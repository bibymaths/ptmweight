//! TFOpt's results (spec §5): the workbook's sheets, columns and row order, `run_config.json`, `diagnostics.json`,
//! the multistart files and the bundle, on the invented fixture. Values against TFOpt itself: `gates/a6_bundle.py`.
#![cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::{read_files, TfoptInputs};
use ptmweight_core::out::kinopt::RunMeta;
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::out::tfopt::{tfopt_report, TfoptReport};
use ptmweight_core::presets::tfopt_fit;
use ptmweight_core::solve::solve_static;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tfopt/example_files/data")
}

fn setup(extra: &str) -> (TfoptConfig, TfoptInputs) {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 4\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = read_files(&cfg, &data()).unwrap();
    (cfg, inputs)
}

fn run(extra: &str) -> (TfoptReport, TfoptInputs) {
    let (cfg, inputs) = setup(extra);
    let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let meta = RunMeta {
        created_utc: "2026-12-28T00:00:00Z".into(),
        results_dir: None,
    };
    (tfopt_report(&cfg, &inputs, &fit, &sol, &meta), inputs)
}

fn header(t: &Table) -> Vec<&str> {
    t.columns.iter().map(|(n, _)| n.as_str()).collect()
}

fn sheet<'a>(r: &'a TfoptReport, name: &str) -> &'a Table {
    &r.sheets.iter().find(|(n, _)| n == name).unwrap().1
}

fn strs(t: &Table, c: &str) -> Vec<Option<String>> {
    match t.get(c) {
        Some(Col::Str(v)) => v.clone(),
        _ => panic!("{c}"),
    }
}

fn keys(v: &serde_json::Value) -> Vec<&str> {
    v.as_object().unwrap().keys().map(String::as_str).collect()
}

#[test]
fn sheets_columns_and_rows() {
    let (r, inputs) = run("");
    let names: Vec<&str> = r.sheets.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "Alpha Values",
            "Beta Values",
            "Residuals",
            "Observed",
            "Estimated",
            "Optimization Results",
            "KKT Diagnostics",
            "KKT Multipliers",
            "Prediction Check",
            "Entities",
            "Metadata"
        ]
    );
    let a = sheet(&r, "Alpha Values");
    assert_eq!(
        header(a),
        [
            "mRNA",
            "TF",
            "Value",
            "target_id",
            "source_id",
            "target_gene",
            "tf_gene",
            "Conditional"
        ]
    );
    assert_eq!(a.rows(), inputs.edges.len());
    let b = sheet(&r, "Beta Values");
    assert_eq!(
        header(b),
        [
            "TF",
            "PSite",
            "Value",
            "Source",
            "source_id",
            "tf_gene",
            "site_id",
            "Status"
        ]
    );
    assert_eq!(
        b.rows(),
        inputs.tfs.iter().map(|t| t.psites.len()).sum::<usize>()
    );
    let o = sheet(&r, "Observed");
    assert_eq!(header(o)[0], "mRNA");
    assert_eq!(o.rows(), inputs.targets.len());
    assert_eq!(header(o).len(), 1 + inputs.layer.times.len());
    let m = strs(sheet(&r, "Optimization Results"), "Metric");
    let m: Vec<&str> = m.iter().map(|s| s.as_deref().unwrap()).collect();
    assert_eq!(
        m,
        [
            "Objective Value",
            "SSE",
            "MSE",
            "RMSE",
            "MAE",
            "MAPE",
            "R^2",
            "Prediction transform",
            "Method",
            "Targets with a negative prediction"
        ]
    );
    assert_eq!(
        header(sheet(&r, "Prediction Check")),
        ["mRNA", "min_prediction", "negative_points", "negative"]
    );
    assert_eq!(
        header(sheet(&r, "Entities")),
        ["table", "input", "id", "gene"]
    );
    let md = strs(sheet(&r, "Metadata"), "key");
    assert_eq!(md.len(), 13);
    assert_eq!(md[0].as_deref(), Some("tool"));
    assert_eq!(md[12].as_deref(), Some("weight_signs"));
}

#[test]
fn kkt_in_tfopts_padded_layout() {
    let (r, inputs) = run("");
    let k = sheet(&r, "KKT Diagnostics");
    assert_eq!(header(k), ["condition", "residual", "tolerance", "passed"]);
    let m = sheet(&r, "KKT Multipliers");
    let (kind, label) = (strs(m, "kind"), strs(m, "label"));
    let eq: Vec<&str> = kind
        .iter()
        .zip(&label)
        .filter(|(k, _)| k.as_deref() == Some("equality"))
        .map(|(_, l)| l.as_deref().unwrap())
        .collect();
    assert_eq!(eq.len(), inputs.targets.len() + inputs.tfs.len());
    assert_eq!(eq[0], format!("sum alpha {}", inputs.targets[0].mrna));
    assert_eq!(
        eq[inputs.targets.len()],
        format!("sum beta {}", inputs.tfs[0].tf)
    );
    // padding is fixed at 0: active at both bounds, with zero multipliers
    let Some(Col::F64(v)) = m.get("value") else {
        panic!()
    };
    let n_reg = inputs
        .targets
        .iter()
        .map(|t| inputs.edges.iter().filter(|e| e.mrna == t.mrna).count())
        .max()
        .unwrap();
    let pads = inputs.targets.len() * n_reg - inputs.edges.len();
    let pad_rows: Vec<f64> = label
        .iter()
        .zip(v)
        .filter(|(l, _)| l.as_deref().unwrap().ends_with(" padding"))
        .map(|(_, v)| v.unwrap())
        .collect();
    assert_eq!(pad_rows.len(), 2 * pads);
    assert!(pad_rows.iter().all(|v| *v == 0.0));
    assert_eq!(
        r.kkt_labels.len(),
        inputs.targets.len() * n_reg + sheet(&r, "Beta Values").rows()
    );
}

#[test]
fn run_config_diagnostics_and_multistart_files() {
    let (r, _) = run("");
    assert_eq!(
        keys(&r.run_config),
        [
            "tfopt_version",
            "git",
            "created_utc",
            "python",
            "config",
            "seeds",
            "selected_start",
            "selected",
            "inputs",
            "network_folder",
            "study",
            "network_provenance",
            "identifiers",
            "time",
            "values",
            "weight_signs",
            "genes",
            "tf_sources",
            "gaps",
            "tf_data",
            "negative_predictions",
            "loss",
            "kkt"
        ]
    );
    assert_eq!(keys(&r.run_config["config"])[0], "input1");
    assert_eq!(keys(&r.run_config["config"]).len(), 44);
    assert_eq!(
        keys(&r.diagnostics),
        [
            "loss_version",
            "penalty_scale",
            "data_fitting_loss",
            "regularization_loss",
            "constraint_penalty",
            "total_penalized_objective",
            "start_seed",
            "prediction_transform",
            "n_starts",
            "jitter_frac",
            "seed",
            "n_jobs",
            "threads_per_worker",
            "success",
            "accepted",
            "message",
            "constraint_violation",
            "method",
            "SSE",
            "MSE",
            "RMSE",
            "MAE",
            "MAPE",
            "R^2",
            "projected_gradient_inf",
            "feasible",
            "stationary",
            "finite_gradient",
            "final_error",
            "runtime_s",
            "nit",
            "negative_prediction_targets",
            "kkt_passed",
            "kkt_stationarity",
            "kkt_primal_feasibility",
            "kkt_dual_feasibility",
            "kkt_complementary_slackness"
        ]
    );
    let s = &r.multistart_summary;
    assert_eq!(
        header(s),
        [
            "start_id",
            "fun",
            "success",
            "constraint_violation",
            "nit",
            "runtime_s",
            "final_error",
            "feasible",
            "accepted",
            "kkt_passed",
            "kkt_stationarity",
            "kkt_primal_feasibility",
            "kkt_dual_feasibility",
            "kkt_complementary_slackness",
            "seed",
            "rank"
        ]
    );
    assert_eq!(s.rows(), 4);
    let Some(Col::I64(rank)) = s.get("rank") else {
        panic!()
    };
    assert_eq!(rank, &[Some(1), Some(2), Some(3), Some(4)]);
    // the npz holds X, fun, success, start_id and params, in the summary's order
    let names = npz_names(&r.multistart_npz);
    assert_eq!(
        names,
        [
            "X.npy",
            "fun.npy",
            "success.npy",
            "start_id.npy",
            "params.npy"
        ]
    );
}

fn npz_names(bytes: &[u8]) -> Vec<String> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    (0..z.len())
        .map(|i| z.by_index(i).unwrap().name().unwrap().to_string())
        .collect()
}

#[test]
fn baseline_share_is_reported_as_tfopt_does() {
    let (r, inputs) = run("baseline_share = true");
    let a = sheet(&r, "Alpha Values");
    assert_eq!(&header(a)[8..], ["Baseline Share", "Baseline High"]);
    assert!(strs(a, "TF")
        .iter()
        .all(|t| t.as_deref() != Some("(baseline)")));
    // the fit's vector carries the constant series: its α slot per target and its β
    assert!(r.kkt_labels.iter().any(|l| l.ends_with(" (baseline)")));
    assert_eq!(r.kkt_labels.last().unwrap(), "beta (baseline) TF");
    assert!(r.run_config["baseline_share"]["enabled"].as_bool().unwrap());
    let names = npz_names(&r.multistart_npz);
    assert_eq!(names.last().unwrap(), "baseline_share.npy");
    // X is the reported vector: no α slot and no β of the constant series
    let width = r.params[0].len();
    assert_eq!(width, r.param_labels.len());
    assert!(r.param_labels.iter().all(|l| !l.contains("(baseline)")));
    let _ = inputs;
}

#[test]
fn bundle_lists_every_file_with_its_sha256() {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let (cfg, inputs) = setup("");
    let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let dir = std::env::temp_dir().join(format!("ptmweight-out-tfopt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    ptmweight_core::out::tfopt::write_results(
        &dir,
        &cfg,
        &inputs,
        &fit,
        &sol,
        None,
        &ptmweight_core::out::WriteOptions::at("2026-12-28T00:00:00Z"),
    )
    .unwrap();
    let run = dir.file_name().unwrap().to_string_lossy().to_string();
    for f in [
        format!("{run}.sbml"),
        format!("{run}.sbgn"),
        format!("{run}.qual/Species.csv"),
        "run_config.json".into(),
        "diagnostics.json".into(),
        "multistart_summary.csv".into(),
        "multistart_params.npz".into(),
        "unresolved_entities.csv".into(),
        "tfopt_results.xlsx".into(),
    ] {
        assert!(dir.join(&f).is_file(), "{f}");
    }
    let mut z =
        zip::ZipArchive::new(std::fs::File::open(dir.join(format!("{run}.tfopt.zip"))).unwrap())
            .unwrap();
    let mut read = |n: &str| {
        let mut b = Vec::new();
        z.by_name(&format!("{run}.tfopt/{n}"))
            .unwrap()
            .read_to_end(&mut b)
            .unwrap();
        b
    };
    let m: serde_json::Value = serde_json::from_slice(&read("manifest.json")).unwrap();
    let files = m["files"].as_array().unwrap();
    for f in files {
        let b = read(f["path"].as_str().unwrap());
        let h: String = Sha256::digest(&b)
            .iter()
            .map(|x| format!("{x:02x}"))
            .collect();
        assert_eq!(
            (h.as_str(), b.len() as u64),
            (f["sha256"].as_str().unwrap(), f["bytes"].as_u64().unwrap())
        );
    }
    let rc = String::from_utf8(read("provenance/run_config.json")).unwrap();
    assert_eq!(z.len(), files.len() + 1, "no unlisted file");
    let listed: Vec<&str> = files.iter().filter_map(|f| f["table"].as_str()).collect();
    for t in [
        "edge_weights",
        "regulator_weights",
        "observed",
        "estimated",
        "residuals",
        "multistart",
        "metrics",
        "entities",
        "reconstruction",
        "tf_series",
    ] {
        assert!(listed.contains(&t), "{t}");
    }
    // the reconstruction from the reported weights reproduces Estimated
    assert!(m["missing"]
        .as_array()
        .unwrap()
        .iter()
        .all(|x| x["item"] != "table reconstruction"));
    // the files the user gave are copied, the bundle names no folder of this computer
    assert!(!rc.contains(&data().display().to_string()));
    assert_eq!(m["source_inputs"].as_array().unwrap().len(), 2);
    let _ = std::fs::remove_dir_all(&dir);
}
