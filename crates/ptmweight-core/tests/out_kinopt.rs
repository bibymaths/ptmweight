//! KinOpt's results (spec §5): the workbook's sheets, columns and row order, `run_config.json`, the multistart files,
//! on the invented fixture. Values against KinOpt itself: `gates/a6_outputs.py`.
#![cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt::read_files;
use ptmweight_core::out::kinopt::{kinopt_report, RunMeta};
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::presets::kinopt_fit;
use ptmweight_core::solve::solve_static;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kinopt/files")
}

fn run(extra: &str) -> (ptmweight_core::out::kinopt::KinoptReport, usize, usize) {
    let text = format!("time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 4\n{extra}");
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = read_files(&cfg, &fixture()).unwrap();
    let edges: usize = inputs.layer.edges.iter().map(|e| e.len()).sum();
    let comps: usize = inputs.layer.components.iter().map(|c| c.len()).sum();
    let fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let meta = RunMeta {
        created_utc: "2026-12-28T00:00:00Z".into(),
        results_dir: None,
    };
    (
        kinopt_report(&cfg, &inputs, &fit, &sol, &meta),
        edges,
        comps,
    )
}

fn header(t: &Table) -> Vec<&str> {
    t.columns.iter().map(|(n, _)| n.as_str()).collect()
}

fn sheet<'a>(r: &'a ptmweight_core::out::kinopt::KinoptReport, name: &str) -> &'a Table {
    &r.sheets.iter().find(|(n, _)| n == name).unwrap().1
}

#[test]
fn sheets_columns_and_rows() {
    let (r, edges, comps) = run("");
    let names: Vec<&str> = r.sheets.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "Alpha Values",
            "Beta Values",
            "Summary",
            "Observed",
            "Estimated",
            "Residuals",
            "KKT",
            "KKT Multipliers",
            "Prediction Check",
            "Dropped Kinase Edges",
            "Metadata"
        ]
    );
    let a = sheet(&r, "Alpha Values");
    assert_eq!(
        header(a),
        [
            "Gene",
            "Psite",
            "Kinase",
            "Alpha",
            "Site ID",
            "Gene Symbol",
            "Kinase Symbol",
            "Conditional"
        ]
    );
    assert_eq!(a.rows(), edges);
    let b = sheet(&r, "Beta Values");
    assert_eq!(
        header(b),
        [
            "Kinase",
            "Psite",
            "Beta",
            "Site ID",
            "Kinase Symbol",
            "Status"
        ]
    );
    assert_eq!(b.rows(), comps);
    let times = sheet(&r, "Observed").columns.len() - 4;
    let obs = header(sheet(&r, "Observed"));
    assert_eq!(
        (obs[0], obs[1], obs[2 + times], obs[3 + times]),
        ("GeneID", "Psite", "Site ID", "Gene Symbol")
    );
    assert_eq!(header(sheet(&r, "Estimated"))[0], "Gene");
    assert_eq!(
        header(sheet(&r, "KKT")),
        ["condition", "residual", "tolerance", "passed", "source"]
    );
    assert_eq!(
        header(sheet(&r, "KKT Multipliers")),
        ["kind", "index", "label", "value"]
    );
    assert_eq!(
        header(sheet(&r, "Prediction Check")),
        [
            "Gene",
            "Psite",
            "min_prediction",
            "negative_points",
            "negative",
            "Site ID",
            "Gene Symbol"
        ]
    );
    assert_eq!(
        header(sheet(&r, "Dropped Kinase Edges")),
        [
            "Kinase",
            "Gene",
            "Psite",
            "Kinase Has Data",
            "Site Fitted",
            "Remaining Kinases",
            "Site ID",
            "Gene Symbol",
            "Kinase Symbol"
        ]
    );
    let Some(Col::Str(metrics)) = sheet(&r, "Summary").get("Metric") else {
        panic!()
    };
    let metrics: Vec<&str> = metrics.iter().map(|m| m.as_deref().unwrap()).collect();
    assert_eq!(
        metrics,
        [
            "Success",
            "Message",
            "Iterations",
            "Function Evaluations",
            "Objective (weighted)",
            "SSE",
            "MSE",
            "RMSE",
            "MAE",
            "MAPE",
            "R-squared",
            "Prediction transform",
            "Method",
            "Loss version",
            "Sites with a negative prediction"
        ]
    );
    let Some(Col::Str(keys)) = sheet(&r, "Metadata").get("key") else {
        panic!()
    };
    assert_eq!(keys.len(), 24);
}

#[test]
fn kkt_in_kinopts_layout() {
    let (r, _, _) = run("");
    let k = sheet(&r, "KKT Multipliers");
    let (Some(Col::Str(kind)), Some(Col::Str(label))) = (k.get("kind"), k.get("label")) else {
        panic!()
    };
    let n_sites = sheet(&r, "Observed").rows();
    let n_kinases = {
        let Some(Col::Str(ks)) = sheet(&r, "Beta Values").get("Kinase") else {
            panic!()
        };
        let mut v: Vec<_> = ks.iter().collect();
        v.dedup();
        v.len()
    };
    let eq = kind
        .iter()
        .filter(|k| k.as_deref() == Some("equality"))
        .count();
    assert_eq!(
        eq,
        n_sites + n_kinases,
        "one sum per site and per kinase, as KinOpt"
    );
    assert!(label[0].as_deref().unwrap().starts_with("sum alpha "));
    assert!(label[n_sites].as_deref().unwrap().starts_with("sum beta "));
    let kkt = &r.run_config["kkt"];
    assert!(kkt["passed"].as_bool().unwrap(), "{kkt}");
    assert!(
        kkt["estimated_multipliers"]["conditions"]
            .as_array()
            .unwrap()
            .len()
            == 4
    );
}

#[test]
fn run_config_and_multistart_files() {
    let (r, _, _) = run("");
    let keys: Vec<&str> = r
        .run_config
        .as_object()
        .unwrap()
        .keys()
        .map(|k| k.as_str())
        .collect();
    // KinOpt 0.14.0's order (files mode: no study)
    assert_eq!(
        keys,
        [
            "kinopt_version",
            "git",
            "created_utc",
            "python",
            "config",
            "seeds",
            "selected_start",
            "inputs",
            "time",
            "values",
            "identifiers",
            "kinase_data",
            "network_provenance",
            "genes",
            "loss",
            "baseline_share",
            "control_protein",
            "weight_signs",
            "alpha_prior",
            "negative_predictions",
            "kkt"
        ]
    );
    assert_eq!(
        r.run_config["config"]["input1"],
        fixture().join("input1.csv").display().to_string()
    );
    assert_eq!(r.run_config["inputs"][0]["name"], "input1");
    assert_eq!(r.run_config["seeds"].as_array().unwrap().len(), 4);
    assert_eq!(
        header(&r.multistart_summary),
        [
            "rank",
            "start_id",
            "seed",
            "fun",
            "delta_from_best",
            "success",
            "constr_violation",
            "runtime_s",
            "param_l2_norm",
            "max_residual",
            "kkt_stationarity",
            "kkt_passed",
            "accepted"
        ]
    );
    let Some(Col::I64(rank)) = r.multistart_summary.get("rank") else {
        panic!()
    };
    assert_eq!(rank, &[Some(1), Some(2), Some(3), Some(4)]);
    assert_eq!(&r.multistart_npz[..2], b"PK");
    assert_eq!(r.params.len(), 4);
    assert_eq!(r.params[0].len(), r.param_labels.len());
}

#[test]
fn baseline_share_is_reported_as_kinopt_does() {
    let (r, edges, comps) = run("baseline_share = true");
    let a = sheet(&r, "Alpha Values");
    assert_eq!(&header(a)[8..], ["Baseline Share", "Baseline High"]);
    assert_eq!(a.rows(), edges);
    // α of a site are the kinases' shares of the rest: they sum to 1
    let (Some(Col::Str(site)), Some(Col::F64(alpha))) = (a.get("Site ID"), a.get("Alpha")) else {
        panic!()
    };
    let mut sums = std::collections::BTreeMap::new();
    for (s, v) in site.iter().zip(alpha) {
        *sums.entry(s.clone()).or_insert(0.0) += v.unwrap();
    }
    assert!(sums.values().all(|s| (s - 1.0).abs() < 1e-9), "{sums:?}");
    assert_eq!(
        sheet(&r, "Beta Values").rows(),
        comps,
        "no row for the constant series"
    );
    let labels = &r.kkt_labels;
    assert!(labels.iter().any(|l| l == "constant series"));
    assert!(labels.iter().any(|l| l.starts_with("baseline ")));
    assert_eq!(r.params[0].len(), edges + comps);
}

#[test]
fn json_as_python_dumps_it() {
    use ptmweight_core::inputs::kinopt::py_json_dumps;
    let v = serde_json::json!({"a": [1, 1e-05, 0.1, true, null], "é\"": {}, "x": []});
    // json.dumps({"a": [1, 1e-05, 0.1, True, None], "é\"": {}, "x": []}, indent=2)
    assert_eq!(
        py_json_dumps(&v),
        "{\n  \"a\": [\n    1,\n    1e-05,\n    0.1,\n    true,\n    null\n  ],\n  \"\\u00e9\\\"\": {},\n  \"x\": []\n}"
    );
}

#[test]
fn bundle_lists_every_file_with_its_sha256() {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let text = "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 4\n";
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = read_files(&cfg, &fixture()).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let dir = std::env::temp_dir().join(format!("ptmweight-out-kinopt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let w = ptmweight_core::out::kinopt::write_results(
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
    ] {
        assert!(dir.join(&f).is_file(), "{f}");
    }
    let mut z =
        zip::ZipArchive::new(std::fs::File::open(dir.join(format!("{run}.kinopt.zip"))).unwrap())
            .unwrap();
    let mut read = |n: &str| {
        let mut b = Vec::new();
        z.by_name(&format!("{run}.kinopt/{n}"))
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
    assert_eq!(z.len(), files.len() + 1, "no unlisted file");
    for t in [
        "edge_weights",
        "regulator_weights",
        "observed",
        "estimated",
        "multistart",
        "metrics",
    ] {
        assert!(files.iter().any(|f| f["table"] == t), "core table {t}");
    }
    // every table of the contract is produced, the analyses included (task 7a)
    let missing = m["missing"].as_array().unwrap();
    assert!(
        !missing.iter().any(|x| x["reason"] == "not produced"),
        "{missing:?}"
    );
    // input changes and export id changes are in the manifest (rule 10)
    let codes: Vec<&str> = m["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w["code"].as_str())
        .collect();
    assert!(
        inputs
            .warnings
            .iter()
            .chain(&w)
            .all(|x| codes.contains(&x.code)),
        "{codes:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
