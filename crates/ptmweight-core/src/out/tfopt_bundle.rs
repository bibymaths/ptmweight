//! TFOpt's run bundle, contract 1.2 (`tfopt.bundle.build.make_bundle`), from a report: the tables of `build_tables`
//! (the analysis tables are listed in `missing` until they exist), provenance with the run's paths made shareable,
//! the parameter array, the re-simulation tables and the manifest. Zip entries carry the zip epoch (spec §5).
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};

use crate::analysis::tfopt as analysis;
use crate::config::TfoptConfig;
use crate::inputs::kinopt::{py_json_dumps, py_json_dumps_sorted};
use crate::inputs::tfopt::TfoptInputs;
use crate::kernels::{ops, Kernel};
use crate::out::kinopt_bundle::{
    arrow_name, bools, f64s, hex, i64s, site, strs, BundleFile, MAX_INPUT_BYTES,
};
use crate::out::table::{contract, npy, zip_files, Col, Table};
use crate::out::tfopt::TfoptReport;
use crate::presets::StaticFit;
use crate::warning::Warning;

/// `workbook_signals`: where each component's series comes from, in Beta Values order.
fn component_sources(inputs: &TfoptInputs) -> Vec<String> {
    inputs
        .tfs
        .iter()
        .flat_map(|t| t.psites.iter().zip(&t.sources))
        .map(|(p, s)| {
            if !p.is_empty() {
                "input1 phosphosite"
            } else if s == "mrna" {
                "input3 mRNA fallback"
            } else {
                "input1 protein"
            }
            .to_string()
        })
        .collect()
}

/// The analysis tables of the bundle (`network_readout`, `_network_tables`, `curve_similarity`) and their
/// warnings, from the report's Alpha Values, Beta Values, Observed and Estimated sheets and the series the model
/// used. In smooth mode these sheets hold the static (λ = ∞) solution (spec §6), and so do the tables.
pub fn readout_tables(
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    fit: &StaticFit,
    report: &TfoptReport,
) -> (Vec<(&'static str, Table)>, Vec<String>) {
    let sheet = |n: &str| &report.sheets.iter().find(|(s, _)| s == n).unwrap().1;
    let l = fit.objective.layer();
    let times = &l.times;
    let (lower, upper) = (cfg.lower_bound, cfg.upper_bound);
    let (a, b, est) = (
        sheet("Alpha Values"),
        sheet("Beta Values"),
        sheet("Estimated"),
    );
    let av = f64s(a, "Value");
    let (btf, bsite) = (
        strs(b, "TF"),
        strs(b, "PSite").iter().map(site).collect::<Vec<_>>(),
    );
    let (bvals, bsid) = (f64s(b, "Value"), strs(b, "site_id"));
    let sources = component_sources(inputs);
    let has_baseline = cfg.baseline_share;
    let bsh = if has_baseline {
        f64s(a, "Baseline Share")
    } else {
        vec![]
    };
    let tcols: Vec<Vec<Option<f64>>> = (0..times.len())
        .map(|i| f64s(est, &est.columns[1 + i].0))
        .collect();
    let obs = sheet("Observed");
    let ocols: Vec<Vec<Option<f64>>> = (0..times.len())
        .map(|i| f64s(obs, &obs.columns[1 + i].0))
        .collect();
    let comps: Vec<analysis::Component> = (0..btf.len())
        .map(|q| analysis::Component {
            tf: btf[q].clone().unwrap_or_default(),
            psite: bsite[q].clone().unwrap_or_default(),
            beta: bvals[q].unwrap(),
            series: l.x[q * l.tp..q * l.tp + l.t].to_vec(),
            source: sources[q].clone(),
            site_id: bsid[q].clone(),
        })
        .collect();
    let targets: Vec<analysis::Target> = inputs
        .targets
        .iter()
        .enumerate()
        .map(|(k, tg)| {
            let r = l.edge_ptr[k]..l.edge_ptr[k + 1];
            analysis::Target {
                mrna: tg.mrna.clone(),
                observed: ocols.iter().map(|c| c[k].unwrap_or(f64::NAN)).collect(),
                estimated: tcols.iter().map(|c| c[k].unwrap_or(f64::NAN)).collect(),
                baseline: if has_baseline && !r.is_empty() {
                    bsh[r.start].unwrap()
                } else {
                    0.0
                },
                edges: r
                    .map(|e| (l.regulators[l.edge_reg[e]].clone(), av[e].unwrap()))
                    .collect(),
            }
        })
        .collect();
    analysis::analyze(
        times,
        cfg.prediction_transform,
        lower,
        upper,
        3,
        3,
        &comps,
        &targets,
    )
}

/// `RECONSTRUCTION_TOL`.
const RECONSTRUCTION_TOL: f64 = 1e-10;
/// `api._PATH_FIELDS`.
const PATH_FIELDS: [&str; 8] = [
    "input1",
    "input3",
    "input4",
    "results_dir",
    "copy_to_ode_data_dir",
    "network",
    "ids",
    "study",
];

fn input_text(name: &str) -> &'static str {
    match name {
        "input1" => "TF series the model read: accessions, minutes, linear fold changes",
        "input3" => "mRNA series the model read: accessions, minutes, linear fold changes",
        "input4" => "TF -> target edges taken from the network, with the sign of each edge",
        "input1_source" => "input1 as given by the user",
        "input3_source" => "input3 as given by the user",
        "data_source" => "data.xlsx of the study folder, as given by the user",
        _ => "id table (ptmweave map --key) as given by the user",
    }
}

/// `os.path.abspath`: absolute against the working folder, `.` and `..` removed lexically.
fn abspath(p: &str) -> PathBuf {
    let full = std::path::absolute(p).unwrap_or_else(|_| PathBuf::from(p));
    let mut out = PathBuf::new();
    for c in full.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

/// `_shared_paths`: every path of the run, as recorded and absolute, to its form relative to the study folder (or
/// the folder holding the results folder), or its last part outside it.
fn shared_paths(rc: &Value) -> BTreeMap<String, String> {
    let cfg = &rc["config"];
    let mut given: Vec<String> = PATH_FIELDS
        .iter()
        .filter_map(|k| cfg[*k].as_str().map(str::to_string))
        .collect();
    given.extend(
        rc["inputs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|i| i["path"].as_str().map(str::to_string)),
    );
    given.extend(rc["network_folder"].as_str().map(str::to_string));
    let base = match cfg["study"].as_str() {
        Some(s) => {
            let b = abspath(s);
            if crate::vfs::is_file(&b) {
                b.parent().map(Path::to_path_buf).unwrap_or(b)
            } else {
                b
            }
        }
        None => abspath(cfg["results_dir"].as_str().unwrap_or("."))
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default(),
    };
    let mut shared = BTreeMap::new();
    shared.insert(base.display().to_string(), ".".to_string());
    for path in given.iter().filter(|p| !p.is_empty()) {
        let full = abspath(path);
        let to = match full.strip_prefix(&base) {
            Ok(r) if r.as_os_str().is_empty() => ".".to_string(),
            Ok(r) => r
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join("/"),
            Err(_) => full
                .file_name()
                .map(|n| n.to_string_lossy().to_string())
                .unwrap_or_default(),
        };
        shared.insert(path.clone(), to.clone());
        shared.insert(full.display().to_string(), to);
    }
    shared
}

fn with_shared_paths(v: &Value, shared: &BTreeMap<String, String>) -> Value {
    match v {
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| (k.clone(), with_shared_paths(x, shared)))
                .collect(),
        ),
        Value::Array(a) => Value::Array(a.iter().map(|x| with_shared_paths(x, shared)).collect()),
        Value::String(s) if Path::new(s).is_absolute() => {
            json!(shared.get(s).cloned().unwrap_or_else(|| s.clone()))
        }
        x => x.clone(),
    }
}

/// `_record_with_shared_paths`: run_config.json as the bundle records it.
fn public_record(rc: &Value, shared: &BTreeMap<String, String>) -> Value {
    let mut out = with_shared_paths(rc, shared);
    for k in PATH_FIELDS {
        if let Some(s) = out["config"][k].as_str().map(str::to_string) {
            out["config"][k] = json!(shared.get(&s).cloned().unwrap_or(s));
        }
    }
    if let Some(items) = out["inputs"].as_array_mut() {
        for i in items {
            if let Some(s) = i["path"].as_str().map(str::to_string) {
                i["path"] = json!(shared.get(&s).cloned().unwrap_or(s));
            }
        }
    }
    if let Some(s) = out["network_folder"].as_str().map(str::to_string) {
        out["network_folder"] = json!(shared.get(&s).cloned().unwrap_or(s));
    }
    out
}

/// `_tidy_series`: mrna, time, value (`melt`: time by time).
fn tidy(sheet: &Table, times: &[f64]) -> Table {
    let names: Vec<&String> = sheet.columns.iter().map(|(n, _)| n).collect();
    let m = strs(sheet, names[0]);
    let (mut mr, mut tm, mut val) = (vec![], vec![], vec![]);
    for (i, t) in times.iter().enumerate() {
        let v = f64s(sheet, names[1 + i]);
        for r in 0..m.len() {
            mr.push(m[r].clone());
            tm.push(Some(*t));
            val.push(v[r]);
        }
    }
    Table::new()
        .col("mrna", Col::Str(mr))
        .col("time", Col::F64(tm))
        .col("value", Col::F64(val))
}

/// Groups of consecutive-or-not equal keys in first-seen order (`groupby(sort=False)`).
fn groups(keys: &[Option<String>]) -> Vec<(Option<String>, Vec<usize>)> {
    let mut out: Vec<(Option<String>, Vec<usize>)> = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        match out.iter_mut().find(|(x, _)| x == k) {
            Some((_, v)) => v.push(i),
            None => out.push((k.clone(), vec![i])),
        }
    }
    out
}

/// `fun.rank(method="first")`.
fn rank_first(v: &[f64]) -> Vec<i64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
    let mut r = vec![0; v.len()];
    for (pos, &i) in idx.iter().enumerate() {
        r[i] = pos as i64 + 1;
    }
    r
}

/// The bundle `<run>.tfopt.zip` of a report. `created_utc` is the bundle's own time (the run's is in the report).
#[allow(clippy::too_many_arguments)]
pub fn tfopt_bundle(
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    fit: &StaticFit,
    report: &TfoptReport,
    run: &str,
    created_utc: &str,
    logs: &[(String, Vec<u8>)],
    extra_warnings: &[Warning],
    smooth: Option<&crate::smooth::fit::SmoothFit>,
) -> Result<Vec<u8>, String> {
    let schema = if smooth.is_some() { "1.3" } else { "1.2" };
    let c = contract("tfopt", schema);
    let rc = &report.run_config;
    let sheet = |n: &str| &report.sheets.iter().find(|(s, _)| s == n).unwrap().1;
    let l = fit.objective.layer();
    let times = &l.times;
    let (lower, upper) = (cfg.lower_bound, cfg.upper_bound);
    let has_baseline = cfg.baseline_share;
    let mut tables: Vec<(&str, Table)> = Vec::new();
    let (mut warnings, mut missing, skipped) = (
        Vec::<Value>::new(),
        Vec::<Value>::new(),
        Vec::<Value>::new(),
    );

    // edge_weights, entities, regulator_weights
    let a = sheet("Alpha Values");
    let n_alpha = a.rows();
    let (am, atf) = (strs(a, "mRNA"), strs(a, "TF"));
    let av = f64s(a, "Value");
    tables.push((
        "edge_weights",
        Table::new()
            .col("mrna", Col::Str(am.clone()))
            .col("tf", Col::Str(atf.clone()))
            .col("alpha", Col::F64(av.clone()))
            .col("target_id", Col::Str(strs(a, "target_id")))
            .col("source_id", Col::Str(strs(a, "source_id")))
            .col("target_gene", Col::Str(strs(a, "target_gene")))
            .col("tf_gene", Col::Str(strs(a, "tf_gene")))
            .col(
                "network_sign",
                Col::i64(inputs.edges.iter().map(|e| e.network_sign)),
            )
            .col("conditional", Col::Bool(bools(a, "Conditional")))
            .col(
                "baseline_share",
                Col::F64(if has_baseline {
                    f64s(a, "Baseline Share")
                } else {
                    vec![None; n_alpha]
                }),
            )
            .col(
                "baseline_high",
                Col::Bool(if has_baseline {
                    bools(a, "Baseline High")
                } else {
                    vec![None; n_alpha]
                }),
            ),
    ));
    let ent = sheet("Entities").clone();
    tables.push(("entities", ent));
    let b = sheet("Beta Values");
    let n_beta = b.rows();
    let (btf, bsite) = (
        strs(b, "TF"),
        strs(b, "PSite").iter().map(site).collect::<Vec<_>>(),
    );
    let (bvals, bsid) = (f64s(b, "Value"), strs(b, "site_id"));
    tables.push((
        "regulator_weights",
        Table::new()
            .col("tf", Col::Str(btf.clone()))
            .col("component", Col::Str(bsite.clone()))
            .col("source", Col::Str(strs(b, "Source")))
            .col("beta", Col::F64(bvals.clone()))
            .col("lower", Col::f64(vec![lower; n_beta]))
            .col("upper", Col::f64(vec![upper; n_beta]))
            .col("source_id", Col::Str(strs(b, "source_id")))
            .col("site_id", Col::Str(bsid.clone()))
            .col("tf_gene", Col::Str(strs(b, "tf_gene")))
            .col("beta_status", Col::Str(strs(b, "Status"))),
    ));
    let data = &rc["tf_data"];
    let len = |v: &Value| v.as_array().map_or(0, |a| a.len());
    if data.is_object() {
        if len(&data["dropped_edges"]) > 0 {
            warnings.push(json!({"code": "tf_data_fallback", "message": format!(
                "tf_data_fallback = {}: {} TF(s) without data, {} edge(s) not fitted (manifest tf_data)",
                data["fallback"].as_str().unwrap_or(""), len(&data["tfs_without_data"]), len(&data["dropped_edges"]))}));
        }
        if len(&data["conditional_targets"]) > 0 {
            warnings.push(json!({"code": "conditional_weights", "message": format!(
                "{} target(s) lost a TF: {}", len(&data["conditional_targets"]),
                data["conditional_weights"].as_str().unwrap_or(""))}));
        }
        if len(&data["own_gene_edges"]) > 0 {
            warnings.push(json!({"code": "own_gene_edges", "message": format!(
                "{} TF(s) regulate their own gene (manifest tf_data.own_gene_edges)", len(&data["own_gene_edges"]))}));
        }
    }
    let obs_sheet = sheet("Observed");
    let est = sheet("Estimated");
    // contract 1.3: the smooth-mode tables (spec §6)
    if let Some(sf) = smooth {
        let get = |n: &str| &tables.iter().find(|(m, _)| *m == n).unwrap().1;
        let st = crate::out::smooth::smooth_tables(
            sf,
            fit,
            &crate::out::smooth::Source {
                ew: get("edge_weights"),
                ew_ids: &["mrna", "tf"],
                conditional: "conditional",
                rw: get("regulator_weights"),
                rw_ids: &["tf", "component"],
                beta_status: "beta_status",
            },
        );
        tables.extend(st.tables);
    }
    tables.push(("observed", tidy(obs_sheet, times)));
    tables.push(("estimated", tidy(est, times)));
    tables.push(("residuals", tidy(sheet("Residuals"), times)));

    // multistart, convergence, multistart_parameters: every start in start order
    let ms = &report.multistart_summary;
    let ms_start = i64s(ms, "start_id");
    let mut order: Vec<usize> = (0..report.params.len()).collect();
    order.sort_by_key(|&i| report.start_ids[i]);
    let row_of = |s: i64| ms_start.iter().position(|x| *x == Some(s)).unwrap();
    let starts: Vec<i64> = order.iter().map(|&i| report.start_ids[i]).collect();
    let rows: Vec<usize> = starts.iter().map(|s| row_of(*s)).collect();
    let pickf = |c: &str| {
        let v = f64s(ms, c);
        rows.iter().map(|&r| v[r]).collect::<Vec<_>>()
    };
    let pickb = |c: &str| {
        let v = bools(ms, c);
        rows.iter().map(|&r| v[r]).collect::<Vec<_>>()
    };
    let picki = |c: &str| {
        let v = i64s(ms, c);
        rows.iter().map(|&r| v[r]).collect::<Vec<_>>()
    };
    let selected = rc["selected_start"].as_i64().unwrap();
    tables.push((
        "multistart",
        Table::new()
            .col("start", Col::i64(starts.clone()))
            .col("seed", Col::I64(picki("seed")))
            .col("objective", Col::F64(pickf("fun")))
            .col("success", Col::Bool(pickb("success")))
            .col("residual", Col::F64(pickf("constraint_violation")))
            .col("accepted", Col::Bool(pickb("accepted")))
            .col("selected", Col::bool(starts.iter().map(|s| *s == selected))),
    ));
    let fun: Vec<f64> = pickf("fun").iter().map(|v| v.unwrap_or(f64::NAN)).collect();
    let best = fun.iter().copied().fold(f64::INFINITY, f64::min);
    tables.push((
        "convergence",
        Table::new()
            .col("start", Col::i64(starts.clone()))
            .col("rank", Col::i64(rank_first(&fun)))
            .col("objective", Col::F64(pickf("fun")))
            .col(
                "delta_from_best",
                Col::F64(fun.iter().map(|f| Some(f - best)).collect()),
            )
            .col("success", Col::Bool(pickb("success")))
            .col("constr_violation", Col::F64(pickf("constraint_violation")))
            .col("runtime_s", Col::F64(pickf("runtime_s")))
            .col(
                "param_l2_norm",
                Col::f64(
                    order
                        .iter()
                        .map(|&i| report.params[i].iter().map(|v| v * v).sum::<f64>().sqrt()),
                ),
            )
            .col("nit", Col::I64(picki("nit")))
            .col("final_error", Col::F64(pickf("final_error")))
            .col("feasible", Col::Bool(pickb("feasible")))
            .col("kkt_passed", Col::Bool(pickb("kkt_passed")))
            .col("kkt_stationarity", Col::F64(pickf("kkt_stationarity")))
            .col(
                "kkt_primal_feasibility",
                Col::F64(pickf("kkt_primal_feasibility")),
            )
            .col(
                "kkt_dual_feasibility",
                Col::F64(pickf("kkt_dual_feasibility")),
            )
            .col(
                "kkt_complementary_slackness",
                Col::F64(pickf("kkt_complementary_slackness")),
            ),
    ));
    let sid_of = |tf: &str, comp: &Option<String>| {
        btf.iter()
            .zip(&bsite)
            .position(|(t, s)| t.as_deref() == Some(tf) && s == comp)
            .and_then(|q| bsid[q].clone())
    };
    let mut mp = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    for (s, &i) in starts.iter().zip(&order) {
        for r in &report.param_rows {
            mp.0.push(*s);
            mp.1.push(r.index as i64);
            mp.2.push(r.kind);
            mp.3.push(r.mrna.clone());
            mp.4.push(r.tf.clone());
            mp.5.push(r.component.clone());
            mp.6.push(report.params[i][r.index]);
            mp.7.push(if r.kind == "beta" {
                sid_of(&r.tf, &r.component)
            } else {
                None
            });
        }
    }
    tables.push((
        "multistart_parameters",
        Table::new()
            .col("start", Col::i64(mp.0))
            .col("index", Col::i64(mp.1))
            .col("parameter", Col::str(mp.2))
            .col("mrna", Col::Str(mp.3))
            .col("tf", Col::str(mp.4))
            .col("component", Col::Str(mp.5))
            .col("value", Col::f64(mp.6))
            .col("site_id", Col::Str(mp.7)),
    ));
    if let Some(i) = order.iter().position(|&i| report.start_ids[i] == selected) {
        let x = &report.params[order[i]];
        let wb: Vec<f64> = av.iter().chain(&bvals).map(|v| v.unwrap()).collect();
        let diff = report
            .param_rows
            .iter()
            .zip(&wb)
            .map(|(r, w)| (x[r.index] - w).abs())
            .fold(0.0f64, f64::max);
        if diff > 1e-8 {
            warnings.push(json!({"code": "selected_start_differs", "message": format!(
                "the selected start's parameters differ from the workbook by up to {} (the workbook holds the polished fit)",
                crate::warning::py_gp(diff, 3))}));
        }
    }

    // metrics: pd.to_numeric of the Optimization Results values, the rest as text
    let summ = sheet("Optimization Results");
    let Some(Col::Mixed(vals)) = summ.get("Value") else {
        unreachable!()
    };
    let num: Vec<Option<f64>> = vals
        .iter()
        .map(|v| match v {
            Value::Number(n) => n.as_f64(),
            Value::Bool(b) => Some(*b as u8 as f64),
            Value::String(s) => s.trim().parse::<f64>().ok().filter(|x| x.is_finite()),
            _ => None,
        })
        .collect();
    let text: Vec<Option<String>> = vals
        .iter()
        .zip(&num)
        .map(|(v, n)| match (n, v) {
            (Some(_), _) | (None, Value::Null) => None,
            (None, Value::String(s)) => Some(s.clone()),
            (None, x) => Some(x.to_string()),
        })
        .collect();
    tables.push((
        "metrics",
        Table::new()
            .col("metric", Col::Str(strs(summ, "Metric")))
            .col("value", Col::F64(num))
            .col("text", Col::Str(text)),
    ));

    // constraint_checks: sums per mRNA and per TF, and the values out of their bounds
    let tol = cfg.feasibility_tol;
    let mut cc = (vec![], vec![], vec![], vec![]);
    for (g, idx) in groups(&am) {
        let r = (idx.iter().map(|&q| av[q].unwrap()).sum::<f64>() - 1.0).abs();
        cc.0.push("alpha_sum".to_string());
        cc.1.push(g.unwrap_or_default());
        cc.2.push(r);
        cc.3.push(r <= tol);
    }
    for (tf, idx) in groups(&btf) {
        let r = (idx.iter().map(|&q| bvals[q].unwrap()).sum::<f64>() - 1.0).abs();
        cc.0.push("beta_sum".into());
        cc.1.push(tf.unwrap_or_default());
        cc.2.push(r);
        cc.3.push(r <= tol);
    }
    for q in 0..n_alpha {
        let v = av[q].unwrap();
        let r = (0.0 - v).max(v - 1.0);
        if r > tol {
            cc.0.push("alpha_bound".into());
            cc.1.push(format!(
                "{} {}",
                am[q].as_deref().unwrap_or(""),
                atf[q].as_deref().unwrap_or("")
            ));
            cc.2.push(r);
            cc.3.push(false);
        }
    }
    for q in 0..n_beta {
        let v = bvals[q].unwrap();
        let r = (lower - v).max(v - upper);
        if r > tol {
            cc.0.push("beta_bound".into());
            cc.1.push(format!(
                "{} {}",
                btf[q].as_deref().unwrap_or(""),
                bsite[q].as_deref().unwrap_or("TF")
            ));
            cc.2.push(r);
            cc.3.push(false);
        }
    }
    tables.push((
        "constraint_checks",
        Table::new()
            .col("check", Col::str(cc.0))
            .col("label", Col::str(cc.1))
            .col("residual", Col::f64(cc.2))
            .col("tolerance", Col::f64(vec![tol; cc.3.len()]))
            .col("passed", Col::bool(cc.3)),
    ));
    let k = sheet("KKT Diagnostics");
    let kkt_source = rc["kkt"]["source"].as_str().map(str::to_string);
    tables.push((
        "kkt_conditions",
        Table::new()
            .col("condition", Col::Str(strs(k, "condition")))
            .col("residual", Col::F64(f64s(k, "residual")))
            .col("tolerance", Col::F64(f64s(k, "tolerance")))
            .col("passed", Col::Bool(bools(k, "passed")))
            .col("source", Col::Str(vec![kkt_source; k.rows()])),
    ));
    tables.push(("kkt_multipliers", sheet("KKT Multipliers").clone()));
    let pc = sheet("Prediction Check");
    tables.push((
        "prediction_check",
        Table::new()
            .col("mrna", Col::Str(strs(pc, "mRNA")))
            .col("min_prediction", Col::F64(f64s(pc, "min_prediction")))
            .col("negative_points", Col::I64(i64s(pc, "negative_points")))
            .col("negative", Col::Bool(bools(pc, "negative"))),
    ));

    // tf_activity, contributions, reconstruction and resim tf_series (`_signal_tables`): the series the model used
    // `workbook_signals`: where each component's series comes from
    let sources = component_sources(inputs);
    let mut activity: Vec<Vec<f64>> = Vec::new();
    let (mut ts, mut q) = ((vec![], vec![], vec![], vec![], vec![], vec![]), 0);
    for j in 0..l.regulators.len() {
        let mut total = vec![0.0; l.t];
        for c in l.comp_ptr[j]..l.comp_ptr[j + 1] {
            let beta = bvals[q].unwrap();
            for (t, tot) in total.iter_mut().enumerate() {
                let v = l.x[c * l.tp + t];
                *tot += beta * v;
                ts.0.push(btf[q].clone());
                ts.1.push(bsite[q].clone());
                ts.2.push(Some(sources[q].clone()));
                ts.3.push(times[t]);
                ts.4.push(v);
                ts.5.push(bsid[q].clone());
            }
            q += 1;
        }
        activity.push(total);
    }
    let (mut ta_tf, mut ta_t, mut ta_v) = (vec![], vec![], vec![]);
    for (j, act) in activity.iter().enumerate() {
        for (t, v) in act.iter().enumerate() {
            ta_tf.push(l.regulators[j].clone());
            ta_t.push(times[t]);
            ta_v.push(*v);
        }
    }
    tables.push((
        "tf_activity",
        Table::new()
            .col("tf", Col::str(ta_tf))
            .col("time", Col::f64(ta_t))
            .col("activity", Col::f64(ta_v)),
    ));
    let bsh = if has_baseline {
        f64s(a, "Baseline Share")
    } else {
        vec![]
    };
    let tcols: Vec<Vec<Option<f64>>> = (0..times.len())
        .map(|i| f64s(est, &est.columns[1 + i].0))
        .collect();
    let (mut co, mut rec_err) = ((vec![], vec![], vec![], vec![]), Vec::new());
    for (k, tg) in inputs.targets.iter().enumerate() {
        let r = l.edge_ptr[k]..l.edge_ptr[k + 1];
        let b0 = if has_baseline && !r.is_empty() {
            bsh[r.start].unwrap()
        } else {
            0.0
        };
        let mut total = vec![0.0; l.t];
        for e in r.clone() {
            let alpha = av[e].unwrap();
            let act = &activity[l.edge_reg[e]];
            for t in 0..l.t {
                let mut c = if alpha == 0.0 { 0.0 } else { alpha * act[t] };
                if b0 != 0.0 {
                    c *= 1.0 - b0;
                }
                total[t] += c;
                co.0.push(tg.mrna.clone());
                co.1.push(l.regulators[l.edge_reg[e]].clone());
                co.2.push(times[t]);
                co.3.push(c);
            }
        }
        if b0 != 0.0 {
            total.iter_mut().for_each(|v| *v += b0);
        }
        let mut y = vec![0.0; l.t];
        ops::transform(
            Kernel::Scalar,
            &total,
            cfg.prediction_transform,
            &mut y,
            None,
        );
        let err = if r.is_empty() {
            f64::NAN
        } else {
            (0..l.t)
                .map(|t| (y[t] - tcols[t][k].unwrap_or(f64::NAN)).abs())
                .fold(0.0f64, f64::max)
        };
        rec_err.push(err);
    }
    tables.push((
        "contributions",
        Table::new()
            .col("mrna", Col::str(co.0))
            .col("tf", Col::str(co.1))
            .col("time", Col::f64(co.2))
            .col("contribution", Col::f64(co.3)),
    ));
    tables.push((
        "reconstruction",
        Table::new()
            .col(
                "mrna",
                Col::str(inputs.targets.iter().map(|t| t.mrna.clone())),
            )
            .col(
                "max_abs_error",
                Col::F64(
                    rec_err
                        .iter()
                        .map(|e| e.is_finite().then_some(*e))
                        .collect(),
                ),
            )
            .col(
                "tolerance",
                Col::f64(vec![RECONSTRUCTION_TOL; rec_err.len()]),
            )
            .col(
                "reproduced",
                Col::bool(
                    rec_err
                        .iter()
                        .map(|e| e.is_finite() && *e <= RECONSTRUCTION_TOL),
                ),
            ),
    ));

    // the analyses of `network_readout`, `_network_tables` and `curve_similarity`, from the same series
    let (analysis_tables, analysis_warnings) = readout_tables(cfg, inputs, fit, report);
    tables.extend(analysis_tables);
    for w in analysis_warnings {
        warnings.push(json!({"code": "analysis", "message": w}));
    }

    // provenance, with the run's paths made shareable
    let shared = shared_paths(rc);
    let public = public_record(rc, &shared);
    let mut prov: Vec<(String, Vec<u8>)> = vec![
        (
            format!("provenance/{}", cfg.out_file),
            crate::out::table::workbook(
                &report
                    .sheets
                    .iter()
                    .map(|(n, t)| (n.as_str(), t))
                    .collect::<Vec<_>>(),
            )?,
        ),
        (
            "provenance/run_config.json".into(),
            py_json_dumps(&public).into_bytes(),
        ),
        (
            "provenance/config_resolved.json".into(),
            py_json_dumps(&public["config"]).into_bytes(),
        ),
        (
            "provenance/diagnostics.json".into(),
            py_json_dumps(&report.diagnostics).into_bytes(),
        ),
        (
            "provenance/General/multistart_params.npz".into(),
            report.multistart_npz.clone(),
        ),
        (
            "provenance/General/multistart_summary.csv".into(),
            report.multistart_summary.csv().into_bytes(),
        ),
    ];
    if logs.is_empty() {
        missing.push(json!({"item": "logs", "reason": "no log files in the results folder"}));
    }
    for (name, bytes) in logs {
        prov.push((format!("provenance/logs/{name}"), bytes.clone()));
    }
    // _copy_network
    let net_prov = &rc["network_provenance"];
    let by_reference = net_prov["licences"]["no_redistribution"]
        .as_bool()
        .unwrap_or(false)
        || rc["study"]["network_storage"].as_str() == Some("reference");
    let mut network = net_prov.clone();
    network["storage"] = json!("reference");
    network["manifest"] = Value::Null;
    if !by_reference {
        let folder = PathBuf::from(rc["network_folder"].as_str().unwrap_or(""));
        let files = net_prov["files_sha256"]
            .as_object()
            .cloned()
            .unwrap_or_default();
        let read: Vec<Option<Vec<u8>>> = files
            .iter()
            .map(|(name, sha)| {
                crate::vfs::read(folder.join(name))
                    .ok()
                    .filter(|b| Some(hex(b).as_str()) == sha.as_str())
            })
            .collect();
        if read.iter().all(Option::is_some) {
            for ((name, _), bytes) in files.iter().zip(read) {
                prov.push((format!("provenance/network/{name}"), bytes.unwrap()));
            }
            network["storage"] = json!("copy");
            network["manifest"] = json!("provenance/network/manifest.json");
        } else {
            warnings.push(json!({"code": "network_not_copied",
                "message": "the network is not available or changed since the run; referenced by sha256"}));
        }
    } else {
        warnings.push(json!({"code": "network_by_reference", "message": "the network's licence allows no \
redistribution (or its terms are unknown), or the study stores it by reference: its files and the edge table are \
referenced by sha256, not copied. The weight tables still name the TF -> target pairs of the fit; check the terms \
before sharing"}));
    }
    let (mut inputs_m, mut source_m) = (Vec::new(), Vec::new());
    for item in rc["inputs"].as_array().cloned().unwrap_or_default() {
        let name = item["name"].as_str().unwrap_or("").to_string();
        let src = PathBuf::from(item["path"].as_str().unwrap_or(""));
        let given_by_user = name.ends_with("_source") || name == "ids";
        let sha = item["sha256"].as_str().unwrap_or("").to_string();
        let mut entry = json!({"name": name.strip_suffix("_source").unwrap_or(&name), "sha256": sha,
            "bytes": item["bytes"], "description": input_text(&name), "copied": false});
        if by_reference && name == "input4" {
            inputs_m.push(entry);
            continue;
        }
        let bytes = crate::vfs::read(&src).ok();
        match bytes {
            Some(b) if hex(&b) == sha && b.len() as u64 <= MAX_INPUT_BYTES => {
                let file = if name == "data_source" {
                    "data.xlsx".to_string()
                } else {
                    format!("{name}.csv")
                };
                entry["copied"] = json!(true);
                entry["path"] = json!(format!("provenance/inputs/{file}"));
                prov.push((format!("provenance/inputs/{file}"), b));
            }
            b => {
                let reason = if b.is_some_and(|b| b.len() as u64 > MAX_INPUT_BYTES) {
                    "larger than the copy limit"
                } else {
                    "not available or changed since the run"
                };
                warnings.push(json!({"code": "input_not_copied",
                    "message": format!("{name} {reason}; referenced by sha256")}));
            }
        }
        if given_by_user {
            source_m.push(entry);
        } else {
            inputs_m.push(entry);
        }
    }
    // ptmweight: every change to the input and every export id change (CLAUDE.md rule 10)
    let smooth_warnings = smooth.map(|sf| sf.warnings()).unwrap_or_default();
    for w in inputs
        .warnings
        .iter()
        .chain(extra_warnings)
        .chain(&smooth_warnings)
    {
        warnings.push(json!({"code": w.code, "message": w.message}));
    }
    prov.sort_by(|x, y| x.0.cmp(&y.0));
    let mut files: Vec<BundleFile> = Vec::new();
    let mut manifest_files: Vec<Value> = Vec::new();
    for (p, bytes) in prov {
        manifest_files.push(
            json!({"path": p, "sha256": hex(&bytes), "bytes": bytes.len(), "kind": "provenance"}),
        );
        files.push(BundleFile { path: p, bytes });
    }

    // tables, in the contract's order
    for (name, spec) in &c.tables {
        let Some((_, t)) = tables.iter().find(|(n, _)| n == name) else {
            let item = format!("table {name}");
            if !missing.iter().any(|m| m["item"] == json!(item)) {
                missing.push(json!({"item": item, "reason": "not produced"}));
            }
            continue;
        };
        let bytes = t.parquet(spec)?;
        let p = format!("tables/{name}.parquet");
        let mut cols: Vec<Value> = spec
            .columns
            .iter()
            .map(|cs| json!({"name": cs.name, "dtype": cs.dtype, "nullable": cs.nullable}))
            .collect();
        for (n, col) in t
            .columns
            .iter()
            .filter(|(n, _)| !spec.columns.iter().any(|cs| &cs.name == n))
        {
            cols.push(json!({"name": n, "dtype": arrow_name(col), "nullable": true}));
        }
        manifest_files.push(
            json!({"path": p, "sha256": hex(&bytes), "bytes": bytes.len(), "kind": "table",
            "table": name, "rows": t.rows(), "columns": cols}),
        );
        files.push(BundleFile { path: p, bytes });
    }

    // arrays: X of every start, in start order
    let width = report.params.first().map_or(0, |p| p.len());
    let flat: Vec<f64> = order
        .iter()
        .flat_map(|&i| report.params[i].clone())
        .collect();
    let arr = npy(&flat, &[order.len(), width]);
    manifest_files.push(json!({"path": "arrays/multistart_params.npy", "sha256": hex(&arr), "bytes": arr.len(),
        "kind": "array", "array": {"name": "multistart_params", "dtype": "float64", "shape": [order.len(), width],
        "axes": ["start", "parameter"], "starts": starts}}));
    files.push(BundleFile {
        path: "arrays/multistart_params.npy".into(),
        bytes: arr,
    });

    // resim
    let series = Table::new()
        .col("tf", Col::Str(ts.0))
        .col("component", Col::Str(ts.1))
        .col("source", Col::Str(ts.2))
        .col("time", Col::f64(ts.3))
        .col("value", Col::f64(ts.4))
        .col("site_id", Col::Str(ts.5));
    let bytes = series.parquet(&c.resim["tf_series"])?;
    manifest_files.push(
        json!({"path": "resim/tf_series.parquet", "sha256": hex(&bytes), "bytes": bytes.len(),
        "kind": "resim", "table": "tf_series", "rows": series.rows()}),
    );
    files.push(BundleFile {
        path: "resim/tf_series.parquet".into(),
        bytes,
    });
    let enabled = rc["baseline_share"]["enabled"].as_bool().unwrap_or(false);
    let mut model = serde_json::Map::new();
    model.insert("equation".into(), json!(if enabled {
        "prediction_i(t) = transform(b_i + (1 - b_i) * sum_TF alpha_i,TF * (beta_TF,0 * X_TF(t) + sum_s beta_TF,s * S_TF,s(t)))"
    } else {
        "prediction_i(t) = transform(sum_TF alpha_i,TF * (beta_TF,0 * X_TF(t) + sum_s beta_TF,s * S_TF,s(t)))"
    }));
    if enabled {
        model.insert("baseline".into(), json!("tables/edge_weights.parquet (mrna, baseline_share): b_i, the share of target i that does not change"));
    }
    for (k, v) in [
        ("transform", json!(cfg.prediction_transform.as_str())),
        (
            "transforms",
            json!({"clip": "max(0, x)", "none": "x", "softplus": "log(1 + exp(x))"}),
        ),
        ("alpha", json!("tables/edge_weights.parquet (mrna, tf, alpha)")),
        (
            "beta",
            json!("tables/regulator_weights.parquet (tf, component, source, beta)"),
        ),
        (
            "series",
            json!("resim/tf_series.parquet (tf, component, source, time, value); component null = the TF-level term X_TF (input1 protein row, else input3 mRNA, as source says)"),
        ),
        ("time_points", json!(times)),
        (
            "constraints",
            json!({"alpha": "sum over an mRNA's TFs = 1, 0 <= alpha <= 1",
                "beta": "sum over a TF's components = 1, lower <= beta <= upper"}),
        ),
    ] {
        model.insert(k.into(), v);
    }
    let bytes = py_json_dumps(&Value::Object(model)).into_bytes();
    manifest_files.push(json!({"path": "resim/model.json", "sha256": hex(&bytes), "bytes": bytes.len(), "kind": "resim"}));
    files.push(BundleFile {
        path: "resim/model.json".into(),
        bytes,
    });
    manifest_files.sort_by(|x, y| x["path"].as_str().cmp(&y["path"].as_str()));

    // manifest
    let cfg_json = py_json_dumps_sorted(&public["config"]);
    let created = rc["created_utc"].as_str().unwrap_or("");
    let version = rc["tfopt_version"].clone();
    let mut manifest = serde_json::Map::new();
    for (k, v) in [
        ("bundle_schema", json!(schema)),
        (
            "bundle_id",
            json!(format!(
                "tfopt-{}",
                &hex(format!("{cfg_json}{created}").as_bytes())[..16]
            )),
        ),
        ("created_utc", json!(created_utc)),
        ("run_created_utc", json!(created)),
        (
            "producer",
            json!({"tfopt_version": version, "git_commit": rc["git"]["commit"], "git_branch": rc["git"]["branch"],
                "git_dirty": rc["git"]["dirty"], "repository": "https://github.com/bibymaths/ptmweight",
                "bundle_writer_version": version, "kernel": fit.objective.kernel().as_str()}),
        ),
        ("workflows", json!(["local"])),
        (
            "model",
            json!({"model_id": "tfopt-local", "variant": cfg.prediction_transform.as_str(),
                "description": "TF weights alpha (mRNA <- TF) and TF-component weights beta (TF-level term and \
phosphosites), fitted by scipy-slsqp"}),
        ),
        ("config", public["config"].clone()),
        ("config_sha256", json!(hex(cfg_json.as_bytes()))),
        (
            "parameter_order_sha256",
            json!(hex(report.param_labels.join("\n").as_bytes())),
        ),
        (
            "seeds",
            json!({"start_seed": cfg.start_seed, "base_seed": cfg.seed, "starts": rc["seeds"]["multistart"]}),
        ),
        ("selected_start", json!(selected)),
        ("network_provenance", network),
        ("identifiers", rc["identifiers"].clone()),
        ("time", rc["time"].clone()),
        ("values", rc["values"].clone()),
        ("weight_signs", rc["weight_signs"].clone()),
    ] {
        manifest.insert(k.into(), v);
    }
    let truthy = |v: &Value| !(v.is_null() || v.as_object().is_some_and(|o| o.is_empty()));
    // as make_bundle: the run's own study and tf_data records
    if truthy(&rc["study"]) {
        manifest.insert("study".into(), rc["study"].clone());
    }
    if truthy(&rc["tf_data"]) {
        manifest.insert("tf_data".into(), rc["tf_data"].clone());
    }
    for (k, v) in [
        ("inputs", json!(inputs_m)),
        ("source_inputs", json!(source_m)),
        ("files", json!(manifest_files)),
        ("missing", json!(missing)),
        ("skipped", json!(skipped)),
        ("warnings", json!(warnings)),
    ] {
        manifest.insert(k.into(), v);
    }
    if let Some(sf) = smooth {
        manifest.insert("smooth".into(), crate::out::smooth::smooth_manifest(sf));
    }
    let root = format!("{run}.tfopt");
    let mut entries: Vec<(String, Vec<u8>)> = vec![(
        format!("{root}/manifest.json"),
        py_json_dumps(&Value::Object(manifest)).into_bytes(),
    )];
    entries.extend(
        files
            .into_iter()
            .map(|f| (format!("{root}/{}", f.path), f.bytes)),
    );
    entries.sort_by(|x, y| x.0.cmp(&y.0));
    Ok(zip_files(&entries))
}
