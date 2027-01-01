//! KinOpt's run bundle, contract 1.2 (`kinopt.bundle.build.make_bundle`), from a report: the tables of
//! `build_tables` (with the analysis tables of `analysis_tables`), provenance, the parameter array, the
//! re-simulation tables and the manifest. Zip entries carry the zip epoch (spec §5).
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::config::KinoptConfig;
use crate::inputs::kinopt::{py_json_dumps, py_json_dumps_sorted, site_id, KinoptInputs};
use crate::kernels::{ops, Kernel};
use crate::out::kinopt::KinoptReport;
use crate::out::table::{contract, npy, zip_files, Col, Table};
use crate::presets::StaticFit;
use crate::warning::Warning;

/// `CONSTRAINT_TOL` of `optimality.checks`.
const CONSTRAINT_TOL: f64 = 1e-10;
/// `DEFAULT_MAX_INPUT_BYTES`.
pub(crate) const MAX_INPUT_BYTES: u64 = 50 * 1024 * 1024;

pub(crate) fn hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// `_site`: None for a protein row.
pub(crate) fn site(s: &Option<String>) -> Option<String> {
    s.clone().filter(|v| !v.trim().is_empty())
}

pub(crate) fn strs(t: &Table, c: &str) -> Vec<Option<String>> {
    match t.get(c) {
        Some(Col::Str(v)) => v.clone(),
        _ => panic!("column {c} is not text"),
    }
}
pub(crate) fn f64s(t: &Table, c: &str) -> Vec<Option<f64>> {
    match t.get(c) {
        Some(Col::F64(v)) => v.clone(),
        _ => panic!("column {c} is not a number"),
    }
}
pub(crate) fn bools(t: &Table, c: &str) -> Vec<Option<bool>> {
    match t.get(c) {
        Some(Col::Bool(v)) => v.clone(),
        _ => panic!("column {c} is not a boolean"),
    }
}
pub(crate) fn i64s(t: &Table, c: &str) -> Vec<Option<i64>> {
    match t.get(c) {
        Some(Col::I64(v)) => v.clone(),
        _ => panic!("column {c} is not an integer"),
    }
}

/// `add_ids`: site_id and gene of a target, kinase_id and kinase_gene of a kinase, site_id of a kinase's component;
/// node_id of a network node.
fn add_ids(mut t: Table, rec: &Value) -> Table {
    let gene = |a: &Option<String>| {
        a.as_ref()
            .and_then(|a| rec["genes"][a].as_str().map(str::to_string))
    };
    let cols: Vec<String> = t.columns.iter().map(|(n, _)| n.clone()).collect();
    let has = |c: &str| cols.iter().any(|n| n == c);
    if has("node") {
        // the kinase's accession, or the target's site id (its protein for a protein row)
        let (n, k, a, p) = (
            strs(&t, "node"),
            strs(&t, "kind"),
            strs(&t, "protein"),
            strs(&t, "psite"),
        );
        let id = (0..n.len())
            .map(|i| {
                if k[i].as_deref() == Some("kinase") {
                    n[i].clone()
                } else {
                    site_id(a[i].as_deref().unwrap_or(""), p[i].as_deref()).or(a[i].clone())
                }
            })
            .collect();
        t.set("node_id", Col::Str(id));
        return t;
    }
    let target = [("protein", "psite"), ("entity", "site")]
        .into_iter()
        .find(|(a, b)| has(a) && has(b));
    let mut sid: Option<Vec<Option<String>>> = None;
    // pandas reads a null protein of a column that also has accessions as NaN, and `NaN or own` keeps the NaN:
    // such a row gets no site_id from its component (multistart_parameters' β rows; ruling R20)
    let mut nan_rows = false;
    if let Some((a, b)) = target {
        let (a, b) = (strs(&t, a), strs(&t, b));
        nan_rows = a.iter().any(Option::is_some);
        sid = Some(
            a.iter()
                .zip(&b)
                .map(|(a, b)| site_id(a.as_deref().unwrap_or(""), b.as_deref()))
                .collect(),
        );
        t.set("site_id", Col::Str(sid.clone().unwrap()));
        t.set("gene", Col::Str(a.iter().map(gene).collect()));
    }
    if has("kinase") {
        let k = strs(&t, "kinase");
        t.set("kinase_id", Col::Str(k.clone()));
        t.set("kinase_gene", Col::Str(k.iter().map(gene).collect()));
        let comp = if has("component") {
            Some("component")
        } else if has("psite") && !has("protein") {
            Some("psite")
        } else {
            None
        };
        // control_dag's psite is the target's, not the kinase's
        if let Some(c) = comp.filter(|_| !has("source")) {
            let own: Vec<Option<String>> = k
                .iter()
                .zip(strs(&t, c))
                .map(|(k, p)| site_id(k.as_deref().unwrap_or(""), p.as_deref()))
                .collect();
            let v = match sid {
                Some(s) if nan_rows => s,
                Some(s) => s.into_iter().zip(own).map(|(a, b)| a.or(b)).collect(),
                None => own,
            };
            t.set("site_id", Col::Str(v));
        }
    }
    t
}

/// `_tidy_series`: entity, site, time, value, one row per site and time (time by time).
fn tidy(sheet: &Table, times: &[f64]) -> Table {
    let names: Vec<&String> = sheet.columns.iter().map(|(n, _)| n).collect();
    let (e, s) = (strs(sheet, names[0]), strs(sheet, names[1]));
    let (mut ent, mut st, mut tm, mut val) = (vec![], vec![], vec![], vec![]);
    for (i, t) in times.iter().enumerate() {
        let v = f64s(sheet, names[2 + i]);
        for r in 0..e.len() {
            ent.push(e[r].clone());
            st.push(site(&s[r]));
            tm.push(Some(*t));
            val.push(v[r]);
        }
    }
    Table::new()
        .col("entity", Col::Str(ent))
        .col("site", Col::Str(st))
        .col("time", Col::F64(tm))
        .col("value", Col::F64(val))
}

/// The arrow type name pyarrow gives an extra column.
pub(crate) fn arrow_name(c: &Col) -> &'static str {
    match c {
        Col::Str(_) | Col::Mixed(_) => "string",
        Col::I64(_) => "int64",
        Col::F64(_) => "double",
        Col::Bool(_) => "bool",
    }
}

/// A file of the bundle: its path inside the bundle and its bytes.
pub struct BundleFile {
    /// The path inside the bundle.
    pub path: String,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// The bundle `<run>.kinopt.zip` of a report. `created_utc` is the bundle's own time (the run's is in the report).
#[allow(clippy::too_many_arguments)]
pub fn kinopt_bundle(
    cfg: &KinoptConfig,
    inputs: &KinoptInputs,
    fit: &StaticFit,
    report: &KinoptReport,
    run: &str,
    created_utc: &str,
    logs: &[(String, Vec<u8>)],
    extra_warnings: &[Warning],
    smooth: Option<&crate::smooth::fit::SmoothFit>,
) -> Result<Vec<u8>, String> {
    let schema = if smooth.is_some() { "1.3" } else { "1.2" };
    let c = contract("kinopt", schema);
    let rc = &report.run_config;
    let rec = &inputs.record;
    let sheet = |n: &str| &report.sheets.iter().find(|(s, _)| s == n).unwrap().1;
    let l = fit.objective.layer();
    let times = &l.times;
    let (lower, upper) = (cfg.lower_bound, cfg.upper_bound);
    let has_baseline = cfg.baseline_share;
    let mut tables: Vec<(&str, Table)> = Vec::new();
    let (mut warnings, mut missing, mut skipped) = (
        Vec::<Value>::new(),
        Vec::<Value>::new(),
        Vec::<Value>::new(),
    );

    // edge_weights, regulator_weights
    let a = sheet("Alpha Values");
    let n_alpha = a.rows();
    let mut ew = Table::new()
        .col("protein", Col::Str(strs(a, "Gene")))
        .col(
            "psite",
            Col::Str(strs(a, "Psite").iter().map(site).collect()),
        )
        .col("kinase", Col::Str(strs(a, "Kinase")))
        .col("alpha", Col::F64(f64s(a, "Alpha")))
        .col("conditional", Col::Bool(bools(a, "Conditional")));
    ew.set(
        "baseline_share",
        Col::F64(if has_baseline {
            f64s(a, "Baseline Share")
        } else {
            vec![None; n_alpha]
        }),
    );
    ew.set(
        "baseline_high",
        Col::Bool(if has_baseline {
            bools(a, "Baseline High")
        } else {
            vec![None; n_alpha]
        }),
    );
    if let Some(m) = &inputs.alpha_prior {
        ew.set(
            "alpha_prior",
            Col::F64(m.iter().map(|v| v.is_finite().then_some(*v)).collect()),
        );
    }
    let b = sheet("Beta Values");
    let n_beta = b.rows();
    let rw = Table::new()
        .col("kinase", Col::Str(strs(b, "Kinase")))
        .col(
            "component",
            Col::Str(strs(b, "Psite").iter().map(site).collect()),
        )
        .col("beta", Col::F64(f64s(b, "Beta")))
        .col("lower", Col::f64(vec![lower; n_beta]))
        .col("upper", Col::f64(vec![upper; n_beta]))
        .col("beta_status", Col::Str(strs(b, "Status")));

    // multistart, convergence, multistart_parameters: every start in start order
    let ms = &report.multistart_summary;
    let ms_start = i64s(ms, "start_id");
    let mut order: Vec<usize> = (0..report.params.len()).collect();
    order.sort_by_key(|&i| report.start_ids[i]);
    let row_of = |s: i64| ms_start.iter().position(|x| *x == Some(s)).unwrap();
    let (ga, gb) = (strs(a, "Gene"), strs(a, "Psite"));
    type Key = (Option<String>, Option<String>);
    let mut groups_a: Vec<(Key, Vec<usize>)> = Vec::new();
    for i in 0..n_alpha {
        let key = (ga[i].clone(), gb[i].clone());
        match groups_a.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push(i),
            None => groups_a.push((key, vec![i])),
        }
    }
    let bk = strs(b, "Kinase");
    let mut groups_b: Vec<(Option<String>, Vec<usize>)> = Vec::new();
    for (i, k) in bk.iter().enumerate() {
        match groups_b.iter_mut().find(|(x, _)| x == k) {
            Some((_, v)) => v.push(i),
            None => groups_b.push((k.clone(), vec![i])),
        }
    }
    let cv = f64s(ms, "constr_violation");
    let mut residual = Vec::new();
    for &i in &order {
        let x = &report.params[i];
        let mut r = 0.0f64;
        for (_, idx) in &groups_a {
            r = r.max((idx.iter().map(|&q| x[q]).sum::<f64>() - 1.0).abs());
        }
        for (_, idx) in &groups_b {
            r = r.max((idx.iter().map(|&q| x[n_alpha + q]).sum::<f64>() - 1.0).abs());
        }
        for (q, v) in x.iter().enumerate() {
            let (lo, hi) = if q < n_alpha {
                (0.0, 1.0)
            } else {
                (lower, upper)
            };
            r = r.max((lo - v).max(v - hi).max(0.0));
        }
        if has_baseline {
            r = r.max(cv[row_of(report.start_ids[i])].unwrap_or(f64::NAN).sqrt());
        }
        residual.push(r);
    }
    let pick = |t: &[Option<i64>]| {
        order
            .iter()
            .map(|&i| t[row_of(report.start_ids[i])])
            .collect::<Vec<_>>()
    };
    let pickf = |t: &[Option<f64>]| {
        order
            .iter()
            .map(|&i| t[row_of(report.start_ids[i])])
            .collect::<Vec<_>>()
    };
    let succ: Vec<bool> = pick(&i64s(ms, "success"))
        .iter()
        .map(|v| *v == Some(1))
        .collect();
    let kkt_passed: Vec<bool> = pick(&i64s(ms, "kkt_passed"))
        .iter()
        .map(|v| *v == Some(1))
        .collect();
    let selected = rc["selected_start"].as_i64().unwrap();
    let starts: Vec<i64> = order.iter().map(|&i| report.start_ids[i]).collect();
    let multistart = Table::new()
        .col("start", Col::i64(starts.clone()))
        .col("seed", Col::I64(pick(&i64s(ms, "seed"))))
        .col("objective", Col::F64(pickf(&f64s(ms, "fun"))))
        .col("success", Col::bool(succ.clone()))
        .col("residual", Col::f64(residual.clone()))
        .col(
            "kkt_stationarity",
            Col::F64(pickf(&f64s(ms, "kkt_stationarity"))),
        )
        .col("kkt_passed", Col::bool(kkt_passed.clone()))
        .col(
            "accepted",
            Col::bool((0..starts.len()).map(|i| succ[i] && residual[i] <= 1e-10 && kkt_passed[i])),
        )
        .col("selected", Col::bool(starts.iter().map(|s| *s == selected)));
    let convergence = Table::new()
        .col("start", Col::i64(starts.clone()))
        .col("rank", Col::I64(pick(&i64s(ms, "rank"))))
        .col("objective", Col::F64(pickf(&f64s(ms, "fun"))))
        .col(
            "delta_from_best",
            Col::F64(pickf(&f64s(ms, "delta_from_best"))),
        )
        .col("success", Col::bool(succ))
        .col("constr_violation", Col::F64(pickf(&cv)))
        .col("runtime_s", Col::F64(pickf(&f64s(ms, "runtime_s"))))
        .col("param_l2_norm", Col::F64(pickf(&f64s(ms, "param_l2_norm"))));
    let (ak, cond) = (strs(a, "Kinase"), bools(a, "Conditional"));
    let bp: Vec<Option<String>> = strs(b, "Psite").iter().map(site).collect();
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
        for (q, v) in report.params[i].iter().enumerate() {
            mp.0.push(*s);
            mp.6.push(*v);
            if q < n_alpha {
                mp.1.push("alpha");
                mp.2.push(ga[q].clone());
                mp.3.push(site(&gb[q]));
                mp.4.push(ak[q].clone());
                mp.5.push(None);
                mp.7.push(cond[q]);
            } else {
                mp.1.push("beta");
                mp.2.push(None);
                mp.3.push(None);
                mp.4.push(bk[q - n_alpha].clone());
                mp.5.push(bp[q - n_alpha].clone());
                mp.7.push(None);
            }
        }
    }
    let msp = Table::new()
        .col("start", Col::i64(mp.0))
        .col("parameter", Col::str(mp.1))
        .col("protein", Col::Str(mp.2))
        .col("psite", Col::Str(mp.3))
        .col("kinase", Col::Str(mp.4))
        .col("component", Col::Str(mp.5))
        .col("value", Col::f64(mp.6))
        .col("conditional", Col::Bool(mp.7));
    let lost = sheet("Dropped Kinase Edges");
    let dke = Table::new()
        .col("kinase", Col::Str(strs(lost, "Kinase")))
        .col("protein", Col::Str(strs(lost, "Gene")))
        .col(
            "psite",
            Col::Str(strs(lost, "Psite").iter().map(site).collect()),
        )
        .col("kinase_has_data", Col::Bool(bools(lost, "Kinase Has Data")))
        .col("site_fitted", Col::Bool(bools(lost, "Site Fitted")))
        .col(
            "remaining_kinases",
            Col::Str(strs(lost, "Remaining Kinases")),
        );

    // metrics: pd.to_numeric of the Summary values, the rest as text
    let summ = sheet("Summary");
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
    let metrics = Table::new()
        .col("metric", Col::Str(strs(summ, "Metric")))
        .col("value", Col::F64(num))
        .col("text", Col::Str(text));

    // constraint_checks (`process_excel_results`): sums per site (sites with a psite: pandas drops the NaN key),
    // per kinase, and the values out of their bounds
    let (alpha_v, beta_v) = (f64s(a, "Alpha"), f64s(b, "Beta"));
    let mut cc = (vec![], vec![], vec![], vec![]);
    for ((g, p), idx) in groups_a.iter().filter(|((_, p), _)| site(p).is_some()) {
        let r = (idx.iter().map(|&q| alpha_v[q].unwrap()).sum::<f64>() - 1.0).abs();
        cc.0.push("alpha_sum".to_string());
        cc.1.push(format!(
            "{} {}",
            g.as_deref().unwrap_or(""),
            p.as_deref().unwrap_or("")
        ));
        cc.2.push(r);
        cc.3.push(r <= CONSTRAINT_TOL);
    }
    for (k, idx) in &groups_b {
        let r = (idx.iter().map(|&q| beta_v[q].unwrap()).sum::<f64>() - 1.0).abs();
        cc.0.push("beta_sum".into());
        cc.1.push(k.clone().unwrap_or_default());
        cc.2.push(r);
        cc.3.push(r <= CONSTRAINT_TOL);
    }
    for q in 0..n_alpha {
        let v = alpha_v[q].unwrap();
        if v < -CONSTRAINT_TOL || v > 1.0 + CONSTRAINT_TOL {
            cc.0.push("alpha_bound".into());
            let p = gb[q].as_deref().unwrap_or("");
            cc.1.push(format!(
                "{} {p} {}",
                ga[q].as_deref().unwrap_or(""),
                ak[q].as_deref().unwrap_or("")
            ));
            cc.2.push((0.0 - v).max(v - 1.0));
            cc.3.push(false);
        }
    }
    for q in 0..n_beta {
        let v = beta_v[q].unwrap();
        if v < lower - CONSTRAINT_TOL || v > upper + CONSTRAINT_TOL {
            cc.0.push("beta_bound".into());
            let p = bp[q].clone().unwrap_or_else(|| "(protein)".into());
            cc.1.push(format!("{} {p}", bk[q].as_deref().unwrap_or("")));
            cc.2.push((lower - v).max(v - upper));
            cc.3.push(false);
        }
    }
    let checks = Table::new()
        .col("check", Col::str(cc.0))
        .col("label", Col::str(cc.1))
        .col("residual", Col::f64(cc.2))
        .col("tolerance", Col::f64(vec![CONSTRAINT_TOL; cc.3.len()]))
        .col("passed", Col::bool(cc.3));
    let k = sheet("KKT");
    let kkt_c = Table::new()
        .col("condition", Col::Str(strs(k, "condition")))
        .col("residual", Col::F64(f64s(k, "residual")))
        .col("tolerance", Col::F64(f64s(k, "tolerance")))
        .col("passed", Col::Bool(bools(k, "passed")))
        .col("source", Col::Str(strs(k, "source")));
    let km = sheet("KKT Multipliers").clone();
    let pc = sheet("Prediction Check");
    let pcheck = Table::new()
        .col("protein", Col::Str(strs(pc, "Gene")))
        .col(
            "psite",
            Col::Str(strs(pc, "Psite").iter().map(site).collect()),
        )
        .col("min_prediction", Col::F64(f64s(pc, "min_prediction")))
        .col("negative_points", Col::I64(i64s(pc, "negative_points")))
        .col("negative", Col::Bool(bools(pc, "negative")));

    // reconstruction: the prediction recomputed from the reported α, β, b and the series, against Estimated
    let est = sheet("Estimated");
    let tcols: Vec<Vec<Option<f64>>> = (0..times.len())
        .map(|i| f64s(est, &est.columns[2 + i].0))
        .collect();
    let bsh = if has_baseline {
        f64s(a, "Baseline Share")
    } else {
        vec![]
    };
    let mut activity = vec![vec![0.0; l.t]; l.regulators.len()];
    let mut q = 0;
    for (j, act) in activity.iter_mut().enumerate() {
        for c in l.comp_ptr[j]..l.comp_ptr[j + 1] {
            let beta = beta_v[q].unwrap();
            for (t, v) in act.iter_mut().enumerate() {
                *v += beta * l.x[c * l.tp + t];
            }
            q += 1;
        }
    }
    let (mut rec_err, mut e) = (Vec::new(), 0usize);
    for k in 0..l.n_targets() {
        let mut z = vec![0.0; l.t];
        let b0 = if has_baseline {
            bsh[l.edge_ptr[k]].unwrap()
        } else {
            0.0
        };
        for _ in l.edge_ptr[k]..l.edge_ptr[k + 1] {
            let j = l.edge_reg[e];
            for t in 0..l.t {
                z[t] += alpha_v[e].unwrap() * activity[j][t];
            }
            e += 1;
        }
        if has_baseline {
            z.iter_mut().for_each(|v| *v = b0 + (1.0 - b0) * *v);
        }
        let mut y = vec![0.0; l.t];
        ops::transform(Kernel::Scalar, &z, cfg.prediction_transform, &mut y, None);
        let err = (0..l.t)
            .map(|t| (tcols[t][k].unwrap_or(f64::NAN) - y[t]).abs())
            .fold(0.0f64, f64::max);
        rec_err.push(err);
    }
    let reconstruction = Table::new()
        .col("protein", Col::Str(strs(pc, "Gene")))
        .col(
            "psite",
            Col::Str(strs(pc, "Psite").iter().map(site).collect()),
        )
        .col("max_abs_error", Col::f64(rec_err.clone()))
        .col("tolerance", Col::f64(vec![1e-12; rec_err.len()]))
        .col("reproduced", Col::bool(rec_err.iter().map(|e| *e <= 1e-12)));

    // contract 1.3: the smooth-mode tables (spec §6)
    if let Some(sf) = smooth {
        let st = crate::out::smooth::smooth_tables(
            sf,
            fit,
            &crate::out::smooth::Source {
                ew: &ew,
                ew_ids: &["protein", "psite", "kinase"],
                conditional: "conditional",
                rw: &rw,
                rw_ids: &["kinase", "component"],
                beta_status: "beta_status",
            },
        );
        for (n, t) in st.tables {
            tables.push((n, t));
        }
    }
    for (n, t) in [
        ("edge_weights", ew),
        ("regulator_weights", rw),
        ("multistart", multistart),
        ("convergence", convergence),
        ("multistart_parameters", msp),
        ("dropped_kinase_edges", dke),
        ("observed", tidy(sheet("Observed"), times)),
        ("estimated", tidy(est, times)),
        ("metrics", metrics),
        ("constraint_checks", checks),
        ("kkt_conditions", kkt_c),
        ("kkt_multipliers", km),
        ("prediction_check", pcheck),
        ("reconstruction", reconstruction),
    ] {
        tables.push((n, add_ids(t, rec)));
    }
    // the analyses, from the reported α and β and the series of each Beta Values row
    let mut series = Vec::with_capacity(n_beta);
    for j in 0..l.regulators.len() {
        for c in l.comp_ptr[j]..l.comp_ptr[j + 1] {
            series.push(Some(l.x[c * l.tp..c * l.tp + l.t].to_vec()));
        }
    }
    let data = crate::analysis::kinopt::Run {
        alpha: a,
        beta: b,
        observed: sheet("Observed"),
        estimated: est,
        series: &series,
        times,
        bounds: (lower, upper),
        control_protein: rc["control_protein"].as_str(),
    };
    for (n, t) in crate::analysis::kinopt::analysis_tables(&data)? {
        tables.push((n, add_ids(t, rec)));
    }
    let prov_net = &rec["network_provenance"];
    let closed = prov_net["licences"]["no_redistribution"]
        .as_bool()
        .unwrap_or(true);
    let by_reference = rec["study"]["network"]["storage"].as_str() == Some("reference");
    if !(closed || by_reference) {
        let ex = &inputs.excluded_edges;
        let g = |id: &str| {
            rec["genes"][id.split('-').next().unwrap_or("")]
                .as_str()
                .map(str::to_string)
        };
        tables.push((
            "excluded_edges",
            Table::new()
                .col(
                    "source_id",
                    Col::str(ex.iter().map(|x| x.source_id.clone())),
                )
                .col(
                    "target_id",
                    Col::str(ex.iter().map(|x| x.target_id.clone())),
                )
                .col("sign", Col::i64(ex.iter().map(|x| x.sign as i64)))
                .col(
                    "source_db",
                    Col::str(ex.iter().map(|x| x.source_db.clone())),
                )
                .col("reason", Col::str(ex.iter().map(|x| x.reason.clone())))
                .col(
                    "source_gene",
                    Col::Str(ex.iter().map(|x| g(&x.source_id)).collect()),
                )
                .col(
                    "target_gene",
                    Col::Str(ex.iter().map(|x| g(&x.target_id)).collect()),
                ),
        ));
    }

    // provenance
    let mut files: Vec<BundleFile> = Vec::new();
    let mut manifest_files: Vec<Value> = Vec::new();
    let sheets: Vec<(&str, &Table)> = report.sheets.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let mut prov: Vec<(String, Vec<u8>)> = vec![
        (
            format!("provenance/{}", cfg.out_file),
            crate::out::table::workbook(&sheets)?,
        ),
        (
            "provenance/run_config.json".into(),
            py_json_dumps(rc).into_bytes(),
        ),
        (
            "provenance/config_resolved.json".into(),
            py_json_dumps(&rc["config"]).into_bytes(),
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
    let mut inputs_m = Vec::new();
    for item in rc["inputs"].as_array().cloned().unwrap_or_default() {
        let name = item["name"].as_str().unwrap_or("").to_string();
        let src = std::path::PathBuf::from(item["path"].as_str().unwrap_or(""));
        let file = src
            .file_name()
            .map(|f| f.to_string_lossy().to_string())
            .unwrap_or_default();
        let folder = if name.starts_with("network_") {
            "network"
        } else if name.starts_with("alpha_prior_") {
            "alpha_prior"
        } else {
            "inputs"
        };
        let sha = item["sha256"].as_str().unwrap_or("").to_string();
        let mut entry = json!({"name": name, "sha256": sha, "bytes": item["bytes"],
            "description": format!("{file} as used by the run"), "copied": false});
        let net_data = name == "network_nodes" || name == "network_edges";
        let bytes = crate::vfs::read(&src).ok();
        let reason = if net_data && closed {
            Some("is not copied: the network's licences do not allow redistribution")
        } else if net_data && by_reference {
            Some("is not copied: the study stores its network by reference")
        } else if name == "alpha_prior_edges" {
            Some("is not copied: ptmlink's data stay with their own bundle")
        } else if bytes.as_ref().is_none_or(|b| hex(b) != sha) {
            Some("not available or changed since the run")
        } else if bytes
            .as_ref()
            .is_some_and(|b| b.len() as u64 > MAX_INPUT_BYTES)
        {
            Some("larger than the copy limit")
        } else {
            None
        };
        match reason {
            None => {
                // KinOpt names the files of the separate-files mode `<name>.csv`; a study's own files keep their name
                let target = match folder {
                    "inputs" if name == "input1" || name == "ids" => format!("provenance/inputs/{name}.csv"),
                    "inputs" => format!("provenance/inputs/{file}"),
                    f => format!("provenance/{f}/{file}"),
                };
                entry["copied"] = json!(true);
                entry["path"] = json!(target);
                prov.push((target, bytes.unwrap()));
            }
            Some(r) => warnings
                .push(json!({"code": "input_not_copied", "message": format!("{name} {r}; referenced by sha256")})),
        }
        inputs_m.push(entry);
    }
    if closed {
        warnings.push(json!({"code": "no_redistribution", "message": "the network's licences do not allow redistribution (or are unknown), and edge_weights and dropped_kinase_edges list its edges: do not share this bundle"}));
        missing.push(json!({"item": "table excluded_edges", "reason": "the network may not be redistributed"}));
    } else if by_reference {
        missing.push(json!({"item": "table excluded_edges", "reason": "the study stores its network by reference"}));
    }
    let prior = &rc["alpha_prior"];
    if prior["licences"]["no_redistribution"].as_bool() == Some(true) {
        warnings.push(json!({"code": "no_redistribution", "message": "the prior on alpha is derived from data that may not be redistributed, and edge_weights lists its means: do not share this bundle"}));
    }
    if rc["control_protein"].is_null() {
        skipped.push(json!({"item": "rows of table control_dag", "reason": "no protein was chosen (setting control_protein)"}));
    }
    let data = &rc["kinase_data"];
    let len = |v: &Value| v.as_array().map_or(0, |a| a.len());
    if len(&data["kinases_without_data"]) > 0 {
        warnings.push(json!({"code": "kinases_without_data", "message": format!(
            "kinase_data_fallback = {}: {} kinase(s) without data and {} edge(s) dropped; {} site(s) not fitted (dropped_kinase_edges)",
            data["fallback"].as_str().unwrap_or(""), len(&data["kinases_without_data"]), len(&data["dropped_edges"]),
            len(&data["sites_without_kinase"]) + len(&data["sites_dropped"]))}));
    }
    if len(&data["declared_drives"]) > 0 {
        let names: Vec<&str> = data["declared_drives"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|d| d["kinase"].as_str())
            .collect();
        warnings.push(json!({"code": "declared_drives", "message": format!(
            "the series of {} is the study's declared drive, not a measurement", names.join(", "))}));
    }
    let high = len(&rc["baseline_share"]["high_sites"]);
    if high > 0 {
        warnings.push(json!({"code": "baseline_high", "message": format!(
            "{high} site(s) have a baseline share above {}: the shares of their kinases mean little",
            crate::inputs::kinopt::fmt_g(rc["baseline_share"]["high_above"].as_f64().unwrap()))}));
    }
    if len(&data["conditional_sites"]) > 0 {
        warnings.push(json!({"code": "conditional_weights", "message": format!(
            "{} site(s) lost a kinase: {}", len(&data["conditional_sites"]), data["conditional_weights"].as_str().unwrap_or(""))}));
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
    let copied_edges = inputs_m
        .iter()
        .any(|i| i["name"] == "network_edges" && i["copied"] == json!(true));
    let net_manifest = inputs_m
        .iter()
        .find(|i| i["name"] == "network_manifest")
        .and_then(|i| i.get("path").cloned());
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

    // arrays
    let width = report.params.first().map_or(0, |p| p.len());
    let flat: Vec<f64> = order
        .iter()
        .flat_map(|&i| report.params[i].clone())
        .collect();
    let arr = npy(&flat, &[order.len(), width]);
    manifest_files.push(json!({"path": "arrays/multistart_params.npy", "sha256": hex(&arr), "bytes": arr.len(),
        "kind": "array", "array": {"name": "multistart_params", "dtype": "float64", "shape": [order.len(), width],
        "axes": ["start", "parameter"]}}));
    files.push(BundleFile {
        path: "arrays/multistart_params.npy".into(),
        bytes: arr,
    });

    // resim: the kinases' series, time by time
    let (mut rk, mut rcpt, mut rt, mut rv) = (vec![], vec![], vec![], vec![]);
    for (i, t) in times.iter().enumerate() {
        let mut q = 0;
        for j in 0..l.regulators.len() {
            for c in l.comp_ptr[j]..l.comp_ptr[j + 1] {
                rk.push(bk[q].clone());
                rcpt.push(bp[q].clone());
                rt.push(*t);
                rv.push(l.x[c * l.tp + i]);
                q += 1;
            }
        }
    }
    let series = add_ids(
        Table::new()
            .col("kinase", Col::Str(rk))
            .col("component", Col::Str(rcpt))
            .col("time", Col::f64(rt))
            .col("value", Col::f64(rv)),
        rec,
    );
    let bytes = series.parquet(&c.resim["kinase_series"])?;
    manifest_files.push(
        json!({"path": "resim/kinase_series.parquet", "sha256": hex(&bytes), "bytes": bytes.len(),
        "kind": "resim", "table": "kinase_series", "rows": series.rows()}),
    );
    files.push(BundleFile {
        path: "resim/kinase_series.parquet".into(),
        bytes,
    });
    let mut model = json!({"equation": "prediction_i(t) = transform(sum_k alpha_ik * sum_j beta_kj * X_kj(t))",
        "transform": cfg.prediction_transform.as_str(),
        "transforms": {"clip": "max(0, x)", "none": "x", "softplus": "log(1 + exp(x))"},
        "alpha": "tables/edge_weights.parquet (protein, psite, kinase, alpha)",
        "beta": "tables/regulator_weights.parquet (kinase, component, beta)",
        "series": "resim/kinase_series.parquet (kinase, component, time, value); component null = protein",
        "constraints": {"alpha": "sum over a site's kinases = 1, 0 <= alpha <= 1",
            "beta": "sum over a kinase's components = 1, lower <= beta <= upper"}});
    if has_baseline {
        model["equation"] =
            json!("prediction_i(t) = transform(b_i + (1 - b_i) * sum_k alpha_ik * sum_j beta_kj * X_kj(t))");
        model["baseline"] =
            json!("tables/edge_weights.parquet (protein, psite, baseline_share): b_i, the same in every row of a site");
        model["constraints"]["baseline"] = json!("0 <= b_i <= 1");
    }
    let bytes = py_json_dumps(&model).into_bytes();
    manifest_files.push(json!({"path": "resim/model.json", "sha256": hex(&bytes), "bytes": bytes.len(), "kind": "resim"}));
    files.push(BundleFile {
        path: "resim/model.json".into(),
        bytes,
    });
    manifest_files.sort_by(|x, y| x["path"].as_str().cmp(&y["path"].as_str()));

    // manifest
    let cfg_json = py_json_dumps_sorted(&rc["config"]);
    let created = rc["created_utc"].as_str().unwrap_or("");
    let version = rc["kinopt_version"].clone();
    let mut licences: Vec<String> = Vec::new();
    let mut blocks = vec![&prov_net["licences"]];
    if !prior.is_null() {
        blocks.push(&prior["licences"]);
    }
    for bl in &blocks {
        for x in bl["licences"].as_array().into_iter().flatten() {
            licences.push(x.as_str().unwrap_or("").to_string());
        }
    }
    licences.sort();
    licences.dedup();
    let notes: Vec<Value> = blocks
        .iter()
        .flat_map(|bl| bl["notes"].as_array().cloned().unwrap_or_default())
        .collect();
    let mut net = prov_net.clone();
    net["storage"] = json!(if copied_edges { "copy" } else { "reference" });
    net["manifest"] = net_manifest.unwrap_or(Value::Null);
    let mut prior_m = prior.clone();
    if let Value::Object(o) = &mut prior_m {
        o.remove("means");
    }
    let mut manifest = json!({
        "bundle_schema": schema,
        "bundle_id": format!("kopt-{}", &hex(format!("{cfg_json}{created}").as_bytes())[..16]),
        "created_utc": created_utc,
        "run_created_utc": created,
        "producer": {"kinopt_version": version, "git_commit": rc["git"]["commit"], "git_branch": rc["git"]["branch"],
            "git_dirty": rc["git"]["dirty"], "repository": "https://github.com/bibymaths/ptmweight",
            "bundle_writer_version": version, "kernel": fit.objective.kernel().as_str()},
        "workflows": ["local"],
        "model": {"model_id": "kinopt-local", "variant": cfg.prediction_transform.as_str(),
            "description": "kinase weights alpha and kinase-component weights beta, fitted by scipy-slsqp"},
        "config": rc["config"],
        "config_sha256": hex(cfg_json.as_bytes()),
        "parameter_order_sha256": hex(report.param_labels.join("\n").as_bytes()),
        "identifiers": rc["identifiers"],
        "time": rc["time"],
        "values": rc["values"],
        "network_provenance": net,
        "loss": rc["loss"],
        "kinase_data": data,
        "baseline_share": rc["baseline_share"],
        "weight_signs": rc["weight_signs"],
        "alpha_prior": prior_m,
        "licences": {"licences": licences,
            "non_commercial": blocks.iter().any(|bl| bl["non_commercial"].as_bool() == Some(true)),
            "no_redistribution": blocks.iter().any(|bl| bl["no_redistribution"].as_bool() == Some(true)),
            "notes": notes},
        "starts": {"count": order.len(), "table": "tables/multistart_parameters.parquet",
            "params": "provenance/General/multistart_params.npz", "summary": "provenance/General/multistart_summary.csv",
            "order": "alpha rows of edge_weights, then beta rows of regulator_weights"},
        "seeds": {"start_seed": cfg.start_seed, "base_seed": cfg.base_seed, "starts": rc["seeds"]},
        "selected_start": selected,
        "inputs": inputs_m,
        "files": manifest_files,
        "missing": missing,
        "skipped": skipped,
        "warnings": warnings,
    });
    if let Some(sf) = smooth {
        manifest["smooth"] = crate::out::smooth::smooth_manifest(sf);
    }
    let root = format!("{run}.kinopt");
    let mut entries: Vec<(String, Vec<u8>)> = vec![(
        format!("{root}/manifest.json"),
        py_json_dumps(&manifest).into_bytes(),
    )];
    entries.extend(
        files
            .into_iter()
            .map(|f| (format!("{root}/{}", f.path), f.bytes)),
    );
    entries.sort_by(|x, y| x.0.cmp(&y.0));
    Ok(zip_files(&entries))
}
