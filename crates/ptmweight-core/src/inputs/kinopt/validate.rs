//! KinOpt 0.14.0 `api.validate_inputs` / `validate_study`: the checks of the inputs a run would fit, from the
//! tables `prepare_inputs` makes (the run's own reader), without a fit.
use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;

use super::prepare::Prepared;
use super::text::fmt_g;
use super::InputError;
use crate::config::KinoptConfig;
use crate::validate::{Check, Status};

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().map(py_str).collect())
        .unwrap_or_default()
}

/// `str(value)` of a JSON value, as the f-strings print it.
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".into(),
        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
        other => other.to_string(),
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The first `n` entries' `key`, joined with ", ".
fn first(v: &Value, key: &str, n: usize) -> String {
    v.as_array()
        .map(|a| {
            a.iter()
                .take(n)
                .map(|e| py_str(&e[key]))
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default()
}

fn len(v: &Value) -> usize {
    v.as_array().map_or(0, Vec::len)
}

/// The check `study readable` of a study that cannot be read.
pub fn study_unreadable(e: &InputError) -> Check {
    Check::new("study readable", Status::Error, 1, e.0.clone())
}

/// `validate_config`: the checks of `[kinopt]`'s separate files, taken from `base_dir`.
pub fn validate_files(cfg: &KinoptConfig, base_dir: &Path) -> Vec<Check> {
    checks(super::prepare_files(cfg, base_dir).map(|(p, _)| p), cfg)
}

/// `validate_study`: `study readable`, `study series without a baseline value`, then the checks of its tables.
pub fn validate_study(folder: &Path, condition: Option<&str>, cfg: &KinoptConfig) -> Vec<Check> {
    let st = match super::study::read_study(folder, condition) {
        Ok(st) => st,
        Err(e) => return vec![study_unreadable(&e)],
    };
    let lost: Vec<String> = st
        .record
        .get("layers")
        .and_then(Value::as_object)
        .map(|layers| {
            layers
                .values()
                .flat_map(|l| strs(&l["series_without_baseline"]))
                .collect()
        })
        .unwrap_or_default();
    let condition = st.record.get("condition").map(py_str).unwrap_or_default();
    let mut rows = vec![
        Check::new(
            "study readable",
            Status::Ok,
            0,
            format!("condition {condition}"),
        ),
        Check::new(
            "study series without a baseline value",
            Status::warn_if(!lost.is_empty()),
            lost.len(),
            lost.iter().take(10).cloned().collect::<Vec<_>>().join(", "),
        ),
    ];
    rows.extend(checks(super::prepare_study(&st, cfg), cfg));
    rows
}

/// `validate_inputs`' rows on what `prepare_inputs` returned.
fn checks(prepared: Result<Prepared, InputError>, cfg: &KinoptConfig) -> Vec<Check> {
    let p = match prepared {
        Ok(p) => p,
        Err(e) => return vec![Check::new("inputs readable", Status::Error, 1, e.0)],
    };
    let mut rows = Vec::new();
    let mut add = |check: &str, status: Status, count: usize, detail: String| {
        rows.push(Check::new(check, status, count, detail));
    };
    let (prov, ident, values) = (
        &p.record["network_provenance"],
        &p.record["identifiers"],
        &p.record["values"],
    );
    add("inputs readable", Status::Ok, 0, String::new());
    let times: Vec<String> = p.time_points.iter().map(|t| fmt_g(*t)).collect();
    add(
        "times",
        Status::Ok,
        p.time_points.len(),
        format!("{} min", times.join(", ")),
    );
    add(
        "values",
        Status::Ok,
        0,
        format!(
            "{}, fitted as linear fold changes",
            py_str(&values["value_type"])
        ),
    );
    let lost = strs(&values["series_without_baseline"]);
    add(
        "series without a baseline value",
        Status::warn_if(!lost.is_empty()),
        lost.len(),
        lost.iter().take(10).cloned().collect::<Vec<_>>().join(", "),
    );
    let un = ident["unresolved"].as_array().cloned().unwrap_or_default();
    let detail = if un.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = un
            .iter()
            .take(10)
            .map(|u| format!("{} ({})", py_str(&u["input"]), py_str(&u["status"])))
            .collect();
        format!("not fitted: {}", items.join("; "))
    };
    add(
        "unresolved input1 rows",
        Status::warn_if(!un.is_empty()),
        un.len(),
        detail,
    );
    let unmapped = &prov["unmapped"];
    add(
        "unmapped network entities",
        Status::warn_if(truthy(unmapped)),
        len(unmapped),
        first(unmapped, "entity", 10),
    );
    let left = prov["edges_left_out"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let count = |v: &Value| v.as_u64().unwrap_or(0) as usize;
    let n = left.get("phosphatase").map_or(0, count);
    add(
        "phosphatase edges",
        Status::warn_if(n != 0),
        n,
        if n != 0 {
            "sign -1: reported, not fitted".into()
        } else {
            String::new()
        },
    );
    let others: Vec<(&String, &Value)> = left.iter().filter(|(k, _)| *k != "phosphatase").collect();
    add(
        "other network edges not fitted",
        Status::Ok,
        others.iter().map(|(_, v)| count(v)).sum(),
        others
            .iter()
            .map(|(k, v)| format!("{k} {}", count(v)))
            .collect::<Vec<_>>()
            .join(", "),
    );
    let kinds: Vec<String> = prov["sources"]
        .as_object()
        .map(|src| {
            src.iter()
                .filter(|(_, e)| truthy(&e["edges_used"]))
                .map(|(db, e)| format!("{db} {}", py_str(&e["score_kind"])))
                .collect()
        })
        .unwrap_or_default();
    add(
        "scores",
        Status::Ok,
        0,
        if kinds.is_empty() {
            String::new()
        } else {
            format!("{}: recorded, not used as weights", kinds.join(", "))
        },
    );
    let lic = &prov["licences"];
    let mut shown = strs(&lic["licences"]);
    let limits: Vec<String> = [
        ("non-commercial", "non_commercial"),
        ("no redistribution", "no_redistribution"),
    ]
    .into_iter()
    .filter(|(_, k)| truthy(&lic[*k]))
    .map(|(t, _)| t.to_string())
    .collect();
    let limited = !limits.is_empty();
    shown.extend(limits);
    add(
        "network licence",
        Status::warn_if(limited),
        0,
        shown.join(", "),
    );
    let kinases: BTreeSet<&String> = p.interactions.iter().flat_map(|(_, _, ks)| ks).collect();
    let data = &p.record["kinase_data"];
    if !p.missing_kinases.is_empty() {
        let names: Vec<String> = p
            .missing_kinases
            .iter()
            .take(20)
            .map(|k| match p.genes.get(k) {
                Some(g) => format!("{k} ({g})"),
                None => k.clone(),
            })
            .collect();
        let names = names.join(", ");
        let fallback = cfg.kinase_data_fallback.as_str();
        if fallback == "error" {
            add(
                "kinase without series",
                Status::Error,
                p.missing_kinases.len(),
                format!(
                    "{names}; add their series, or set kinase_data_fallback to drop or drop_sites"
                ),
            );
        } else {
            let what = if fallback == "drop" {
                "dropped"
            } else {
                "dropped with their sites"
            };
            add(
                "kinase without series",
                Status::Warning,
                p.missing_kinases.len(),
                format!(
                    "{what}: {names}; {} edges lost, {} sites not fitted",
                    p.dropped_edges.len(),
                    p.skipped.len()
                ),
            );
        }
        let cond = &data["conditional_sites"];
        if truthy(cond) {
            add(
                "sites that lost a kinase",
                Status::Warning,
                len(cond),
                format!(
                    "their weights are conditional on the drop: {}",
                    first(cond, "site_id", 10)
                ),
            );
        }
    } else {
        add("kinase without series", Status::Ok, 0, String::new());
    }
    let drives = &data["declared_drives"];
    if truthy(drives) {
        add(
            "declared kinase drives",
            Status::Ok,
            len(drives),
            format!(
                "no data; the drive is the series: {}",
                first(drives, "kinase", 10)
            ),
        );
    }
    let unused = strs(&data["drives_not_used"]);
    if !unused.is_empty() {
        add(
            "declared drives not used",
            Status::Warning,
            unused.len(),
            format!(
                "measured, so the data are used here, but PhosKinTime uses the drive: {}",
                unused
                    .iter()
                    .take(10)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        );
    }
    let own = &data["own_site_edges"];
    if truthy(own) {
        add(
            "kinases acting on their own fitted site",
            Status::Warning,
            len(own),
            format!(
                "such a kinase can explain its site with the site's own series: {}",
                first(own, "target_id", 10)
            ),
        );
    }
    if p.interactions.is_empty() {
        add(
            "fitted sites",
            Status::Error,
            1,
            "no site of input1 has a phosphorylation edge in the network".into(),
        );
    }
    let missing: BTreeSet<&String> = p.missing_kinases.iter().collect();
    let with_series = kinases.iter().filter(|k| !missing.contains(*k)).count();
    let sites = p.interactions.len();
    let edges: usize = p.interactions.iter().map(|(_, _, ks)| ks.len()).sum();
    add(
        "coverage",
        Status::Ok,
        sites,
        format!(
            "{sites} sites, {} kinases ({with_series} with input1 series), {edges} kinase-site edges",
            kinases.len()
        ),
    );
    rows
}
