//! TFOpt 0.4.0 `api.validate` (`_validate`): the checks of the inputs a run would fit, on the tables the run's own
//! reader prepares (`prepare_inputs` / `prepare_study`), without a fit.
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

use serde_json::Value;

use super::prepare::Row;
use super::series::{
    build_tf_series, error_message, gap_notes, own_gene_note, regulation_map, source_counts,
    tf_data_record,
};
use super::InputError;
use crate::config::TfoptConfig;
use crate::validate::{Check, Status};

fn non_finite(rows: &[Row]) -> Vec<bool> {
    rows.iter()
        .map(|r| r.values.iter().any(|v| !v.is_finite()))
        .collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default()
}

/// The first ten of `items`, joined with `sep`.
fn head(items: impl IntoIterator<Item = String>, sep: &str) -> String {
    items.into_iter().take(10).collect::<Vec<_>>().join(sep)
}

/// `validate(config)`: the checks of `cfg.inputs` (a study folder or separate files, relative to `base_dir`). The
/// `Err` is a failure TFOpt does not catch either (its `build_tf_series` raising after the checks passed).
pub fn validate(cfg: &TfoptConfig, base_dir: &Path) -> Result<Vec<Check>, InputError> {
    let mut rows: Vec<Check> = Vec::new();
    let mut add = |check: &str, status: Status, count: usize, detail: String| {
        rows.push(Check::new(check, status, count, detail));
    };
    let p = match super::prepare_files(cfg, base_dir) {
        Ok(p) => p,
        Err(e) => {
            add("inputs", Status::Error, 1, e.0);
            return Ok(rows);
        }
    };
    add("inputs", Status::Ok, 0, String::new());
    add(
        "entities without an id",
        Status::warn_if(!p.unresolved.is_empty()),
        p.unresolved.len(),
        head(
            p.unresolved
                .iter()
                .map(|u| format!("{} {}: {}", u.table, u.input, u.reason)),
            "; ",
        ),
    );
    let not_used = p.network["edges_left_out"]
        .as_object()
        .cloned()
        .unwrap_or_default();
    let n = |v: &Value| v.as_u64().unwrap_or(0) as usize;
    add(
        "network edges not used",
        Status::Ok,
        not_used.values().map(n).sum(),
        not_used
            .iter()
            .map(|(k, v)| format!("{k} {}", n(v)))
            .collect::<Vec<_>>()
            .join(", "),
    );
    let grid = super::grid_errors(&p, cfg);
    add(
        "time grids",
        if grid.is_empty() {
            Status::Ok
        } else {
            Status::Error
        },
        grid.len(),
        grid.join("; "),
    );
    if !grid.is_empty() {
        return Ok(rows);
    }
    for (name, frame, site) in [("input1", &p.input1, true), ("input3", &p.input3, false)] {
        let bad = non_finite(frame);
        let labels = frame.iter().zip(&bad).filter(|(_, b)| **b).map(|(r, _)| {
            if site {
                format!("{} {}", r.gene_id, r.psite)
            } else {
                r.gene_id.clone()
            }
        });
        let count = bad.iter().filter(|b| **b).count();
        add(
            &format!("{name} time series values"),
            if count > 0 { Status::Error } else { Status::Ok },
            count,
            if count > 0 {
                format!(
                    "rows with missing or non-numeric values: {}",
                    head(labels, ", ")
                )
            } else {
                String::new()
            },
        );
    }
    // duplicated(['GeneID', 'Psite'], keep=False), Psite stripped
    let key1: Vec<(&str, &str)> = p
        .input1
        .iter()
        .map(|r| (r.gene_id.as_str(), r.psite.trim()))
        .collect();
    let dup1: Vec<&(&str, &str)> = key1
        .iter()
        .filter(|k| key1.iter().filter(|o| o == k).count() > 1)
        .collect();
    let mut shown: Vec<String> = Vec::new();
    for (g, s) in &dup1 {
        let label = format!("{g} {s}");
        if !shown.contains(&label) {
            shown.push(label);
        }
    }
    add(
        "duplicated input1 row",
        if dup1.is_empty() {
            Status::Ok
        } else {
            Status::Error
        },
        dup1.len(),
        head(shown, ", "),
    );
    let genes3: Vec<&str> = p.input3.iter().map(|r| r.gene_id.as_str()).collect();
    let dup3 = genes3
        .iter()
        .filter(|g| genes3.iter().filter(|o| o == g).count() > 1)
        .count();
    add(
        "duplicated input3 row",
        Status::warn_if(dup3 > 0),
        dup3,
        if dup3 > 0 {
            "the first row of each GeneID is used".into()
        } else {
            String::new()
        },
    );
    if rows.iter().any(|r| r.status == Status::Error) {
        return Ok(rows);
    }
    let mut add = |check: &str, status: Status, count: usize, detail: String| {
        rows.push(Check::new(check, status, count, detail));
    };

    let series = build_tf_series(&p, &cfg.tf_protein_source).map_err(InputError)?;
    let reg = regulation_map(&p);
    let targets_rna: HashSet<String> = p.input3.iter().map(|r| r.gene_id.trim().into()).collect();
    let edges: Vec<(&String, &String)> = reg
        .0
        .iter()
        .flat_map(|g| reg.1[g].iter().map(move |tf| (tf, g)))
        .collect();
    let record = tf_data_record(
        &reg,
        &series.sources,
        &series.excluded,
        &targets_rna,
        &cfg.tf_data_fallback,
        &p.genes,
    );
    let targets_dropped = strs(&record["targets_dropped"]);
    let left_out_targets: HashSet<&String> = targets_dropped.iter().collect();
    let mut drop: Vec<(String, String, String)> = Vec::new();
    for (tf, gene) in &edges {
        let reason = if !targets_rna.contains(*gene) {
            "target has no input3 row".to_string()
        } else if !series.sources.contains_key(*tf) {
            let why = series
                .excluded
                .get(*tf)
                .map_or("no input1 or input3 series", String::as_str);
            format!("TF has {why}")
        } else if left_out_targets.contains(gene) {
            "target lost a TF without data (tf_data_fallback = drop_targets)".to_string()
        } else {
            continue;
        };
        drop.push(((*tf).clone(), (*gene).clone(), reason));
    }
    let dropped: HashSet<(&String, &String)> = drop.iter().map(|(t, g, _)| (t, g)).collect();
    let used: Vec<&(&String, &String)> = edges.iter().filter(|e| !dropped.contains(e)).collect();
    let targets: BTreeSet<&String> = edges.iter().map(|(_, g)| *g).collect();
    let targets_used: BTreeSet<&String> = used.iter().map(|(_, g)| *g).collect();
    for g in targets.difference(&targets_used) {
        if targets_rna.contains(*g) && !left_out_targets.contains(g) {
            drop.push((
                String::new(),
                (*g).clone(),
                "target has no regulator with a series".into(),
            ));
        }
    }
    let used_tfs: BTreeSet<&String> = used.iter().map(|(t, _)| *t).collect();
    let kinds = source_counts(used_tfs.iter().map(|t| series.sources[*t].as_str()));
    let all_tfs: BTreeSet<&String> = edges.iter().map(|(t, _)| *t).collect();
    let tfs_excluded = all_tfs.difference(&used_tfs).count();
    let notes = gap_notes(&p, &series.sources, &cfg.tf_protein_source);
    add(
        "gaps in TF series",
        Status::warn_if(!notes.is_empty()),
        notes.len(),
        head(notes.iter().cloned(), "; "),
    );
    let n_tf_drop = drop.iter().filter(|(_, _, r)| r.starts_with("TF ")).count();
    let without = record["tfs_without_data"]
        .as_array()
        .is_some_and(|a| !a.is_empty());
    if cfg.tf_data_fallback == "error" && without {
        add(
            "TF without series",
            Status::Error,
            tfs_excluded,
            error_message(&record),
        );
    } else {
        add(
            "TF without series",
            Status::warn_if(n_tf_drop > 0),
            tfs_excluded,
            if n_tf_drop > 0 {
                format!("{n_tf_drop} edges dropped")
            } else {
                String::new()
            },
        );
    }
    let cond: Vec<String> = record["conditional_targets"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(|t| t["target_id"].as_str())
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();
    add(
        "targets that lost a TF",
        Status::warn_if(!cond.is_empty() || !targets_dropped.is_empty()),
        cond.len() + targets_dropped.len(),
        if !cond.is_empty() {
            format!("conditional alpha: {}", head(cond.iter().cloned(), ", "))
        } else if !targets_dropped.is_empty() {
            format!(
                "left out (tf_data_fallback = drop_targets): {}",
                head(targets_dropped.iter().cloned(), ", ")
            )
        } else {
            String::new()
        },
    );
    let own = record["own_gene_edges"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    add(
        "TFs regulating their own gene",
        Status::warn_if(!own.is_empty()),
        own.len(),
        head(own.iter().map(own_gene_note), "; "),
    );
    let n_target_drop = drop
        .iter()
        .filter(|(_, _, r)| r.starts_with("target"))
        .count();
    let dropped_targets: BTreeSet<&String> = drop
        .iter()
        .filter(|(_, _, r)| r.starts_with("target"))
        .map(|(_, g, _)| g)
        .collect();
    add(
        "target dropped",
        Status::warn_if(n_target_drop > 0),
        n_target_drop,
        head(dropped_targets.into_iter().cloned(), ", "),
    );
    add(
        "targets to fit",
        if targets_used.is_empty() {
            Status::Error
        } else {
            Status::Ok
        },
        targets_used.len(),
        if targets_used.is_empty() {
            "no target has a regulator with a series".into()
        } else {
            String::new()
        },
    );
    let k = |key: &str| kinds[key].as_u64().unwrap_or(0);
    add(
        "coverage",
        Status::Ok,
        targets_used.len(),
        format!(
            "{} targets, {} TFs ({} protein, {} mRNA, {} first site, {} sites only), {} of {} edges",
            targets_used.len(),
            used_tfs.len(),
            k("protein"),
            k("mrna"),
            k("first_site"),
            k("site"),
            used.len(),
            edges.len()
        ),
    );
    Ok(rows)
}
