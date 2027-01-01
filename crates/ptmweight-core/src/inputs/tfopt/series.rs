//! The TF series and the layer of the fit, as `api.run` builds them from `Prepared`: `local/optcon/filter.py`
//! (`load_and_filter_data`, `prepare_data`), `processing/tfseries.py` (base series X and sites S, `by_time`
//! alignment), `processing/tfdata.py` (`tf_data_fallback`) and `local/optcon/construct.py` (regulator order).
use std::collections::{HashMap, HashSet};

use serde_json::{json, Value};

use super::prepare::Prepared;
use super::timecols::format_time;
use crate::pchip::Pchip;
use crate::warning::Warning;

/// `TF_LEVEL`: sources of a TF-level series; any other source is the label of a TF's first site.
const TF_LEVEL: [&str; 3] = ["protein", "mrna", "first_site"];
/// The `has_data` rule of the `tf_data` record: when a TF counts as having data.
pub const HAS_DATA: &str =
    "the TF's input1 protein row, its input3 mRNA or any of its own input1 phosphosites has a series";
/// The `conditional_weights` note of the record: what α mean after a TF without data is dropped.
pub const CONDITIONAL_WEIGHTS: &str = "the alpha of a target that lost a TF without data are conditional on the \
    drop: they still sum to 1 over the remaining TFs, so they can contain the share of the dropped ones. Do not \
    compare them with weights fitted to all TFs";

/// `base_row`: the PSite label and Source of a TF's first β.
pub fn base_row(source: &str) -> (String, String) {
    if TF_LEVEL.contains(&source) {
        (String::new(), source.into())
    } else {
        (source.into(), "site".into())
    }
}

/// `source_counts`: TFs per kind of base series.
pub fn source_counts<'a>(sources: impl Iterator<Item = &'a str>) -> Value {
    let kinds: Vec<&str> = sources
        .map(|s| if TF_LEVEL.contains(&s) { s } else { "site" })
        .collect();
    let n = |k: &str| kinds.iter().filter(|&&x| x == k).count();
    json!({"protein": n("protein"), "mrna": n("mrna"), "first_site": n("first_site"), "site": n("site")})
}

fn check_grid(points: &[f64], name: &str) -> Result<(), String> {
    if points.is_empty()
        || points.iter().any(|t| !t.is_finite())
        || points.windows(2).any(|w| w[1] - w[0] <= 0.0)
    {
        return Err(format!(
            "{name} time points must be finite and strictly increasing"
        ));
    }
    Ok(())
}

/// `align_to_rna(..., "by_time")`: input1 series (MS grid) at the RNA times — the value itself where the MS grid has
/// the RNA time, otherwise PCHIP over the full MS grid. TFOpt does not extrapolate.
pub fn align_to_rna(rows: &[Vec<f64>], ms: &[f64], rna: &[f64]) -> Result<Vec<Vec<f64>>, String> {
    check_grid(ms, "MS")?;
    check_grid(rna, "RNA")?;
    if let Some(r) = rows.iter().find(|r| r.len() != ms.len()) {
        return Err(format!(
            "input1 series has {} values; the MS grid has {} time points",
            r.len(),
            ms.len()
        ));
    }
    let position: HashMap<u64, usize> = ms
        .iter()
        .enumerate()
        .map(|(k, t)| ((*t + 0.0).to_bits(), k))
        .collect();
    let at = |t: f64| position.get(&(t + 0.0).to_bits()).copied();
    let missing: Vec<usize> = (0..rna.len()).filter(|&k| at(rna[k]).is_none()).collect();
    let outside: Vec<f64> = missing
        .iter()
        .map(|&k| rna[k])
        .filter(|&t| t < ms[0] || t > ms[ms.len() - 1])
        .collect();
    if !outside.is_empty() {
        return Err(format!(
            "RNA times [{}] min are outside the MS grid ({} to {} min; times in minutes, whatever the study's unit) \
             and cannot be interpolated; TFOpt does not extrapolate. Measure protein and phospho at those times, or \
             leave them out of the mRNA",
            outside.iter().map(|t| format_time(*t)).collect::<Vec<_>>().join(", "),
            format_time(ms[0]),
            format_time(ms[ms.len() - 1])
        ));
    }
    rows.iter()
        .map(|row| {
            let p = if missing.is_empty() {
                None
            } else {
                Some(Pchip::new(ms, row)?)
            };
            Ok(rna
                .iter()
                .map(|&t| match at(t) {
                    Some(k) => row[k],
                    None => p.as_ref().unwrap().eval(t),
                })
                .collect())
        })
        .collect()
}

/// `TFSeries`: per TF its base series X (at the RNA times), its sites S and their labels, its source.
#[derive(Debug, Clone, Default)]
pub struct TfSeries {
    /// The TFs, in order.
    pub tf_ids: Vec<String>,
    /// Per TF: its base series X (protein, else mRNA) at the RNA times.
    pub protein: HashMap<String, Vec<f64>>,
    /// Per TF: its phosphosite series at the RNA times.
    pub sites: HashMap<String, Vec<Vec<f64>>>,
    /// Per TF: its phosphosites' labels.
    pub labels: HashMap<String, Vec<String>>,
    /// Per TF: the source of its base series (`protein`, `mrna`, …).
    pub sources: HashMap<String, String>,
    /// Per TF left out: the reason.
    pub excluded: HashMap<String, String>,
}

/// `build_tf_series` for `protein_then_mrna` and `mrna`, `by_time`.
pub fn build_tf_series(p: &Prepared, source: &str) -> Result<TfSeries, String> {
    let (ms, rna) = (&p.ms_time_points, &p.time_points);
    let raw: Vec<Vec<f64>> = p.input1.iter().map(|r| r.values.clone()).collect();
    let aligned = align_to_rna(&raw, ms, rna)?;
    let mut protein_row: HashMap<String, Vec<f64>> = HashMap::new();
    let mut site_rows: HashMap<String, Vec<(String, Vec<f64>)>> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for (r, series) in p.input1.iter().zip(aligned) {
        let tf = r.gene_id.trim().to_string();
        let psite = r.psite.trim();
        let is_site = ["S_", "T_", "Y_"].iter().any(|s| psite.starts_with(s));
        if !order.contains(&tf) {
            order.push(tf.clone());
        }
        if psite.is_empty() {
            if protein_row.contains_key(&tf) {
                return Err(format!("input1: duplicate protein row for {tf}"));
            }
            protein_row.insert(tf, series);
        } else if is_site {
            let own = site_rows.entry(tf.clone()).or_default();
            if own.iter().any(|(l, _)| l == psite) {
                return Err(format!("input1: duplicate site {tf} {psite}"));
            }
            own.push((psite.into(), series));
        }
    }
    let mut mrna: HashMap<String, Vec<f64>> = HashMap::new();
    let mut mrna_order: Vec<String> = Vec::new();
    for r in &p.input3 {
        let g = r.gene_id.trim().to_string();
        if let std::collections::hash_map::Entry::Vacant(e) = mrna.entry(g) {
            mrna_order.push(e.key().clone());
            e.insert(r.values.clone());
        }
    }
    let mut out = TfSeries::default();
    let candidates: Vec<String> = order
        .iter()
        .cloned()
        .chain(mrna_order.into_iter().filter(|g| !order.contains(g)))
        .collect();
    for tf in candidates {
        let mut own = site_rows.remove(&tf).unwrap_or_default();
        let (x, kind) = if source == "protein_then_mrna" && protein_row.contains_key(&tf) {
            (protein_row[&tf].clone(), "protein".to_string())
        } else if let Some(m) = mrna.get(&tf) {
            (m.clone(), "mrna".to_string())
        } else if source == "protein_then_mrna" && !own.is_empty() {
            let (label, s) = own.remove(0);
            (s, label)
        } else {
            let reason = if source != "mrna" {
                "no input1 row and no input3 mRNA"
            } else {
                "no input3 mRNA"
            };
            out.excluded.insert(tf, reason.into());
            continue;
        };
        out.tf_ids.push(tf.clone());
        out.protein.insert(tf.clone(), x);
        out.labels
            .insert(tf.clone(), own.iter().map(|(l, _)| l.clone()).collect());
        out.sites
            .insert(tf.clone(), own.into_iter().map(|(_, s)| s).collect());
        out.sources.insert(tf, kind);
    }
    Ok(out)
}

/// `regulation_map` of the network edges: target → its TFs, first appearance first.
pub fn regulation_map(p: &Prepared) -> (Vec<String>, HashMap<String, Vec<String>>) {
    let (mut order, mut map): (Vec<String>, HashMap<String, Vec<String>>) =
        (Vec::new(), HashMap::new());
    for e in &p.edges {
        let (s, t) = (e.source.trim().to_string(), e.target.trim().to_string());
        let tfs = map.entry(t.clone()).or_insert_with(|| {
            order.push(t.clone());
            Vec::new()
        });
        if !tfs.contains(&s) {
            tfs.push(s);
        }
    }
    (order, map)
}

fn kind(source: &str) -> &str {
    if TF_LEVEL.contains(&source) {
        source
    } else {
        "phosphosites"
    }
}

/// `tf_data_record`: the TFs without data and what the fallback does with their edges (genes filled in by the
/// caller, as `api.run` does).
pub fn tf_data_record(
    reg: &(Vec<String>, HashMap<String, Vec<String>>),
    sources: &HashMap<String, String>,
    excluded: &HashMap<String, String>,
    targets: &HashSet<String>,
    fallback: &str,
    genes: &[(String, String)],
) -> Value {
    let gene = |tf: &str| {
        genes
            .iter()
            .find(|(a, _)| a == tf)
            .map(|(_, g)| json!(g))
            .unwrap_or(Value::Null)
    };
    let mut edged: Vec<(&String, &Vec<String>)> = reg
        .0
        .iter()
        .filter(|g| targets.contains(*g) && !reg.1[*g].is_empty())
        .map(|g| (g, &reg.1[g]))
        .collect();
    edged.sort();
    let mut used: Vec<&String> = edged.iter().flat_map(|(_, t)| t.iter()).collect();
    used.sort();
    used.dedup();
    let missing: Vec<&String> = used
        .iter()
        .copied()
        .filter(|t| !sources.contains_key(*t))
        .collect();
    let (mut conditional, mut without, mut dropped_targets) = (Vec::new(), Vec::new(), Vec::new());
    for (g, tfs) in &edged {
        let lost: Vec<&String> = tfs.iter().filter(|t| !sources.contains_key(*t)).collect();
        let left: Vec<&String> = tfs.iter().filter(|t| sources.contains_key(*t)).collect();
        if lost.is_empty() {
            continue;
        }
        if left.is_empty() {
            without.push(json!(g));
        } else if fallback == "drop_targets" {
            dropped_targets.push((*g).clone());
        } else {
            conditional.push(json!({"target_id": g, "lost_tfs": lost, "remaining_tfs": left}));
        }
    }
    let gone: HashSet<&String> = dropped_targets.iter().collect();
    let dropped: Vec<Value> = edged
        .iter()
        .flat_map(|(g, tfs)| {
            tfs.iter()
                .filter(|t| !sources.contains_key(*t) || gone.contains(g))
                .map(move |t| json!({"source_id": t, "target_id": g}))
        })
        .collect();
    let own: Vec<Value> = edged
        .iter()
        .filter(|(g, _)| !gone.contains(g))
        .flat_map(|(g, tfs)| {
            tfs.iter()
                .filter(move |t| *t == *g && sources.contains_key(*t))
                .map(move |t| json!({"source_id": t, "target_id": g, "series": kind(&sources[t])}))
        })
        .collect();
    json!({
        "fallback": fallback,
        "has_data": HAS_DATA,
        "tfs_with_data": used.iter().filter(|t| sources.contains_key(**t))
            .map(|t| json!({"tf": t, "gene": gene(t), "series": kind(&sources[*t])})).collect::<Vec<_>>(),
        "tfs_without_data": missing.iter().map(|t| {
            let mut lost: Vec<&String> = edged.iter().filter(|(_, tfs)| tfs.contains(t)).map(|(g, _)| *g).collect();
            lost.sort();
            json!({"tf": t, "gene": gene(t), "reason": excluded.get(*t).map(String::as_str).unwrap_or("no series"),
                   "lost_targets": lost})
        }).collect::<Vec<_>>(),
        "dropped_edges": dropped,
        "conditional_targets": conditional,
        "targets_without_tf": without,
        "targets_dropped": dropped_targets,
        "conditional_weights": CONDITIONAL_WEIGHTS,
        "own_gene_edges": own,
    })
}

/// `error_message` of `tf_data_fallback = "error"`.
pub fn error_message(record: &Value) -> String {
    let tfs = record["tfs_without_data"].as_array().unwrap();
    let names: Vec<String> = tfs
        .iter()
        .take(10)
        .map(|t| {
            let lost: Vec<&str> = t["lost_targets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_str().unwrap())
                .collect();
            format!(
                "{} ({}; targets {})",
                t["tf"].as_str().unwrap(),
                t["reason"].as_str().unwrap(),
                lost.join(", ")
            )
        })
        .collect();
    format!(
        "{} TF(s) without data: {}. Add their series, or set tf_data_fallback to drop or drop_targets",
        tfs.len(),
        names.join("; ")
    )
}

/// `own_gene_note`.
pub fn own_gene_note(edge: &Value) -> String {
    let tf = edge["source_id"].as_str().unwrap();
    let series = edge["series"].as_str().unwrap();
    if series == "mrna" {
        format!(
            "TF {tf} regulates its own gene, and its series is that gene's mRNA: alpha = 1 on it explains the target \
             exactly"
        )
    } else {
        format!("TF {tf} regulates its own gene (its series: {series})")
    }
}

/// `gap_notes`: what an incomplete series means for each TF that has edges, in words.
pub fn gap_notes(
    p: &Prepared,
    sources: &HashMap<String, String>,
    tf_protein_source: &str,
) -> Vec<String> {
    let targets: HashSet<&String> = p.input3.iter().map(|r| &r.gene_id).collect();
    let tfs: HashSet<&String> = p
        .edges
        .iter()
        .filter(|e| targets.contains(&e.target))
        .map(|e| &e.source)
        .collect();
    let mut notes = Vec::new();
    for g in &p.gaps {
        let source = sources.get(&g.accession).map(String::as_str);
        let at = format!(
            "no value at {} min",
            g.times_min
                .iter()
                .map(|t| super::py::fmt_g(*t))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let tf_level = g.psite.is_empty();
        let unused = if g.input == "input3" {
            source == Some("protein")
        } else {
            tf_protein_source != "protein_then_mrna"
        };
        if !tfs.contains(&g.accession) || (tf_level && unused && !g.filled) {
            continue;
        }
        let what = format!("{} {}", g.input, g.label);
        if g.filled {
            notes.push(format!("{what}: {at}; filled by interpolation"));
        } else if !tf_level {
            notes.push(format!("{what}: {at}; the site is left out"));
        } else {
            let used = match source {
                None => "the TF has no other series and is dropped with its edges",
                Some("mrna") => "its mRNA is used instead",
                Some(_) => "its phosphosites alone are used",
            };
            notes.push(format!("{what}: {at}; {used}"));
        }
    }
    notes
}

/// What `load_and_filter_data` and `prepare_data` return, in the Python tool's order.
#[derive(Debug, Clone)]
pub struct Filtered {
    /// The fitted genes (targets), in order.
    pub gene_ids: Vec<String>,
    /// Their mRNA series.
    pub expr: Vec<Vec<f64>>,
    /// The TFs with data, in order.
    pub tf_ids: Vec<String>,
    /// The TFs' series.
    pub series: TfSeries,
    /// Per fitted gene its TFs, in network order.
    pub reg: Vec<Vec<String>>,
    /// The `tf_data` record: which TFs had data and what was dropped (goes to `run_config.json`).
    pub tf_data: Value,
    /// The changes made to the input.
    pub warnings: Vec<Warning>,
}

fn validate_finite(rows: &[super::prepare::Row]) -> Result<(), String> {
    if rows.iter().any(|r| r.values.iter().any(|v| !v.is_finite())) {
        return Err("Time series contains missing or non-finite values".into());
    }
    Ok(())
}

/// `load_and_filter_data(..., with_sources=True, with_tf_data=True)` on the prepared tables.
pub fn load_and_filter(p: &Prepared, source: &str, fallback: &str) -> Result<Filtered, String> {
    validate_finite(&p.input3)?;
    validate_finite(&p.input1)?;
    let mut w = Vec::new();
    let gene_ids: Vec<String> = p.input3.iter().map(|r| r.gene_id.clone()).collect();
    let series = build_tf_series(p, source)?;
    let mut reg = regulation_map(p);
    let targets: HashSet<String> = gene_ids.iter().cloned().collect();
    // log_tf_sources
    let mut used: Vec<&String> = Vec::new();
    for g in reg.0.iter().filter(|g| targets.contains(*g)) {
        for tf in &reg.1[g] {
            if !used.contains(&tf) {
                used.push(tf);
            }
        }
    }
    for tf in &used {
        match series.sources.get(*tf).map(String::as_str) {
            Some("mrna") => w.push(Warning::new(
                "tf_mrna_fallback",
                format!("TF {tf}: base series X is its input3 mRNA (fallback; no input1 protein row used)"),
            )),
            Some(s) if !TF_LEVEL.contains(&s) => w.push(Warning::new(
                "tf_sites_only",
                format!("TF {tf}: no protein row and no mRNA; fitted from its phosphosites alone"),
            )),
            _ => {}
        }
    }
    for g in reg.0.iter().filter(|g| targets.contains(*g)) {
        for tf in reg.1[g].iter().filter(|t| !series.sources.contains_key(*t)) {
            let reason = series
                .excluded
                .get(tf)
                .map(String::as_str)
                .unwrap_or("no input1 or input3 series");
            w.push(Warning::new(
                "dropped_edge",
                format!("Edge {tf} -> {g} excluded: TF {tf} has {reason}"),
            ));
        }
    }
    let tf_data = tf_data_record(
        &reg,
        &series.sources,
        &series.excluded,
        &targets,
        fallback,
        &[],
    );
    if fallback == "error" && !tf_data["tfs_without_data"].as_array().unwrap().is_empty() {
        return Err(error_message(&tf_data));
    }
    for g in tf_data["targets_dropped"].as_array().unwrap() {
        let g = g.as_str().unwrap();
        w.push(Warning::new(
            "dropped_target",
            format!(
                "Target {g} excluded (tf_data_fallback = drop_targets): it lost TF(s) without data"
            ),
        ));
        reg.1.insert(g.into(), Vec::new());
    }
    let has = |g: &String| {
        reg.1
            .get(g)
            .is_some_and(|tfs| tfs.iter().any(|t| series.tf_ids.contains(t)))
    };
    let kept: Vec<usize> = (0..gene_ids.len()).filter(|&i| has(&gene_ids[i])).collect();
    let mut no_edge = Vec::new();
    for (i, g) in gene_ids.iter().enumerate() {
        if kept.contains(&i) {
            continue;
        }
        match reg.1.get(g).filter(|t| !t.is_empty()) {
            Some(tfs) => w.push(Warning::new(
                "dropped_target",
                format!(
                    "Target {g} excluded: no regulator with a series (TFs {})",
                    tfs.join(", ")
                ),
            )),
            None if !reg.1.contains_key(g) => no_edge.push(g.as_str()),
            None => {}
        }
    }
    if !no_edge.is_empty() {
        // Not logged by TFOpt (a gene without an edge is simply not a target); listed here by rule 10.
        w.push(Warning::new(
            "target_without_edge",
            format!(
                "{} input3 mRNA(s) have no tf->gene edge in the network and are not fitted: {}{}",
                no_edge.len(),
                no_edge
                    .iter()
                    .take(10)
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", "),
                if no_edge.len() > 10 { ", ..." } else { "" }
            ),
        ));
    }
    if kept.is_empty() {
        return Err("No genes with regulators found. Exiting.".into());
    }
    let gene_ids: Vec<String> = kept.iter().map(|&i| gene_ids[i].clone()).collect();
    let expr: Vec<Vec<f64>> = kept.iter().map(|&i| p.input3[i].values.clone()).collect();
    let mut relevant: HashSet<String> = HashSet::new();
    let regs: Vec<Vec<String>> = gene_ids
        .iter()
        .map(|g| {
            let r: Vec<String> = reg.1[g]
                .iter()
                .filter(|t| series.tf_ids.contains(t))
                .cloned()
                .collect();
            relevant.extend(r.iter().cloned());
            r
        })
        .collect();
    let tf_ids: Vec<String> = series
        .tf_ids
        .iter()
        .filter(|t| relevant.contains(*t))
        .cloned()
        .collect();
    Ok(Filtered {
        gene_ids,
        expr,
        tf_ids,
        series,
        reg: regs,
        tf_data,
        warnings: w,
    })
}

/// `penalty_scale`: the mean over targets of the variance over time of the observed series (`jnp.var`, ddof 0).
/// As XLA evaluates it: each mean is a sum times 1/n; the sums over time run in time order. XLA's order for the sum
/// over targets is vectorized and not reproduced here (gate A0 reports the difference; spec §3 uses the value only
/// as a scale).
pub fn penalty_scale(expr: &[Vec<f64>]) -> f64 {
    let mut vars = Vec::with_capacity(expr.len());
    for row in expr {
        let inv = 1.0 / row.len() as f64;
        let mean = row.iter().fold(0.0, |s, v| s + v) * inv;
        vars.push(row.iter().fold(0.0, |s, v| s + (v - mean) * (v - mean)) * inv);
    }
    vars.iter().fold(0.0, |s, v| s + v) * (1.0 / expr.len() as f64)
}
