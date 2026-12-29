//! The optional prior on α from ptmlink's calibrated probabilities (`kinopt/inputs/prior.py`).
use std::collections::HashMap;
use std::path::Path;

use serde_json::{json, Value};

use super::frame::read_parquet;
use super::ids::site_id;
use super::network::sha256;
use super::text::{np_sum, Cell};
use super::InputError;

pub const PTMLINK_FORMAT: &str = "ptmlink-links/1";

/// The prior of a run: the mean per α in the parameter order (NaN where the site has none), and the record.
#[derive(Debug, Clone)]
pub struct AlphaPrior {
    pub mean: Vec<f64>,
    pub record: Value,
}

/// `read_alpha_prior`. `sites`: `(accession, psite, kinases)` per fitted site, in parameter order.
pub fn read_alpha_prior(
    folder: &Path,
    strength: Option<f64>,
    sites: &[(String, String, Vec<String>)],
) -> Result<AlphaPrior, InputError> {
    let Some(strength) = strength.filter(|s| *s > 0.0) else {
        return Err(InputError(
            "alpha_prior needs alpha_prior_strength, a number above 0 (it has no default)".into(),
        ));
    };
    let man_path = folder.join("manifest.json");
    let edge_path = folder.join("edges.parquet");
    if !crate::vfs::is_file(&man_path) || !crate::vfs::is_file(&edge_path) {
        return Err(InputError(format!(
            "alpha_prior: {} is not a ptmlink bundle (manifest.json and edges.parquet)",
            folder.display()
        )));
    }
    let text = crate::vfs::read_to_string(&man_path).map_err(|e| {
        InputError(format!(
            "alpha_prior: cannot read {}: {e}",
            man_path.display()
        ))
    })?;
    let manifest: Value = serde_json::from_str(&text).map_err(|e| {
        InputError(format!(
            "alpha_prior: cannot read {}: {e}",
            man_path.display()
        ))
    })?;
    let fmt = manifest.get("format").cloned().unwrap_or(Value::Null);
    if fmt != Value::String(PTMLINK_FORMAT.into()) {
        return Err(InputError(format!(
            "alpha_prior: format {} is not supported (expected {PTMLINK_FORMAT})",
            super::text::py_json_repr(&fmt)
        )));
    }
    let kind = manifest
        .get("edges")
        .and_then(|e| e.get("score_kind"))
        .cloned()
        .unwrap_or(Value::Null);
    let edges = read_parquet(&edge_path)
        .map_err(|e| InputError(format!("alpha_prior: cannot read edges.parquet: {e}")))?;
    for c in ["source_id", "target_id", "score", "score_kind"] {
        if !edges.has(c) {
            return Err(InputError(format!(
                "alpha_prior: edges.parquet has no column {c}"
            )));
        }
    }
    let calibrated = manifest.get("calibration").is_some_and(|c| match c {
        Value::Null | Value::Bool(false) => false,
        Value::Object(o) => !o.is_empty(),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        _ => true,
    });
    let all_probability = edges
        .col("score_kind")
        .iter()
        .all(|c| *c == Cell::Str("probability".into()));
    if kind != Value::String("probability".into()) || !calibrated || !all_probability {
        let shown = match &kind {
            Value::String(s) => s.clone(),
            Value::Null => "None".into(),
            v => v.to_string(),
        };
        return Err(InputError(format!(
            "alpha_prior: the bundle's score is a {shown}, not a calibrated probability; score with `ptmlink score \
             --calibration`"
        )));
    }
    let digest = sha256(&edge_path)?;
    let listed = manifest
        .get("outputs")
        .and_then(Value::as_array)
        .map(|o| {
            o.iter()
                .filter(|x| x.get("file").and_then(Value::as_str) == Some("edges.parquet"))
                .filter_map(|x| x.get("sha256").and_then(Value::as_str))
                .next_back()
                .map(str::to_string)
        })
        .unwrap_or(None);
    if listed.as_deref() != Some(digest.as_str()) {
        return Err(InputError(
            "alpha_prior: edges.parquet does not match the sha256 in its manifest".into(),
        ));
    }
    let licences = manifest.get("licences").cloned().unwrap_or(Value::Null);
    let has_licence = licences.get("licences").is_some_and(|l| match l {
        Value::Array(a) => !a.is_empty(),
        Value::String(s) => !s.is_empty(),
        Value::Null | Value::Bool(false) => false,
        _ => true,
    });
    if !has_licence {
        return Err(InputError(
            "alpha_prior: the bundle states no licence".into(),
        ));
    }
    let score: Vec<f64> = edges.col("score").iter().map(Cell::to_numeric).collect();
    if score.iter().any(|p| *p < 0.0 || *p > 1.0) {
        return Err(InputError(
            "alpha_prior: a probability is outside [0, 1]".into(),
        ));
    }
    let mut prob: HashMap<(String, String), f64> = HashMap::new();
    for (i, &p) in score.iter().enumerate() {
        if !p.is_nan() {
            prob.insert(
                (
                    edges.col("source_id")[i].py_str(),
                    edges.col("target_id")[i].py_str(),
                ),
                p,
            );
        }
    }
    let (mut mean, mut with_prior) = (Vec::new(), 0usize);
    for (acc, psite, kinases) in sites {
        let sid = site_id(acc, Some(psite)).unwrap_or_default();
        let p: Vec<f64> = kinases
            .iter()
            .map(|k| {
                prob.get(&(k.clone(), sid.clone()))
                    .copied()
                    .unwrap_or(f64::NAN)
            })
            .collect();
        let total = np_sum(&p);
        let ok = p.iter().all(|v| v.is_finite()) && total > 0.0;
        with_prior += usize::from(ok);
        if ok {
            mean.extend(p.iter().map(|v| v / total));
        } else {
            mean.extend(std::iter::repeat_n(f64::NAN, kinases.len()));
        }
    }
    if with_prior == 0 {
        return Err(InputError(
            "alpha_prior: no fitted site has a probability for every one of its kinases".into(),
        ));
    }
    let calibration = &manifest["calibration"];
    let record = json!({
        "source": "ptmlink", "format": manifest["format"],
        "ptmlink_version": manifest.get("generator").and_then(|g| g.get("version")).cloned().unwrap_or(Value::Null),
        "score_kind": "probability", "edges_sha256": digest, "manifest_sha256": sha256(&man_path)?,
        "calibration_sha256": calibration.get("sha256").cloned().unwrap_or(Value::Null),
        "strength": strength, "form": "strength / n_sites * sum (alpha - mean)^2; mean = p / sum of p per site",
        "sites": sites.len(), "sites_with_prior": with_prior,
        "licences": licences, "calibration_licence": calibration.get("licence").cloned().unwrap_or(Value::Null),
        "citations": manifest.get("citations").cloned().unwrap_or(Value::Null),
    });
    Ok(AlphaPrior { mean, record })
}
