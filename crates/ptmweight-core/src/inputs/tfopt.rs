//! Inputs of the `tfopt` preset, as TFOpt 0.4.0 reads them (spec §2): a PhosKinTime study folder
//! (`processing/study.py`) or separate files (`processing/prepare.py`), then the tables `api.run` builds for the fit
//! (`local/optcon/filter.py`, `processing/tfseries.py`, `processing/tfdata.py`).
//!
//! The layer is in the Python tool's order: targets as the Observed sheet, each target's TFs as Alpha Values, each
//! TF's components as Beta Values (its base series first: protein, else mRNA, else its first site). Every row, edge
//! or target left out and every filled value is a [`Warning`].
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use serde_json::{json, Value};

use crate::config::TfoptConfig;
use crate::problem::LayerSpec;
use crate::warning::Warning;

pub mod ids;
pub mod network;
pub mod prepare;
pub mod py;
pub mod series;
pub mod study;
pub mod timecols;
mod validate;

pub use prepare::{Entity, Gap, Prepared, Unresolved};
pub use validate::validate;

/// An input that cannot be read as declared. The text is the Python tool's.
#[derive(Debug, Clone, PartialEq)]
pub struct InputError(pub String);

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InputError {}

impl From<String> for InputError {
    fn from(s: String) -> Self {
        InputError(s)
    }
}

/// What each weight's sign means (`api.WEIGHT_SIGNS`). The network sign is kept with the edge, never fitted.
pub const WEIGHT_SIGNS_ALPHA: &str =
    "alpha >= 0: the share of a TF in its target (sums to 1 per mRNA); it has no sign";
/// What β means and its sign (`api.WEIGHT_SIGNS`).
pub const WEIGHT_SIGNS_BETA: &str = "beta may be negative: the component (the TF-level term or a phosphosite) lowers \
    the TF activity; betas sum to 1 per TF. Kept as fitted; not a mode of regulation. The sign of a network edge is \
    recorded with the edge (network_sign) and is not used by the fit";

/// A fitted target mRNA (a row of Observed).
#[derive(Debug, Clone, PartialEq)]
pub struct TargetInfo {
    /// `mRNA` (= `target_id`, the accession).
    pub mrna: String,
    /// `Target Gene`: the gene symbol.
    pub target_gene: Option<String>,
    /// It lost a TF without data: its α are conditional (`Conditional` of Alpha Values).
    pub conditional: bool,
}

/// One α (a row of Alpha Values), in the sheet's order.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeInfo {
    /// `mRNA`: the target.
    pub mrna: String,
    /// `TF`: the regulator.
    pub tf: String,
    /// The network's sign (+1, −1, 0 unknown); recorded, never used by the fit.
    pub network_sign: i64,
}

/// A TF of the fit (its rows of Beta Values).
#[derive(Debug, Clone, PartialEq)]
pub struct TfInfo {
    /// `TF` (= `source_id`, the accession).
    pub tf: String,
    /// `TF Gene`: the gene symbol.
    pub tf_gene: Option<String>,
    /// `PSite` of each component: "" for the TF-level series, else the site (`S_15`).
    pub psites: Vec<String>,
    /// `Source` of each component: `protein`, `mrna` or `site`.
    pub sources: Vec<String>,
    /// `site_id` of each component.
    pub site_ids: Vec<String>,
    /// `fitted` or `fixed_single_series`.
    pub status: String,
}

/// The inputs of a TFOpt fit.
#[derive(Debug, Clone)]
pub struct TfoptInputs {
    /// The layer: targets = mRNAs in the Observed order, regulators = TFs, edges per mRNA in the Alpha Values order.
    pub layer: LayerSpec,
    /// The fitted mRNAs, in the Observed order.
    pub targets: Vec<TargetInfo>,
    /// The α rows, in the Alpha Values order.
    pub edges: Vec<EdgeInfo>,
    /// The TFs, in the regulators' order.
    pub tfs: Vec<TfInfo>,
    /// The Entities sheet.
    pub entities: Vec<Entity>,
    /// `unresolved_entities.csv`.
    pub unresolved: Vec<Unresolved>,
    /// (TF, mRNA) edges left out for a TF without data, or with their target (`tf_data.dropped_edges`).
    pub excluded_edges: Vec<(String, String)>,
    /// `penalty_scale(expression_matrix, T_use)`.
    pub penalty_scale: f64,
    /// The changes made to the input.
    pub warnings: Vec<Warning>,
    /// What `run_config.json` records about the inputs.
    pub record: Value,
}

/// Read a study folder (`prepare_study`) and build the fit's inputs.
pub fn read_study(
    folder: &Path,
    condition: Option<&str>,
    cfg: &TfoptConfig,
) -> Result<TfoptInputs, InputError> {
    let p = study::prepare_study(folder, condition, cfg.fill_gaps)?;
    from_prepared(p, cfg)
}

const FILE_SETTINGS: [&str; 7] = [
    "input1",
    "input3",
    "network",
    "ids",
    "time_unit",
    "value_type",
    "baseline",
];

/// Read the separate files of `cfg.inputs` (paths relative to `base_dir`, as `[paths] data_dir` of a TFOpt
/// config.toml), or the study folder its `study` key names.
pub fn read_files(cfg: &TfoptConfig, base_dir: &Path) -> Result<TfoptInputs, InputError> {
    from_prepared(prepare_files(cfg, base_dir)?, cfg)
}

/// The tables of `cfg.inputs` (`_prepare`): the study folder its `study` key names (`prepare_study`), or its
/// separate files (`prepare_inputs`), relative to `base_dir`.
fn prepare_files(cfg: &TfoptConfig, base_dir: &Path) -> Result<Prepared, InputError> {
    let t = &cfg.inputs;
    let text = |k: &str| t.get(k).map(|v| py::Val::from_toml(v).py_str());
    if let Some(study) = text("study") {
        let also: Vec<&str> = FILE_SETTINGS
            .iter()
            .copied()
            .filter(|k| t.contains_key(*k))
            .collect();
        if !also.is_empty() {
            return Err(InputError(format!(
                "a study folder holds every input; do not also set {}",
                also.join(", ")
            )));
        }
        return study::prepare_study(
            &base_dir.join(study),
            text("condition").as_deref(),
            cfg.fill_gaps,
        )
        .map_err(InputError);
    }
    if t.contains_key("condition") {
        return Err(InputError(
            "condition selects the condition of a study folder; set study".into(),
        ));
    }
    let missing: Vec<&str> = ["network", "time_unit", "value_type"]
        .into_iter()
        .filter(|k| !t.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        return Err(InputError(format!(
            "[tfopt] must set {}; TFOpt assumes no network, time unit or kind of value",
            missing.join(", ")
        )));
    }
    let path = |k: &str, default: &str| base_dir.join(text(k).unwrap_or_else(|| default.into()));
    let network = path("network", "");
    let ids = text("ids").map(|s| base_dir.join(s));
    prepare::prepare_inputs(
        &path("input1", "input1.csv"),
        &path("input3", "input3.csv"),
        Some(&network),
        ids.as_deref(),
        t.get("time_unit"),
        t.get("value_type"),
        t.get("baseline"),
        cfg.fill_gaps,
    )
    .map_err(InputError)
}

/// `_grid_errors`: how the configured grids differ from the times the files name.
pub(crate) fn grid_errors(p: &Prepared, cfg: &TfoptConfig) -> Vec<String> {
    let mut out = Vec::new();
    for (name, grid, times) in [
        ("input1", &cfg.ms_time_points, &p.ms_time_points),
        ("input3", &cfg.time_points, &p.time_points),
    ] {
        if let Some(g) = grid {
            let same = g.len() == times.len()
                && g.iter()
                    .zip(times)
                    .all(|(a, b)| py::isclose(*a, *b, 1e-9, 1e-12));
            if !same {
                out.push(format!(
                    "{name} has the times {} (min), the configuration {}",
                    py::repr_floats(times),
                    py::repr_floats(g)
                ));
            }
        }
    }
    out
}

fn gene_of<'a>(genes: &'a [(String, String)], acc: &str) -> Option<&'a String> {
    genes.iter().find(|(a, _)| a == acc).map(|(_, g)| g)
}

fn file_record(name: &str, path: &Path) -> Result<Value, InputError> {
    let bytes =
        crate::vfs::file_len(path).map_err(|e| InputError(format!("{}: {e}", path.display())))?;
    Ok(
        json!({"name": name, "path": path.display().to_string(), "sha256": network::sha256(path)?, "bytes": bytes}),
    )
}

/// The tables `api.run` builds from `Prepared` (`load_and_filter_data`, `prepare_data`), as a layer.
pub fn from_prepared(p: Prepared, cfg: &TfoptConfig) -> Result<TfoptInputs, InputError> {
    let errors = grid_errors(&p, cfg);
    if !errors.is_empty() {
        return Err(InputError(errors.join("; ")));
    }
    let mut warnings: Vec<Warning> = p.warnings.clone();
    for u in &p.unresolved {
        warnings.push(Warning::new(
            "unresolved_entity",
            format!(
                "{} {} left out: {} ({})",
                u.table, u.input, u.status, u.reason
            ),
        ));
    }
    let f = match series::load_and_filter(&p, &cfg.tf_protein_source, &cfg.tf_data_fallback) {
        Ok(f) => f,
        Err(e)
            if e.contains("No genes with regulators") && cfg.tf_data_fallback == "drop_targets" =>
        {
            return Err(InputError(format!(
                "{e} (tf_data_fallback = drop_targets left out every target that lost a TF)"
            )))
        }
        Err(e) => return Err(InputError(e)),
    };
    warnings.extend(f.warnings.iter().cloned());
    let mut tf_data = f.tf_data.clone();
    for key in ["tfs_with_data", "tfs_without_data"] {
        for entry in tf_data[key].as_array_mut().unwrap() {
            let tf = entry["tf"].as_str().unwrap().to_string();
            entry["gene"] = gene_of(&p.genes, &tf)
                .map(|g| json!(g))
                .unwrap_or(Value::Null);
        }
    }
    let conditional: Vec<String> = tf_data["conditional_targets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["target_id"].as_str().unwrap().to_string())
        .collect();
    if !conditional.is_empty() {
        warnings.push(Warning::new(
            "conditional_alpha",
            format!(
                "{} target(s) lost a TF without data; their alpha are conditional: {}",
                conditional.len(),
                conditional
                    .iter()
                    .take(10)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        ));
    }
    for edge in tf_data["own_gene_edges"].as_array().unwrap() {
        warnings.push(Warning::new("own_gene_edge", series::own_gene_note(edge)));
    }
    let sources: HashMap<String, String> = f
        .tf_ids
        .iter()
        .map(|t| (t.clone(), f.series.sources[t].clone()))
        .collect();
    for note in series::gap_notes(&p, &sources, &cfg.tf_protein_source) {
        warnings.push(Warning::new("gap", format!("Gap in a TF series: {note}")));
    }

    let index: HashMap<&String, usize> = f.tf_ids.iter().enumerate().map(|(i, t)| (t, i)).collect();
    let sign: HashMap<(&String, &String), i64> = p
        .edges
        .iter()
        .map(|e| ((&e.target, &e.source), e.sign))
        .collect();
    let mut tfs = Vec::new();
    let mut components = Vec::new();
    for tf in &f.tf_ids {
        let src = &f.series.sources[tf];
        let (base_psite, base_source) = series::base_row(src);
        let labels = &f.series.labels[tf];
        let mut comps = vec![(base_psite.clone(), f.series.protein[tf].clone())];
        comps.extend(
            labels
                .iter()
                .cloned()
                .zip(f.series.sites[tf].iter().cloned()),
        );
        let psites: Vec<String> = comps.iter().map(|(l, _)| l.clone()).collect();
        let site_ids = psites
            .iter()
            .map(|s| ids::site_id(tf, s).unwrap_or_default())
            .collect();
        let mut srcs = vec![base_source];
        srcs.extend(labels.iter().map(|_| "site".to_string()));
        tfs.push(TfInfo {
            tf: tf.clone(),
            tf_gene: gene_of(&p.genes, tf).cloned(),
            status: if comps.len() >= 2 {
                "fitted"
            } else {
                "fixed_single_series"
            }
            .into(),
            psites,
            sources: srcs,
            site_ids,
        });
        components.push(comps);
    }
    let targets = f
        .gene_ids
        .iter()
        .map(|g| TargetInfo {
            mrna: g.clone(),
            target_gene: gene_of(&p.genes, g).cloned(),
            conditional: conditional.contains(g),
        })
        .collect();
    let edges = f
        .gene_ids
        .iter()
        .zip(&f.reg)
        .flat_map(|(g, regs)| {
            let sign = &sign;
            regs.iter().map(move |t| EdgeInfo {
                mrna: g.clone(),
                tf: t.clone(),
                network_sign: sign[&(g, t)],
            })
        })
        .collect();
    let layer = LayerSpec {
        times: p.time_points.clone(),
        targets: f.gene_ids.clone(),
        observed: f.expr.clone(),
        regulators: f.tf_ids.clone(),
        components,
        edges: f
            .reg
            .iter()
            .map(|regs| regs.iter().map(|t| index[t]).collect())
            .collect(),
        baseline_share: cfg.baseline_share,
    };
    let excluded_edges = tf_data["dropped_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                e["source_id"].as_str().unwrap().to_string(),
                e["target_id"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let mut inputs = Vec::new();
    for (k, path) in &p.sources {
        let name = if k == "ids" {
            k.clone()
        } else {
            format!("{k}_source")
        };
        inputs.push(file_record(&name, path)?);
    }
    let record = json!({
        "inputs": inputs,
        "network_folder": p.network_folder.display().to_string(),
        "study": p.study.clone().unwrap_or(Value::Null),
        "network_provenance": p.network,
        "identifiers": {"scheme": "ptmweave", "unresolved": p.unresolved.iter()
            .filter(|u| ids::STATUSES.contains(&u.status.as_str()))
            .map(|u| json!({"table": u.table, "input": u.input, "status": u.status, "reason": u.reason}))
            .collect::<Vec<_>>()},
        "time": p.time,
        "values": p.values,
        "weight_signs": {"alpha": WEIGHT_SIGNS_ALPHA, "beta": WEIGHT_SIGNS_BETA},
        "genes": p.genes.iter().map(|(a, g)| (a.clone(), json!(g))).collect::<serde_json::Map<_, _>>(),
        "tf_sources": series::source_counts(f.tf_ids.iter().map(|t| f.series.sources[t].as_str())),
        "gaps": p.gaps.iter().map(Gap::record).collect::<Vec<_>>(),
        "tf_data": tf_data,
    });
    Ok(TfoptInputs {
        penalty_scale: series::penalty_scale(&f.expr),
        layer,
        targets,
        edges,
        tfs,
        entities: p.entities,
        unresolved: p.unresolved,
        excluded_edges,
        warnings,
        record,
    })
}
