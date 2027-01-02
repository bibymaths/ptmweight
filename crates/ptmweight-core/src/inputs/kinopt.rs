//! Inputs of the `kinopt` preset, as KinOpt 0.14.0 reads them (spec §2): a PhosKinTime study folder or separate
//! files (input1, ids, a ptmweave network) → one [`LayerSpec`] in KinOpt's row, edge and component order, plus the
//! ids, the dropped edges, the optional α prior, the warnings and the record that `run_config.json` keeps.
//!
//! The order is KinOpt's: sites in the order of input1 (the Observed sheet), each site's kinases sorted (the Alpha
//! Values sheet), kinases sorted, and each kinase's series in input1 order (the Beta Values sheet). The series are
//! fitted as KinOpt fits them: linear fold changes, then `scaling_method`.
use std::fmt;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::config::KinoptConfig;
use crate::problem::LayerSpec;
use crate::warning::Warning;

mod bundle;
mod drive;
mod frame;
mod ids;
mod legacy;
mod network;
mod prepare;
mod prior;
mod scale;
mod study;
pub(crate) mod text;
mod timecols;
mod validate;
mod values;

pub use drive::np_interp;
pub use ids::{parse_id, parse_psite, site_id};
pub use legacy::{entities, Entities};
pub use prepare::DroppedEdge;
pub use study::resolve;
pub use text::{fmt_g, py_json_dumps, py_json_dumps_sorted};
pub use timecols::{format_time, parse_time_header, time_columns};
pub use validate::{study_unreadable, validate_files, validate_study};

use ids::read_text_table;
use prepare::{prepare_inputs, Declared, Prepared};
use values::Baseline;

/// An input breaks its contract. The text is KinOpt's `InputError` / `ValueError` message.
#[derive(Debug, Clone, PartialEq)]
pub struct InputError(pub String);

impl fmt::Display for InputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for InputError {}

/// A fitted site: the columns of the Observed and Alpha Values sheets.
#[derive(Debug, Clone, PartialEq)]
pub struct SiteInfo {
    /// `GeneID`: the UniProt accession.
    pub gene_id: String,
    /// `Psite`: `S_15`.
    pub psite: String,
    /// `Site ID`: `ACC-S-15-phospho`.
    pub site_id: String,
    /// `Gene Symbol`.
    pub gene_symbol: Option<String>,
    /// `Conditional` of Alpha Values: the site lost a kinase without data.
    pub conditional: bool,
}

/// How a kinase's β came about (`Status` of Beta Values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BetaStatus {
    /// β fitted (the kinase has several series).
    Fitted,
    /// β = 1, fixed (the kinase has one series).
    FixedSingleSeries,
    /// The kinase's declared drive series, fixed.
    DeclaredDrive,
}

impl BetaStatus {
    /// The `Status` text: `fitted`, `fixed_single_series`, `declared_drive`.
    pub fn as_str(self) -> &'static str {
        match self {
            BetaStatus::Fitted => "fitted",
            BetaStatus::FixedSingleSeries => "fixed_single_series",
            BetaStatus::DeclaredDrive => "declared_drive",
        }
    }
}

/// A kinase: its accession, symbol and series (the rows of Beta Values).
#[derive(Debug, Clone, PartialEq)]
pub struct KinaseInfo {
    /// The kinase's UniProt accession.
    pub id: String,
    /// Its gene symbol.
    pub symbol: Option<String>,
    /// `Psite` of each series as Beta Values prints it: None for the protein (or the declared drive).
    pub components: Vec<Option<String>>,
    /// How its β came about.
    pub status: BetaStatus,
}

/// A row of the Dropped Kinase Edges sheet.
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedRow {
    /// The dropped pair.
    pub edge: DroppedEdge,
    /// The site's Site ID, if the site is fitted.
    pub site_id: Option<String>,
    /// The site's gene symbol.
    pub gene_symbol: Option<String>,
    /// The kinase's gene symbol.
    pub kinase_symbol: Option<String>,
}

/// An enzyme->site edge of the network that is not fitted (`network_edges_not_fitted.csv`).
pub use prepare::ExcludedEdge;

/// What a run reads: the layer and everything the reports and the manifest need.
#[derive(Debug, Clone)]
pub struct KinoptInputs {
    /// Targets = sites (their Site ID) in the Observed order; times in minutes; observed as fitted; regulators =
    /// kinases sorted; components per kinase in the Beta Values order; edges per site in the Alpha Values order.
    pub layer: LayerSpec,
    /// The fitted sites, in the Observed order.
    pub sites: Vec<SiteInfo>,
    /// The kinases, sorted (the regulators' order).
    pub kinases: Vec<KinaseInfo>,
    /// The Dropped Kinase Edges sheet.
    pub dropped_edges: Vec<DroppedRow>,
    /// The enzyme->site edges not fitted, with their reason.
    pub excluded_edges: Vec<ExcludedEdge>,
    /// The prior mean per α (NaN where the site has none), with `alpha_prior`.
    pub alpha_prior: Option<Vec<f64>>,
    /// `control_protein` resolved to an accession.
    pub control_protein: Option<String>,
    /// Every row, edge and site left out and every value filled.
    pub warnings: Vec<Warning>,
    /// What `run_config.json` records about the inputs.
    pub record: Value,
    /// `RunConfig.input1`, `network`, `ids`: the files read (a study has no input1 or ids file; ruling R19).
    pub paths: (Option<PathBuf>, PathBuf, Option<PathBuf>),
}

fn missing_input(cfg: &KinoptConfig, key: &str) -> Option<String> {
    match cfg.inputs.get(key) {
        None => None,
        Some(toml::Value::String(s)) if s.is_empty() => None,
        Some(v) => Some(text::py_toml_str(v)),
    }
}

/// The files of `[kinopt]` (`input1`, `network`, `ids`) taken from `base_dir`, and `prepare_inputs` on them: what
/// `read_files` fits and `validate` checks.
fn prepare_files(
    cfg: &KinoptConfig,
    base_dir: &Path,
) -> Result<(Prepared, [PathBuf; 3]), InputError> {
    let path = |key: &str, default: &str| {
        base_dir.join(missing_input(cfg, key).unwrap_or_else(|| default.into()))
    };
    let (input1, network, ids) = (
        path("input1", "input1.csv"),
        path("network", "network"),
        path("ids", "ids.csv"),
    );
    let absent: Vec<&str> = ["time_unit", "value_type"]
        .into_iter()
        .filter(|k| missing_input(cfg, k).is_none())
        .collect();
    if !absent.is_empty() {
        return Err(InputError(format!(
            "the configuration does not declare [kinopt] {}: time_unit is min, h or s; value_type is linear_fc, \
             log2_fc, intensity or log2_intensity",
            absent.join(" and ")
        )));
    }
    let time_unit = missing_input(cfg, "time_unit").unwrap();
    timecols::unit_factor(&time_unit).map_err(InputError)?;
    let value_type =
        values::value_type_name(&missing_input(cfg, "value_type").unwrap())?.to_string();
    let baseline = match cfg.inputs.get("baseline") {
        None => Baseline::None,
        Some(v) => Baseline::Given {
            text: text::py_toml_str(v),
            repr: text::py_toml_repr(v),
        },
    };
    let t1 = read_text_table(&input1, "input1")?;
    let tid = read_text_table(&ids, "ids")?;
    let d = Declared {
        time_unit: &time_unit,
        value_type: &value_type,
        baseline,
        time_points: cfg.time_points.as_deref(),
        fallback: &cfg.kinase_data_fallback,
        drive: None,
    };
    let prepared = prepare_inputs(&t1, &network, &tid, &d)?;
    Ok((prepared, [input1, network, ids]))
}

/// Read the separate files of `[kinopt]` (`input1`, `network`, `ids`, `time_unit`, `value_type`, `baseline`);
/// relative paths are taken from `base_dir` (KinOpt's `[paths] data_dir`).
pub fn read_files(cfg: &KinoptConfig, base_dir: &Path) -> Result<KinoptInputs, InputError> {
    let (prepared, [input1, network, ids]) = prepare_files(cfg, base_dir)?;
    let mut inputs_used = Vec::new();
    for (name, p) in [("input1", &input1), ("ids", &ids)] {
        inputs_used.push((name.to_string(), p.clone()));
    }
    for (name, p) in &prepared.network.files {
        inputs_used.push((format!("network_{name}"), p.clone()));
    }
    let prior_dir = cfg.alpha_prior.as_ref().map(|p| base_dir.join(p));
    if let Some(dir) = &prior_dir {
        inputs_used.push(("alpha_prior_manifest".into(), dir.join("manifest.json")));
        inputs_used.push(("alpha_prior_edges".into(), dir.join("edges.parquet")));
    }
    let mut record = Map::new();
    let mut files = Vec::new();
    for (n, p) in &inputs_used {
        if !crate::vfs::is_file(p) {
            return Err(InputError(format!(
                "input files not found: {n} ({})",
                p.display()
            )));
        }
        files.push(
            json!({"name": n, "path": p.display().to_string(), "sha256": network::sha256(p)?,
                          "bytes": crate::vfs::file_len(p).unwrap_or(0)}),
        );
    }
    record.insert("inputs".into(), Value::Array(files));
    let paths = (Some(input1), network, Some(ids));
    build(
        cfg,
        prepared,
        prior_dir.as_deref(),
        record,
        Vec::new(),
        paths,
    )
}

/// `prepare_inputs` on a study's tables (minutes, linear fold changes, its declared drive).
fn prepare_study(st: &study::Study, cfg: &KinoptConfig) -> Result<Prepared, InputError> {
    let d = Declared {
        time_unit: "min",
        value_type: "linear_fc",
        baseline: Baseline::None,
        time_points: cfg.time_points.as_deref(),
        fallback: &cfg.kinase_data_fallback,
        drive: st.drive.as_ref(),
    };
    prepare_inputs(&st.input1, &st.network, &st.ids, &d)
}

/// Read a PhosKinTime study folder (or its config.toml); `condition` is needed when the data have several.
/// A relative `alpha_prior` is taken from `<study>/data`, as KinOpt reads a study's `kinopt.toml`.
pub fn read_study(
    folder: &Path,
    condition: Option<&str>,
    cfg: &KinoptConfig,
) -> Result<KinoptInputs, InputError> {
    let st = study::read_study(folder, condition)?;
    let prepared = prepare_study(&st, cfg)?;
    let mut record = Map::new();
    // the files read: the study's own (as its record names them), then the network's
    let mut files = Vec::new();
    if let Some(Value::Object(sha)) = st.record.get("files_sha256") {
        for (rel, h) in sha {
            let p = st.folder.join(rel);
            files.push(
                json!({"name": format!("study_{rel}"), "path": p.display().to_string(), "sha256": h,
                "bytes": crate::vfs::file_len(&p).unwrap_or(0)}),
            );
        }
    }
    for (name, p) in &prepared.network.files {
        files.push(
            json!({"name": format!("network_{name}"), "path": p.display().to_string(),
            "sha256": network::sha256(p)?, "bytes": crate::vfs::file_len(p).unwrap_or(0)}),
        );
    }
    record.insert("inputs".into(), Value::Array(files));
    record.insert("study".into(), Value::Object(st.record.clone()));
    let prior_dir = cfg
        .alpha_prior
        .as_ref()
        .map(|p| st.folder.join("data").join(p));
    let warnings = st
        .events
        .iter()
        .map(|(c, m)| Warning::new(c, m.clone()))
        .collect();
    let paths = (None, st.network.clone(), None);
    build(cfg, prepared, prior_dir.as_deref(), record, warnings, paths)
}

/// `_control_protein`: the accession among the proteins with a fitted site.
fn control_protein(
    name: Option<&str>,
    fitted: &[String],
    genes: &std::collections::HashMap<String, String>,
) -> Result<Option<String>, InputError> {
    let Some(name) = name else { return Ok(None) };
    let mut hits: Vec<String> = if fitted.iter().any(|f| f == name) {
        vec![name.to_string()]
    } else {
        let mut h: Vec<String> = fitted
            .iter()
            .filter(|a| genes.get(*a).map(String::as_str) == Some(name))
            .cloned()
            .collect();
        h.sort();
        h.dedup();
        h
    };
    if hits.len() != 1 {
        let what = if hits.is_empty() {
            "has no fitted site".to_string()
        } else {
            format!(
                "is the symbol of several: {}; give the accession",
                hits.join(", ")
            )
        };
        return Err(InputError(format!(
            "control_protein {} {what}",
            text::py_str_repr(name)
        )));
    }
    Ok(hits.pop())
}

fn build(
    cfg: &KinoptConfig,
    p: Prepared,
    prior_dir: Option<&Path>,
    mut record: Map<String, Value>,
    mut warnings: Vec<Warning>,
    paths: (Option<PathBuf>, PathBuf, Option<PathBuf>),
) -> Result<KinoptInputs, InputError> {
    if p.interactions.is_empty() {
        let gone = if p.missing_kinases.is_empty() {
            String::new()
        } else {
            format!(
                " of a kinase with data; without data: {}",
                p.missing_kinases.join(", ")
            )
        };
        return Err(InputError(format!(
            "no site of input1 has a phosphorylation edge in the network{gone}"
        )));
    }
    if !p.missing_kinases.is_empty() && cfg.kinase_data_fallback == "error" {
        return Err(InputError(format!(
            "kinases without any input1 series: {}; add their series, or set kinase_data_fallback to drop (only these \
             kinases) or drop_sites (their sites)",
            p.missing_kinases.join(", ")
        )));
    }
    warnings.extend(events(&p));
    let mut values = p.series.values.clone();
    let seg = (cfg.scaling_method == "segmented").then_some(cfg.segment_points.as_slice());
    scale::apply_scaling(&mut values, &cfg.scaling_method, cfg.split_point, seg)?;
    if cfg.scaling_method != "none" {
        warnings.push(Warning::new(
            "scaled",
            format!(
                "the series are scaled with scaling_method = '{}' before the fit",
                cfg.scaling_method
            ),
        ));
    }
    let row_of = |g: &str, ps: Option<&str>| {
        p.series
            .gene_id
            .iter()
            .zip(&p.series.psite)
            .position(|(a, b)| a == g && b.as_deref() == ps)
    };
    let conditional = p.conditional_sites();
    let genes = &p.genes;
    let mut sites = Vec::new();
    let mut observed = Vec::new();
    for (g, ps, _) in &p.interactions {
        let i = row_of(g, Some(ps))
            .ok_or_else(|| InputError(format!("Site ({g}, {ps}) has no time series in input1")))?;
        observed.push(values[i].clone());
        sites.push(SiteInfo {
            gene_id: g.clone(),
            psite: ps.clone(),
            site_id: site_id(g, Some(ps)).unwrap_or_default(),
            gene_symbol: genes.get(g).cloned(),
            conditional: conditional.contains(&(g.clone(), ps.clone())),
        });
    }
    let fitted: Vec<String> = sites.iter().map(|s| s.gene_id.clone()).collect();
    let control = control_protein(cfg.control_protein.as_deref(), &fitted, genes)?;
    let mut kinase_ids: Vec<String> = p
        .interactions
        .iter()
        .flat_map(|(_, _, ks)| ks.iter().cloned())
        .collect();
    kinase_ids.sort();
    kinase_ids.dedup();
    let driven = p.driven_kinases();
    let mut kinases = Vec::new();
    let mut components = Vec::new();
    for k in &kinase_ids {
        let rows: Vec<usize> = (0..p.series.gene_id.len())
            .filter(|&i| p.series.gene_id[i] == *k)
            .collect();
        if rows.is_empty() {
            return Err(InputError(format!(
                "Kinase {k} has no time series in input1 (no protein or site rows)"
            )));
        }
        let comps: Vec<Option<String>> = rows.iter().map(|&i| p.series.psite[i].clone()).collect();
        let status = if driven.contains(k) {
            BetaStatus::DeclaredDrive
        } else if rows.len() == 1 {
            BetaStatus::FixedSingleSeries
        } else {
            BetaStatus::Fitted
        };
        components.push(
            rows.iter()
                .map(|&i| {
                    (
                        p.series.psite[i]
                            .clone()
                            .unwrap_or_else(|| "(protein)".into()),
                        values[i].clone(),
                    )
                })
                .collect(),
        );
        kinases.push(KinaseInfo {
            id: k.clone(),
            symbol: genes.get(k).cloned(),
            components: comps,
            status,
        });
    }
    let edges = p
        .interactions
        .iter()
        .map(|(_, _, ks)| {
            ks.iter()
                .map(|k| kinase_ids.binary_search(k).unwrap())
                .collect()
        })
        .collect();
    let alpha_prior = match prior_dir {
        None => None,
        Some(dir) => {
            let sites_arg: Vec<(String, String, Vec<String>)> = p.interactions.clone();
            let prior = prior::read_alpha_prior(dir, cfg.alpha_prior_strength, &sites_arg)?;
            let means: Vec<Value> = prior
                .mean
                .iter()
                .map(|m| if m.is_nan() { Value::Null } else { json!(m) })
                .collect();
            let mut r = prior.record.as_object().unwrap().clone();
            r.insert("means".into(), Value::Array(means));
            record.insert("alpha_prior".into(), Value::Object(r));
            Some(prior.mean)
        }
    };
    if prior_dir.is_none() {
        record.insert("alpha_prior".into(), Value::Null);
    }
    let dropped_edges = p
        .dropped_edges
        .iter()
        .map(|d| DroppedRow {
            site_id: site_id(&d.protein, Some(&d.psite)),
            gene_symbol: genes.get(&d.protein).cloned(),
            kinase_symbol: genes.get(&d.kinase).cloned(),
            edge: d.clone(),
        })
        .collect();
    for (k, v) in p.record.clone() {
        record.insert(k, v);
    }
    let mut named: std::collections::BTreeSet<&String> = p.series.gene_id.iter().collect();
    named.extend(p.dropped_edges.iter().map(|d| &d.kinase));
    let gene_record: Map<String, Value> = named
        .into_iter()
        .filter_map(|a| genes.get(a).map(|g| (a.clone(), json!(g))))
        .collect();
    record.insert("genes".into(), Value::Object(gene_record));
    record.insert(
        "control_protein".into(),
        control.as_ref().map_or(Value::Null, |c| json!(c)),
    );
    let layer = LayerSpec {
        times: p.time_points.clone(),
        targets: sites.iter().map(|s| s.site_id.clone()).collect(),
        observed,
        regulators: kinase_ids,
        components,
        edges,
        baseline_share: cfg.baseline_share,
    };
    Ok(KinoptInputs {
        paths,
        layer,
        sites,
        kinases,
        dropped_edges,
        excluded_edges: p.excluded_edges.clone(),
        alpha_prior,
        control_protein: control,
        warnings,
        record: Value::Object(record),
    })
}

/// The events KinOpt logs or tabulates about its inputs (`_log_inputs` and the excluded edges), as warnings.
fn events(p: &Prepared) -> Vec<Warning> {
    let mut w = Vec::new();
    for (k, why) in &p.rows_left_out {
        w.push(Warning::new(
            "row_not_fitted",
            format!("input1 row {} is not fitted: {why}", text::py_str_repr(k)),
        ));
    }
    let data = &p.record["kinase_data"];
    for d in data["declared_drives"].as_array().unwrap() {
        w.push(Warning::new(
            "declared_drive",
            format!(
                "Kinase {} has no data; its series is the declared drive ({}), multiplied by {} to be 1 at {} min",
                d["kinase"].as_str().unwrap(),
                d["kind"].as_str().unwrap_or(""),
                fmt_g(d["scale_factor"].as_f64().unwrap()),
                fmt_g(d["reference_min"].as_f64().unwrap())
            ),
        ));
    }
    let unused: Vec<&str> = data["drives_not_used"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(Value::as_str)
        .collect();
    if !unused.is_empty() {
        w.push(Warning::new(
            "drive_not_used",
            format!(
                "Declared drives not used, because the kinases have data: {}. PhosKinTime uses the drive",
                unused.join(", ")
            ),
        ));
    }
    for e in data["own_site_edges"].as_array().unwrap() {
        w.push(Warning::new(
            "own_site_edge",
            format!(
                "Kinase {} acts on its own site {}, whose series is also part of the kinase's activity: a high weight \
                 there can be the site explaining itself",
                e["source_id"].as_str().unwrap(),
                e["target_id"].as_str().unwrap()
            ),
        ));
    }
    for k in data["kinases_without_data"].as_array().unwrap() {
        let lost: Vec<&str> = k["lost_sites"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        w.push(Warning::new(
            "kinase_without_data",
            format!(
                "Kinase {} ({}) has no data; kinase_data_fallback = '{}' removes it from {} site(s): {}",
                k["kinase"].as_str().unwrap(),
                k["gene"].as_str().unwrap_or("None"),
                data["fallback"].as_str().unwrap(),
                lost.len(),
                lost.join(", ")
            ),
        ));
    }
    for s in data["conditional_sites"].as_array().unwrap() {
        let j = |v: &Value| {
            v.as_array()
                .unwrap()
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        };
        w.push(Warning::new(
            "conditional_site",
            format!(
                "Site {} lost {}; the weights of its remaining kinases ({}) are conditional on the drop",
                s["site_id"].as_str().unwrap(),
                j(&s["lost_kinases"]),
                j(&s["remaining_kinases"])
            ),
        ));
    }
    for (g, ps, why) in &p.skipped {
        w.push(Warning::new(
            "site_dropped",
            format!("Site {g} {ps} dropped: {why}"),
        ));
    }
    for e in &p.excluded_edges {
        w.push(Warning::new(
            "edge_not_fitted",
            format!(
                "network edge {} -> {} ({}) is not fitted: {}",
                e.source_id, e.target_id, e.source_db, e.reason
            ),
        ));
    }
    w
}

/// A study folder's `kinopt.toml` `[kinopt]` table, if it has one (KinOpt's `_study_settings` without a config).
pub fn study_settings(folder: &Path) -> Result<Option<toml::Table>, InputError> {
    let root = study::resolve(folder);
    let root = if crate::vfs::is_file(&root) {
        root.parent().unwrap().to_path_buf()
    } else {
        root
    };
    let path: PathBuf = root.join(study::SETTINGS_FILE);
    if !crate::vfs::is_file(&path) {
        return Ok(None);
    }
    let raw: toml::Table = crate::vfs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|t| t.parse().map_err(|e: toml::de::Error| e.to_string()))
        .map_err(|e| InputError(format!("study: cannot read {}: {e}", path.display())))?;
    match raw.get("kinopt") {
        // `[plots]` is ptmweight's own table (`run::kinopt_plan` reads it)
        Some(toml::Value::Table(t)) if raw.keys().all(|k| k == "kinopt" || k == "plots") => {
            let decides = [
                "input1",
                "input2",
                "ids",
                "network",
                "time_unit",
                "value_type",
                "baseline",
                "results_dir",
            ];
            let mut wrong: Vec<&String> =
                t.keys().filter(|k| decides.contains(&k.as_str())).collect();
            wrong.sort();
            if !wrong.is_empty() {
                return Err(InputError(format!(
                    "study: {}: {} cannot be set here (the study folder decides the inputs; other names are not \
                     KinOpt settings)",
                    path.display(),
                    wrong.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
                )));
            }
            let mut t = t.clone();
            if let Some(toml::Value::Table(modes)) = t.remove("modes") {
                if let Some(toml::Value::Table(local)) = modes.get("local") {
                    t.extend(local.clone());
                }
            }
            Ok(Some(t))
        }
        _ => {
            let mut found: Vec<&String> = raw.keys().collect();
            found.sort();
            let found = if found.is_empty() {
                "nothing".to_string()
            } else {
                found
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            Err(InputError(format!(
                "study: {} holds [kinopt] with fit settings and, optionally, [plots]; found {found}",
                path.display()
            )))
        }
    }
}
