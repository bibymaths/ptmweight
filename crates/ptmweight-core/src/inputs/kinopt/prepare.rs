//! From input1, ids and the network to the model's tables (`kinopt/inputs/prepare.py`).
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use serde_json::{json, Map, Value};

use super::drive::{covers, drive_series, Drive, KINDS};
use super::ids::{entity_key, parse_id, parse_psite, read_ids, TextTable, ENTITY_KEY};
use super::network::{classify, read_network, Network};
use super::text::{py_parse_float, py_str_repr};
use super::timecols::{check_grid, column_minutes, time_columns};
use super::values::{to_linear_fc, value_type_name, Baseline};
use super::InputError;

pub const INPUT_LAYOUT: &str = "named_times/1";
pub const CONDITIONAL_WEIGHTS: &str = "the alpha of a site that lost a kinase without data are conditional on the drop: \
they still sum to 1 over the remaining kinases, so they can contain the share of the dropped ones. Do not compare them \
with weights fitted to all kinases";

/// The series table: `GeneID`, `Psite` (None for a protein or a drive) and one value per time.
#[derive(Debug, Clone, Default)]
pub struct Series {
    pub gene_id: Vec<String>,
    pub psite: Vec<Option<String>>,
    pub values: Vec<Vec<f64>>,
}

/// A kinase–site pair that `kinase_data_fallback` removed (`DROPPED_COLUMNS`).
#[derive(Debug, Clone, PartialEq)]
pub struct DroppedEdge {
    /// The kinase.
    pub kinase: String,
    /// The site's protein (UniProt accession).
    pub protein: String,
    /// The site (`S_15`).
    pub psite: String,
    /// The kinase has a series.
    pub kinase_has_data: bool,
    /// The site is fitted.
    pub site_fitted: bool,
    /// The site's kinases that remain, `;`-joined; None when none remain.
    pub remaining_kinases: Option<String>,
}

/// An enzyme->site edge that is not fitted (`excluded_edges`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExcludedEdge {
    /// The enzyme (kinase).
    pub source_id: String,
    /// The target (site).
    pub target_id: String,
    /// The network's sign of the edge.
    pub sign: f64,
    /// The database the edge came from.
    pub source_db: String,
    /// Why it is not fitted.
    pub reason: String,
}

/// `PreparedInputs`.
#[derive(Debug, Clone)]
pub struct Prepared {
    pub series: Series,
    /// `(GeneID, Psite, kinases sorted)` per fitted site, in the order of `series`.
    pub interactions: Vec<(String, String, Vec<String>)>,
    pub time_points: Vec<f64>,
    pub genes: HashMap<String, String>,
    pub excluded_edges: Vec<ExcludedEdge>,
    /// `(GeneID, Psite, reason)` of the sites not fitted.
    pub skipped: Vec<(String, String, String)>,
    pub missing_kinases: Vec<String>,
    pub network: Network,
    pub record: Map<String, Value>,
    pub dropped_edges: Vec<DroppedEdge>,
    /// `(series key, why)` of every input1 row left out (no canonical id, not phospho, no baseline value).
    pub rows_left_out: Vec<(String, String)>,
}

impl Prepared {
    pub fn driven_kinases(&self) -> BTreeSet<String> {
        self.record["kinase_data"]["declared_drives"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d["kinase"].as_str().unwrap().to_string())
            .collect()
    }

    /// `(GeneID, Psite)` of the fitted sites that lost a kinase.
    pub fn conditional_sites(&self) -> BTreeSet<(String, String)> {
        self.dropped_edges
            .iter()
            .filter(|d| d.site_fitted)
            .map(|d| (d.protein.clone(), d.psite.clone()))
            .collect()
    }
}

fn keys(text: &TextTable, key: &str) -> Result<Vec<String>, InputError> {
    if let Some(i) = text.col(key) {
        return Ok(text.rows.iter().map(|r| r[i].trim().to_string()).collect());
    }
    if key == ENTITY_KEY {
        if let (Some(g), Some(p)) = (text.col("GeneID"), text.col("Psite")) {
            return Ok(text.rows.iter().map(|r| entity_key(&r[g], &r[p])).collect());
        }
    }
    Err(InputError(format!(
        "input1 has no column {}, the key of the ids file",
        py_str_repr(key)
    )))
}

/// The series, their times in minutes, the genes of ids, and the record of the values.
type SeriesRead = (
    Series,
    Vec<f64>,
    HashMap<String, String>,
    Map<String, Value>,
);

/// `read_series`: `(series, minutes, genes, record)`, the record with `time`, `values` and `identifiers`.
pub fn read_series(
    text: &TextTable,
    ids: &TextTable,
    time_unit: &str,
    value_type: &str,
    baseline: &Baseline,
    time_points: Option<&[f64]>,
    left_out: &mut Vec<(String, String)>,
) -> Result<SeriesRead, InputError> {
    let header: Vec<String> = text.header.iter().map(|c| c.trim().to_string()).collect();
    let labels = time_columns(&header, "input1").map_err(InputError)?;
    let minutes = column_minutes(&labels, time_unit).map_err(InputError)?;
    if minutes.len() < 2 {
        return Err(InputError(
            "input1: a time series needs at least two times".into(),
        ));
    }
    if let Some(tp) = time_points {
        check_grid(&minutes, tp, "input1").map_err(InputError)?;
    }
    let value_type = value_type_name(value_type)?;
    let (key, table) = read_ids(ids)?;
    let text = TextTable {
        header: header.clone(),
        rows: text.rows.clone(),
    };
    let keys = keys(&text, &key)?;
    let cols: Vec<usize> = labels
        .iter()
        .map(|l| header.iter().position(|h| h == l).unwrap())
        .collect();
    let values: Vec<Vec<f64>> = text
        .rows
        .iter()
        .map(|r| {
            cols.iter()
                .map(|&j| py_parse_float(&r[j]).unwrap_or(f64::NAN))
                .collect()
        })
        .collect();

    let (mut rows, mut keep, mut unresolved, mut absent) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut seen: HashMap<String, String> = HashMap::new();
    let mut genes = HashMap::new();
    for (i, k) in keys.iter().enumerate() {
        let Some(entry) = table.get(k) else {
            let bad_site = key == ENTITY_KEY
                && k.split_once('|')
                    .is_some_and(|(_, s)| parse_psite(s).is_none());
            if bad_site {
                unresolved.push(json!({"table": "input1", "input": k, "status": "unknown",
                                       "reason": "the site is not one residue and position"}));
                left_out.push((k.clone(), "the site is not one residue and position".into()));
            } else {
                absent.push(k.clone());
            }
            continue;
        };
        let Some(id) = &entry.id else {
            unresolved.push(json!({"table": "input1", "input": k, "status": entry.status, "reason": entry.reason}));
            left_out.push((
                k.clone(),
                format!(
                    "{}: {}",
                    entry.status,
                    entry.reason.as_deref().unwrap_or("None")
                ),
            ));
            continue;
        };
        let parsed = parse_id(id)?;
        if !matches!(parsed.ptm(), None | Some("phospho")) {
            let reason = format!("{id}: KinOpt fits phosphorylation only");
            unresolved.push(
                json!({"table": "input1", "input": k, "status": "not_phospho", "reason": reason}),
            );
            left_out.push((k.clone(), format!("not_phospho: {reason}")));
            continue;
        }
        if let Some(prev) = seen.get(id) {
            return Err(InputError(format!(
                "input1: {} and {} are the same entity, {id}; keep one row",
                py_str_repr(prev),
                py_str_repr(k)
            )));
        }
        seen.insert(id.clone(), k.clone());
        if let Some(g) = &entry.gene {
            genes.insert(parsed.accession.clone(), g.clone());
        }
        rows.push((
            parsed.accession.clone(),
            parsed.site.as_ref().map(|(r, p, _)| format!("{r}_{p}")),
        ));
        keep.push(i);
    }
    if !absent.is_empty() {
        let shown: Vec<String> = absent.iter().take(5).map(|k| py_str_repr(k)).collect();
        return Err(InputError(format!(
            "input1: {} rows are not in the ids file: {}; run `ptmweave map` again for these entities",
            absent.len(),
            shown.join(", ")
        )));
    }
    if rows.is_empty() {
        return Err(InputError("input1: no row has a canonical id".into()));
    }
    let values: Vec<Vec<f64>> = keep.iter().map(|&i| values[i].clone()).collect();
    let bad: Vec<usize> = (0..values.len())
        .filter(|&i| !values[i].iter().all(|v| v.is_finite()))
        .collect();
    if !bad.is_empty() {
        let shown: Vec<String> = bad
            .iter()
            .take(5)
            .map(|&i| py_str_repr(&keys[keep[i]]))
            .collect();
        return Err(InputError(format!(
            "input1: {} rows have missing or non-numeric values: {}",
            bad.len(),
            shown.join(", ")
        )));
    }
    let (converted, usable, reference) = to_linear_fc(&values, &labels, value_type, baseline)?;
    if !usable.iter().any(|u| *u) {
        return Err(InputError(
            "input1: no series has a non-zero value at the baseline".into(),
        ));
    }
    if converted
        .iter()
        .zip(&usable)
        .any(|(r, u)| *u && !r.iter().all(|v| v.is_finite()))
    {
        return Err(InputError(format!(
            "input1: value_type {value_type} overflows; are the values really on a log2 scale?"
        )));
    }
    let mut series = Series::default();
    let mut without_baseline = Vec::new();
    for (i, ((acc, psite), vals)) in rows.into_iter().zip(converted).enumerate() {
        if usable[i] {
            series.gene_id.push(acc);
            series.psite.push(psite);
            series.values.push(vals);
        } else {
            without_baseline.push(keys[keep[i]].clone());
            left_out.push((keys[keep[i]].clone(), "no value at the baseline".into()));
        }
    }
    let mut record = Map::new();
    record.insert(
        "time".into(),
        json!({"input_layout": INPUT_LAYOUT, "time_unit": time_unit,
               "times": labels.iter().map(|c| py_parse_float(c).unwrap()).collect::<Vec<_>>(),
               "times_min": minutes}),
    );
    record.insert(
        "values".into(),
        json!({"value_type": value_type, "baseline": reference, "fitted_scale": "linear_fc",
               "series_without_baseline": without_baseline}),
    );
    record.insert(
        "identifiers".into(),
        json!({"scheme": "ptmweave", "key": key, "resolved": seen.len(), "unresolved": unresolved}),
    );
    Ok((series, minutes, genes, record))
}

/// Settings of `prepare_inputs` that are not files.
pub struct Declared<'a> {
    pub time_unit: &'a str,
    pub value_type: &'a str,
    pub baseline: Baseline,
    pub time_points: Option<&'a [f64]>,
    pub fallback: &'a str,
    pub drive: Option<&'a Drive>,
}

/// `prepare_inputs`.
pub fn prepare_inputs(
    input1: &TextTable,
    network: &Path,
    ids: &TextTable,
    d: &Declared,
) -> Result<Prepared, InputError> {
    let mut rows_left_out = Vec::new();
    let (mut series, minutes, input_genes, mut record) = read_series(
        input1,
        ids,
        d.time_unit,
        d.value_type,
        &d.baseline,
        d.time_points,
        &mut rows_left_out,
    )?;
    let net = read_network(network)?;
    let mut reason: Vec<Option<&'static str>> =
        net.edges.iter().map(classify).collect::<Result<_, _>>()?;
    let mut measured: Vec<(String, (String, String))> = Vec::new();
    let mut measured_idx: HashMap<String, usize> = HashMap::new();
    for (acc, psite) in series.gene_id.iter().zip(&series.psite) {
        if let Some((r, p)) = psite.as_deref().and_then(parse_psite) {
            let sid = format!("{acc}-{r}-{p}-phospho");
            measured_idx.insert(sid.clone(), measured.len());
            measured.push((sid, (acc.clone(), psite.clone().unwrap())));
        }
    }
    let edges = &net.edges;
    for (e, r) in edges.iter().zip(reason.iter_mut()) {
        if r.is_none() && !measured_idx.contains_key(&e.target_id) {
            *r = Some("site_not_measured");
        }
    }
    let proteins: BTreeSet<&String> = series.gene_id.iter().collect();
    let usable =
        |reason: &[Option<&str>]| -> Vec<bool> { reason.iter().map(Option::is_none).collect() };
    let ok = usable(&reason);
    let sources: BTreeSet<&String> = edges
        .iter()
        .zip(&ok)
        .filter(|(_, u)| **u)
        .map(|(e, _)| &e.source_id)
        .collect();
    let mut drives: Vec<(String, (Vec<f64>, f64))> = Vec::new();
    for k in sources.iter().filter(|k| !proteins.contains(*k)) {
        if covers(d.drive, k) {
            drives.push(((*k).clone(), drive_series(d.drive.unwrap(), k, &minutes)?));
        }
    }
    let driven: BTreeSet<&String> = drives.iter().map(|(k, _)| k).collect();
    let unused: Vec<String> = sources
        .iter()
        .filter(|k| {
            proteins.contains(*k)
                && covers(d.drive, k)
                && d.drive.unwrap().kind().is_some_and(|k| KINDS.contains(&k))
        })
        .map(|k| (*k).clone())
        .collect();
    let without: Vec<bool> = edges
        .iter()
        .zip(&ok)
        .map(|(e, u)| *u && !proteins.contains(&e.source_id) && !driven.contains(&e.source_id))
        .collect();
    let missing: Vec<String> = edges
        .iter()
        .zip(&without)
        .filter(|(_, w)| **w)
        .map(|(e, _)| e.source_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut before: Vec<(String, String)> = Vec::new();
    let mut before_set = BTreeSet::new();
    for (e, u) in edges.iter().zip(&ok) {
        if *u && before_set.insert((e.source_id.clone(), e.target_id.clone())) {
            before.push((e.source_id.clone(), e.target_id.clone()));
        }
    }
    match d.fallback {
        "drop" => {
            for (r, w) in reason.iter_mut().zip(&without) {
                if *w {
                    *r = Some("kinase_without_data");
                }
            }
        }
        "drop_sites" => {
            let targets: BTreeSet<&String> = edges
                .iter()
                .zip(&without)
                .filter(|(_, w)| **w)
                .map(|(e, _)| &e.target_id)
                .collect();
            for ((e, r), u) in edges.iter().zip(reason.iter_mut()).zip(&ok) {
                if *u && targets.contains(&e.target_id) {
                    *r = Some("site_with_unmeasured_kinase");
                }
            }
        }
        _ => {}
    }
    let mut kinases: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (e, r) in edges.iter().zip(&reason) {
        if r.is_none() {
            kinases
                .entry(e.target_id.clone())
                .or_default()
                .push(e.source_id.clone());
        }
    }
    for v in kinases.values_mut() {
        v.sort();
        v.dedup();
    }
    let interactions: Vec<(String, String, Vec<String>)> = measured
        .iter()
        .filter_map(|(s, (acc, psite))| {
            kinases
                .get(s)
                .map(|ks| (acc.clone(), psite.clone(), ks.clone()))
        })
        .collect();
    let mut genes: HashMap<String, String> = net.genes.clone();
    genes.extend(input_genes);
    let measured_map: HashMap<&String, &(String, String)> =
        measured.iter().map(|(s, v)| (s, v)).collect();
    let (dropped, skipped, mut kinase_data) = kinase_data(
        d.fallback,
        &before,
        &kinases,
        &missing,
        &measured_map,
        &genes,
        &series,
        &driven,
    );
    let gene_of = |k: &str| {
        genes
            .get(k)
            .map_or(Value::Null, |g| Value::String(g.clone()))
    };
    let drive_decl = d.drive;
    kinase_data.insert(
        "declared_drives".into(),
        Value::Array(
            drives
                .iter()
                .map(|(k, (values, factor))| {
                    let dd = drive_decl.unwrap();
                    let source = dd.decl.get("source").map(super::text::py_toml_str).unwrap_or_default();
                    let truthy_source = match dd.decl.get("source") {
                        None => String::new(),
                        Some(toml::Value::String(s)) => s.clone(),
                        Some(toml::Value::Boolean(false)) => String::new(),
                        Some(toml::Value::Integer(0)) => String::new(),
                        Some(toml::Value::Float(f)) if *f == 0.0 => String::new(),
                        Some(toml::Value::Array(a)) if a.is_empty() => String::new(),
                        Some(toml::Value::Table(t)) if t.is_empty() => String::new(),
                        Some(_) => source,
                    };
                    json!({"kinase": k, "gene": gene_of(k), "kind": dd.kind(),
                           "source": if truthy_source.is_empty() { Value::Null } else { Value::String(truthy_source) },
                           "scale_factor": factor, "reference_min": dd.reference_min, "values": values})
                })
                .collect(),
        ),
    );
    kinase_data.insert("drives_not_used".into(), json!(unused));
    let own: Vec<Value> = kinases
        .iter()
        .flat_map(|(s, ks)| {
            let acc = &measured_map[s].0;
            ks.iter()
                .filter(move |k| *k == acc)
                .map(move |k| json!({"source_id": k, "target_id": s}))
        })
        .collect();
    kinase_data.insert("own_site_edges".into(), Value::Array(own));
    record.insert("kinase_data".into(), Value::Object(kinase_data));
    for (k, (values, _)) in &drives {
        series.gene_id.push(k.clone());
        series.psite.push(None);
        series.values.push(values.clone());
    }
    record.insert("network_provenance".into(), provenance(&net, &reason));
    let excluded = edges
        .iter()
        .zip(&reason)
        .filter_map(|(e, r)| {
            (e.edge_type == "enzyme->site").then_some(())?;
            r.map(|r| ExcludedEdge {
                source_id: e.source_id.clone(),
                target_id: e.target_id.clone(),
                sign: e.sign,
                source_db: e.source_db.clone(),
                reason: r.to_string(),
            })
        })
        .collect();
    Ok(Prepared {
        series,
        interactions,
        time_points: minutes,
        genes,
        excluded_edges: excluded,
        skipped,
        missing_kinases: missing,
        network: net,
        record,
        dropped_edges: dropped,
        rows_left_out,
    })
}

type KinaseData = (
    Vec<DroppedEdge>,
    Vec<(String, String, String)>,
    Map<String, Value>,
);

#[allow(clippy::too_many_arguments)]
fn kinase_data(
    fallback: &str,
    before: &[(String, String)],
    kinases: &BTreeMap<String, Vec<String>>,
    missing: &[String],
    measured: &HashMap<&String, &(String, String)>,
    genes: &HashMap<String, String>,
    series: &Series,
    driven: &BTreeSet<&String>,
) -> KinaseData {
    let protein: BTreeSet<&String> = series
        .gene_id
        .iter()
        .zip(&series.psite)
        .filter(|(_, p)| p.is_none())
        .map(|(g, _)| g)
        .collect();
    let sites: BTreeSet<&String> = series
        .gene_id
        .iter()
        .zip(&series.psite)
        .filter(|(_, p)| p.is_some())
        .map(|(g, _)| g)
        .collect();
    let mut per_site: BTreeMap<&String, BTreeSet<&String>> = BTreeMap::new();
    for (k, s) in before {
        per_site.entry(s).or_default().insert(k);
    }
    let (mut rows, mut conditional, mut no_kinase, mut whole) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let empty = Vec::new();
    for (site, all) in &per_site {
        let left = kinases.get(*site).unwrap_or(&empty);
        let lost: Vec<&String> = all.iter().copied().filter(|k| !left.contains(k)).collect();
        if lost.is_empty() {
            continue;
        }
        let (acc, psite) = measured[site];
        for k in &lost {
            rows.push(DroppedEdge {
                kinase: (*k).clone(),
                protein: acc.clone(),
                psite: psite.clone(),
                kinase_has_data: !missing.contains(k),
                site_fitted: !left.is_empty(),
                remaining_kinases: (!left.is_empty()).then(|| left.join(";")),
            });
        }
        if !left.is_empty() {
            conditional
                .push(json!({"site_id": site, "lost_kinases": lost, "remaining_kinases": left}));
        } else if all.iter().all(|k| missing.contains(k)) {
            no_kinase.push((*site).clone());
        } else {
            whole.push((*site).clone());
        }
    }
    let skipped: Vec<(String, String, String)> = no_kinase
        .iter()
        .map(|s| (s, "none of its kinases has data"))
        .chain(whole.iter().map(|s| (s, "a kinase has no input1 series")))
        .map(|(s, why)| {
            let (acc, psite) = measured[s];
            (acc.clone(), psite.clone(), why.to_string())
        })
        .collect();
    let lost_sites: BTreeSet<String> = conditional
        .iter()
        .map(|c| c["site_id"].as_str().unwrap().to_string())
        .chain(no_kinase.iter().cloned())
        .chain(whole.iter().cloned())
        .collect();
    let mut lost_pairs: Vec<(&String, &String)> = before
        .iter()
        .filter(|(_, s)| lost_sites.contains(s))
        .map(|(k, s)| (s, k))
        .collect();
    lost_pairs.sort();
    let dropped_record: Vec<Value> = lost_pairs
        .iter()
        .filter(|(s, k)| !kinases.get(*s).unwrap_or(&empty).contains(k))
        .map(|(s, k)| json!({"source_id": k, "target_id": s}))
        .collect();
    let gene_of = |k: &str| {
        genes
            .get(k)
            .map_or(Value::Null, |g| Value::String(g.clone()))
    };
    let all_sources: BTreeSet<&String> = before.iter().map(|(k, _)| k).collect();
    let with_data: Vec<Value> = all_sources
        .iter()
        .filter(|k| !missing.contains(k) && !driven.contains(*k))
        .map(|k| {
            let data = match (protein.contains(k), sites.contains(k)) {
                (true, true) => "both",
                (true, false) => "protein",
                _ => "phosphosites",
            };
            json!({"kinase": k, "gene": gene_of(k), "data": data})
        })
        .collect();
    let without_data: Vec<Value> = if fallback == "error" {
        Vec::new()
    } else {
        missing
            .iter()
            .map(|k| {
                let mut lost: Vec<&String> = before
                    .iter()
                    .filter(|(s, _)| s == k)
                    .map(|(_, t)| t)
                    .collect();
                lost.sort();
                json!({"kinase": k, "gene": gene_of(k), "lost_sites": lost})
            })
            .collect()
    };
    let mut record = Map::new();
    record.insert("fallback".into(), json!(fallback));
    record.insert(
        "has_data".into(),
        json!("the kinase's protein or any of its phosphosites has a series in input1"),
    );
    record.insert("kinases_with_data".into(), Value::Array(with_data));
    record.insert("kinases_without_data".into(), Value::Array(without_data));
    record.insert("dropped_edges".into(), Value::Array(dropped_record));
    record.insert("conditional_sites".into(), Value::Array(conditional));
    record.insert("sites_without_kinase".into(), json!(no_kinase));
    record.insert("sites_dropped".into(), json!(whole));
    record.insert("conditional_weights".into(), json!(CONDITIONAL_WEIGHTS));
    (rows, skipped, record)
}

fn provenance(net: &Network, reason: &[Option<&str>]) -> Value {
    let m = &net.manifest;
    let mut sources = Map::new();
    if let Some(Value::Object(src)) = m.get("sources") {
        for (db, entry) in src {
            let rows: Vec<&Option<&str>> = net
                .edges
                .iter()
                .zip(reason)
                .filter(|(e, _)| &e.source_db == db)
                .map(|(_, r)| r)
                .collect();
            let g = |k: &str| entry.get(k).cloned().unwrap_or(Value::Null);
            sources.insert(
                db.clone(),
                json!({"score_kind": g("score_kind"), "score_range": g("score_range"), "version": g("version"),
                       "licence": g("licence"), "non_commercial": g("non_commercial"),
                       "edges_used": rows.iter().filter(|r| r.is_none()).count(),
                       "edges_left_out": rows.iter().filter(|r| r.is_some()).count()}),
            );
        }
    }
    let used: Vec<&super::network::Edge> = net
        .edges
        .iter()
        .zip(reason)
        .filter(|(_, r)| r.is_none())
        .map(|(e, _)| e)
        .collect();
    let pairs: BTreeSet<(&String, &String)> =
        used.iter().map(|e| (&e.source_id, &e.target_id)).collect();
    let mut left_out: BTreeMap<&str, usize> = BTreeMap::new();
    for r in reason.iter().flatten() {
        *left_out.entry(r).or_default() += 1;
    }
    let edges_name = net
        .file("edges")
        .file_name()
        .unwrap()
        .to_string_lossy()
        .to_string();
    json!({
        "format": m["format"], "ptmweave_version": m.get("ptmweave_version").cloned().unwrap_or(Value::Null),
        "created": m.get("created").cloned().unwrap_or(Value::Null),
        "input_sha256": m["input"]["sha256"],
        "edges_sha256": net.hashes[&edges_name], "edges_file": edges_name,
        "files_sha256": net.hashes,
        "licences": m["licences"], "sources": sources, "unmapped": m["unmapped"],
        "edges_used": used.len(), "kinase_site_pairs": pairs.len(),
        "edges_left_out": left_out,
        "score_used_as_weight": false,
    })
}
