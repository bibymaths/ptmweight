//! From the declared input files to the tables the model reads (TFOpt `processing/prepare.py`): canonical ids,
//! time columns in minutes, linear fold changes and the TF → target edges of a network.
//!
//! Value types: `linear_fc` as it is, `log2_fc` → 2^v, `intensity` → v / v(baseline) per series, `log2_intensity`
//! → 2^v, then as an intensity.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::ids::{read_ids, resolve, IdRec};
use super::network::{read_network, tf_edges, Network, TfEdge};
use super::py::{fmt_g, isclose, py_float_parse, repr_floats, repr_str, Val};
use super::timecols::{
    check_header, format_time, parse_time_header, time_columns, to_minutes, unit_name,
};
use crate::pchip::Pchip;
use crate::warning::Warning;

/// `VALUE_NAMES`: the declared kinds of value and their spellings.
const VALUE_NAMES: [(&str, &[&str]); 4] = [
    (
        "linear_fc",
        &["linear_fc", "fc", "fold_change", "linear", "linear fc"],
    ),
    (
        "log2_fc",
        &[
            "log2_fc",
            "log2fc",
            "log2_fold_change",
            "log2_ratio",
            "log2 fc",
        ],
    ),
    ("intensity", &["intensity", "linear_intensity"]),
    (
        "log2_intensity",
        &["log2_intensity", "log2intensity", "log2 intensity"],
    ),
];
/// Status of a series whose reference value is missing or zero (`NO_REFERENCE`).
pub const NO_REFERENCE: &str = "no_reference";
/// Status of a study's series without a value at some time (`INCOMPLETE`).
pub const INCOMPLETE: &str = "incomplete";
/// The refusal of `input4`, the legacy edge table (TFOpt's message).
pub const INPUT4_MESSAGE: &str = "input4 (Source, Target) is the legacy edge table and is not read by a run. Give a \
    ptmweave network folder (network = \"...\"), or convert the table once with: tfopt convert-input4 input4.csv --ids \
    ids.csv --out network";

/// `value_type_name`: the canonical name of a declared value type.
pub fn value_type_name(v: &Val) -> Result<&'static str, String> {
    if !matches!(v, Val::None) {
        let text = v.py_str().trim().to_lowercase();
        if let Some((name, _)) = VALUE_NAMES.iter().find(|(_, a)| a.contains(&text.as_str())) {
            return Ok(name);
        }
    }
    Err(format!(
        "value_type must be declared as one of linear_fc, log2_fc, intensity, log2_intensity, got {}; nothing is \
         assumed about the values",
        v.py_repr()
    ))
}

/// The declaration of one data file.
#[derive(Debug, Clone, PartialEq)]
pub struct Decl {
    /// `s`, `min` or `h`.
    pub time_unit: String,
    /// `linear_fc`, `log2_fc`, `intensity` or `log2_intensity`.
    pub value_type: String,
    /// The reference time of an intensity, in the file's unit.
    pub baseline: Option<f64>,
}

/// `per_input`: one value for both files, or `{input1 = .., input3 = ..}` / `"input1=min, input3=h"`.
fn per_input(value: &toml::Value, name: &str) -> Result<[Val; 2], String> {
    let table: Option<Vec<(String, Val)>> = match value {
        toml::Value::String(s) if s.contains('=') => Some(
            s.split(',')
                .map(|item| {
                    let (k, v) = item.split_once('=').unwrap_or((item, ""));
                    (k.trim().to_string(), Val::Str(v.trim().to_string()))
                })
                .collect(),
        ),
        toml::Value::Table(t) => Some(
            t.iter()
                .map(|(k, v)| (k.clone(), Val::from_toml(v)))
                .collect(),
        ),
        _ => None,
    };
    match table {
        Some(t) => {
            let mut unknown: Vec<&String> = t
                .iter()
                .map(|(k, _)| k)
                .filter(|k| *k != "input1" && *k != "input3")
                .collect();
            unknown.sort();
            unknown.dedup();
            if !unknown.is_empty() {
                return Err(format!(
                    "{name}: unknown input(s) {}; name input1 and input3",
                    unknown
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ));
            }
            let get = |k: &str| {
                t.iter()
                    .rev()
                    .find(|(n, _)| n == k)
                    .map(|(_, v)| v.clone())
                    .unwrap_or(Val::None)
            };
            Ok([get("input1"), get("input3")])
        }
        None => {
            let v = Val::from_toml(value);
            Ok([v.clone(), v])
        }
    }
}

/// `declarations(time_unit, value_type, baseline)` for input1 and input3, checked.
pub fn declarations(
    time_unit: Option<&toml::Value>,
    value_type: Option<&toml::Value>,
    baseline: Option<&toml::Value>,
) -> Result<[Decl; 2], String> {
    let none = |v: Option<&toml::Value>, n| match v {
        Some(v) => per_input(v, n),
        None => Ok([Val::None, Val::None]),
    };
    let (units, types, bases) = (
        none(time_unit, "time_unit")?,
        none(value_type, "value_type")?,
        none(baseline, "baseline")?,
    );
    let mut out = Vec::new();
    for (k, name) in ["input1", "input3"].into_iter().enumerate() {
        let unit = unit_name(&units[k]).map_err(|e| format!("{name}: {e}"))?;
        let kind = value_type_name(&types[k]).map_err(|e| format!("{name}: {e}"))?;
        let base = match &bases[k] {
            Val::None => None,
            b if b.py_str().trim().is_empty() => None,
            b => Some(b.to_float()?),
        };
        if kind.ends_with("intensity") && base.is_none() {
            return Err(format!(
                "{name}: value_type {kind} needs a baseline (the reference time, in {unit}, each series is divided by)"
            ));
        }
        out.push(Decl {
            time_unit: unit.into(),
            value_type: kind.into(),
            baseline: if kind.ends_with("intensity") {
                base
            } else {
                None
            },
        });
    }
    Ok([out[0].clone(), out[1].clone()])
}

/// A series without a value at some time (`Prepared.gaps`).
#[derive(Debug, Clone, PartialEq)]
pub struct Gap {
    /// `input1` or `input3`.
    pub input: String,
    /// The series' row label.
    pub label: String,
    /// The series' accession.
    pub accession: String,
    /// The phosphosite; empty for a protein or mRNA row.
    pub psite: String,
    /// The times without a value, in minutes.
    pub times_min: Vec<f64>,
    /// The gap was filled by PCHIP (`fill_gaps`).
    pub filled: bool,
}

impl Gap {
    /// The gap as TFOpt records it (`input`, `label`, `accession`, `psite`, `times_min`, `filled`).
    pub fn record(&self) -> Value {
        json!({"input": self.input, "label": self.label, "accession": self.accession, "psite": self.psite,
               "times_min": self.times_min, "filled": self.filled})
    }
}

/// A row of `Prepared.entities` (`table, input, id, gene`).
#[derive(Debug, Clone, PartialEq)]
pub struct Entity {
    /// `input1` or `input3`.
    pub table: String,
    /// The row's label in the file.
    pub input: String,
    /// The canonical id (accession, with `-<psite>` for a site).
    pub id: String,
    /// The gene symbol of the accession, if known.
    pub gene: Option<String>,
}

/// A row of `Prepared.unresolved` (`table, input, status, reason`).
#[derive(Debug, Clone, PartialEq)]
pub struct Unresolved {
    /// `input1` or `input3`.
    pub table: String,
    /// The row's label in the file.
    pub input: String,
    /// Why the row is left out (e.g. `no_reference`, `incomplete`).
    pub status: String,
    /// The explanation.
    pub reason: String,
}

/// A row of input1 (`GeneID`, `Psite`; empty for a protein) or input3 (`Psite` empty), linear fold changes.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The gene's accession.
    pub gene_id: String,
    /// The phosphosite; empty for a protein or mRNA row.
    pub psite: String,
    /// The values at the file's times, as linear fold changes.
    pub values: Vec<f64>,
}

/// `Prepared`: the tables the model reads, and the record of how they were made.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// TF protein and phosphosite series, at the MS times.
    pub input1: Vec<Row>,
    /// mRNA series: the targets and the TFs' mRNA fallback, at the RNA times.
    pub input3: Vec<Row>,
    /// `input4`: the network's TF → gene edges (`Source, Target, Sign`).
    pub edges: Vec<TfEdge>,
    /// Accession → gene symbol, in insertion order.
    pub genes: Vec<(String, String)>,
    /// The resolved rows (`table, input, id, gene`).
    pub entities: Vec<Entity>,
    /// The rows left out, with the reason.
    pub unresolved: Vec<Unresolved>,
    /// The network's provenance record.
    pub network: Value,
    /// The time record: layout, and each file's unit, times and times in minutes.
    pub time: Value,
    /// The values record: the fitted scale and each file's value type, baseline and series without a reference.
    pub values: Value,
    /// input1's times, in minutes.
    pub ms_time_points: Vec<f64>,
    /// input3's times, in minutes.
    pub time_points: Vec<f64>,
    /// The study's record (study input only).
    pub study: Option<Value>,
    /// The files the user gave (`data`, `ids`, `input1`, `input3`), for provenance.
    pub sources: Vec<(String, PathBuf)>,
    /// The ptmweave network folder read.
    pub network_folder: PathBuf,
    /// The series with a missing value, and whether each was filled.
    pub gaps: Vec<Gap>,
    /// Changes `assemble` made (times of input1 snapped to input3's).
    pub warnings: Vec<Warning>,
}

/// `fill_series`: gaps filled by PCHIP in time over the measured values, or None if a gap is not between two
/// measured times. Measured values are returned unchanged; nothing is extrapolated.
pub fn fill_series(values: &[f64], times: &[f64]) -> Option<Vec<f64>> {
    let n = values.len();
    if n < 2 || !(values[0].is_finite() && values[n - 1].is_finite()) {
        return None;
    }
    let (x, y): (Vec<f64>, Vec<f64>) = times
        .iter()
        .zip(values)
        .filter(|(_, v)| v.is_finite())
        .map(|(t, v)| (*t, *v))
        .unzip();
    let p = Pchip::new(&x, &y).ok()?;
    Some(
        times
            .iter()
            .zip(values)
            .map(|(t, v)| if v.is_finite() { *v } else { p.eval(*t) })
            .collect(),
    )
}

/// pandas' default NA strings (`read_csv` na_values).
pub const NA_STRINGS: [&str; 19] = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

fn na(s: &str) -> bool {
    NA_STRINGS.contains(&s)
}

/// `_linear`: values as linear fold changes, and the rows whose reference is unusable.
fn linear(
    values: &mut [Vec<f64>],
    times: &[f64],
    kind: &str,
    baseline: Option<f64>,
) -> Result<Vec<bool>, String> {
    if kind.starts_with("log2") {
        for v in values.iter_mut().flatten() {
            *v = v.exp2();
        }
    }
    if !kind.ends_with("intensity") {
        return Ok(vec![false; values.len()]);
    }
    let base = baseline.unwrap();
    let Some(at) = times.iter().position(|&t| isclose(t, base, 1e-9, 1e-12)) else {
        return Err(format!(
            "the baseline {} is not one of the measured times {}",
            fmt_g(base),
            repr_floats(times)
        ));
    };
    Ok(values
        .iter_mut()
        .map(|row| {
            let r = row[at];
            let bad = !r.is_finite() || r == 0.0;
            let d = if bad { 1.0 } else { r };
            for v in row.iter_mut() {
                *v /= d;
            }
            bad
        })
        .collect())
}

struct DataTable {
    rows: Vec<Row>,
    times: Vec<f64>,
    minutes: Vec<f64>,
    entities: Vec<Entity>,
    unresolved: Vec<Unresolved>,
    gaps: Vec<Gap>,
}

/// `_data_table`: one data file in the model's form.
fn data_table(
    path: &Path,
    name: &str,
    decl: &Decl,
    table: Option<&HashMap<String, IdRec>>,
    fill_gaps: bool,
) -> Result<DataTable, String> {
    check_header(path)?;
    let (header, cells) = super::ids::read_text_csv(path)?;
    // pandas names an empty header cell "Unnamed: <i>"
    let header: Vec<String> = header
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if h.is_empty() {
                format!("Unnamed: {i}")
            } else {
                h.clone()
            }
        })
        .collect();
    let meta: &[&str] = if name == "input1" {
        &["GeneID", "Psite", "ptm_id", "gene"]
    } else {
        &["GeneID", "ptm_id", "gene"]
    };
    let ids: Vec<&str> = meta
        .iter()
        .copied()
        .filter(|c| header.iter().any(|h| h == c))
        .collect();
    let need: &[&str] = if name == "input1" {
        &["GeneID", "Psite"]
    } else {
        &["GeneID"]
    };
    for c in need {
        if !header.iter().any(|h| h == c) {
            return Err(format!("{name}: missing column {c}"));
        }
    }
    let col = |n: &str| header.iter().position(|h| h == n);
    let c_gene = col("GeneID").unwrap();
    if cells
        .iter()
        .any(|r| na(&r[c_gene]) || r[c_gene].trim().is_empty())
    {
        return Err(format!("{name}: a row has no GeneID"));
    }
    let cols = time_columns(&header, &ids, None, &decl.time_unit, name)?;
    let times: Vec<f64> = cols.iter().map(|c| parse_time_header(c).unwrap()).collect();
    let minutes: Vec<f64> = times
        .iter()
        .map(|&t| to_minutes(t, &decl.time_unit))
        .collect();
    let idx: Vec<usize> = cols.iter().map(|c| col(c).unwrap()).collect();
    let mut values: Vec<Vec<f64>> = cells
        .iter()
        .map(|r| {
            idx.iter()
                .map(|&i| {
                    if na(&r[i]) {
                        f64::NAN
                    } else {
                        py_float_parse(&r[i]).unwrap_or(f64::NAN)
                    }
                })
                .collect()
        })
        .collect();
    let bad = linear(&mut values, &times, &decl.value_type, decl.baseline)
        .map_err(|e| format!("{name}: {e}"))?;
    let text = |r: &Vec<String>, c: Option<usize>| c.map(|c| r[c].clone()).filter(|s| !na(s));
    let mut out = DataTable {
        rows: Vec::new(),
        times,
        minutes,
        entities: Vec::new(),
        unresolved: Vec::new(),
        gaps: Vec::new(),
    };
    let mut owner: HashMap<String, String> = HashMap::new();
    for (k, r) in cells.iter().enumerate() {
        let gene = r[c_gene].trim().to_string();
        let psite = if name == "input1" {
            text(r, col("Psite")).unwrap_or_default().trim().to_string()
        } else {
            String::new()
        };
        let label = format!("{gene} {psite}").trim().to_string();
        let ptm_id = text(r, col("ptm_id"));
        let mut res = resolve(&gene, &psite, table, ptm_id.as_deref())?;
        if res.status == "ok" && bad[k] {
            res.id = None;
            res.status = NO_REFERENCE.into();
            res.reason = "no finite, non-zero value at the baseline".into();
        }
        let Some(id) = res.id.clone() else {
            out.unresolved.push(Unresolved {
                table: name.into(),
                input: label,
                status: res.status,
                reason: res.reason,
            });
            continue;
        };
        let first = owner.entry(id.clone()).or_insert_with(|| label.clone());
        if *first != label {
            return Err(format!(
                "{name}: {} and {} reach one id, {id}; keep one of them",
                repr_str(first),
                repr_str(&label)
            ));
        }
        let accession = res.accession.clone().unwrap();
        let symbol = text(r, col("gene"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let shown = res
            .gene
            .clone()
            .filter(|s| !s.is_empty())
            .or(symbol)
            .or((gene != accession).then(|| gene.clone()));
        out.entities.push(Entity {
            table: name.into(),
            input: label.clone(),
            id,
            gene: shown,
        });
        let mut v = values[k].clone();
        if fill_gaps && !v.iter().all(|x| x.is_finite()) {
            if let Some(filled) = fill_series(&v, &out.minutes) {
                out.gaps.push(Gap {
                    input: name.into(),
                    label,
                    accession: accession.clone(),
                    psite: res.psite.clone(),
                    times_min: out
                        .minutes
                        .iter()
                        .zip(&v)
                        .filter(|(_, x)| !x.is_finite())
                        .map(|(t, _)| *t)
                        .collect(),
                    filled: true,
                });
                v = filled;
            }
        }
        out.rows.push(Row {
            gene_id: accession,
            psite: res.psite,
            values: v,
        });
    }
    if out.rows.is_empty() {
        let first = out
            .unresolved
            .first()
            .map(|u| format!(" (first: {}, {})", repr_str(&u.input), u.reason))
            .unwrap_or_default();
        return Err(format!(
            "{name}: no row has a canonical id{first}. Write the entity table with `tfopt ids-input` and map it with \
             `ptmweave map --key`"
        ));
    }
    Ok(out)
}

/// `prepare_inputs`: the separate files mode.
#[allow(clippy::too_many_arguments)]
pub fn prepare_inputs(
    input1: &Path,
    input3: &Path,
    network: Option<&Path>,
    ids: Option<&Path>,
    time_unit: Option<&toml::Value>,
    value_type: Option<&toml::Value>,
    baseline: Option<&toml::Value>,
    fill_gaps: bool,
) -> Result<Prepared, String> {
    let Some(network) = network else {
        return Err(format!(
            "a network is required: network = \"<folder>\" (ptmweave-network/1). {INPUT4_MESSAGE}"
        ));
    };
    let [d1, d3] = declarations(time_unit, value_type, baseline)?;
    let table = ids.map(read_ids).transpose()?;
    let t1 = data_table(input1, "input1", &d1, table.as_ref(), fill_gaps)?;
    let t3 = data_table(input3, "input3", &d3, table.as_ref(), false)?;
    let mut sources = vec![
        ("input1".to_string(), input1.to_path_buf()),
        ("input3".to_string(), input3.to_path_buf()),
    ];
    if let Some(p) = ids {
        sources.push(("ids".into(), p.to_path_buf()));
    }
    let decl = [decl_record(&d1), decl_record(&d3)];
    let mut entities = t1.entities;
    entities.extend(t3.entities);
    let mut unresolved = t1.unresolved;
    unresolved.extend(t3.unresolved);
    assemble(
        (t1.rows, t1.minutes),
        (t3.rows, t3.minutes),
        &read_network(network)?,
        decl,
        entities,
        unresolved,
        Some([t1.times, t3.times]),
        None,
        sources,
        network.to_path_buf(),
        t1.gaps,
    )
}

fn decl_record(d: &Decl) -> Value {
    json!({"time_unit": d.time_unit, "value_type": d.value_type, "baseline": d.baseline})
}

/// `assemble`: the two converted tables and the network together. `decl` is the record of each input's
/// declaration (`time_unit`, `value_type`, `baseline`); `times` the declared times of the files (None: a study).
#[allow(clippy::too_many_arguments)]
pub fn assemble(
    data1: (Vec<Row>, Vec<f64>),
    data3: (Vec<Row>, Vec<f64>),
    net: &Network,
    decl: [Value; 2],
    mut entities: Vec<Entity>,
    unresolved: Vec<Unresolved>,
    times: Option<[Vec<f64>; 2]>,
    study: Option<Value>,
    sources: Vec<(String, PathBuf)>,
    network_folder: PathBuf,
    gaps: Vec<Gap>,
) -> Result<Prepared, String> {
    let ((d1, m1), (d3, m3)) = (data1, data3);
    let mut warnings = Vec::new();
    // Files in different units can give one time two float values (0.1 h, 6 min): input3's is used for both.
    let snapped: Vec<f64> = m1
        .iter()
        .map(|&t| {
            m3.iter()
                .copied()
                .find(|&r| isclose(t, r, 1e-9, 1e-12))
                .unwrap_or(t)
        })
        .collect();
    for (a, b) in m1.iter().zip(&snapped) {
        if a.to_bits() != b.to_bits() {
            warnings.push(Warning::new(
                "time_snapped",
                format!(
                    "input1 time {} min is taken as input3's {} min",
                    format_time(*a),
                    format_time(*b)
                ),
            ));
        }
    }
    let m1 = snapped;
    let (edges, symbols, record) = tf_edges(net)?;
    if edges.is_empty() {
        return Err(format!(
            "network {}: no tf->gene edge",
            network_folder.display()
        ));
    }
    let mut genes: Vec<(String, String)> = Vec::new();
    let mut put = |k: &str, v: &str| match genes.iter_mut().find(|(a, _)| a == k) {
        Some(slot) => slot.1 = v.into(),
        None => genes.push((k.into(), v.into())),
    };
    for e in &entities {
        if let Some(g) = e.gene.as_deref().filter(|g| !g.is_empty()) {
            put(e.id.split('-').next().unwrap(), g);
        }
    }
    for (k, v) in &symbols {
        put(k, v);
    }
    for e in &mut entities {
        let acc = e.id.split('-').next().unwrap();
        e.gene = genes.iter().find(|(a, _)| a == acc).map(|(_, g)| g.clone());
    }
    let mut time = serde_json::Map::new();
    time.insert("input_layout".into(), json!("named_times/1"));
    let mut values = serde_json::Map::new();
    values.insert("fitted_scale".into(), json!("linear_fc"));
    for (k, (name, minutes)) in [("input1", &m1), ("input3", &m3)].into_iter().enumerate() {
        let (unit, shown) = match &times {
            Some(t) => (decl[k]["time_unit"].clone(), json!(t[k])),
            None => (json!("min"), json!(minutes)),
        };
        time.insert(
            name.into(),
            json!({"time_unit": unit, "times": shown, "times_min": minutes}),
        );
        let no_ref: Vec<&String> = unresolved
            .iter()
            .filter(|u| u.table == name && u.status == NO_REFERENCE)
            .map(|u| &u.input)
            .collect();
        values.insert(
            name.into(),
            json!({"value_type": decl[k]["value_type"], "baseline": decl[k]["baseline"], "no_reference": no_ref}),
        );
    }
    Ok(Prepared {
        input1: d1,
        input3: d3,
        edges,
        genes,
        entities,
        unresolved,
        network: record,
        time: Value::Object(time),
        values: Value::Object(values),
        ms_time_points: m1,
        time_points: m3,
        study,
        sources,
        network_folder,
        gaps,
        warnings,
    })
}
