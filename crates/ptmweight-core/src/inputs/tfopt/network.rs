//! A ptmweave network (`ptmweave-network/1`: manifest.json, nodes and edges as parquet or csv) and its TF → gene
//! edges (TFOpt `processing/ptmweave_net.py`). The sign is recorded with each edge and never used by the fit.
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use arrow_array::{Array, RecordBatch};
use arrow_schema::DataType;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::ids::{parse_id_repr, read_text_csv};
use super::py::{repr_str, Val};

/// The network format ptmweight reads (the manifest's `format`).
pub const FORMAT: &str = "ptmweave-network/1";

/// A table as pandas reads it: column names and rows of cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    /// The column names, in file order.
    pub columns: Vec<String>,
    /// The rows, as cells.
    pub rows: Vec<Vec<Val>>,
}

impl Table {
    /// The index of the column `name`.
    pub fn col(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }
}

/// `read_network`'s result.
#[derive(Debug, Clone)]
pub struct Network {
    /// The nodes table.
    pub nodes: Table,
    /// The edges table.
    pub edges: Table,
    /// The manifest.
    pub manifest: Value,
    /// File name → path, in the order read (manifest, nodes, edges).
    pub files: Vec<(String, PathBuf)>,
}

/// One TF → gene edge: accessions and the network sign (+1, −1; 0 unknown or sources that disagree).
#[derive(Debug, Clone, PartialEq)]
pub struct TfEdge {
    /// The TF's accession.
    pub source: String,
    /// The gene's accession.
    pub target: String,
    /// The network sign: +1, −1, or 0 (unknown or sources that disagree).
    pub sign: i64,
}

/// The SHA-256 of a file, as lowercase hex.
pub fn sha256(path: &Path) -> Result<String, String> {
    let bytes = crate::vfs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn cell(a: &dyn Array, i: usize) -> Result<Val, String> {
    use arrow_array::cast::AsArray;
    use arrow_array::types::*;
    if a.is_null(i) {
        return Ok(Val::None);
    }
    Ok(match a.data_type() {
        DataType::Null => Val::None,
        DataType::Utf8 => Val::Str(a.as_string::<i32>().value(i).into()),
        DataType::LargeUtf8 => Val::Str(a.as_string::<i64>().value(i).into()),
        DataType::Utf8View => Val::Str(a.as_string_view().value(i).into()),
        DataType::Boolean => Val::Bool(a.as_boolean().value(i)),
        DataType::Int8 => Val::Int(a.as_primitive::<Int8Type>().value(i).into()),
        DataType::Int16 => Val::Int(a.as_primitive::<Int16Type>().value(i).into()),
        DataType::Int32 => Val::Int(a.as_primitive::<Int32Type>().value(i).into()),
        DataType::Int64 => Val::Int(a.as_primitive::<Int64Type>().value(i)),
        DataType::UInt8 => Val::Int(a.as_primitive::<UInt8Type>().value(i).into()),
        DataType::UInt16 => Val::Int(a.as_primitive::<UInt16Type>().value(i).into()),
        DataType::UInt32 => Val::Int(a.as_primitive::<UInt32Type>().value(i).into()),
        DataType::Float32 => Val::Float(a.as_primitive::<Float32Type>().value(i).into()),
        DataType::Float64 => Val::Float(a.as_primitive::<Float64Type>().value(i)),
        DataType::Dictionary(_, _) => {
            let d = a.as_any_dictionary();
            let k = d.normalized_keys()[i];
            cell(d.values().as_ref(), k)?
        }
        other => return Err(format!("column type {other} is not read")),
    })
}

fn read_parquet(path: &Path) -> Result<Table, String> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let file = bytes::Bytes::from(crate::vfs::read(path).map_err(|e| err(&e))?);
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| err(&e))?
        .build()
        .map_err(|e| err(&e))?;
    let mut table = Table {
        columns: Vec::new(),
        rows: Vec::new(),
    };
    for batch in reader {
        let batch: RecordBatch = batch.map_err(|e| err(&e))?;
        if table.columns.is_empty() {
            table.columns = batch
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect();
        }
        for i in 0..batch.num_rows() {
            let row = batch
                .columns()
                .iter()
                .map(|c| cell(c.as_ref(), i))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| err(&e))?;
            table.rows.push(row);
        }
    }
    if table.columns.is_empty() {
        let file = bytes::Bytes::from(crate::vfs::read(path).map_err(|e| err(&e))?);
        let b = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| err(&e))?;
        table.columns = b
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
    }
    Ok(table)
}

fn table(folder: &Path, name: &str) -> Result<(Table, PathBuf), String> {
    let parquet = folder.join(format!("{name}.parquet"));
    if crate::vfs::is_file(&parquet) {
        return Ok((read_parquet(&parquet)?, parquet));
    }
    let csv = folder.join(format!("{name}.csv"));
    if crate::vfs::is_file(&csv) {
        let (columns, rows) = read_text_csv(&csv)?;
        let rows = rows
            .into_iter()
            .map(|r| r.into_iter().map(Val::Str).collect())
            .collect();
        return Ok((Table { columns, rows }, csv));
    }
    Err(format!(
        "network {}: no {name}.parquet or {name}.csv",
        folder.display()
    ))
}

/// `read_network`: the manifest checks, then nodes and edges (parquet preferred over csv).
pub fn read_network(folder: &Path) -> Result<Network, String> {
    let f = folder.display();
    let man = folder.join("manifest.json");
    if !crate::vfs::is_file(&man) {
        return Err(format!("network {f}: no manifest.json"));
    }
    let text = crate::vfs::read_to_string(&man).map_err(|e| format!("{}: {e}", man.display()))?;
    let manifest: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", man.display()))?;
    if manifest.get("format").and_then(Value::as_str) != Some(FORMAT) {
        let got = match manifest.get("format") {
            Some(Value::String(s)) => repr_str(s),
            None | Some(Value::Null) => "None".into(),
            Some(v) => v.to_string(),
        };
        return Err(format!(
            "network {f}: format {got}; this TFOpt reads {}",
            repr_str(FORMAT)
        ));
    }
    let truthy = |v: Option<&Value>| match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        _ => true,
    };
    if !truthy(manifest.get("input").and_then(|i| i.get("sha256"))) {
        return Err(format!("network {f}: the manifest has no input.sha256"));
    }
    if !manifest.get("licences").is_some_and(Value::is_object) {
        return Err(format!("network {f}: the manifest has no licence summary"));
    }
    let (nodes, n_path) = table(folder, "nodes")?;
    let (edges, e_path) = table(folder, "edges")?;
    for (name, t, need) in [
        ("nodes", &nodes, &["gene", "id"][..]),
        (
            "edges",
            &edges,
            &["edge_type", "sign", "source_db", "source_id", "target_id"][..],
        ),
    ] {
        let lack: Vec<String> = need
            .iter()
            .filter(|c| t.col(c).is_none())
            .map(|c| repr_str(c))
            .collect();
        if !lack.is_empty() {
            return Err(format!("network {f}: {name} lack [{}]", lack.join(", ")));
        }
    }
    for (name, t) in [("nodes", &nodes), ("edges", &edges)] {
        let said = manifest.get("counts").and_then(|c| c.get(name));
        if said.and_then(Value::as_u64) != Some(t.rows.len() as u64) {
            let said = match said {
                None | Some(Value::Null) => "None".to_string(),
                Some(v) => v.to_string(),
            };
            return Err(format!(
                "network {f}: {} {name}, the manifest says {said}; the table was changed after the network was built",
                t.rows.len()
            ));
        }
    }
    let db = edges.col("source_db").unwrap();
    let mut dbs: Vec<String> = edges.rows.iter().map(|r| r[db].py_str()).collect();
    dbs.sort();
    dbs.dedup();
    for d in &dbs {
        if manifest
            .get("sources")
            .and_then(|s| s.get(d))
            .and_then(|s| s.get("score_kind"))
            .is_none()
        {
            return Err(format!(
                "network {f}: the manifest gives no sources.{d}.score_kind; a score is read with its kind, never from \
                 the score column alone"
            ));
        }
    }
    let name = |p: &Path| p.file_name().unwrap().to_string_lossy().into_owned();
    Ok(Network {
        nodes,
        edges,
        manifest,
        files: vec![
            ("manifest.json".into(), man.clone()),
            (name(&n_path), n_path),
            (name(&e_path), e_path),
        ],
    })
}

fn reason(edge_type: &str, sign: i64) -> &'static str {
    match edge_type {
        "enzyme->site" if sign < 0 => "phosphatase",
        "enzyme->site" if sign > 0 => "kinase_site",
        "enzyme->site" => "unsigned_enzyme",
        "ptm<->ptm" => "ptm<->ptm",
        "protein-protein" => "protein-protein",
        _ => "other",
    }
}

/// Python's `int(float(v))` with its message.
fn int_float(v: &Val) -> Result<i64, String> {
    let x = v.to_float()?;
    if x.is_nan() {
        return Err("cannot convert float NaN to integer".into());
    }
    if x.is_infinite() {
        return Err("cannot convert float infinity to integer".into());
    }
    Ok(x.trunc() as i64)
}

/// What `tf_edges` returns.
pub type TfEdges = (Vec<TfEdge>, Vec<(String, String)>, Value);

/// `tf_edges`: the TF → gene edges (first appearance first), accession → symbol of the nodes, and the provenance
/// record (`network_provenance`).
pub fn tf_edges(net: &Network) -> Result<TfEdges, String> {
    let e = &net.edges;
    let (c_src, c_tgt, c_kind, c_sign, c_db) = (
        e.col("source_id").unwrap(),
        e.col("target_id").unwrap(),
        e.col("edge_type").unwrap(),
        e.col("sign").unwrap(),
        e.col("source_db").unwrap(),
    );
    let mut by_source: BTreeMap<String, serde_json::Map<String, Value>> = BTreeMap::new();
    for r in &e.rows {
        let db = r[c_db].py_str();
        if by_source.contains_key(&db) {
            continue;
        }
        let s = &net.manifest["sources"][&db];
        let get = |k: &str| s.get(k).cloned().unwrap_or(Value::Null);
        let mut m = serde_json::Map::new();
        m.insert("score_kind".into(), get("score_kind"));
        m.insert("score_range".into(), get("score_range"));
        m.insert("licence".into(), get("licence"));
        m.insert("non_commercial".into(), get("non_commercial"));
        m.insert("edges_used".into(), json!(0));
        m.insert("edges_left_out".into(), json!(0));
        by_source.insert(db, m);
    }
    let mut pairs: Vec<(String, String)> = Vec::new();
    let mut signs: HashMap<(String, String), Vec<i64>> = HashMap::new();
    let mut left: Vec<(String, i64)> = Vec::new();
    for r in &e.rows {
        let kind = r[c_kind].py_str();
        let (s, t) = (&r[c_src], &r[c_tgt]);
        let parsed = int_float(&r[c_sign]).and_then(|sign| {
            let src = parse_id_repr(&s.py_str(), &s.py_repr())?;
            let tgt = parse_id_repr(&t.py_str(), &t.py_repr())?;
            Ok((sign, src, tgt))
        });
        let (sign, src, tgt) =
            parsed.map_err(|x| format!("network edge {} -> {}: {x}", s.py_str(), t.py_str()))?;
        let db = by_source.get_mut(&r[c_db].py_str()).unwrap();
        if kind == "tf->gene" && src.1.is_empty() && tgt.1.is_empty() {
            let key = (src.0, tgt.0);
            if !signs.contains_key(&key) {
                pairs.push(key.clone());
            }
            signs.entry(key).or_default().push(sign);
            *db.get_mut("edges_used").unwrap() = json!(db["edges_used"].as_i64().unwrap() + 1);
        } else {
            let why = reason(&kind, sign);
            match left.iter_mut().find(|(k, _)| k == why) {
                Some((_, n)) => *n += 1,
                None => left.push((why.into(), 1)),
            }
            *db.get_mut("edges_left_out").unwrap() =
                json!(db["edges_left_out"].as_i64().unwrap() + 1);
        }
    }
    let mut conflicts = 0;
    let edges: Vec<TfEdge> = pairs
        .into_iter()
        .map(|(a, b)| {
            let mut known: Vec<i64> = signs[&(a.clone(), b.clone())]
                .iter()
                .copied()
                .filter(|&s| s != 0)
                .collect();
            known.sort();
            known.dedup();
            conflicts += usize::from(known.len() > 1);
            let sign = if known.len() == 1 { known[0] } else { 0 };
            TfEdge {
                source: a,
                target: b,
                sign,
            }
        })
        .collect();
    let n = &net.nodes;
    let (c_id, c_gene) = (n.col("id").unwrap(), n.col("gene").unwrap());
    let mut genes: Vec<(String, String)> = Vec::new();
    for r in &n.rows {
        let (id, g) = (r[c_id].py_str(), &r[c_gene]);
        if id.contains('-') || g.is_na() || g.py_str().is_empty() {
            continue;
        }
        match genes.iter_mut().find(|(k, _)| *k == id) {
            Some(slot) => slot.1 = g.py_str(),
            None => genes.push((id, g.py_str())),
        }
    }
    let mut files = serde_json::Map::new();
    for (name, p) in &net.files {
        files.insert(name.clone(), json!(sha256(p)?));
    }
    let edges_file = net
        .files
        .iter()
        .find(|(n, _)| n.starts_with("edges."))
        .unwrap()
        .0
        .clone();
    let m = &net.manifest;
    let record = json!({
        "format": FORMAT,
        "ptmweave_version": m.get("ptmweave_version").cloned().unwrap_or(Value::Null),
        "input_sha256": m["input"]["sha256"],
        "edges_sha256": files[&edges_file],
        "edges_file": edges_file,
        "files_sha256": files,
        "licences": m["licences"],
        "sources": by_source,
        "edges_used": edges.len(),
        "edges_left_out": left.iter().map(|(k, v)| (k.clone(), json!(v))).collect::<serde_json::Map<_, _>>(),
        "sign_conflicts": conflicts,
        "score_used_as_weight": false,
        "unmapped": match m.get("unmapped") {
            Some(Value::Array(a)) if !a.is_empty() => Value::Array(a.clone()),
            _ => json!([]),
        },
    });
    Ok((edges, genes, record))
}
