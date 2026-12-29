//! A ptmweave network folder (`ptmweave-network/1`), read as it is (`kinopt/inputs/network.py`).
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::frame::{csv_text_column, read_csv_frame, read_parquet, Frame};
use super::ids::parse_id;
use super::text::{py_json_repr, py_str_repr, Cell};
use super::InputError;

pub const NETWORK_FORMAT: &str = "ptmweave-network/1";
const NODE_COLUMNS: [&str; 4] = ["id", "kind", "uniprot", "gene"];
const EDGE_COLUMNS: [&str; 8] = [
    "source_id",
    "target_id",
    "edge_type",
    "sign",
    "score",
    "evidence_class",
    "source_db",
    "licence",
];

/// sha256 of a file, hex.
pub fn sha256(path: &Path) -> Result<String, InputError> {
    let bytes = crate::vfs::read(path)
        .map_err(|e| InputError(format!("cannot read {}: {e}", path.display())))?;
    let d = Sha256::digest(&bytes);
    Ok(d.iter().map(|b| format!("{b:02x}")).collect())
}

/// One edge, with the columns KinOpt uses.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    pub source_id: String,
    pub target_id: String,
    pub edge_type: String,
    pub sign: f64,
    pub source_db: String,
}

/// A network folder.
#[derive(Debug, Clone)]
pub struct Network {
    pub manifest: Value,
    /// Gene symbol per accession (display only).
    pub genes: HashMap<String, String>,
    /// Every edge, in file order.
    pub edges: Vec<Edge>,
    /// `manifest`, `nodes` and `edges` paths.
    pub files: Vec<(&'static str, PathBuf)>,
    /// sha256 per file name.
    pub hashes: BTreeMap<String, String>,
}

impl Network {
    pub fn file(&self, what: &str) -> &Path {
        &self.files.iter().find(|(n, _)| *n == what).unwrap().1
    }
}

fn read_table(
    folder: &Path,
    stem: &str,
    columns: &[&str],
) -> Result<(PathBuf, Frame, bool), InputError> {
    let parquet = folder.join(format!("{stem}.parquet"));
    let csv = folder.join(format!("{stem}.csv"));
    let is_parquet = crate::vfs::exists(&parquet);
    let path = if is_parquet { parquet } else { csv };
    if !crate::vfs::exists(&path) {
        return Err(InputError(format!(
            "network: {} has no {stem}.parquet or {stem}.csv",
            folder.display()
        )));
    }
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let df = if is_parquet {
        read_parquet(&path)
    } else {
        read_csv_frame(&path)
    }
    .map_err(|e| InputError(format!("network: cannot read {name}: {e}")))?;
    let missing: Vec<&str> = columns.iter().copied().filter(|c| !df.has(c)).collect();
    if !missing.is_empty() {
        return Err(InputError(format!(
            "network: {name} lacks the columns {}",
            missing.join(", ")
        )));
    }
    Ok((path, df, is_parquet))
}

fn id_text(c: &Cell) -> String {
    c.py_str()
}

/// `read_network`.
pub fn read_network(folder: &Path) -> Result<Network, InputError> {
    let man_path = folder.join("manifest.json");
    if !crate::vfs::is_file(&man_path) {
        return Err(InputError(format!(
            "network: {} is not a ptmweave network folder (no manifest.json)",
            folder.display()
        )));
    }
    let text = crate::vfs::read_to_string(&man_path)
        .map_err(|e| InputError(format!("network: manifest.json is not JSON: {e}")))?;
    let manifest: Value = serde_json::from_str(&text)
        .map_err(|e| InputError(format!("network: manifest.json is not JSON: {e}")))?;
    let fmt = manifest.get("format").cloned().unwrap_or(Value::Null);
    if fmt != Value::String(NETWORK_FORMAT.into()) {
        return Err(InputError(format!(
            "network: format {} is not supported (expected {NETWORK_FORMAT})",
            py_json_repr(&fmt)
        )));
    }
    for key in ["input", "sources", "licences", "unmapped", "counts"] {
        if manifest.get(key).is_none() {
            return Err(InputError(format!("network: manifest.json has no '{key}'")));
        }
    }
    let truthy = |v: Option<&Value>| match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(_) => true,
    };
    if !truthy(manifest["input"].get("sha256")) {
        return Err(InputError(
            "network: manifest.json has no input.sha256".into(),
        ));
    }
    for key in ["licences", "non_commercial", "no_redistribution"] {
        if manifest["licences"].get(key).is_none() {
            return Err(InputError(format!(
                "network: manifest.json's licences block has no '{key}'"
            )));
        }
    }
    let (node_path, nodes, nodes_parquet) = read_table(folder, "nodes", &NODE_COLUMNS)?;
    let (edge_path, edges, _) = read_table(folder, "edges", &EDGE_COLUMNS)?;
    for (name, df) in [("nodes", &nodes), ("edges", &edges)] {
        let said = manifest["counts"].get(name).cloned().unwrap_or(Value::Null);
        if said.as_f64() != Some(df.len() as f64) {
            let shown = match &said {
                Value::Null => "None".to_string(),
                v => py_json_repr(v),
            };
            return Err(InputError(format!(
                "network: {} {name}, the manifest says {shown}",
                df.len()
            )));
        }
    }
    let node_ids: BTreeSet<String> = nodes.col("id").iter().map(id_text).collect();
    let ends: BTreeSet<String> = edges
        .col("source_id")
        .iter()
        .chain(edges.col("target_id"))
        .map(id_text)
        .collect();
    let lost: Vec<&String> = ends.difference(&node_ids).collect();
    if !lost.is_empty() {
        let shown: Vec<&str> = lost.iter().take(5).map(|s| s.as_str()).collect();
        return Err(InputError(format!(
            "network: edges name ids that are not nodes: {}",
            shown.join(", ")
        )));
    }
    let signs: Vec<f64> = edges.col("sign").iter().map(Cell::to_numeric).collect();
    if signs.iter().any(|s| ![-1.0, 0.0, 1.0].contains(s)) {
        return Err(InputError(
            "network: an edge's sign is not -1, 0 or 1".into(),
        ));
    }
    let dbs: BTreeSet<String> = edges.col("source_db").iter().map(id_text).collect();
    for db in &dbs {
        let Some(entry) = manifest["sources"].get(db) else {
            return Err(InputError(format!(
                "network: source {} has edges but no entry in the manifest",
                py_str_repr(db)
            )));
        };
        if !truthy(entry.get("score_kind")) {
            return Err(InputError(format!(
                "network: source {} does not say what its score is (score_kind); rebuild the network with \
                 ptmweave 0.2 or later",
                py_str_repr(db)
            )));
        }
    }
    let mut genes = HashMap::new();
    let gene_is_text = nodes_parquet || csv_text_column(nodes.col("gene"));
    if gene_is_text {
        for (u, g) in nodes.col("uniprot").iter().zip(nodes.col("gene")) {
            if let Cell::Str(g) = g {
                if !g.is_empty() {
                    genes.insert(id_text(u), g.clone());
                }
            }
        }
    }
    let edge_list = (0..edges.len())
        .map(|i| Edge {
            source_id: id_text(&edges.col("source_id")[i]),
            target_id: id_text(&edges.col("target_id")[i]),
            edge_type: id_text(&edges.col("edge_type")[i]),
            sign: signs[i],
            source_db: id_text(&edges.col("source_db")[i]),
        })
        .collect();
    let files = vec![
        ("manifest", man_path),
        ("nodes", node_path),
        ("edges", edge_path),
    ];
    let mut hashes = BTreeMap::new();
    for (_, p) in &files {
        hashes.insert(
            p.file_name().unwrap().to_string_lossy().to_string(),
            sha256(p)?,
        );
    }
    Ok(Network {
        manifest,
        genes,
        edges: edge_list,
        files,
        hashes,
    })
}

/// `classify_edges`: why an edge is not a phosphorylation edge (None for those KinOpt can use).
pub fn classify(e: &Edge) -> Result<Option<&'static str>, InputError> {
    if e.edge_type != "enzyme->site" {
        return Ok(Some("not_enzyme_site"));
    }
    if parse_id(&e.target_id)?.ptm() != Some("phospho") {
        return Ok(Some("not_phospho"));
    }
    Ok(match e.sign as i64 {
        -1 => Some("phosphatase"),
        0 => Some("sign_unknown"),
        _ => None,
    })
}
