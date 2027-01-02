//! KinOpt 0.14.0 `inputs/legacy.py` `write_entities` (`kinopt entities`): the entity table of old input files
//! (input1 with `GeneID`, `Psite`; input2 with `GeneID`, `Psite`, `Kinase`) for `ptmweave map --key entity`.
use std::collections::HashSet;
use std::path::Path;

use super::ids::{entity_key, parse_psite, read_text_table, TextTable, ENTITY_KEY};
use super::InputError;
use crate::out::table::{Col, Table};

/// The table `kinopt entities` writes and what it prints.
#[derive(Debug, Clone, PartialEq)]
pub struct Entities {
    /// `entity, gene, residue, position, ptm`, one row per entity, in the files' order.
    pub table: Table,
    /// The labels left out: a blank gene, or a site that is not one residue and position.
    pub left_out: Vec<String>,
}

/// `kinase_names`: the names in an input2 `Kinase` cell, `{K1,K2}` or `K1`.
fn kinase_names(cell: &str) -> Vec<String> {
    cell.trim()
        .trim_matches(|c| c == '{' || c == '}')
        .split(',')
        .map(str::trim)
        .filter(|k| !k.is_empty())
        .map(String::from)
        .collect()
}

/// `_read`: the file as text, refused without `columns`.
fn read(path: &Path, columns: &[&str], name: &str) -> Result<TextTable, InputError> {
    let t = read_text_table(path, name)?;
    let missing: Vec<&str> = columns
        .iter()
        .copied()
        .filter(|c| t.col(c).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(InputError(format!(
            "{name}: missing columns {}",
            missing.join(", ")
        )));
    }
    Ok(t)
}

fn pairs_of(t: &TextTable) -> impl Iterator<Item = (String, String)> + '_ {
    let (g, p) = (t.col("GeneID").unwrap(), t.col("Psite").unwrap());
    t.rows.iter().map(move |r| (r[g].clone(), r[p].clone()))
}

/// `write_entities(out, input1, input2)`: the entity table of input1, input2 or both.
pub fn entities(input1: Option<&Path>, input2: Option<&Path>) -> Result<Entities, InputError> {
    let (mut pairs, mut seen): (Vec<(String, String)>, HashSet<(String, String)>) =
        (Vec::new(), HashSet::new());
    let mut push = |pair: (String, String)| {
        if seen.insert(pair.clone()) {
            pairs.push(pair);
        }
    };
    if let Some(p) = input1 {
        pairs_of(&read(p, &["GeneID", "Psite"], "input1")?).for_each(&mut push);
    }
    if let Some(p) = input2 {
        let t = read(p, &["GeneID", "Psite", "Kinase"], "input2")?;
        pairs_of(&t).for_each(&mut push);
        let k = t.col("Kinase").unwrap();
        for r in &t.rows {
            kinase_names(&r[k])
                .into_iter()
                .for_each(|name| push((name, String::new())));
        }
    }
    if pairs.is_empty() {
        return Err(InputError("give input1, input2 or both".into()));
    }
    let (mut rows, mut left_out): (Vec<[String; 5]>, Vec<String>) = (Vec::new(), Vec::new());
    let mut keys: HashSet<String> = HashSet::new();
    for (gene, psite) in &pairs {
        let parsed = parse_psite(psite);
        let key = entity_key(gene, psite);
        if gene.trim().is_empty() || (parsed.is_none() && !psite.trim().is_empty()) {
            left_out.push(key);
            continue;
        }
        if !keys.insert(key.clone()) {
            continue;
        }
        let (residue, position, ptm) = match parsed {
            Some((r, p)) => (r, p, "phospho".to_string()),
            None => (String::new(), String::new(), String::new()),
        };
        rows.push([key, gene.trim().to_string(), residue, position, ptm]);
    }
    let names = [ENTITY_KEY, "gene", "residue", "position", "ptm"];
    let mut table = Table::new();
    for (j, name) in names.iter().enumerate() {
        table.set(name, Col::str(rows.iter().map(|r| r[j].clone())));
    }
    Ok(Entities { table, left_out })
}
