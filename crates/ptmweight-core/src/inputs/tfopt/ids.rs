//! Canonical identifiers (TFOpt `processing/ids.py`, ptmweave's): a protein is its UniProt accession, a site
//! `PROTEIN-RESIDUE-POSITION-PTM`. Data and network join on these ids only; an entity without one is left out with
//! its status and reason.
use std::collections::HashMap;
use std::path::Path;

use super::py::repr_str;

/// ptmweave's statuses (`STATUSES`).
pub const STATUSES: [&str; 5] = [
    "ok",
    "unknown",
    "isoform",
    "ambiguous_gene",
    "residue_mismatch",
];
/// Columns of `ptmweave map`'s output (`MAP_COLUMNS`).
pub const MAP_COLUMNS: [&str; 10] = [
    "input_row",
    "input",
    "id",
    "accession",
    "gene",
    "residue",
    "position",
    "ptm",
    "status",
    "reason",
];

fn upper(c: u8) -> bool {
    c.is_ascii_uppercase()
}
fn digit(c: u8) -> bool {
    c.is_ascii_digit()
}
fn alnum(c: u8) -> bool {
    upper(c) || digit(c)
}

/// UniProt's accession format: `[OPQ][0-9][A-Z0-9]{3}[0-9]` or `[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}`.
pub fn is_accession(text: &str) -> bool {
    let b = text.trim().as_bytes();
    if b.len() == 6
        && b"OPQ".contains(&b[0])
        && digit(b[1])
        && b[2..5].iter().all(|&c| alnum(c))
        && digit(b[5])
    {
        return true;
    }
    let first = b.first().is_some_and(|&c| upper(c) && !b"OPQ".contains(&c));
    if !(first && (b.len() == 6 || b.len() == 10) && digit(b[1])) {
        return false;
    }
    b[2..]
        .chunks(4)
        .all(|g| upper(g[0]) && alnum(g[1]) && alnum(g[2]) && digit(g[3]))
}

/// `ACC-n`, alone or followed by a site (`^(\S+?)-\d+(?:[\s-].*)?$` with an accession before the dash).
pub fn is_numbered_isoform(text: &str) -> bool {
    let s = text.trim();
    for (i, c) in s.char_indices() {
        if c.is_whitespace() {
            return false; // \S+? cannot reach past a space
        }
        if c != '-' || i == 0 {
            continue;
        }
        let rest = &s[i + 1..];
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        if n == 0 {
            continue;
        }
        let tail = &rest[n..];
        let ok = tail.is_empty()
            || (tail.starts_with(|c: char| c.is_whitespace() || c == '-') && !tail.contains('\n'));
        if ok {
            return is_accession(&s[..i]);
        }
    }
    false
}

/// `_PSITE`: `S_15`, `T_3`, `Y_7` → (residue, position).
pub fn psite_parts(psite: &str) -> Option<(char, &str)> {
    let b = psite.as_bytes();
    if b.len() >= 3
        && b"STY".contains(&b[0])
        && b[1] == b'_'
        && (b'1'..=b'9').contains(&b[2])
        && b[3..].iter().all(|c| c.is_ascii_digit())
    {
        Some((b[0] as char, &psite[2..]))
    } else {
        None
    }
}

fn site_match(text: &str) -> Option<(&str, &str, &str, &str)> {
    let parts: Vec<&str> = text.split('-').collect();
    if parts.len() != 4 {
        return None;
    }
    let (p, r, n, m) = (parts[0], parts[1], parts[2], parts[3]);
    let ok = !p.is_empty()
        && !p.chars().any(char::is_whitespace)
        && r.len() == 1
        && r.bytes().all(|c| c.is_ascii_uppercase())
        && n.as_bytes()
            .first()
            .is_some_and(|c| (b'1'..=b'9').contains(c))
        && n.bytes().all(|c| c.is_ascii_digit())
        && !m.is_empty()
        && m.bytes().all(|c| c.is_ascii_lowercase());
    ok.then_some((p, r, n, m))
}

/// `parse_id`: (accession, psite, ptm) of a canonical id; psite "" and ptm None for a protein.
pub fn parse_id(node_id: &str) -> Result<(String, String, Option<String>), String> {
    parse_id_repr(node_id, &repr_str(node_id))
}

/// `parse_id` with the repr the message shows (a missing value is `None`).
pub fn parse_id_repr(
    node_id: &str,
    repr: &str,
) -> Result<(String, String, Option<String>), String> {
    let text = node_id.trim();
    if is_accession(text) {
        return Ok((text.into(), String::new(), None));
    }
    if let Some((p, r, n, m)) = site_match(text) {
        if is_accession(p) {
            return Ok((p.into(), format!("{r}_{n}"), Some(m.into())));
        }
    }
    Err(format!(
        "{repr} is not a canonical id (P04637 or P04637-S-15-phospho)"
    ))
}

/// `site_id`: the accession, or `ACC-S-15-phospho` for psite `S_15`.
pub fn site_id(accession: &str, psite: &str) -> Result<String, String> {
    let psite = psite.trim();
    if psite.is_empty() {
        return Ok(accession.into());
    }
    match psite_parts(psite) {
        Some((r, n)) => Ok(format!("{accession}-{r}-{n}-phospho")),
        None => Err(format!(
            "{accession} {}: not a phosphosite S_/T_/Y_<position>",
            repr_str(psite)
        )),
    }
}

/// `entity_key`: `TFA` for a protein or mRNA, `TFA|S_10` for a site.
pub fn entity_key(gene: &str, psite: &str) -> String {
    if psite.is_empty() {
        gene.trim().into()
    } else {
        format!("{}|{psite}", gene.trim())
    }
}

/// One answer of `ptmweave map --key`.
#[derive(Debug, Clone, PartialEq)]
pub struct IdRec {
    /// The canonical id; None when the key has none.
    pub id: Option<String>,
    /// The gene symbol.
    pub gene: Option<String>,
    /// ptmweave's status of the answer.
    pub status: String,
    /// Why there is no id (empty when there is one).
    pub reason: String,
}

/// A CSV read as pandas `read_csv(dtype=str, keep_default_na=False)` does: (header, rows of text).
pub fn read_text_csv(path: &Path) -> Result<(Vec<String>, Vec<Vec<String>>), String> {
    let text = crate::vfs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(text.as_bytes());
    let header: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .iter()
        .map(String::from)
        .collect();
    let mut rows = Vec::new();
    for r in rdr.records() {
        let r = r.map_err(|e| format!("{}: {e}", path.display()))?;
        let mut row: Vec<String> = r.iter().map(String::from).collect();
        if row.len() > header.len() {
            return Err(format!(
                "{}: Error tokenizing data. C error: Expected {} fields, saw {}",
                path.display(),
                header.len(),
                row.len()
            ));
        }
        row.resize(header.len(), String::new());
        rows.push(row);
    }
    Ok((header, rows))
}

/// `read_ids`: the output of `ptmweave map --key` as {key: answer}.
pub fn read_ids(path: &Path) -> Result<HashMap<String, IdRec>, String> {
    let (header, rows) = read_text_csv(path)?;
    let missing: Vec<&str> = MAP_COLUMNS
        .iter()
        .copied()
        .filter(|c| !header.iter().any(|h| h == c))
        .collect();
    if !missing.is_empty() {
        return Err(format!(
            "{}: not the output of `ptmweave map` (missing columns {})",
            path.display(),
            missing.join(", ")
        ));
    }
    let keys: Vec<usize> = (0..header.len())
        .filter(|&i| !MAP_COLUMNS.contains(&header[i].as_str()))
        .collect();
    if keys.len() != 1 {
        return Err(format!(
            "{}: one key column is needed; write the table with `ptmweave map ids_input.csv --key key -o ids.csv`",
            path.display()
        ));
    }
    let col = |name: &str| header.iter().position(|h| h == name).unwrap();
    let (c_id, c_gene, c_status, c_reason, c_input) = (
        col("id"),
        col("gene"),
        col("status"),
        col("reason"),
        col("input"),
    );
    let mut out: HashMap<String, IdRec> = HashMap::new();
    for (k, r) in rows.iter().enumerate() {
        let n = k + 2;
        let status = &r[c_status];
        if !STATUSES.contains(&status.as_str()) {
            return Err(format!(
                "{} line {n}: unknown status {}; known: {}",
                path.display(),
                repr_str(status),
                STATUSES.join(", ")
            ));
        }
        let key = r[keys[0]].trim().to_string();
        let gene = r[c_gene].trim();
        let mut rec = IdRec {
            id: None,
            gene: (!gene.is_empty()).then(|| gene.to_string()),
            status: status.clone(),
            reason: r[c_reason].trim().to_string(),
        };
        if status == "ok" {
            if let Err(e) = parse_id(&r[c_id]) {
                return Err(format!("{} line {n}: status ok, but {e}", path.display()));
            }
            let id = r[c_id].trim().to_string();
            if id.contains('-') && is_numbered_isoform(&r[c_input]) {
                rec = IdRec {
                    id: None,
                    status: "isoform".into(),
                    reason: "a site on a numbered isoform has no id".into(),
                    ..rec
                };
            } else {
                rec.id = Some(id);
            }
        }
        if out.get(&key).is_some_and(|o| *o != rec) {
            return Err(format!(
                "{} line {n}: key {} is listed twice with different answers",
                path.display(),
                repr_str(&key)
            ));
        }
        out.insert(key, rec);
    }
    Ok(out)
}

/// The canonical id of one input row, or why it has none (`resolve`).
#[derive(Debug, Clone, PartialEq)]
pub struct Resolved {
    /// The canonical id; None when the row has none.
    pub id: Option<String>,
    /// The UniProt accession.
    pub accession: Option<String>,
    /// The site (`S_15`), as the row gives it.
    pub psite: String,
    /// The gene symbol.
    pub gene: Option<String>,
    /// `ok`, or why the row was refused (`isoform`, …).
    pub status: String,
    /// Why there is no id (empty when there is one).
    pub reason: String,
}

/// `resolve(gene, psite, table=, ptm_id=)`. Err is the ValueError of an id that disagrees with its row.
pub fn resolve(
    gene: &str,
    psite: &str,
    table: Option<&HashMap<String, IdRec>>,
    ptm_id: Option<&str>,
) -> Result<Resolved, String> {
    let (gene, psite) = (gene.trim(), psite.trim());
    let refuse = |status: &str, reason: String, symbol: Option<String>| Resolved {
        id: None,
        accession: None,
        psite: psite.into(),
        gene: symbol,
        status: status.into(),
        reason,
    };
    if !psite.is_empty() && psite_parts(psite).is_none() {
        return Ok(refuse(
            "unknown",
            "Psite is neither empty nor a phosphosite S_/T_/Y_<position>".into(),
            None,
        ));
    }
    let given = ptm_id.map(str::trim).unwrap_or("");
    let mut symbol = None;
    let found = if !given.is_empty() {
        if is_numbered_isoform(given) {
            return Ok(refuse(
                "isoform",
                "a site on a numbered isoform has no id".into(),
                None,
            ));
        }
        if let Some(t) = table {
            symbol = t.get(&entity_key(gene, psite)).and_then(|r| r.gene.clone());
        }
        given.to_string()
    } else if let Some(t) = table {
        let Some(rec) = t.get(&entity_key(gene, psite)) else {
            return Ok(refuse("unknown", "not in the id table".into(), None));
        };
        if rec.status != "ok" {
            let reason = if rec.reason.is_empty() {
                rec.status.clone()
            } else {
                rec.reason.clone()
            };
            return Ok(refuse(&rec.status, reason, rec.gene.clone()));
        }
        symbol = rec.gene.clone();
        rec.id.clone().unwrap_or_default()
    } else if is_accession(gene) {
        site_id(gene, psite)?
    } else if is_numbered_isoform(gene) {
        return Ok(refuse(
            "isoform",
            "a numbered isoform is not a canonical id; map it with `ptmweave map --key`".into(),
            None,
        ));
    } else {
        return Ok(refuse(
            "unknown",
            "not a UniProt accession, and no id table is given (`ptmweave map --key`)".into(),
            None,
        ));
    };
    let (accession, found_psite, ptm) = parse_id(&found)?;
    if !matches!(ptm.as_deref(), None | Some("phospho")) {
        return Ok(refuse(
            "unknown",
            format!("{found} is not a phosphosite; the model reads phosphosites"),
            symbol,
        ));
    }
    if found_psite != psite || (!given.is_empty() && is_accession(gene) && accession != gene) {
        return Err(
            format!("the id {found} disagrees with the row {gene} {psite}")
                .trim_end()
                .to_string(),
        );
    }
    Ok(Resolved {
        id: Some(found),
        accession: Some(accession),
        psite: psite.into(),
        gene: symbol,
        status: "ok".into(),
        reason: String::new(),
    })
}

/// The key column `tfopt ids-input` writes (`KEY`).
pub const KEY: &str = "key";

/// `ids_input(*tables)`: the entity table for `ptmweave map --key key` of input1 (`GeneID`, `Psite`), input3
/// (`GeneID`) and legacy input4 (`Source`, `Target`) files, read as `pd.read_csv(path, dtype=str)` (pandas' NA
/// strings are missing: a missing name is `nan`, a missing Psite empty). Columns `key, protein, residue, position,
/// ptm`; one row per entity, first appearance first; rows whose Psite is not S_/T_/Y_<position> are not listed.
pub fn ids_input(paths: &[&Path]) -> Result<crate::out::table::Table, String> {
    use crate::out::table::{Col, Table};
    let na = |s: &str| super::prepare::NA_STRINGS.contains(&s);
    let name = |s: &str| {
        if na(s) {
            "nan".to_string()
        } else {
            s.to_string()
        }
    };
    let mut rows: Vec<[String; 5]> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for path in paths {
        let (header, records) = read_text_csv(path)?;
        let col = |c: &str| header.iter().position(|h| h == c);
        let pairs: Vec<(String, String)> = if let Some(g) = col("GeneID") {
            let p = col("Psite");
            records
                .iter()
                .map(|r| {
                    let psite = p.map_or(String::new(), |p| {
                        if na(&r[p]) {
                            String::new()
                        } else {
                            r[p].clone()
                        }
                    });
                    (name(&r[g]), psite)
                })
                .collect()
        } else {
            let mut v = Vec::new();
            for c in ["Source", "Target"] {
                let j = col(c).ok_or_else(|| {
                    format!("{}: no column GeneID, and no column {c}", path.display())
                })?;
                v.extend(records.iter().map(|r| (name(&r[j]), String::new())));
            }
            v
        };
        for (gene, psite) in pairs {
            let (gene, psite) = (gene.trim().to_string(), psite.trim().to_string());
            let m = psite_parts(&psite);
            if !psite.is_empty() && m.is_none() {
                continue;
            }
            let key = entity_key(&gene, &psite);
            if !seen.insert(key.clone()) {
                continue;
            }
            let (residue, position, ptm) = match m {
                Some((r, n)) => (r.to_string(), n.to_string(), "phospho".to_string()),
                None => (String::new(), String::new(), String::new()),
            };
            rows.push([key, gene, residue, position, ptm]);
        }
    }
    let mut table = Table::new();
    for (j, c) in [KEY, "protein", "residue", "position", "ptm"]
        .iter()
        .enumerate()
    {
        table.set(c, Col::str(rows.iter().map(|r| r[j].clone())));
    }
    Ok(table)
}
