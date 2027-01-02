//! Canonical ids and `ids.csv` of `ptmweave map --key` (`kinopt/inputs/ids.py`).
use std::collections::HashMap;
use std::path::Path;

use super::text::{py_list_repr, py_str_repr};
use super::InputError;

/// `IDS_COLUMNS`: ptmweave's own columns; any other is the user's key.
pub const IDS_COLUMNS: [&str; 10] = [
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
/// `STATUSES` of ptmweave map 0.3.
pub const STATUSES: [&str; 5] = [
    "ok",
    "unknown",
    "isoform",
    "ambiguous_gene",
    "residue_mismatch",
];
/// `ENTITY_KEY`.
pub const ENTITY_KEY: &str = "entity";

fn upper_or_digit(b: u8) -> bool {
    b.is_ascii_uppercase() || b.is_ascii_digit()
}

/// `_PROTEIN_ID`: `^[A-Z0-9]+$`.
fn is_protein_id(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(upper_or_digit)
}

/// A parsed canonical id: accession, then residue, position and ptm for a site.
#[derive(Debug, Clone, PartialEq)]
pub struct Id {
    pub accession: String,
    pub site: Option<(String, String, String)>,
}

impl Id {
    pub fn ptm(&self) -> Option<&str> {
        self.site.as_ref().map(|s| s.2.as_str())
    }
}

/// `_SITE_ID`: `^([A-Z0-9]+)-([A-Z])-([1-9][0-9]*)-([a-z]+)$`.
fn match_site_id(s: &str) -> Option<Id> {
    let parts: Vec<&str> = s.split('-').collect();
    if parts.len() != 4 {
        return None;
    }
    let (acc, res, pos, ptm) = (parts[0], parts[1], parts[2], parts[3]);
    let ok = is_protein_id(acc)
        && res.len() == 1
        && res.as_bytes()[0].is_ascii_uppercase()
        && !pos.is_empty()
        && pos.as_bytes()[0] != b'0'
        && pos.bytes().all(|b| b.is_ascii_digit())
        && !ptm.is_empty()
        && ptm.bytes().all(|b| b.is_ascii_lowercase());
    ok.then(|| Id {
        accession: acc.into(),
        site: Some((res.into(), pos.into(), ptm.into())),
    })
}

/// `parse_id`.
pub fn parse_id(text: &str) -> Result<Id, InputError> {
    if let Some(id) = match_site_id(text) {
        return Ok(id);
    }
    if is_protein_id(text) {
        return Ok(Id {
            accession: text.into(),
            site: None,
        });
    }
    Err(InputError(format!(
        "{} is not a canonical id (P04637 or P04637-S-15-phospho)",
        py_str_repr(text)
    )))
}

/// `parse_psite`: `(residue, position)` of `S_15` or `S15`.
pub fn parse_psite(psite: &str) -> Option<(String, String)> {
    let s = psite.trim();
    let b = s.as_bytes();
    if b.len() < 2 || !b[0].is_ascii_alphabetic() {
        return None;
    }
    let rest = if b[1] == b'_' { &s[2..] } else { &s[1..] };
    let ok =
        !rest.is_empty() && rest.as_bytes()[0] != b'0' && rest.bytes().all(|c| c.is_ascii_digit());
    ok.then(|| (s[..1].to_ascii_uppercase(), rest.to_string()))
}

/// `site_id`: `ACC-S-15-phospho` of a site row, None for a protein row.
pub fn site_id(accession: &str, psite: Option<&str>) -> Option<String> {
    let (r, p) = parse_psite(psite?)?;
    if accession.trim().is_empty() {
        return None;
    }
    Some(format!("{accession}-{r}-{p}-phospho"))
}

/// `entity_key`: `GENE` or `GENE|S_15`.
pub fn entity_key(gene: &str, psite: &str) -> String {
    if psite.trim().is_empty() {
        gene.trim().to_string()
    } else {
        format!("{}|{}", gene.trim(), psite.trim())
    }
}

/// `_ACCESSION`: a UniProt accession.
pub fn is_accession(s: &str) -> bool {
    let b = s.as_bytes();
    let d = |i: usize| b[i].is_ascii_digit();
    let u = |i: usize| b[i].is_ascii_uppercase();
    let ud = |i: usize| upper_or_digit(b[i]);
    if b.len() == 6 && matches!(b[0], b'O'..=b'Q') && d(1) && ud(2) && ud(3) && ud(4) && d(5) {
        return true;
    }
    if (b.len() == 6 || b.len() == 10) && u(0) && !matches!(b[0], b'O'..=b'Q') && d(1) {
        return (2..b.len())
            .step_by(4)
            .all(|i| u(i) && ud(i + 1) && ud(i + 2) && d(i + 3));
    }
    false
}

/// `_ISOFORM`: `ACC-n`, optionally after `sp|` or `tr|`.
pub fn is_isoform(s: &str) -> bool {
    let s = s
        .strip_prefix("sp|")
        .or_else(|| s.strip_prefix("tr|"))
        .unwrap_or(s);
    match s.rsplit_once('-') {
        Some((acc, n)) => {
            !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) && is_accession(acc)
        }
        None => false,
    }
}

/// A CSV read as text (`pd.read_csv(dtype=str, keep_default_na=False)`): header and rows.
#[derive(Debug, Clone, Default)]
pub struct TextTable {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

impl TextTable {
    pub fn col(&self, name: &str) -> Option<usize> {
        self.header.iter().position(|h| h == name)
    }

    pub fn get<'a>(&'a self, row: &'a [String], name: &str) -> Option<&'a str> {
        self.col(name)
            .map(|i| row.get(i).map_or("", |s| s.as_str()))
    }
}

/// Read every record of a CSV as text (blank lines skipped, short rows padded), or the reader's error.
pub fn read_csv_records(path: &Path) -> Result<Vec<Vec<String>>, String> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(crate::vfs::open(path).map_err(|e| crate::vfs::py_os_error(&e, path))?);
    let mut out = Vec::new();
    for rec in rdr.records() {
        let rec = rec.map_err(|e| e.to_string())?;
        if rec.len() == 1 && rec[0].is_empty() {
            continue;
        }
        out.push(rec.iter().map(str::to_string).collect::<Vec<_>>());
    }
    Ok(out)
}

/// `read_table(source, what)`: a CSV as text with its first row as the header.
pub fn read_text_table(path: &Path, what: &str) -> Result<TextTable, InputError> {
    let mut records = read_csv_records(path)
        .map_err(|e| InputError(format!("{what}: cannot read {}: {e}", path.display())))?;
    if records.is_empty() {
        return Err(InputError(format!(
            "{what}: cannot read {}: No columns to parse from file",
            path.display()
        )));
    }
    let header = records.remove(0);
    let width = header.len();
    for (i, r) in records.iter_mut().enumerate() {
        if r.len() > width {
            return Err(InputError(format!(
                "{what}: cannot read {}: Error tokenizing data. C error: Expected {width} fields in line {}, saw {}",
                path.display(),
                i + 2,
                r.len()
            )));
        }
        r.resize(width, String::new());
    }
    Ok(TextTable {
        header,
        rows: records,
    })
}

/// One row of `ids.csv` as `read_ids` keeps it.
#[derive(Debug, Clone, PartialEq)]
pub struct IdEntry {
    /// The canonical id; None unless the status is `ok`.
    pub id: Option<String>,
    pub accession: Option<String>,
    pub gene: Option<String>,
    pub status: String,
    pub reason: Option<String>,
    pub input: String,
}

fn non_empty(s: &str) -> Option<String> {
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_string())
}

/// `read_ids`: the key column's name and the entry of every key.
pub fn read_ids(df: &TextTable) -> Result<(String, HashMap<String, IdEntry>), InputError> {
    let missing: Vec<&str> = ["id", "accession", "gene", "status", "reason"]
        .into_iter()
        .filter(|c| df.col(c).is_none())
        .collect();
    if !missing.is_empty() {
        return Err(InputError(format!(
            "ids: missing columns {}; write the file with `ptmweave map ENTITIES --key COLUMN -o ids.csv`",
            missing.join(", ")
        )));
    }
    let keys: Vec<String> = df
        .header
        .iter()
        .filter(|c| !IDS_COLUMNS.contains(&c.as_str()))
        .cloned()
        .collect();
    if keys.len() != 1 {
        let found = if keys.is_empty() {
            "none".to_string()
        } else {
            py_list_repr(&keys)
        };
        return Err(InputError(format!(
            "ids: expected one key column besides ptmweave's own, found {found}; run `ptmweave map` with --key, so \
             that rows are joined on it and not on their order"
        )));
    }
    let key = keys[0].clone();
    let mut out: HashMap<String, IdEntry> = HashMap::new();
    for row in &df.rows {
        let g = |c: &str| df.get(row, c).unwrap_or("");
        let k = g(&key).trim().to_string();
        let status = g("status").trim().to_string();
        if k.is_empty() {
            return Err(InputError(format!(
                "ids: empty key in column {}",
                py_str_repr(&key)
            )));
        }
        if !STATUSES.contains(&status.as_str()) {
            return Err(InputError(format!(
                "ids: {k}: unknown status {} (known: {})",
                py_str_repr(&status),
                STATUSES.join(", ")
            )));
        }
        let mut entry = IdEntry {
            id: None,
            accession: None,
            gene: non_empty(g("gene")),
            status,
            reason: non_empty(g("reason")),
            input: non_empty(g("input")).unwrap_or_else(|| k.clone()),
        };
        if entry.status == "ok" {
            let given = g("id").trim().to_string();
            let parsed = parse_id(&given)?;
            if g("accession").trim() != parsed.accession {
                return Err(InputError(format!(
                    "ids: {k}: id {} and accession {} differ",
                    g("id"),
                    py_str_repr(g("accession"))
                )));
            }
            let first_word = entry.input.split(' ').next().unwrap_or("");
            if parsed.site.is_some() && is_isoform(first_word) {
                entry.status = "isoform".into();
                entry.reason = Some("site on a numbered isoform".into());
            } else {
                entry.id = Some(given);
                entry.accession = Some(parsed.accession);
            }
        }
        if out.get(&k).is_some_and(|e| *e != entry) {
            return Err(InputError(format!(
                "ids: key {} has two different rows",
                py_str_repr(&k)
            )));
        }
        out.insert(k, entry);
    }
    if out.is_empty() {
        return Err(InputError("ids: the file has no rows".into()));
    }
    Ok((key, out))
}
