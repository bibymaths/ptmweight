//! A PhosKinTime study folder read as KinOpt's inputs (`kinopt/inputs/study.py`): its `protein` and `phospho` layers
//! (a sheet of the xlsx, or the raw observations of a ptmcurve bundle) and its ptmweave network.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};

use calamine::{Data, Reader};
use serde_json::{json, Map, Value};
use toml::Table;

use super::drive::{find_drive, Drive};
use super::ids::{
    is_accession, is_isoform, parse_id, read_ids, read_text_table, IdEntry, TextTable,
};
use super::network::sha256;
use super::text::{
    fmt_g, kahan_mean, label as cell_label, np_sum, py_json_dumps_strs, py_str_repr, py_toml_repr,
    py_toml_str, text as cell_text, Cell,
};
use super::timecols::{format_time, parse_time_header, time_columns, unit_factor};
use super::values::value_type_name;
use super::InputError;

/// The layers KinOpt reads, and whether their rows are sites.
const LAYERS: [(&str, bool); 2] = [("protein", false), ("phospho", true)];
pub const SETTINGS_FILE: &str = "kinopt.toml";
const IDS_INPUT: &str = "ids_input.csv";
pub(super) const IDS: &str = "ids.csv";
const NETWORK_REFERENCE: &str = "network_reference.json";
const KEY: [&str; 5] = ["protein", "gene", "residue", "position", "ptm"];
const ID_COLUMNS: [&str; 10] = [
    "protein",
    "gene",
    "residue",
    "position",
    "ptm",
    "site",
    "ptm_id",
    "condition",
    "replicate",
    "state",
];
const ID_COLUMNS_SD: &str = "sd";
pub(super) const DEFAULT_CONDITION: &str = "default";
pub(super) const BUNDLE_FORMATS: [i64; 2] = [2, 3];

fn is_id_column(c: &str) -> bool {
    ID_COLUMNS.contains(&c) || c == ID_COLUMNS_SD
}

fn err<T>(m: impl Into<String>) -> Result<T, InputError> {
    Err(InputError(m.into()))
}

fn ptm_name(p: &str) -> Option<&'static str> {
    match p {
        "phospho" | "phosphorylation" | "phosphorylated" | "p" | "ph" => Some("phospho"),
        _ => None,
    }
}

/// `Path.resolve()` (strict=False): symlinks of the existing part resolved, `.` and `..` removed.
pub fn resolve(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        crate::vfs::current_dir().unwrap_or_default().join(p)
    };
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => {
                out.push(other);
                if let Ok(real) = crate::vfs::canonicalize(&out) {
                    out = real;
                }
            }
        }
    }
    out
}

fn read_toml(path: &Path) -> Result<Table, InputError> {
    let text = crate::vfs::read_to_string(path)
        .map_err(|e| InputError(format!("study: cannot read {}: {e}", path.display())))?;
    text.parse::<Table>()
        .map_err(|e| InputError(format!("study: cannot read {}: {e}", path.display())))
}

fn inside(root: &Path, value: &toml::Value, what: &str) -> Result<PathBuf, InputError> {
    let path = resolve(&root.join(py_toml_str(value)));
    if !path.starts_with(root) {
        return err(format!(
            "study: [study] {what} = {} points outside the study folder",
            py_toml_repr(value)
        ));
    }
    if !crate::vfs::exists(&path) {
        return err(format!(
            "study: [study] {what} = {}: {} not found",
            py_toml_repr(value),
            path.display()
        ));
    }
    Ok(path)
}

/// One layer's source: sheet name, `where`, whether the sheet was named, the bundle value.
#[derive(Debug, Clone)]
struct Source {
    layer: &'static str,
    sheet: String,
    filter: Table,
    named: bool,
    bundle: Option<toml::Value>,
}

fn sources(root: &Path, st: &Table) -> Result<(Vec<Source>, Option<PathBuf>), InputError> {
    let default: Vec<Source> = LAYERS
        .iter()
        .map(|(l, _)| Source {
            layer: l,
            sheet: l.to_string(),
            filter: Table::new(),
            named: false,
            bundle: None,
        })
        .collect();
    let path = match st.get("mechanism") {
        Some(v) => inside(root, v, "mechanism")?,
        None => root.join("mechanism.toml"),
    };
    if !crate::vfs::is_file(&path) {
        return Ok((default, None));
    }
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    let entries = read_toml(&path)?.get("observables").cloned();
    let entries: Vec<toml::Value> = match entries {
        Some(toml::Value::Array(a)) if !a.is_empty() => a,
        _ => return Ok((default, Some(path))),
    };
    let mut out: Vec<Source> = Vec::new();
    for e in &entries {
        let Some(e) = e.as_table() else { continue };
        let Some(layer) = e
            .get("layer")
            .and_then(|l| l.as_str())
            .and_then(|l| LAYERS.iter().find(|(n, _)| *n == l))
        else {
            continue;
        };
        let layer = layer.0;
        if out.iter().any(|s| s.layer == layer) {
            return err(format!(
                "study: {name} [[observables]] names the layer '{layer}' twice"
            ));
        }
        if e.contains_key("bundle") && e.contains_key("sheet") {
            return err(format!(
                "study: {name} [[observables]] layer '{layer}': sheet and bundle; a layer has one source"
            ));
        }
        let filter = match e.get("where") {
            None => Table::new(),
            Some(toml::Value::Table(t)) => t.clone(),
            Some(_) => {
                return err(format!(
                    "study: {name} [[observables]] {layer}: where must be a table"
                ))
            }
        };
        out.push(Source {
            layer,
            sheet: e
                .get("sheet")
                .map_or_else(|| layer.to_string(), py_toml_str),
            filter,
            named: e.contains_key("sheet"),
            bundle: e.get("bundle").cloned(),
        });
    }
    Ok((out, Some(path)))
}

/// A declared value (`time_unit`, `value_type`, `baseline`) of one source.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum DeclValue {
    Text(String),
    Number(f64),
}

impl DeclValue {
    fn repr(&self) -> String {
        match self {
            DeclValue::Text(s) => py_str_repr(s),
            DeclValue::Number(x) => crate::config::py_float(*x),
        }
    }
    fn json(&self) -> Value {
        match self {
            DeclValue::Text(s) => json!(s),
            DeclValue::Number(x) => json!(x),
        }
    }
}

/// time_unit, value_type and baseline of a layer.
#[derive(Debug, Clone)]
pub(super) struct Declaration {
    pub(super) time_unit: String,
    pub(super) value_type: String,
    /// None, `"first"` (Text) or a time (Number) in the layer's unit.
    pub(super) baseline: Option<DeclValue>,
}

impl Declaration {
    fn to_json(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("time_unit".into(), json!(self.time_unit));
        m.insert("value_type".into(), json!(self.value_type));
        m.insert(
            "baseline".into(),
            self.baseline.as_ref().map_or(Value::Null, DeclValue::json),
        );
        m
    }
}

/// A raw declared value: from a meta sheet cell, metadata.json or `[study.sources]`.
#[derive(Debug, Clone)]
pub(super) enum Raw {
    Cell(Cell),
    Toml(toml::Value),
    Json(Value),
}

impl Raw {
    fn text(&self) -> String {
        match self {
            Raw::Cell(c) => cell_text(c),
            Raw::Toml(v) => cell_text(&toml_cell(v)),
            Raw::Json(v) => cell_text(&json_cell(v)),
        }
    }
    fn py_str(&self) -> String {
        match self {
            Raw::Cell(c) => c.py_str(),
            Raw::Toml(v) => py_toml_str(v),
            Raw::Json(v) => json_cell(v).py_str(),
        }
    }
    fn repr(&self) -> String {
        match self {
            Raw::Cell(c) => c.py_repr(),
            Raw::Toml(v) => py_toml_repr(v),
            Raw::Json(v) => super::text::py_json_repr(v),
        }
    }
}

fn toml_cell(v: &toml::Value) -> Cell {
    match v {
        toml::Value::String(s) => Cell::Str(s.clone()),
        toml::Value::Integer(i) => Cell::Int(*i),
        toml::Value::Float(x) => Cell::Float(*x),
        toml::Value::Boolean(b) => Cell::Bool(*b),
        other => Cell::Str(py_toml_repr(other)),
    }
}

pub(super) fn json_cell(v: &Value) -> Cell {
    match v {
        Value::Null => Cell::Empty,
        Value::String(s) => Cell::Str(s.clone()),
        Value::Bool(b) => Cell::Bool(*b),
        Value::Number(n) if n.is_i64() => Cell::Int(n.as_i64().unwrap()),
        Value::Number(n) => Cell::Float(n.as_f64().unwrap_or(f64::NAN)),
        other => Cell::Str(super::text::py_json_repr(other)),
    }
}

pub(super) fn declaration(
    label: &str,
    meta: &HashMap<String, Raw>,
    config: &HashMap<String, Raw>,
    first: &str,
) -> Result<Declaration, InputError> {
    let unit = |v: &Raw| -> Result<DeclValue, InputError> {
        let s = v.py_str().trim().to_lowercase();
        let name = match s.as_str() {
            "s" | "sec" | "second" | "seconds" => "s",
            "min" | "minute" | "minutes" => "min",
            "h" | "hr" | "hour" | "hours" => "h",
            _ => {
                return err(format!(
                    "study: {label}: unknown time_unit {}; one of min, h, s",
                    v.repr()
                ))
            }
        };
        Ok(DeclValue::Text(name.into()))
    };
    let values = |v: &Raw| -> Result<DeclValue, InputError> {
        let name = v.py_str().trim().to_lowercase();
        let name = match name.as_str() {
            "linear" => "linear_fc".to_string(),
            "log2fc" | "log2_fold_change" => "log2_fc".to_string(),
            "linear_intensity" => "intensity".to_string(),
            "log2intensity" => "log2_intensity".to_string(),
            _ => name,
        };
        value_type_name(&name)
            .map(|n| DeclValue::Text(n.into()))
            .map_err(|e| InputError(format!("study: {label}: {}", e.0)))
    };
    let baseline = |v: &Raw| -> Result<DeclValue, InputError> {
        if v.py_str().trim().to_lowercase() == "first" {
            return Ok(DeclValue::Text("first".into()));
        }
        match parse_time_header(&v.py_str()) {
            Some(t) => Ok(DeclValue::Number(t)),
            None => err(format!(
                "study: {label}: baseline {} is not a time or \"first\"",
                v.repr()
            )),
        }
    };
    type Read<'a> = &'a dyn Fn(&Raw) -> Result<DeclValue, InputError>;
    let mut out: Vec<Option<DeclValue>> = Vec::new();
    for (key, read) in [
        ("time_unit", &unit as Read),
        ("value_type", &values),
        ("baseline", &baseline),
    ] {
        let mut given = Vec::new();
        for (place, d) in [(first, meta), ("[study.sources]", config)] {
            if let Some(v) = d.get(key) {
                if !v.text().is_empty() {
                    given.push((place, read(v)?));
                }
            }
        }
        if given.len() == 2 && given[0].1 != given[1].1 {
            return err(format!(
                "study: {label}: {key} is {} in the meta sheet and {} in [study.sources]",
                given[0].1.repr(),
                given[1].1.repr()
            ));
        }
        if given.is_empty() && key != "baseline" {
            return err(format!(
                "study: {label}: no {key} declared ({first}, or [study.sources] in config.toml)"
            ));
        }
        out.push(given.into_iter().next().map(|g| g.1));
    }
    let text = |v: &Option<DeclValue>| match v {
        Some(DeclValue::Text(s)) => s.clone(),
        _ => unreachable!(),
    };
    let decl = Declaration {
        time_unit: text(&out[0]),
        value_type: text(&out[1]),
        baseline: out[2].clone(),
    };
    if decl.value_type.ends_with("intensity") && decl.baseline.is_none() {
        return err(format!(
            "study: {label}: value_type {} needs a baseline (a time, or \"first\")",
            decl.value_type
        ));
    }
    Ok(decl)
}

/// A sheet read as pandas does with `header=None, dtype=object`, padded from A1.
fn read_sheet_cells(
    book: &mut calamine::Sheets<std::io::Cursor<Vec<u8>>>,
    name: &str,
) -> Result<Vec<Vec<Cell>>, InputError> {
    let range = book.worksheet_range(name).map_err(|e| {
        InputError(format!(
            "study: cannot read sheet {}: {e}",
            py_str_repr(name)
        ))
    })?;
    let Some((r0, c0)) = range.start() else {
        return Ok(Vec::new());
    };
    let mut rows: Vec<Vec<Cell>> = vec![Vec::new(); r0 as usize];
    for r in range.rows() {
        let mut row = vec![Cell::Empty; c0 as usize];
        row.extend(r.iter().map(data_cell));
        rows.push(row);
    }
    let width = rows.iter().map(Vec::len).max().unwrap_or(0);
    for r in rows.iter_mut() {
        r.resize(width, Cell::Empty);
    }
    Ok(rows)
}

fn data_cell(d: &Data) -> Cell {
    match d {
        Data::Empty => Cell::Empty,
        Data::Int(i) => Cell::Int(*i),
        Data::Float(x) => {
            if x.fract() == 0.0 && x.abs() < 9.2e18 {
                Cell::Int(*x as i64)
            } else {
                Cell::Float(*x)
            }
        }
        Data::String(s) => Cell::from_str_na(s),
        Data::Bool(b) => Cell::Bool(*b),
        Data::DateTime(dt) => Cell::Str(dt.to_string()),
        Data::DateTimeIso(s) | Data::DurationIso(s) => Cell::Str(s.clone()),
        Data::Error(e) => Cell::from_str_na(&e.to_string()),
    }
}

/// A sheet's rows: column names, cells, and the row number a spreadsheet shows.
#[derive(Debug, Clone, Default)]
struct Sheet {
    columns: Vec<String>,
    rows: Vec<Vec<Cell>>,
    row_no: Vec<usize>,
}

impl Sheet {
    fn col(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }
    fn get<'a>(&self, row: &'a [Cell], name: &str) -> Option<&'a Cell> {
        self.col(name).map(|i| &row[i])
    }
}

fn sheet(
    book: &mut calamine::Sheets<std::io::Cursor<Vec<u8>>>,
    name: &str,
) -> Result<Sheet, InputError> {
    let cells = read_sheet_cells(book, name)?;
    if cells.is_empty() || cells[0].is_empty() {
        return err(format!("study: sheet {} is empty", py_str_repr(name)));
    }
    let head = &cells[0];
    let empty: Vec<usize> = (0..head.len())
        .filter(|&i| cell_text(&head[i]).is_empty())
        .collect();
    if cells[1..]
        .iter()
        .any(|r| empty.iter().any(|&i| !r[i].is_na()))
    {
        return err(format!(
            "study: sheet {} has values in a column without a header",
            py_str_repr(name)
        ));
    }
    let keep: Vec<usize> = (0..head.len()).filter(|i| !empty.contains(i)).collect();
    let columns = keep
        .iter()
        .map(|&i| {
            let l = cell_label(&head[i]);
            if is_id_column(&l) {
                l
            } else {
                cell_text(&head[i])
            }
        })
        .collect();
    let mut out = Sheet {
        columns,
        ..Default::default()
    };
    for (k, r) in cells[1..].iter().enumerate() {
        let row: Vec<Cell> = keep.iter().map(|&i| r[i].clone()).collect();
        if row.iter().any(|c| !c.is_na()) {
            out.rows.push(row);
            out.row_no.push(k + 2);
        }
    }
    Ok(out)
}

/// The meta sheet: the row of each sheet it declares.
fn meta(
    book: &mut calamine::Sheets<std::io::Cursor<Vec<u8>>>,
) -> Result<HashMap<String, HashMap<String, Raw>>, InputError> {
    if !book.sheet_names().iter().any(|s| s == "meta") {
        return Ok(HashMap::new());
    }
    let cells = read_sheet_cells(book, "meta")?;
    let Some((head, rows)) = cells.split_first() else {
        return err("study: the meta sheet needs a 'sheet' column");
    };
    // pandas names an empty header "Unnamed: i" and repeats "x.1"; neither can be one of the declared keys
    let mut seen: HashMap<String, usize> = HashMap::new();
    let columns: Vec<String> = head
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let base = if c.is_na() {
                format!("Unnamed: {i}")
            } else {
                c.py_str()
            };
            let n = seen.entry(base.clone()).or_insert(0);
            let name = if *n == 0 {
                base.clone()
            } else {
                format!("{base}.{n}")
            };
            *n += 1;
            cell_label(&Cell::Str(name))
        })
        .collect();
    let Some(si) = columns.iter().position(|c| c == "sheet") else {
        return err("study: the meta sheet needs a 'sheet' column");
    };
    let mut out = HashMap::new();
    for r in rows {
        if r.iter().all(Cell::is_na) {
            continue;
        }
        let name = cell_text(&r[si]);
        if out.contains_key(&name) {
            return err(format!(
                "study: the meta sheet declares the sheet {} twice",
                py_str_repr(&name)
            ));
        }
        if !name.is_empty() {
            let row = columns
                .iter()
                .cloned()
                .zip(r.iter().map(|c| Raw::Cell(c.clone())))
                .collect();
            out.insert(name, row);
        }
    }
    Ok(out)
}

type IdTable = HashMap<[String; 5], IdEntry>;

fn id_table(root: &Path) -> Result<Option<IdTable>, InputError> {
    let (given, mapped) = (root.join(IDS_INPUT), root.join(IDS));
    if !crate::vfs::is_file(&given) && !crate::vfs::is_file(&mapped) {
        return Ok(None);
    }
    let again = format!("run phoskintime study map {}", root.display());
    if !(crate::vfs::is_file(&given) && crate::vfs::is_file(&mapped)) {
        return err(format!(
            "{}: {IDS_INPUT} and {IDS} go together; {again}",
            root.display()
        ));
    }
    let keys = read_text_table(&given, "ids")?;
    let mut ids = read_text_table(&mapped, "ids")?;
    if keys.header != KEY {
        return err(format!(
            "study: {IDS_INPUT} has the columns {}, expected {}; {again}",
            super::text::py_list_repr(&keys.header),
            super::text::py_list_repr(&KEY.map(String::from))
        ));
    }
    let rows_ok = ids.col("input_row").is_some_and(|c| {
        ids.rows.len() == keys.rows.len()
            && ids
                .rows
                .iter()
                .enumerate()
                .all(|(i, r)| r[c] == (i + 1).to_string())
    });
    if !rows_ok {
        return err(format!(
            "study: {IDS} is not the output of ptmweave map for {IDS_INPUT}; {again}"
        ));
    }
    ids.header.push("key".into());
    for (r, k) in ids.rows.iter_mut().zip(&keys.rows) {
        r.push(py_json_dumps_strs(k));
    }
    let (_, table) = read_ids(&ids)?;
    let by_json: HashMap<String, &Vec<String>> = keys
        .rows
        .iter()
        .map(|k| (py_json_dumps_strs(k), k))
        .collect();
    Ok(Some(
        table
            .into_iter()
            .map(|(k, e)| {
                let key = by_json[&k];
                (
                    [
                        key[0].clone(),
                        key[1].clone(),
                        key[2].clone(),
                        key[3].clone(),
                        key[4].clone(),
                    ],
                    e,
                )
            })
            .collect(),
    ))
}

fn agree(given: &str, protein: &str, residue: &str, position: &str, ptm: &str) -> bool {
    let Ok(id) = parse_id(given) else { return true };
    let kind = id.ptm();
    let phospho = ptm.is_empty()
        || (ptm_name(&ptm.to_lowercase()) == Some("phospho")) == (kind == Some("phospho"));
    let (res, pos) = id
        .site
        .as_ref()
        .map_or(("", ""), |(r, p, _)| (r.as_str(), p.as_str()));
    protein == id.accession
        && (residue.is_empty() || residue == res)
        && (position.is_empty() || position == pos)
        && phospho
}

/// The id of one row (`_entity`).
#[derive(Debug, Clone)]
pub(super) struct Entity {
    pub(super) label: String,
    pub(super) id: Option<String>,
    pub(super) gene: String,
    pub(super) status: String,
    pub(super) reason: String,
}

fn entity(
    sh: &Sheet,
    row: &[Cell],
    site: bool,
    table: Option<&IdTable>,
    whr: &str,
    seen: &mut BTreeSet<[String; 5]>,
) -> Result<Entity, InputError> {
    let t = |c: &str| sh.get(row, c).map_or(String::new(), cell_text);
    let (mut residue, mut position) = (t("residue").to_uppercase(), t("position"));
    if !t("site").is_empty() {
        let s = t("site");
        let m = site_match(&s);
        if m.is_none() && site && t("ptm_id").is_empty() {
            return err(format!(
                "study: {whr}: site {} is not like S15 or S_15",
                sh.get(row, "site").unwrap().py_repr()
            ));
        }
        (residue, position) = m.map_or((String::new(), String::new()), |(r, p)| {
            (r.to_uppercase(), p)
        });
    }
    if let Some(n) = parse_time_header(&position) {
        if n.fract() == 0.0 {
            position = format!("{n:.0}");
        }
    }
    let (protein, gene, ptm) = (t("protein"), t("gene"), t("ptm"));
    let key: [String; 5] = if site {
        [
            protein.clone(),
            gene.clone(),
            residue.clone(),
            position.clone(),
            ptm.clone(),
        ]
    } else {
        [
            protein.clone(),
            gene.clone(),
            String::new(),
            String::new(),
            String::new(),
        ]
    };
    let mut label = key
        .iter()
        .filter(|k| !k.is_empty())
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let readable = is_accession(&protein).then(|| {
        let lower = ptm.to_lowercase();
        let name = ptm_name(&lower).map_or(lower.clone(), str::to_string);
        if site {
            format!("{protein}-{residue}-{position}-{name}")
        } else {
            protein.clone()
        }
    });
    let given = t("ptm_id");
    let mut gene = gene;
    let cid = if !given.is_empty() {
        if let Some(r) = &readable {
            if !agree(&given, &protein, &residue, &position, &ptm) {
                return err(format!(
                    "study: {whr}: ptm_id {} and the readable columns ({r}) disagree",
                    py_str_repr(&given)
                ));
            }
        }
        label = given.clone();
        given
    } else if let Some(table) = table {
        seen.insert(key.clone());
        let entry = table.get(&key);
        match entry.and_then(|e| e.id.clone()) {
            None => {
                let (status, reason) = entry.map_or(("unknown".to_string(), String::new()), |e| {
                    (e.status.clone(), e.reason.clone().unwrap_or_default())
                });
                return Ok(Entity {
                    label,
                    id: None,
                    gene,
                    status,
                    reason,
                });
            }
            Some(id) => {
                if let Some(g) = entry.unwrap().gene.clone() {
                    gene = g;
                }
                id
            }
        }
    } else if let Some(r) = readable {
        label = r.clone();
        r
    } else if site && is_isoform(&protein) {
        return Ok(Entity {
            label,
            id: None,
            gene,
            status: "isoform".into(),
            reason: "site on a numbered isoform".into(),
        });
    } else {
        let what = if protein.is_empty() {
            "the row".to_string()
        } else {
            protein.clone()
        };
        return err(format!(
            "study: {whr}: {} is not a UniProt accession and the study has no {IDS}; run `phoskintime study map` \
             (KinOpt does not resolve gene symbols)",
            py_str_repr(&what)
        ));
    };
    let is_site = parse_id(&cid)
        .map_err(|e| InputError(format!("study: {whr}: {}", e.0)))?
        .site
        .is_some();
    if is_site != site {
        let k = |b: bool| if b { "site" } else { "protein" };
        return err(format!(
            "study: {whr}: {} is a {} id in a {} sheet",
            py_str_repr(&cid),
            k(is_site),
            k(site)
        ));
    }
    Ok(Entity {
        label,
        id: Some(cid),
        gene,
        status: "ok".into(),
        reason: String::new(),
    })
}

/// `_SITE`: `^([A-Za-z])_?([0-9]+)$`.
fn site_match(s: &str) -> Option<(String, String)> {
    let b = s.as_bytes();
    if b.len() < 2 || !b[0].is_ascii_alphabetic() {
        return None;
    }
    let rest = if b[1] == b'_' { &s[2..] } else { &s[1..] };
    (!rest.is_empty() && rest.bytes().all(|c| c.is_ascii_digit()))
        .then(|| (s[..1].to_string(), rest.to_string()))
}

fn wanted(v: &toml::Value) -> Vec<Cell> {
    match v {
        toml::Value::Array(a) => a.iter().map(toml_cell).collect(),
        other => vec![toml_cell(other)],
    }
}

/// `_filter`: the rows whose columns have the wanted values.
pub(super) fn filter_rows(
    columns: &[String],
    rows: &[usize],
    cell: &dyn Fn(usize, usize) -> Cell,
    filter: &Table,
    sheet: &str,
) -> Result<Vec<usize>, InputError> {
    let mut keep = rows.to_vec();
    for (column, want) in filter {
        let c = cell_label(&Cell::Str(column.clone()));
        let Some(ci) = columns.iter().position(|x| *x == c) else {
            return err(format!(
                "study: [[observables]] where names the column {}, which sheet {} does not have",
                py_str_repr(column),
                py_str_repr(sheet)
            ));
        };
        let name = |v: &Cell| -> String {
            if c == "ptm" {
                let l = cell_text(v).to_lowercase();
                ptm_name(&l).map_or(l, str::to_string)
            } else {
                cell_text(v)
            }
        };
        let w: Vec<String> = wanted(want).iter().map(name).collect();
        keep.retain(|&r| w.contains(&name(&cell(r, ci))));
    }
    Ok(keep)
}

/// One row of a layer: the entity and its values (linear fold changes).
#[derive(Debug, Clone)]
pub(super) struct LayerRow {
    pub(super) e: Entity,
    pub(super) condition: String,
    pub(super) replicate: String,
    pub(super) state: String,
    pub(super) values: Vec<f64>,
}

fn exp2_rows(x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|r| r.iter().map(|v| v.exp2()).collect())
        .collect()
}

/// `_fold_changes`: linear fold changes of every row, and which rows have a non-zero value at their baseline.
pub(super) fn fold_changes(
    x: &[Vec<f64>],
    times: &[f64],
    decl: &Declaration,
    sheet: &str,
) -> Result<(Vec<Vec<f64>>, Vec<bool>), InputError> {
    let mut out = if decl.value_type.starts_with("log2") {
        exp2_rows(x)
    } else {
        x.to_vec()
    };
    let mut usable = vec![true; x.len()];
    if decl.value_type.ends_with("intensity") {
        let at: Vec<usize> = match &decl.baseline {
            Some(DeclValue::Text(_)) => out
                .iter()
                .map(|r| r.iter().position(|v| v.is_finite()).unwrap_or(0))
                .collect(),
            Some(DeclValue::Number(b)) => {
                let hit = times
                    .iter()
                    .position(|t| (t - b).abs() <= 1e-8 + 1e-5 * b.abs());
                let Some(hit) = hit else {
                    return err(format!(
                        "study: sheet {}: the baseline {} is not one of its times",
                        py_str_repr(sheet),
                        fmt_g(*b)
                    ));
                };
                vec![hit; out.len()]
            }
            None => unreachable!("refused by the declaration"),
        };
        for (i, r) in out.iter_mut().enumerate() {
            let base = r[at[i]];
            usable[i] = base.is_finite() && base != 0.0;
            if usable[i] {
                r.iter_mut().for_each(|v| *v /= base);
            }
        }
    }
    let used = || {
        out.iter()
            .zip(&usable)
            .filter(|(_, u)| **u)
            .flat_map(|(r, _)| r.iter())
    };
    if used().any(|v| *v < 0.0) {
        return err(format!(
            "study: sheet {}: value_type {} cannot have negative values; log2 fold changes are log2_fc",
            py_str_repr(sheet),
            decl.value_type
        ));
    }
    if used().any(|v| v.is_infinite()) {
        return err(format!(
            "study: sheet {}: value_type {} overflows; are the values on a log2 scale?",
            py_str_repr(sheet),
            decl.value_type
        ));
    }
    Ok((out, usable))
}

/// A layer read: its rows, times in minutes, rows with a baseline value, and (bundles) the record and files.
pub(super) struct LayerRead {
    pub(super) source_label: String,
    pub(super) decl: Declaration,
    pub(super) rows: Vec<LayerRow>,
    pub(super) minutes: Vec<f64>,
    pub(super) usable: Vec<bool>,
    pub(super) bundle_record: Option<Value>,
}

#[allow(clippy::too_many_arguments)]
fn layer(
    book: &mut calamine::Sheets<std::io::Cursor<Vec<u8>>>,
    name: &str,
    filter: &Table,
    site: bool,
    decl: Declaration,
    table: Option<&IdTable>,
    seen: &mut BTreeSet<[String; 5]>,
) -> Result<LayerRead, InputError> {
    let mut sh = sheet(book, name)?;
    let q = py_str_repr(name);
    if !sh.columns.iter().any(|c| c == "protein" || c == "ptm_id") {
        let first = sh.columns[0].clone();
        sh.columns
            .iter_mut()
            .filter(|c| **c == first)
            .for_each(|c| *c = "protein".into());
    }
    let mut names = BTreeSet::new();
    if let Some(dup) = sh.columns.iter().find(|c| !names.insert(c.as_str())) {
        return err(format!(
            "study: sheet {q} has the column {} twice",
            py_str_repr(dup)
        ));
    }
    if sh.col("site").is_some() && (sh.col("residue").is_some() || sh.col("position").is_some()) {
        return err(format!(
            "study: sheet {q}: give a site as 'site' or as 'residue' and 'position', not both"
        ));
    }
    let headers: Vec<String> = sh
        .columns
        .iter()
        .filter(|c| !is_id_column(c))
        .cloned()
        .collect();
    let other: Vec<String> = headers
        .iter()
        .filter(|c| parse_time_header(c).is_none())
        .cloned()
        .collect();
    let mut times: Vec<String> = headers
        .iter()
        .filter(|c| !other.contains(c))
        .cloned()
        .collect();
    times.sort_by(|a, b| {
        parse_time_header(a)
            .unwrap()
            .total_cmp(&parse_time_header(b).unwrap())
    });
    let all: Vec<String> = times.iter().chain(&other).cloned().collect();
    let labels = time_columns(&all, &format!("study: sheet {q}")).map_err(InputError)?;
    if !other.is_empty() {
        return err(format!(
            "study: sheet {q}: the columns {} are neither id columns nor times",
            super::text::py_list_repr(&other)
        ));
    }
    let all_rows: Vec<usize> = (0..sh.rows.len()).collect();
    let keep = filter_rows(
        &sh.columns,
        &all_rows,
        &|r, c| sh.rows[r][c].clone(),
        filter,
        name,
    )?;
    let mut rows = Vec::new();
    for &r in &keep {
        let whr = format!("sheet {q} row {}", sh.row_no[r]);
        let e = entity(&sh, &sh.rows[r], site, table, &whr, seen)?;
        let t = |c: &str| sh.get(&sh.rows[r], c).map_or(String::new(), cell_text);
        let condition = t("condition");
        rows.push(LayerRow {
            e,
            condition: if condition.is_empty() {
                DEFAULT_CONDITION.into()
            } else {
                condition
            },
            replicate: t("replicate"),
            state: t("state"),
            values: Vec::new(),
        });
    }
    let mut labels_of: BTreeMap<&String, BTreeSet<&String>> = BTreeMap::new();
    for row in &rows {
        if let Some(id) = &row.e.id {
            if row.e.label != *id {
                labels_of.entry(id).or_default().insert(&row.e.label);
            }
        }
    }
    if let Some((cid, ls)) = labels_of.iter().find(|(_, l)| l.len() > 1) {
        return err(format!(
            "study: sheet {q}: {} are the same entity, {cid}; keep one, or give them as replicates of one entity",
            ls.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
        ));
    }
    let cols: Vec<usize> = labels.iter().map(|l| sh.col(l).unwrap()).collect();
    let mut raw = Vec::with_capacity(keep.len());
    for &r in &keep {
        let cells: Vec<&Cell> = cols.iter().map(|&c| &sh.rows[r][c]).collect();
        let vals: Vec<f64> = cells.iter().map(|c| c.to_numeric()).collect();
        if let Some(j) =
            (0..cells.len()).find(|&j| !cell_text(cells[j]).is_empty() && vals[j].is_nan())
        {
            return err(format!(
                "study: sheet {q} row {}: {} is not a number",
                sh.row_no[r],
                cells[j].py_repr()
            ));
        }
        raw.push(vals);
    }
    let sheet_times: Vec<f64> = labels
        .iter()
        .map(|c| parse_time_header(c).unwrap())
        .collect();
    let (values, usable) = fold_changes(&raw, &sheet_times, &decl, name)?;
    let factor = unit_factor(&decl.time_unit).map_err(InputError)?;
    let minutes = sheet_times.iter().map(|t| t * factor).collect();
    for (row, v) in rows.iter_mut().zip(values) {
        row.values = v;
    }
    Ok(LayerRead {
        source_label: name.to_string(),
        decl,
        rows,
        minutes,
        usable,
        bundle_record: None,
    })
}

/// One series: its entity key, the entity and the values.
type Series1 = (String, Entity, Vec<f64>);

/// One series per entity (`_one_series`): the mean over its replicates, in the sheet's order.
fn one_series(rows: &[LayerRow], sheet: &str) -> Result<Vec<Series1>, InputError> {
    let q = py_str_repr(sheet);
    let ok: Vec<&LayerRow> = rows.iter().filter(|r| r.e.id.is_some()).collect();
    let mut states: BTreeMap<&String, BTreeSet<&String>> = BTreeMap::new();
    for r in &ok {
        states
            .entry(r.e.id.as_ref().unwrap())
            .or_default()
            .insert(&r.state);
    }
    if let Some((id, _)) = states.iter().find(|(_, s)| s.len() > 1) {
        return err(format!(
            "study: sheet {q}: {id} has several states; KinOpt fits one series per entity (select one with \
             [[observables]] where)"
        ));
    }
    let mut pairs = BTreeSet::new();
    for r in &ok {
        if !pairs.insert((r.e.id.as_ref().unwrap(), &r.replicate)) {
            return err(format!(
                "study: sheet {q}: {} has several rows with the same condition and replicate; give a replicate column",
                r.e.id.as_ref().unwrap()
            ));
        }
    }
    if ok.iter().any(|r| !r.replicate.is_empty()) && ok.iter().any(|r| r.replicate.is_empty()) {
        return err(format!(
            "study: sheet {q}: some rows have a replicate and some do not"
        ));
    }
    let entity_of = |r: &LayerRow| r.e.id.clone().unwrap_or_else(|| r.e.label.clone());
    let mut order: Vec<String> = Vec::new();
    let mut members: HashMap<String, Vec<usize>> = HashMap::new();
    let mut codes = Vec::with_capacity(rows.len());
    for (i, r) in rows.iter().enumerate() {
        let k = entity_of(r);
        if !members.contains_key(&k) {
            order.push(k.clone());
        }
        members.entry(k.clone()).or_default().push(i);
        codes.push(order.iter().position(|o| *o == k).unwrap());
    }
    // pandas 3.1 averages with np.add.reduceat when the groups are contiguous and the block has no NaN, else with
    // the Kahan sum of its Cython kernel.
    let monotonic = codes.windows(2).all(|w| w[0] <= w[1]);
    let no_nan = rows.iter().all(|r| r.values.iter().all(|v| !v.is_nan()));
    let t = rows.first().map_or(0, |r| r.values.len());
    Ok(order
        .iter()
        .map(|k| {
            let idx = &members[k];
            let first = &rows[idx[0]];
            let mean = (0..t)
                .map(|j| {
                    let col: Vec<f64> = idx.iter().map(|&i| rows[i].values[j]).collect();
                    if monotonic && no_nan {
                        np_sum(&col) / col.len() as f64
                    } else {
                        kahan_mean(&col)
                    }
                })
                .collect();
            (k.clone(), first.e.clone(), mean)
        })
        .collect())
}

fn network(root: &Path, st: &Table) -> Result<(PathBuf, Value), InputError> {
    let value = st
        .get("network")
        .cloned()
        .unwrap_or_else(|| toml::Value::String("network".into()));
    if py_toml_str(&value).trim().to_lowercase() == "none"
        || (!st.contains_key("network") && !crate::vfs::is_dir(&root.join("network")))
    {
        return err("study: it has no network; KinOpt needs the kinases of each site (a ptmweave network folder)");
    }
    let folder = inside(root, &value, "network")?;
    let path = folder.join(NETWORK_REFERENCE);
    let mut reference = Value::Object(Map::new());
    if crate::vfs::is_file(&path) {
        let text = crate::vfs::read_to_string(&path)
            .map_err(|e| InputError(format!("study: cannot read {}: {e}", path.display())))?;
        reference = serde_json::from_str(&text)
            .map_err(|e| InputError(format!("study: cannot read {}: {e}", path.display())))?;
    }
    let build = st
        .get("network_build")
        .map(py_toml_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            reference
                .get("build")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        });
    if !["parquet", "csv"]
        .iter()
        .any(|ext| crate::vfs::is_file(&folder.join(format!("edges.{ext}"))))
    {
        let how = match build {
            Some(b) => format!("build it in {} with: {b}", root.display()),
            None => "and the study gives no command to build it".into(),
        };
        return err(format!(
            "study: the network's tables are not in {}; {how} (KinOpt never runs this command)",
            folder.display()
        ));
    }
    let mut changed = Vec::new();
    if let Some(Value::Object(files)) = reference.get("files_sha256") {
        for (n, h) in files {
            let p = folder.join(n);
            if !crate::vfs::is_file(&p) || Some(sha256(&p)?.as_str()) != h.as_str() {
                changed.push(n.clone());
            }
        }
    }
    if !changed.is_empty() {
        changed.sort();
        return err(format!(
            "study: {} in {} differ from {NETWORK_REFERENCE}",
            changed.join(", "),
            folder.display()
        ));
    }
    let rel = folder.strip_prefix(root).unwrap();
    let rel = rel
        .components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/");
    let storage = st
        .get("network_storage")
        .map_or(json!("copy"), super::drive::toml_to_json);
    Ok((
        folder,
        json!({"folder": if rel.is_empty() { ".".to_string() } else { rel }, "storage": storage}),
    ))
}

/// What `read_study` returns: the tables a run reads (`input1`, `ids` as KinOpt writes them) and the record.
pub struct Study {
    pub folder: PathBuf,
    pub input1: TextTable,
    pub ids: TextTable,
    pub network: PathBuf,
    pub record: Map<String, Value>,
    /// The kinase drive declared by the mechanism file.
    pub drive: Option<Drive>,
    /// Rows and columns left out, for the warnings: `(code, message)`.
    pub events: Vec<(&'static str, String)>,
}

fn opt_text(v: &Option<String>) -> String {
    v.clone().unwrap_or_default()
}

/// `read_study`.
pub fn read_study(folder: &Path, condition: Option<&str>) -> Result<Study, InputError> {
    let mut root = resolve(&expand_user(folder));
    if crate::vfs::is_file(&root) {
        root = root.parent().unwrap().to_path_buf();
    }
    let config = root.join("config.toml");
    if !crate::vfs::is_file(&config) {
        return err(format!(
            "study: {} is not a study folder (no config.toml)",
            root.display()
        ));
    }
    let Some(toml::Value::Table(st)) = read_toml(&config)?.get("study").cloned() else {
        return err(format!(
            "study: {} has no [study] table (`phoskintime study init` writes one)",
            config.display()
        ));
    };
    let (sources, mechanism) = sources(&root, &st)?;
    let data = match st.get("data") {
        Some(v) => inside(&root, v, "data")?,
        None => root.join("data.xlsx"),
    };
    if !crate::vfs::is_file(&data)
        && (sources.iter().any(|s| s.bundle.is_none()) || st.contains_key("data"))
    {
        return err(format!("study: {} has no data.xlsx", root.display()));
    }
    let (network, network_record) = network(&root, &st)?;
    let table = id_table(&root)?;
    let declared: HashMap<String, HashMap<String, Raw>> = match st.get("sources") {
        Some(toml::Value::Table(t)) => t
            .iter()
            .map(|(k, v)| {
                let m = v.as_table().map_or_else(HashMap::new, |t| {
                    t.iter()
                        .map(|(k, v)| (k.clone(), Raw::Toml(v.clone())))
                        .collect()
                });
                (k.clone(), m)
            })
            .collect(),
        _ => HashMap::new(),
    };
    let none = HashMap::new();
    let mut layers: HashMap<&'static str, LayerRead> = HashMap::new();
    let mut seen: BTreeMap<String, BTreeSet<[String; 5]>> = BTreeMap::new();
    let mut bundle_files: Vec<PathBuf> = Vec::new();
    let mut book = if crate::vfs::is_file(&data) {
        Some(
            crate::vfs::open_workbook(&data)
                .map_err(|e| InputError(format!("study: cannot read {}: {e}", data.display())))?,
        )
    } else {
        None
    };
    let sheet_names: Vec<String> = book.as_ref().map_or_else(Vec::new, |b| b.sheet_names());
    for s in &sources {
        let Some(value) = &s.bundle else { continue };
        if sheet_names.iter().any(|n| n == s.layer) {
            return err(format!(
                "study: layer '{}': bundle {} and a sheet '{}' in {}; one source per layer (rename or remove the sheet)",
                s.layer,
                py_toml_repr(value),
                s.layer,
                data.file_name().unwrap().to_string_lossy()
            ));
        }
        let folder = bundle_folder(&root, value, s.layer)?;
        let site = LAYERS.iter().find(|(l, _)| *l == s.layer).unwrap().1;
        let vs = py_toml_str(value);
        let (read, files) = super::bundle::bundle_layer(
            &folder,
            &vs,
            site,
            &s.filter,
            declared.get(&vs).unwrap_or(&none),
        )?;
        bundle_files.extend(files);
        layers.insert(s.layer, read);
    }
    let meta = match book.as_mut() {
        Some(b) => meta(b)?,
        None => HashMap::new(),
    };
    for s in &sources {
        if s.bundle.is_some() {
            continue;
        }
        if !sheet_names.contains(&s.sheet) {
            if s.named {
                return err(format!(
                    "study: {} has no sheet {}, which feeds the layer '{}'",
                    data.file_name().unwrap().to_string_lossy(),
                    py_str_repr(&s.sheet),
                    s.layer
                ));
            }
            continue;
        }
        let decl = declaration(
            &format!("sheet {}", py_str_repr(&s.sheet)),
            meta.get(&s.sheet).unwrap_or(&none),
            declared.get(&s.sheet).unwrap_or(&none),
            "the meta sheet",
        )?;
        let site = LAYERS.iter().find(|(l, _)| *l == s.layer).unwrap().1;
        let seen_sheet = seen.entry(s.sheet.clone()).or_default();
        let read = layer(
            book.as_mut().unwrap(),
            &s.sheet,
            &s.filter,
            site,
            decl,
            table.as_ref(),
            seen_sheet,
        )?;
        layers.insert(s.layer, read);
    }
    let order: Vec<&Source> = sources
        .iter()
        .filter(|s| layers.contains_key(s.layer))
        .collect();
    if let Some(table) = &table {
        check_entities(&root, table, &seen)?;
    }
    if !layers.contains_key("phospho") {
        return err("study: no phospho sheet; KinOpt fits phosphorylation sites");
    }
    let conditions: Vec<String> = order
        .iter()
        .flat_map(|s| layers[s.layer].rows.iter().map(|r| r.condition.clone()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let condition = match condition {
        Some(c) => c.to_string(),
        None => {
            if conditions.len() > 1 {
                return err(format!(
                    "study: the data have several conditions ({}); choose one with --condition",
                    conditions.join(", ")
                ));
            }
            conditions
                .first()
                .cloned()
                .unwrap_or_else(|| DEFAULT_CONDITION.into())
        }
    };
    let mut events = Vec::new();
    let mut parts: Vec<(Vec<Series1>, Vec<f64>)> = Vec::new();
    let mut record_layers = Map::new();
    let mut times_of: Vec<(String, Vec<f64>)> = Vec::new();
    for s in &order {
        let l = &layers[s.layer];
        let sheet = &l.source_label;
        let chosen: Vec<bool> = l.rows.iter().map(|r| r.condition == condition).collect();
        if !chosen.iter().any(|c| *c) {
            let have: BTreeSet<&String> = l.rows.iter().map(|r| &r.condition).collect();
            let have = if have.is_empty() {
                "no rows".to_string()
            } else {
                have.into_iter().cloned().collect::<Vec<_>>().join(", ")
            };
            return err(format!(
                "study: sheet {} has no rows of the condition {} (it has {have})",
                py_str_repr(sheet),
                py_str_repr(&condition)
            ));
        }
        let lost: Vec<String> = l
            .rows
            .iter()
            .enumerate()
            .filter(|(i, r)| chosen[*i] && !l.usable[*i] && r.e.id.is_some())
            .map(|(_, r)| {
                [r.e.id.clone().unwrap(), r.replicate.clone()]
                    .into_iter()
                    .filter(|x| !x.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        let rows: Vec<LayerRow> = l
            .rows
            .iter()
            .enumerate()
            .filter(|(i, _)| chosen[*i] && l.usable[*i])
            .map(|(_, r)| r.clone())
            .collect();
        let keep_t: Vec<usize> = (0..l.minutes.len())
            .filter(|&j| rows.iter().any(|r| !r.values[j].is_nan()))
            .collect();
        for (j, &m) in l.minutes.iter().enumerate() {
            if !keep_t.contains(&j) {
                events.push((
                    "time_not_used",
                    format!(
                        "study: {}: the time {} min has no value in the condition {}; it is not one of its times",
                        sheet,
                        fmt_g(m),
                        py_str_repr(&condition)
                    ),
                ));
            }
        }
        let minutes: Vec<f64> = keep_t.iter().map(|&j| l.minutes[j]).collect();
        let rows: Vec<LayerRow> = rows
            .into_iter()
            .map(|mut r| {
                r.values = keep_t.iter().map(|&j| r.values[j]).collect();
                r
            })
            .collect();
        let part = one_series(&rows, sheet)?;
        let n_rows = chosen.iter().filter(|c| **c).count();
        if part.len() < rows.len() {
            events.push((
                "replicates_averaged",
                format!(
                    "study: {sheet}: {} rows averaged into {} series (mean of the linear fold changes)",
                    rows.len(),
                    part.len()
                ),
            ));
        }
        for x in &lost {
            events.push((
                "series_without_baseline",
                format!(
                    "Study sheet {}: {x} has no value at the baseline; left out",
                    py_str_repr(sheet)
                ),
            ));
        }
        let replicates: BTreeSet<&String> = rows
            .iter()
            .map(|r| &r.replicate)
            .filter(|r| !r.is_empty())
            .collect();
        let mut rec = Map::new();
        match &l.bundle_record {
            Some(b) => {
                rec.insert("sheet".into(), Value::Null);
                rec.insert("bundle".into(), b.clone());
            }
            None => {
                rec.insert("sheet".into(), json!(sheet));
            }
        }
        rec.extend(l.decl.to_json());
        rec.insert("times_min".into(), json!(minutes));
        rec.insert("rows".into(), json!(n_rows));
        rec.insert("entities".into(), json!(part.len()));
        rec.insert("replicates".into(), json!(replicates));
        rec.insert("series_without_baseline".into(), json!(lost));
        record_layers.insert(s.layer.into(), Value::Object(rec));
        if let Some(slot) = times_of.iter_mut().find(|(n, _)| n == sheet) {
            slot.1 = minutes.clone();
        } else {
            times_of.push((sheet.clone(), minutes.clone()));
        }
        parts.push((part, minutes));
    }
    let (first, grid) = times_of[0].clone();
    for (sheet, t) in &times_of[1..] {
        let close = t.len() == grid.len()
            && t.iter()
                .zip(&grid)
                .all(|(a, b)| (a - b).abs() <= 1e-12 + 1e-9 * b.abs());
        if !close {
            let show = |ts: &[f64]| ts.iter().map(|x| fmt_g(*x)).collect::<Vec<_>>().join(", ");
            return err(format!(
                "study: the times differ: sheet {} has {} min and sheet {} has {} min. KinOpt fits both together on \
                 one set of times and does not interpolate; give both sheets the same times, or run KinOpt with \
                 separate files",
                py_str_repr(&first),
                show(&grid),
                py_str_repr(sheet),
                show(t)
            ));
        }
    }
    let phospho = &layers["phospho"].decl;
    let reference = match &phospho.baseline {
        None | Some(DeclValue::Text(_)) => grid[0],
        Some(DeclValue::Number(b)) => b * unit_factor(&phospho.time_unit).map_err(InputError)?,
    };
    let drive = match &mechanism {
        Some(m) => find_drive(read_toml(m)?.get("inputs"), reference)?,
        None => None,
    };
    let mut header = vec!["entity".to_string()];
    header.extend(grid.iter().map(|t| format_time(*t)));
    let mut input1 = TextTable {
        header,
        rows: Vec::new(),
    };
    let mut ids = TextTable {
        header: [
            "entity",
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
        ]
        .map(String::from)
        .to_vec(),
        rows: Vec::new(),
    };
    for (part, _) in &parts {
        for (entity, e, values) in part {
            let mut row = vec![entity.clone()];
            row.extend(values.iter().map(|v| {
                if v.is_nan() {
                    String::new()
                } else {
                    crate::config::py_float(*v)
                }
            }));
            input1.rows.push(row);
            let parsed = e.id.as_ref().map(|i| parse_id(i)).transpose()?;
            let (acc, res, pos, ptm) = match &parsed {
                None => (String::new(), String::new(), String::new(), String::new()),
                Some(p) => {
                    let (r, po, pt) = p.site.clone().unwrap_or_default();
                    (p.accession.clone(), r, po, pt)
                }
            };
            ids.rows.push(vec![
                entity.clone(),
                (ids.rows.len() + 1).to_string(),
                e.label.clone(),
                opt_text(&e.id),
                acc,
                e.gene.clone(),
                res,
                pos,
                ptm,
                e.status.clone(),
                e.reason.clone(),
            ]);
        }
    }
    let mut files = vec![config.clone()];
    if crate::vfs::is_file(&data) {
        files.push(data.clone());
    }
    files.extend(bundle_files);
    if let Some(m) = &mechanism {
        files.push(m.clone());
    }
    if table.is_some() {
        files.push(root.join(IDS_INPUT));
        files.push(root.join(IDS));
    }
    let settings = root.join(SETTINGS_FILE);
    if crate::vfs::is_file(&settings) {
        files.push(settings.clone());
    }
    // in KinOpt's order (config, data, bundle files, mechanism, ids, settings), not sorted (rule 4)
    let mut files_sha = Map::new();
    for p in &files {
        let rel = p.strip_prefix(&root).unwrap_or(p);
        let rel = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().to_string())
            .collect::<Vec<_>>()
            .join("/");
        files_sha.insert(rel, Value::String(sha256(p)?));
    }
    let name = st
        .get("name")
        .map(py_toml_str)
        .filter(|n| !n.is_empty() && st.get("name").is_some_and(truthy_toml));
    let name = name.unwrap_or_else(|| {
        root.file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_default()
    });
    let mut record = Map::new();
    record.insert("name".into(), json!(name));
    record.insert("folder".into(), json!(root.display().to_string()));
    record.insert("condition".into(), json!(condition));
    record.insert("conditions".into(), json!(conditions));
    record.insert("layers".into(), Value::Object(record_layers));
    record.insert(
        "replicates".into(),
        json!("mean of the linear fold changes"),
    );
    record.insert(
        "ids_from".into(),
        json!(if table.is_some() {
            format!("ptm_id, then {IDS}")
        } else {
            "ptm_id, then the accession in protein".into()
        }),
    );
    record.insert(
        "kinase_drive".into(),
        drive.as_ref().map_or(Value::Null, Drive::to_json),
    );
    record.insert("network".into(), network_record);
    record.insert("files_sha256".into(), json!(files_sha));
    record.insert(
        "settings_file".into(),
        if crate::vfs::is_file(&settings) {
            json!(settings.display().to_string())
        } else {
            Value::Null
        },
    );
    Ok(Study {
        folder: root,
        input1,
        ids,
        network,
        record,
        drive,
        events,
    })
}

fn truthy_toml(v: &toml::Value) -> bool {
    match v {
        toml::Value::String(s) => !s.is_empty(),
        toml::Value::Integer(i) => *i != 0,
        toml::Value::Float(f) => *f != 0.0,
        toml::Value::Boolean(b) => *b,
        toml::Value::Array(a) => !a.is_empty(),
        toml::Value::Table(t) => !t.is_empty(),
        toml::Value::Datetime(_) => true,
    }
}

fn expand_user(p: &Path) -> PathBuf {
    match p.strip_prefix("~") {
        Ok(rest) => std::env::var_os("HOME")
            .map_or_else(|| p.to_path_buf(), |h| PathBuf::from(h).join(rest)),
        Err(_) => p.to_path_buf(),
    }
}

fn check_entities(
    root: &Path,
    table: &IdTable,
    seen: &BTreeMap<String, BTreeSet<[String; 5]>>,
) -> Result<(), InputError> {
    let want: BTreeSet<&[String; 5]> = seen.values().flatten().collect();
    let have: BTreeSet<&[String; 5]> = table.keys().collect();
    let new: Vec<&&[String; 5]> = want.difference(&have).collect();
    let gone: Vec<&&[String; 5]> = have
        .difference(&want)
        .filter(|k| k[2..].iter().any(|x| !x.is_empty()))
        .collect();
    if !new.is_empty() || !gone.is_empty() {
        let e = new.first().or(gone.first()).unwrap();
        let tuple = format!(
            "({})",
            e.iter()
                .map(|s| py_str_repr(s))
                .collect::<Vec<_>>()
                .join(", ")
        );
        return err(format!(
            "{} does not list the data's entities ({} new, {} gone, e.g. {tuple}); run phoskintime study map {}",
            root.join(IDS_INPUT).display(),
            new.len(),
            gone.len(),
            root.display()
        ));
    }
    Ok(())
}

fn bundle_folder(root: &Path, value: &toml::Value, layer: &str) -> Result<PathBuf, InputError> {
    let path = resolve(&root.join(py_toml_str(value)));
    if !path.starts_with(root) {
        return err(format!(
            "study: [[observables]] {layer} bundle = {} points outside the study folder",
            py_toml_repr(value)
        ));
    }
    if !crate::vfs::is_dir(&path) {
        return err(format!(
            "study: [[observables]] {layer} bundle = {}: {} not found",
            py_toml_repr(value),
            path.display()
        ));
    }
    Ok(path)
}
