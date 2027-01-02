//! A PhosKinTime study folder as the one input of a run (TFOpt `processing/study.py`): `data.xlsx` (sheets mrna,
//! protein, phospho and meta), `network/`, optional `ids_input.csv` + `ids.csv`, `config.toml` (`[study]`) and
//! `mechanism.toml` (`[[observables]]`). Replicates are averaged after each is converted to linear fold changes; a
//! series without a value at each time of its layer is left out and listed (or filled with `fill_gaps`).
use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use calamine::{Data, Reader};
use serde_json::{json, Value};

use super::ids::{is_accession, is_numbered_isoform, parse_id, read_text_csv, STATUSES};
use super::network::{read_network, sha256, Network};
use super::prepare::{
    assemble, fill_series, value_type_name, Entity, Gap, Prepared, Row, Unresolved, INCOMPLETE,
    NA_STRINGS, NO_REFERENCE,
};
use super::py::{fmt_g, isclose, repr_floats, repr_str, repr_tuple, Val};
use super::timecols::{format_time, parse_time_header, time_columns, to_minutes, unit_name};
use crate::warning::Warning;

mod bundle;

const DATA: &str = "data.xlsx";
const NETWORK: &str = "network";
const MECHANISM: &str = "mechanism.toml";
const CONFIG: &str = "config.toml";
/// The study's entity table, the input of `ptmweave map` (`IDS_INPUT`).
pub const IDS_INPUT: &str = "ids_input.csv";
/// `ptmweave map`'s answer for it (`IDS`).
pub const IDS: &str = "ids.csv";
const SETTINGS: &str = "tfopt.toml";
const REFERENCE: &str = "network_reference.json";
/// The columns of `IDS_INPUT`.
pub const IDS_COLUMNS: [&str; 5] = ["protein", "gene", "residue", "position", "ptm"];
/// Layers of a study, whether their rows are sites, and the model's table they go to.
const LAYERS: [(&str, bool, &str); 3] = [
    ("mrna", false, "input3"),
    ("protein", false, "input1"),
    ("phospho", true, "input1"),
];
const RESERVED: [&str; 2] = ["meta", "conditions"];
const ID_COLUMNS: [&str; 11] = [
    "protein",
    "gene",
    "residue",
    "position",
    "site",
    "ptm",
    "ptm_id",
    "condition",
    "replicate",
    "state",
    "sd",
];
const PHOSPHO: [&str; 5] = ["phospho", "phosphorylation", "p", "ph", "phosphorylated"];
const DECLARED: [&str; 3] = ["time_unit", "value_type", "baseline"];

fn site_layer(layer: &str) -> bool {
    LAYERS.iter().find(|l| l.0 == layer).unwrap().1
}
fn table_of(layer: &str) -> &'static str {
    LAYERS.iter().find(|l| l.0 == layer).unwrap().2
}

/// `_ptm`: the ptm of a cell, its phospho spellings as `phospho`.
fn ptm(v: &Val) -> String {
    let t = v.clean().to_lowercase();
    if PHOSPHO.contains(&t.as_str()) {
        "phospho".into()
    } else {
        t
    }
}

fn toml_file(path: &Path) -> Result<toml::Table, String> {
    let text = crate::vfs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    text.parse::<toml::Table>()
        .map_err(|e| format!("{}: {}", path.display(), e.message()))
}

/// `Path.resolve()`: symlinks followed where the path exists, else made absolute and normalised.
fn resolve_path(p: &Path) -> PathBuf {
    if let Ok(c) = crate::vfs::canonicalize(p) {
        return c;
    }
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
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn inside(root: &Path, value: &toml::Value, what: &str) -> Result<PathBuf, String> {
    let v = Val::from_toml(value);
    let path = resolve_path(&root.join(v.py_str()));
    if !path.starts_with(root) {
        return Err(format!(
            "[study] {what} = {} points outside the study folder",
            v.py_repr()
        ));
    }
    if !crate::vfs::exists(&path) {
        return Err(format!(
            "[study] {what} = {}: {} not found",
            v.py_repr(),
            path.display()
        ));
    }
    Ok(path)
}

/// `study_root`: the study folder of a path (the folder, or its config.toml).
pub fn study_root(path: &Path) -> Result<PathBuf, String> {
    let mut root = resolve_path(path);
    if crate::vfs::is_file(&root) {
        root.pop();
    }
    if !crate::vfs::is_dir(&root) {
        return Err(format!("study folder {} not found", root.display()));
    }
    Ok(root)
}

/// A sheet as pandas reads it (`read_excel(header=None, dtype=object)` with openpyxl): from cell A1, numbers that are
/// whole as int, pandas' NA strings and empty cells as missing.
type Grid = Vec<Vec<Val>>;

fn cell(d: &Data) -> Val {
    match d {
        Data::Empty | Data::Error(_) => Val::None,
        Data::String(s) => {
            if NA_STRINGS.contains(&s.as_str()) {
                Val::None
            } else {
                Val::Str(s.clone())
            }
        }
        Data::Int(i) => Val::Int(*i),
        Data::Float(f) => {
            if f.is_finite() && f.fract() == 0.0 && f.abs() < 9.2e18 {
                Val::Int(*f as i64)
            } else {
                Val::Float(*f)
            }
        }
        Data::Bool(b) => Val::Bool(*b),
        Data::DateTime(dt) => Val::Str(dt.to_string()),
        Data::DateTimeIso(s) | Data::DurationIso(s) => Val::Str(s.clone()),
    }
}

/// A sheet read by `_sheet`: lower-cased id columns, the rows with a value and their row numbers.
struct Frame {
    columns: Vec<String>,
    /// (row number in the sheet, counted from 1; cells).
    rows: Vec<(usize, Vec<Val>)>,
}

impl Frame {
    fn col(&self, name: &str) -> Option<usize> {
        self.columns.iter().position(|c| c == name)
    }
}

/// A source of a layer.
#[derive(Debug, Clone)]
enum Source {
    Sheet {
        sheet: String,
        filter: Vec<(String, toml::Value)>,
    },
    /// A ptmcurve bundle (`[[observables]] bundle = "<folder>"`): its name as given, its folder.
    Bundle {
        bundle: String,
        path: PathBuf,
        filter: Vec<(String, toml::Value)>,
    },
}

impl Source {
    /// The label of the layer's source in messages.
    fn label(&self, l: &Layout) -> String {
        match self {
            Source::Sheet { sheet, .. } => {
                format!("{} sheet {}", file_name(&l.data), repr_str(sheet))
            }
            Source::Bundle { bundle, .. } => format!("ptmcurve bundle {bundle}"),
        }
    }
}

struct Layout {
    root: PathBuf,
    name: String,
    study: toml::Table,
    data: PathBuf,
    sheet_names: Vec<String>,
    book: HashMap<String, Grid>,
    config: Option<PathBuf>,
    mechanism: Option<PathBuf>,
    layers: Vec<(String, Source)>,
    declared: toml::Table,
    network: PathBuf,
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn layout(root: &Path) -> Result<Layout, String> {
    let config = root.join(CONFIG);
    let st: toml::Table = if crate::vfs::is_file(&config) {
        match toml_file(&config)?.get("study") {
            Some(toml::Value::Table(t)) => t.clone(),
            _ => toml::Table::new(),
        }
    } else {
        toml::Table::new()
    };
    let data = match st.get("data") {
        Some(v) => inside(root, v, "data")?,
        None => root.join(DATA),
    };
    if !crate::vfs::is_file(&data) {
        return Err(format!(
            "{}: no {DATA}. A study folder has {DATA} (sheets mrna, protein, phospho and meta) and {NETWORK}/",
            root.display()
        ));
    }
    let mechanism = match st.get("mechanism") {
        Some(v) => inside(root, v, "mechanism")?,
        None => root.join(MECHANISM),
    };
    let entries: Vec<toml::Table> = {
        let given = if crate::vfs::is_file(&mechanism) {
            match toml_file(&mechanism)?.get("observables") {
                Some(toml::Value::Array(a)) if !a.is_empty() => Some(
                    a.iter()
                        .map(|e| e.as_table().cloned().unwrap_or_default())
                        .collect(),
                ),
                _ => None,
            }
        } else {
            None
        };
        given.unwrap_or_else(|| {
            LAYERS
                .iter()
                .map(|(k, _, _)| {
                    let mut t = toml::Table::new();
                    t.insert("layer".into(), toml::Value::String((*k).into()));
                    t
                })
                .collect()
        })
    };
    let mut wb =
        crate::vfs::open_workbook(&data).map_err(|e| format!("{}: {e}", data.display()))?;
    let sheet_names: Vec<String> = wb.sheet_names().to_vec();
    let mut book = HashMap::new();
    for name in &sheet_names {
        let range = wb
            .worksheet_range(name)
            .map_err(|e| format!("{}: {e}", data.display()))?;
        let mut grid: Grid = Vec::new();
        if let Some((r0, c0)) = range.start() {
            let (h, w) = range.get_size();
            grid = vec![vec![Val::None; c0 as usize + w]; r0 as usize + h];
            for (i, row) in range.rows().enumerate() {
                for (j, d) in row.iter().enumerate() {
                    grid[r0 as usize + i][c0 as usize + j] = cell(d);
                }
            }
        }
        book.insert(name.clone(), grid);
    }
    let mech_name = file_name(&mechanism);
    let mut layers: Vec<(String, Source)> = Vec::new();
    for e in &entries {
        let layer_v = e.get("layer").map(Val::from_toml).unwrap_or(Val::None);
        let layer = match &layer_v {
            Val::Str(s) if LAYERS.iter().any(|l| l.0 == s) => s.clone(),
            _ => String::new(),
        };
        let twice = layers.iter().any(|(l, _)| *l == layer && !layer.is_empty());
        if layer.is_empty() || twice {
            return Err(format!(
                "{mech_name} [[observables]]: layer {} is {}",
                layer_v.py_repr(),
                if twice {
                    "given twice".to_string()
                } else {
                    "not one of mrna, protein, phospho".to_string()
                }
            ));
        }
        let filter: Vec<(String, toml::Value)> = match e.get("where") {
            Some(toml::Value::Table(t)) => t.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            _ => Vec::new(),
        };
        if let Some(b) = e.get("bundle") {
            let b = Val::from_toml(b).py_str();
            if e.contains_key("sheet") {
                return Err(format!(
                    "{mech_name} [[observables]] layer {}: sheet and bundle; a layer has one source",
                    repr_str(&layer)
                ));
            }
            if sheet_names.contains(&layer) {
                return Err(format!(
                    "layer {}: bundle {} and a sheet {} in {}; one source per layer (rename or remove the sheet)",
                    repr_str(&layer),
                    repr_str(&b),
                    repr_str(&layer),
                    file_name(&data)
                ));
            }
            let path = resolve_path(&root.join(&b));
            if !path.starts_with(root) || path == root {
                return Err(format!(
                    "[[observables]] {layer} bundle {} points outside the study folder",
                    repr_str(&b)
                ));
            }
            if !crate::vfs::is_dir(&path) {
                return Err(format!(
                    "[[observables]] {layer} bundle {}: {} not found",
                    repr_str(&b),
                    path.display()
                ));
            }
            layers.push((
                layer,
                Source::Bundle {
                    bundle: b,
                    path,
                    filter,
                },
            ));
            continue;
        }
        let explicit = e.get("sheet").map(|v| Val::from_toml(v).py_str());
        let sheet = explicit.clone().unwrap_or_else(|| layer.clone());
        if RESERVED.contains(&sheet.as_str()) {
            return Err(format!(
                "layer {}: sheet {} is reserved",
                repr_str(&layer),
                repr_str(&sheet)
            ));
        }
        if !sheet_names.contains(&sheet) {
            if explicit.is_some() {
                return Err(format!(
                    "{mech_name} [[observables]] layer {}: {} has no sheet {}",
                    repr_str(&layer),
                    file_name(&data),
                    repr_str(&sheet)
                ));
            }
            continue;
        }
        if layers
            .iter()
            .any(|(_, s)| matches!(s, Source::Sheet { sheet: x, .. } if *x == sheet))
        {
            return Err(format!("sheet {} feeds two layers", repr_str(&sheet)));
        }
        layers.push((layer, Source::Sheet { sheet, filter }));
    }
    let used: Vec<&String> = layers
        .iter()
        .filter_map(|(_, s)| match s {
            Source::Sheet { sheet, .. } => Some(sheet),
            Source::Bundle { .. } => None,
        })
        .collect();
    let bundles: Vec<&String> = layers
        .iter()
        .filter_map(|(_, s)| match s {
            Source::Bundle { bundle, .. } => Some(bundle),
            Source::Sheet { .. } => None,
        })
        .collect();
    let stray: Vec<&str> = sheet_names
        .iter()
        .filter(|s| !used.contains(s) && !RESERVED.contains(&s.as_str()))
        .map(String::as_str)
        .collect();
    if !stray.is_empty() {
        return Err(format!(
            "{}: sheet(s) {} feed no layer. The sheets are mrna, protein and phospho (or those {MECHANISM} names), meta \
             and conditions",
            file_name(&data),
            stray.join(", ")
        ));
    }
    if !layers.iter().any(|(l, _)| l == "mrna") {
        return Err(format!(
            "{}: no mrna sheet; TFOpt fits the mRNA of the targets",
            file_name(&data)
        ));
    }
    if layers.len() == 1 {
        return Err(format!(
            "{}: neither a protein nor a phospho sheet; TFOpt needs the series of the TFs",
            file_name(&data)
        ));
    }
    let declared = match st.get("sources") {
        Some(toml::Value::Table(t)) => t.clone(),
        _ => toml::Table::new(),
    };
    for name in declared.keys() {
        if !used.contains(&name) && !bundles.contains(&name) {
            return Err(format!(
                "[study.sources.{name}]: no layer reads {}",
                repr_str(name)
            ));
        }
    }
    if st
        .get("network")
        .map(|v| Val::from_toml(v).py_str().trim().to_lowercase())
        == Some("none".into())
    {
        return Err(
            "the study has no network ([study] network = \"none\"); TFOpt fits the network's tf->gene edges".into()
        );
    }
    let network = match st.get("network") {
        Some(v) => inside(root, v, "network")?,
        None => root.join(NETWORK),
    };
    if !crate::vfs::is_dir(&network) {
        return Err(format!(
            "{}: no {NETWORK}/ folder (a ptmweave network); TFOpt fits its tf->gene edges",
            root.display()
        ));
    }
    let name = match st.get("name").map(Val::from_toml) {
        Some(v)
            if !matches!(v, Val::Str(ref s) if s.is_empty())
                && v != Val::Bool(false)
                && v != Val::Int(0) =>
        {
            v.py_str()
        }
        _ => file_name(root),
    };
    Ok(Layout {
        root: root.to_path_buf(),
        name,
        study: st,
        data,
        sheet_names,
        book,
        config: crate::vfs::is_file(&config).then_some(config),
        mechanism: crate::vfs::is_file(&mechanism).then_some(mechanism),
        layers,
        declared,
        network,
    })
}

/// `_sheet`: a sheet with its header as text (id columns lower-cased, spaces as `_`).
fn sheet(l: &Layout, sheet: &str, label: &str) -> Result<Frame, String> {
    let raw = &l.book[sheet];
    let width = raw.iter().map(Vec::len).max().unwrap_or(0);
    if raw.is_empty() || width == 0 {
        return Err(format!("{label}: the sheet is empty"));
    }
    let at = |r: &Vec<Val>, j: usize| r.get(j).cloned().unwrap_or(Val::None);
    let keep: Vec<usize> = (0..width)
        .filter(|&j| raw.iter().any(|r| !at(r, j).is_na()))
        .collect();
    let mut names = Vec::new();
    for &j in &keep {
        let text = at(&raw[0], j).clean();
        let name = text.to_lowercase().replace(' ', "_");
        names.push(if ID_COLUMNS.contains(&name.as_str()) || sheet == "meta" {
            name
        } else {
            text
        });
    }
    if names.iter().any(String::is_empty) {
        return Err(format!("{label}: a column with values has no header"));
    }
    let mut twice: Vec<&String> = names
        .iter()
        .filter(|n| names.iter().filter(|m| m == n).count() > 1)
        .collect();
    twice.sort();
    twice.dedup();
    if !twice.is_empty() {
        return Err(format!(
            "{label}: column(s) {} appear more than once",
            twice
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let rows = raw
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, r)| (i + 1, keep.iter().map(|&j| at(r, j)).collect::<Vec<_>>()))
        .filter(|(_, r)| r.iter().any(|v| !v.is_na()))
        .collect();
    Ok(Frame {
        columns: names,
        rows,
    })
}

type Declaration = HashMap<String, Val>;

/// `_meta`: the declarations of the meta sheet, by sheet.
fn meta(l: &Layout) -> Result<HashMap<String, Declaration>, String> {
    if !l.sheet_names.iter().any(|s| s == "meta") {
        return Ok(HashMap::new());
    }
    let label = format!("{} sheet 'meta'", file_name(&l.data));
    let m = sheet(l, "meta", &label)?;
    let Some(c_sheet) = m.col("sheet") else {
        return Err(format!("{label}: needs a 'sheet' column"));
    };
    let mut unknown: Vec<&String> = m
        .columns
        .iter()
        .filter(|c| !["sheet", "doc"].contains(&c.as_str()) && !DECLARED.contains(&c.as_str()))
        .collect();
    unknown.sort();
    if !unknown.is_empty() {
        return Err(format!(
            "{label}: unknown column(s) {}",
            unknown
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let mut out = HashMap::new();
    for (_, r) in &m.rows {
        let name = r[c_sheet].clean();
        if name.is_empty() {
            continue;
        }
        if out.contains_key(&name) {
            return Err(format!(
                "{label}: sheet {} is declared twice",
                repr_str(&name)
            ));
        }
        if !l.sheet_names.contains(&name) {
            return Err(format!(
                "{label} declares sheet {}, which the file does not have",
                repr_str(&name)
            ));
        }
        let decl: Declaration = DECLARED
            .iter()
            .map(|k| {
                (
                    k.to_string(),
                    m.col(k).map(|c| r[c].clone()).unwrap_or(Val::None),
                )
            })
            .collect();
        out.insert(name, decl);
    }
    Ok(out)
}

/// A layer's baseline: a time, `first` (each series' first measured time), or a time per (id, condition) (a ptmcurve
/// bundle's contrasts.csv).
#[derive(Debug, Clone, PartialEq)]
enum Baseline {
    None,
    First,
    Time(f64),
    PerSeries(bundle::PerSeries),
}

#[derive(Debug, Clone, PartialEq)]
struct Decl {
    time_unit: &'static str,
    value_type: &'static str,
    baseline: Baseline,
}

impl Decl {
    fn record(&self) -> Value {
        let baseline = match self.baseline {
            Baseline::None => Value::Null,
            Baseline::First => json!("first"),
            Baseline::Time(t) => json!(t),
            Baseline::PerSeries(ref m) => Value::Object(
                m.iter()
                    .map(|((id, c), t)| (format!("{id}|{c}"), json!(t)))
                    .collect(),
            ),
        };
        json!({"time_unit": self.time_unit, "value_type": self.value_type, "baseline": baseline})
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Read {
    Unit(&'static str),
    Kind(&'static str),
    Base(Baseline),
}

impl Read {
    fn repr(&self) -> String {
        match self {
            Read::Unit(s) | Read::Kind(s) => repr_str(s),
            Read::Base(Baseline::First) => repr_str("first"),
            Read::Base(Baseline::Time(t)) => crate::config::py_float(*t),
            Read::Base(Baseline::None) => "None".into(),
            Read::Base(Baseline::PerSeries(m)) => format!(
                "{{{}}}",
                m.iter()
                    .map(|((id, c), t)| format!(
                        "({}, {}): {}",
                        repr_str(id),
                        repr_str(c),
                        crate::config::py_float(*t)
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
}

/// `_declaration`: one declaration of a sheet from its places; they must agree, and nothing is assumed. A bundle's
/// baseline per series, `per_series`, is the first place's baseline.
fn declaration(
    label: &str,
    places: &[(String, Option<Declaration>)],
    per_series: Option<&bundle::PerSeries>,
) -> Result<Decl, String> {
    let mut out: Vec<(String, Read, String)> = Vec::new();
    for (k, (place, given)) in places.iter().enumerate() {
        let Some(given) = given else { continue };
        for key in DECLARED {
            if let (0, "baseline", Some(m)) = (k, key, per_series) {
                out.push((
                    key.to_string(),
                    Read::Base(Baseline::PerSeries(m.clone())),
                    place.clone(),
                ));
                continue;
            }
            let Some(value) = given.get(key) else {
                continue;
            };
            if value.clean().is_empty() {
                continue;
            }
            let v = match key {
                "time_unit" => unit_name(value).map(Read::Unit),
                "value_type" => value_type_name(value).map(Read::Kind),
                _ => {
                    if value.py_str().trim().to_lowercase() == "first" {
                        Ok(Read::Base(Baseline::First))
                    } else {
                        value.to_float().map(|t| Read::Base(Baseline::Time(t)))
                    }
                }
            }
            .map_err(|e| format!("{label} ({place}) {key}: {e}"))?;
            match out.iter().find(|(k, _, _)| k == key) {
                Some((_, old, by)) if *old != v => {
                    return Err(format!(
                        "{label}: {key} is {} in {by} and {} in {place}",
                        old.repr(),
                        v.repr()
                    ))
                }
                Some(_) => {}
                None => out.push((key.to_string(), v, place.clone())),
            }
        }
    }
    let get = |k: &str| {
        out.iter()
            .find(|(n, _, _)| n == k)
            .map(|(_, v, _)| v.clone())
    };
    for key in ["time_unit", "value_type"] {
        if get(key).is_none() {
            return Err(format!(
                "{label}: no {key} declared. Give it in the meta sheet (columns sheet, time_unit, value_type, \
                 baseline); nothing is assumed"
            ));
        }
    }
    let (Some(Read::Unit(time_unit)), Some(Read::Kind(value_type))) =
        (get("time_unit"), get("value_type"))
    else {
        unreachable!()
    };
    let baseline = if value_type.ends_with("intensity") {
        match get("baseline") {
            Some(Read::Base(b)) => b,
            _ => {
                return Err(format!(
                    "{label}: value_type {value_type} needs a baseline (the reference time, or \"first\")"
                ))
            }
        }
    } else {
        Baseline::None
    };
    Ok(Decl {
        time_unit,
        value_type,
        baseline,
    })
}

type Record = HashMap<String, Val>;

fn get(rec: &Record, k: &str) -> Val {
    rec.get(k).cloned().unwrap_or(Val::None)
}

/// `_site_cells`: `site` (S15 or S_15) as residue and position.
fn site_cells(mut rec: Record, label: &str) -> Result<Record, String> {
    let Some(site) = rec.remove("site") else {
        return Ok(rec);
    };
    let text = site.clean().replace('_', "");
    let mut chars = text.chars();
    let first = chars.next();
    let rest: String = chars.collect();
    if first.is_some_and(char::is_alphabetic)
        && !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_digit())
    {
        rec.insert("residue".into(), Val::Str(first.unwrap().to_string()));
        rec.insert("position".into(), Val::Str(rest));
    } else if get(&rec, "ptm_id").clean().is_empty() {
        return Err(format!(
            "{label}: site {} is not like S15 or S_15",
            repr_str(&text)
        ));
    }
    Ok(rec)
}

/// `_position`: a whole number without its decimals.
fn position(v: &Val) -> String {
    let text = v.clean();
    match super::py::py_float_parse(&text) {
        Some(x) if !text.is_empty() && x.is_finite() && x.fract() == 0.0 => format_time(x),
        _ => text,
    }
}

/// `_key`: the entity of a row as ids_input.csv lists it.
fn key(rec: &Record, site: bool) -> Vec<String> {
    let (p, g) = (get(rec, "protein").clean(), get(rec, "gene").clean());
    if site {
        vec![
            p,
            g,
            get(rec, "residue").clean().to_uppercase(),
            position(&get(rec, "position")),
            get(rec, "ptm").clean(),
        ]
    } else {
        vec![p, g, String::new(), String::new(), String::new()]
    }
}

struct LayerRows {
    records: Vec<Record>,
    numbers: Vec<usize>,
    times: Vec<String>,
    values: Vec<Vec<Val>>,
    label: String,
    /// Per record: why a bundle row has no id (status, reason); None for a sheet's rows.
    missing: Vec<Option<(String, String)>>,
    /// What a bundle declares and records (None for a sheet).
    bundle: Option<bundle::BundleInfo>,
}

/// `_rows`: the rows of a layer's sheet that `where` selects.
fn rows(l: &Layout, layer: &str) -> Result<LayerRows, String> {
    let (_, src) = l.layers.iter().find(|(n, _)| n == layer).unwrap();
    let (name, filter) = match src {
        Source::Sheet { sheet, filter } => (sheet, filter),
        Source::Bundle {
            bundle,
            path,
            filter,
            ..
        } => return bundle::bundle_rows(bundle, path, filter, site_layer(layer)),
    };
    let label = format!("{} sheet {}", file_name(&l.data), repr_str(name));
    let mut f = sheet(l, name, &label)?;
    if f.col("protein").is_none() && f.col("ptm_id").is_none() {
        let first = f.columns[0].clone();
        for c in f.columns.iter_mut().filter(|c| **c == first) {
            *c = "protein".into();
        }
    }
    if f.col("site").is_some() && (f.col("residue").is_some() || f.col("position").is_some()) {
        return Err(format!(
            "{label}: give a site as 'site' or as 'residue' and 'position', not both"
        ));
    }
    for (column, want) in filter {
        let name = column.trim().to_lowercase().replace(' ', "_");
        let Some(c) = f.col(&name) else {
            return Err(format!(
                "{label}: where names the column {}, which the sheet does not have",
                repr_str(column)
            ));
        };
        let text = |v: &Val| if name == "ptm" { ptm(v) } else { v.clean() };
        let wanted: Vec<String> = match want {
            toml::Value::Array(a) => a.iter().map(|w| text(&Val::from_toml(w))).collect(),
            w => vec![text(&Val::from_toml(w))],
        };
        f.rows.retain(|(_, r)| wanted.contains(&text(&r[c])));
    }
    let ids: Vec<&str> = f
        .columns
        .iter()
        .map(String::as_str)
        .filter(|c| ID_COLUMNS.contains(c))
        .collect();
    let times = time_columns(&f.columns, &ids, None, "min", &label)?;
    let tcols: Vec<usize> = times.iter().map(|t| f.col(t).unwrap()).collect();
    let site = site_layer(layer);
    let mut out = LayerRows {
        records: Vec::new(),
        numbers: Vec::new(),
        times,
        values: Vec::new(),
        label: label.clone(),
        missing: Vec::new(),
        bundle: None,
    };
    for (n, r) in &f.rows {
        let rec: Record = f
            .columns
            .iter()
            .zip(r)
            .filter(|(c, _)| ID_COLUMNS.contains(&c.as_str()))
            .map(|(c, v)| (c.clone(), v.clone()))
            .collect();
        let rec = if site {
            site_cells(rec, &format!("{label} row {n}"))?
        } else {
            rec
        };
        out.records.push(rec);
        out.numbers.push(*n);
        out.missing.push(None);
        out.values
            .push(tcols.iter().map(|&c| r[c].clone()).collect());
    }
    Ok(out)
}

/// `entities(path)` (`tfopt ids-input STUDY`): the entities of a study's sheet rows without a `ptm_id`, sorted, as
/// rows of `IDS_COLUMNS` (ids_input.csv, the input of `ptmweave map`).
pub fn entities(path: &Path) -> Result<Vec<Vec<String>>, String> {
    let l = layout(&study_root(path)?)?;
    let mut all: HashMap<String, LayerRows> = HashMap::new();
    for (layer, src) in &l.layers {
        if matches!(src, Source::Sheet { .. }) {
            all.insert(layer.clone(), rows(&l, layer)?);
        }
    }
    Ok(entities_of(&l, &all))
}

/// `_entities`: the entities of the rows without a `ptm_id` (the input of `ptmweave map`), sorted.
fn entities_of(l: &Layout, all: &HashMap<String, LayerRows>) -> Vec<Vec<String>> {
    let mut keys: Vec<Vec<String>> = Vec::new();
    for (layer, src) in &l.layers {
        // a bundle names its ids itself
        if matches!(src, Source::Bundle { .. }) {
            continue;
        }
        for r in &all[layer].records {
            if get(r, "ptm_id").clean().is_empty() {
                keys.push(key(r, site_layer(layer)));
            }
        }
    }
    keys.sort();
    keys.dedup();
    keys
}

type IdTable = HashMap<Vec<String>, HashMap<String, String>>;

/// `_id_table`: {entity: ptmweave's answer} from ids_input.csv and ids.csv, or None without them.
fn id_table(l: &Layout, all: &HashMap<String, LayerRows>) -> Result<Option<IdTable>, String> {
    let (asked, answered) = (l.root.join(IDS_INPUT), l.root.join(IDS));
    if !crate::vfs::is_file(&asked) && !crate::vfs::is_file(&answered) {
        return Ok(None);
    }
    let again = format!("run phoskintime study map {}", l.root.display());
    if !(crate::vfs::is_file(&asked) && crate::vfs::is_file(&answered)) {
        return Err(format!(
            "{}: {IDS_INPUT} and {IDS} go together; {again}",
            l.root.display()
        ));
    }
    let (cols, given) = read_text_csv(&asked)?;
    if cols != IDS_COLUMNS {
        return Err(format!(
            "{}: columns {}; expected {}",
            asked.display(),
            cols.join(", "),
            IDS_COLUMNS.join(", ")
        ));
    }
    let keys: Vec<Vec<String>> = given;
    let mut asked_set = keys.clone();
    asked_set.sort();
    asked_set.dedup();
    let want = entities_of(l, all);
    if asked_set != want {
        let new: Vec<&Vec<String>> = want.iter().filter(|k| !asked_set.contains(k)).collect();
        let gone: Vec<&Vec<String>> = asked_set.iter().filter(|k| !want.contains(k)).collect();
        let first = new.first().or(gone.first()).unwrap();
        return Err(format!(
            "{} does not list the data's entities ({} new, {} gone, e.g. {}); {again}",
            asked.display(),
            new.len(),
            gone.len(),
            repr_tuple(first)
        ));
    }
    let (tcols, rows) = read_text_csv(&answered)?;
    let need = ["input_row", "id", "gene", "status", "reason"];
    if need.iter().any(|c| !tcols.iter().any(|t| t == c)) || rows.len() != keys.len() {
        return Err(format!(
            "{} is not the output of ptmweave map for {IDS_INPUT}; {again}",
            answered.display()
        ));
    }
    let c_row = tcols.iter().position(|t| t == "input_row").unwrap();
    let order: Vec<f64> = rows
        .iter()
        .map(|r| super::py::py_float_parse(&r[c_row]).unwrap_or(f64::NAN))
        .collect();
    let mut idx: Vec<usize> = (0..rows.len()).collect();
    idx.sort_by(|&a, &b| {
        order[a]
            .partial_cmp(&order[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let min = order.iter().copied().fold(f64::INFINITY, f64::min);
    if idx
        .iter()
        .enumerate()
        .any(|(k, &i)| order[i] - min != k as f64)
    {
        return Err(format!(
            "{}: input_row does not number the rows of {IDS_INPUT}",
            answered.display()
        ));
    }
    let c_status = tcols.iter().position(|t| t == "status").unwrap();
    let mut statuses: Vec<&String> = rows
        .iter()
        .map(|r| &r[c_status])
        .filter(|s| !STATUSES.contains(&s.as_str()))
        .collect();
    statuses.sort();
    if let Some(s) = statuses.first() {
        return Err(format!(
            "{}: unknown status {}; known: {}",
            answered.display(),
            repr_str(s),
            STATUSES.join(", ")
        ));
    }
    Ok(Some(
        keys.into_iter()
            .zip(idx)
            .map(|(k, i)| {
                (
                    k,
                    tcols.iter().cloned().zip(rows[i].iter().cloned()).collect(),
                )
            })
            .collect(),
    ))
}

/// A row of a layer with its canonical id or why it has none (`_read_layer`).
#[derive(Debug, Clone)]
struct LayerRow {
    id: Option<String>,
    accession: String,
    psite: String,
    status: String,
    reason: String,
    gene: Option<String>,
    mapped: bool,
    label: String,
    entity: Vec<String>,
    values: Vec<f64>,
    condition: String,
    replicate: String,
    state: String,
    reference: bool,
}

/// `_resolve`: the canonical id of a row (its ptm_id, else ptmweave's answer, else its readable accession).
fn resolve_row(
    rec: &Record,
    missing: Option<&(String, String)>,
    site: bool,
    table: Option<&IdTable>,
    label: &str,
) -> Result<LayerRow, String> {
    let protein = get(rec, "protein").clean();
    let mut gene = get(rec, "gene").clean();
    let mut row = LayerRow {
        id: None,
        accession: String::new(),
        psite: String::new(),
        status: String::new(),
        reason: String::new(),
        gene: None,
        mapped: false,
        label: String::new(),
        entity: Vec::new(),
        values: Vec::new(),
        condition: String::new(),
        replicate: String::new(),
        state: String::new(),
        reference: true,
    };
    let refuse = |mut row: LayerRow, status: &str, reason: String, gene: &str| {
        row.status = status.into();
        row.reason = reason;
        row.gene = (!gene.is_empty()).then(|| gene.to_string());
        Ok(row)
    };
    // a bundle row without an id
    if let Some((status, reason)) = missing {
        return refuse(row, status, reason.clone(), &gene);
    }
    let mut readable = None;
    if is_accession(&protein) {
        readable = Some(protein.clone());
        if site {
            let cells = [
                get(rec, "residue").clean().to_uppercase(),
                position(&get(rec, "position")),
                ptm(&get(rec, "ptm")),
            ];
            readable = cells
                .iter()
                .all(|c| !c.is_empty())
                .then(|| format!("{protein}-{}", cells.join("-")));
        }
    }
    let given = get(rec, "ptm_id").clean();
    let mut mapped = false;
    let found = if !given.is_empty() {
        if let Some(r) = &readable {
            if *r != given {
                return Err(format!(
                    "{label}: ptm_id {} and the readable columns ({}) disagree",
                    repr_str(&given),
                    repr_str(r)
                ));
            }
        }
        given
    } else if let Some(t) = table {
        let hit = &t[&key(rec, site)];
        if gene.is_empty() {
            gene = hit["gene"].trim().to_string();
        }
        if hit["status"] != "ok" || hit["id"].trim().is_empty() {
            let status = if hit["status"] != "ok" {
                hit["status"].clone()
            } else {
                "unknown".into()
            };
            let reason = if hit["reason"].is_empty() {
                hit["status"].clone()
            } else {
                hit["reason"].clone()
            };
            return refuse(row, &status, reason, &gene);
        }
        mapped = true;
        if site && is_numbered_isoform(&protein) {
            return refuse(
                row,
                "isoform",
                "a site on a numbered isoform has no id".into(),
                &gene,
            );
        }
        hit["id"].trim().to_string()
    } else if is_numbered_isoform(&protein) {
        return refuse(
            row,
            "isoform",
            "a numbered isoform is not a canonical id".into(),
            &gene,
        );
    } else if !is_accession(&protein) {
        return refuse(
            row,
            "unknown",
            format!("not a UniProt accession, and the study has no {IDS}"),
            &gene,
        );
    } else if let Some(r) = readable {
        r
    } else {
        return Err(format!(
            "{label}: a site needs residue, position and ptm (or ptm_id)"
        ));
    };
    let (accession, psite, kind) = match parse_id(&found) {
        Ok(x) => x,
        Err(e) => {
            let status = if is_numbered_isoform(&found) {
                "isoform"
            } else {
                "unknown"
            };
            return refuse(row, status, e, &gene);
        }
    };
    if psite.is_empty() == site {
        if site && matches!(kind.as_deref(), None | Some("phospho")) {
            return Err(format!("{label}: {found} is a protein id in a site sheet"));
        }
        if !site {
            return Err(format!(
                "{label}: {found} is a site id in a protein or mRNA sheet"
            ));
        }
    }
    if site
        && (kind.as_deref() != Some("phospho")
            || !["S_", "T_", "Y_"].iter().any(|p| psite.starts_with(p)))
    {
        return refuse(
            row,
            "unknown",
            format!("{found} is not a phosphosite of S, T or Y; the model reads those"),
            &gene,
        );
    }
    row.id = Some(found);
    row.accession = accession;
    row.psite = psite;
    row.status = "ok".into();
    row.gene = (!gene.is_empty()).then_some(gene);
    row.mapped = mapped;
    Ok(row)
}

/// `_read_layer`: a layer as linear fold changes per row.
fn read_layer(
    l: &Layout,
    layer: &str,
    lr: &LayerRows,
    table: Option<&IdTable>,
    meta: &HashMap<String, Declaration>,
) -> Result<(Vec<LayerRow>, Decl, Vec<f64>), String> {
    let (_, src) = l.layers.iter().find(|(n, _)| n == layer).unwrap();
    let label = &lr.label;
    let sources = |name: &str| -> Option<Declaration> {
        l.declared.get(name).and_then(|v| v.as_table()).map(|t| {
            t.iter()
                .map(|(k, v)| (k.clone(), Val::from_toml(v)))
                .collect()
        })
    };
    let decl = match (src, &lr.bundle) {
        (Source::Bundle { bundle, .. }, Some(b)) => declaration(
            label,
            &[
                ("metadata.json".into(), Some(b.declared.clone())),
                (format!("[study.sources.{bundle}]"), sources(bundle)),
            ],
            b.per_series.as_ref(),
        )?,
        (Source::Sheet { sheet, .. }, _) => declaration(
            label,
            &[
                ("meta sheet".into(), meta.get(sheet).cloned()),
                (format!("[study.sources.{sheet}]"), sources(sheet)),
            ],
            None,
        )?,
        (Source::Bundle { .. }, None) => {
            unreachable!("a bundle layer's rows carry its declarations")
        }
    };
    let mut values: Vec<Vec<f64>> = Vec::new();
    for r in &lr.values {
        let mut row = Vec::new();
        for (k, v) in r.iter().enumerate() {
            row.push(match v {
                Val::None => f64::NAN,
                Val::Str(s) => super::py::py_float_parse(s).ok_or_else(|| {
                    format!("{label}: a value is not a number (Unable to parse string \"{s}\" at position {k})")
                })?,
                other => other.to_float()?,
            });
        }
        values.push(row);
    }
    let axis: Vec<f64> = lr
        .times
        .iter()
        .map(|c| parse_time_header(c).unwrap())
        .collect();
    if decl.value_type.starts_with("log2") {
        for v in values.iter_mut().flatten() {
            *v = v.exp2();
        }
    }
    let intensity = decl.value_type.ends_with("intensity");
    let mut at = None;
    if let (true, Baseline::Time(base)) = (intensity, &decl.baseline) {
        at = axis.iter().position(|&t| isclose(t, *base, 1e-9, 1e-12));
        if at.is_none() {
            return Err(format!(
                "{label}: the baseline {} is not one of its times {}",
                fmt_g(*base),
                repr_floats(&axis)
            ));
        }
    }
    let site = site_layer(layer);
    let mut out = Vec::new();
    for (((n, rec), v), missing) in lr
        .numbers
        .iter()
        .zip(&lr.records)
        .zip(values)
        .zip(&lr.missing)
    {
        let k = key(rec, site);
        let head = [
            k[0].clone(),
            k[1].clone(),
            get(rec, "ptm_id").clean(),
            get(rec, "site_id").clean(),
        ]
        .into_iter()
        .find(|x| !x.is_empty())
        .unwrap_or_default();
        let name = [head, format!("{}{}", k[2], k[3])]
            .into_iter()
            .filter(|x| !x.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        let mut row = resolve_row(
            rec,
            missing.as_ref(),
            site,
            table,
            &format!("{label} row {n}"),
        )?;
        row.label = name;
        row.entity = k;
        row.values = v;
        row.condition = Some(get(rec, "condition").clean())
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| "default".into());
        row.replicate = get(rec, "replicate").clean();
        row.state = get(rec, "state").clean();
        if intensity {
            if let Some(first) = row.values.iter().position(|x| x.is_finite()) {
                let r = match &decl.baseline {
                    Baseline::First => row.values[first],
                    Baseline::PerSeries(m) => {
                        let t = m
                            .iter()
                            .find(|((id, c), _)| Some(id) == row.id.as_ref() && *c == row.condition)
                            .map(|(_, t)| *t);
                        t.and_then(|t| axis.iter().position(|&x| isclose(x, t, 1e-9, 1e-12)))
                            .map_or(f64::NAN, |k| row.values[k])
                    }
                    _ => row.values[at.unwrap()],
                };
                row.reference = r.is_finite() && r != 0.0;
                if row.reference {
                    for x in row.values.iter_mut() {
                        *x /= r;
                    }
                }
            }
        }
        out.push(row);
    }
    Ok((out, decl, axis))
}

type Left = (String, String, String);
/// Series by id, in first-appearance order.
type Series = Vec<(String, LayerRow)>;

/// `_combine`: one series per id, the mean of its replicates.
fn combine(
    rows: &[&LayerRow],
    label: &str,
) -> Result<(Series, Vec<Left>, Vec<bool>, usize), String> {
    let with_rep = rows.iter().filter(|r| !r.replicate.is_empty()).count();
    if with_rep > 0 && with_rep < rows.len() {
        return Err(format!(
            "{label}: some rows have a replicate and some do not"
        ));
    }
    let mut left: Vec<Left> = Vec::new();
    let mut groups: Vec<(String, Vec<&LayerRow>)> = Vec::new();
    for r in rows {
        match &r.id {
            None => left.push((r.label.clone(), r.status.clone(), r.reason.clone())),
            Some(_) if !r.state.is_empty() => left.push((
                r.label.clone(),
                INCOMPLETE.into(),
                format!(
                    "a State series ({}), not the abundance of the entity",
                    r.state
                ),
            )),
            Some(_) if !r.reference => left.push((
                format!("{} {}", r.label, r.replicate).trim().to_string(),
                NO_REFERENCE.into(),
                "no finite, non-zero value at the baseline".into(),
            )),
            Some(id) if r.values.iter().any(|v| v.is_finite()) => {
                match groups.iter_mut().find(|(i, _)| i == id) {
                    Some((_, g)) => g.push(r),
                    None => groups.push((id.clone(), vec![r])),
                }
            }
            Some(_) => left.push((r.label.clone(), INCOMPLETE.into(), "no value".into())),
        }
    }
    let t = rows.first().map(|r| r.values.len()).unwrap_or(0);
    let mut measured = vec![false; t];
    let mut reached = Vec::new();
    let mut averaged = 0;
    for (id, group) in groups {
        let mut names: Vec<&Vec<String>> = group
            .iter()
            .filter(|r| r.mapped)
            .map(|r| &r.entity)
            .collect();
        names.sort();
        names.dedup();
        if names.len() > 1 {
            let mut labels: Vec<&String> = group.iter().map(|r| &r.label).collect();
            labels.sort();
            return Err(format!(
                "{label}: {} entities reach one id, {id} ({}); keep one of them",
                names.len(),
                labels
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        let mut seen: Vec<&String> = Vec::new();
        for r in &group {
            if seen.contains(&&r.replicate) {
                let same: Vec<&&LayerRow> = group
                    .iter()
                    .filter(|x| x.replicate == r.replicate)
                    .collect();
                if (0..t).any(|k| same.iter().filter(|x| x.values[k].is_finite()).count() > 1) {
                    return Err(format!(
                        "{label}: rows of {} share a condition, a replicate and a time; give a replicate column",
                        group[0].label
                    ));
                }
            } else {
                seen.push(&r.replicate);
            }
        }
        if group.len() > 1 {
            averaged += 1;
        }
        let mut values = vec![f64::NAN; t];
        for (k, out) in values.iter_mut().enumerate() {
            let count = group.iter().filter(|r| r.values[k].is_finite()).count();
            if count > 0 {
                let mut sum = 0.0;
                for (j, r) in group.iter().enumerate() {
                    let x = if r.values[k].is_finite() {
                        r.values[k]
                    } else {
                        0.0
                    };
                    sum = if j == 0 { x } else { sum + x };
                }
                *out = sum / count as f64;
                measured[k] = true;
            }
        }
        let mut first = group[0].clone();
        first.values = values;
        reached.push((id, first));
    }
    Ok((reached, left, measured, averaged))
}

fn network_of(l: &Layout) -> Result<Network, String> {
    let folder = &l.network;
    let ref_path = folder.join(REFERENCE);
    let reference: Option<Value> = if crate::vfs::is_file(&ref_path) {
        let text = crate::vfs::read_to_string(&ref_path)
            .map_err(|e| format!("{}: {e}", ref_path.display()))?;
        Some(serde_json::from_str(&text).map_err(|e| format!("{}: {e}", ref_path.display()))?)
    } else {
        None
    };
    let has_tables = ["parquet", "csv"]
        .iter()
        .any(|x| crate::vfs::is_file(&folder.join(format!("edges.{x}"))));
    if let (false, Some(r)) = (has_tables, &reference) {
        let build = l
            .study
            .get("network_build")
            .map(|v| Val::from_toml(v).py_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                r.get("build")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(String::from)
            })
            .unwrap_or_else(|| "(no build command is given)".into());
        return Err(format!(
            "{}: the network is stored by reference and its tables are not in the folder. Build it in {} with: {build}",
            folder.display(),
            l.root.display()
        ));
    }
    let net = read_network(folder)?;
    if let Some(r) = reference {
        let mut differ = Vec::new();
        for (n, p) in &net.files {
            let want = r
                .get("files_sha256")
                .and_then(|f| f.get(n))
                .and_then(Value::as_str)
                .unwrap_or("");
            if want != sha256(p)? {
                differ.push(n.clone());
            }
        }
        differ.sort();
        if !differ.is_empty() {
            return Err(format!(
                "{}: {} differ from {REFERENCE}; this is not the study's network",
                folder.display(),
                differ.join(", ")
            ));
        }
    }
    Ok(net)
}

/// `prepare_study(path, condition, fill_gaps)`: read a study folder and convert it to the model's form.
pub fn prepare_study(
    path: &Path,
    condition: Option<&str>,
    fill_gaps: bool,
) -> Result<Prepared, String> {
    let l = layout(&study_root(path)?)?;
    // the sheets' rows first (their entities decide the id table); a bundle's rows where TFOpt reads them, in
    // `_read_layer`
    let mut all: HashMap<String, LayerRows> = HashMap::new();
    for (layer, src) in &l.layers {
        if matches!(src, Source::Sheet { .. }) {
            all.insert(layer.clone(), rows(&l, layer)?);
        }
    }
    let table = id_table(&l, &all)?;
    let m = meta(&l)?;
    let mut read = Vec::new();
    for (layer, _) in &l.layers {
        if !all.contains_key(layer) {
            all.insert(layer.clone(), rows(&l, layer)?);
        }
        read.push((
            layer.clone(),
            read_layer(&l, layer, &all[layer], table.as_ref(), &m)?,
        ));
    }
    let mut found: Vec<String> = read
        .iter()
        .flat_map(|(_, (rows, _, _))| rows.iter().map(|r| r.condition.clone()))
        .collect();
    found.sort();
    found.dedup();
    if condition.is_none() && found.len() > 1 {
        return Err(format!(
            "the study has the conditions {}; TFOpt fits one: give it with --condition (condition in [tfopt] or \
             RunConfig)",
            found.join(", ")
        ));
    }
    let condition = condition
        .map(String::from)
        .unwrap_or_else(|| found.first().cloned().unwrap_or_else(|| "default".into()));
    let mut warnings = Vec::new();
    let mut parts: HashMap<String, (Series, Vec<f64>, Vec<bool>)> = HashMap::new();
    let mut left: Vec<(String, String, String, String)> = Vec::new();
    let mut record = serde_json::Map::new();
    let mut declared: HashMap<String, Value> = HashMap::new();
    for (layer, (rows, decl, axis)) in &read {
        let (_, src) = l.layers.iter().find(|(n, _)| n == layer).unwrap();
        let label = src.label(&l);
        let chosen: Vec<&LayerRow> = rows.iter().filter(|r| r.condition == condition).collect();
        if chosen.is_empty() {
            return Err(format!(
                "{label} has no row of the condition {} (conditions of the study: {})",
                repr_str(&condition),
                found.join(", ")
            ));
        }
        let (series, out, measured, averaged) = combine(&chosen, &label)?;
        let minutes: Vec<f64> = axis
            .iter()
            .map(|&t| to_minutes(t, decl.time_unit))
            .collect();
        for x in out {
            let entry = (table_of(layer).to_string(), x.0, x.1, x.2);
            if !left.contains(&entry) {
                left.push(entry);
            }
        }
        let mut reps: Vec<String> = chosen
            .iter()
            .filter(|r| !r.replicate.is_empty())
            .map(|r| r.replicate.clone())
            .collect();
        reps.sort();
        reps.dedup();
        if averaged > 0 {
            warnings.push(Warning::new(
                "replicates_averaged",
                format!(
                    "{label}: {averaged} series are the mean of their replicates ({})",
                    reps.join(", ")
                ),
            ));
        }
        let mut rec = decl.record();
        declared.insert(layer.clone(), rec.clone());
        let o = rec.as_object_mut().unwrap();
        match src {
            Source::Sheet { sheet, .. } => {
                o.insert("sheet".into(), json!(sheet));
            }
            Source::Bundle { bundle, .. } => {
                o.insert("bundle".into(), json!(bundle));
                let b = all[layer].bundle.as_ref().unwrap();
                o.insert("ptmcurve".into(), b.record.clone());
            }
        }
        o.insert("times".into(), json!(axis));
        o.insert("series".into(), json!(0));
        o.insert("replicates".into(), json!(reps));
        record.insert(layer.clone(), rec);
        parts.insert(layer.clone(), (series, minutes, measured));
    }
    let ms: Vec<&str> = ["protein", "phospho"]
        .into_iter()
        .filter(|k| parts.contains_key(*k))
        .collect();
    let grid_of = |k: &str| -> Vec<f64> {
        let (_, minutes, measured) = &parts[k];
        minutes
            .iter()
            .zip(measured)
            .filter(|(_, m)| **m)
            .map(|(t, _)| *t)
            .collect()
    };
    if ms.len() == 2 {
        let (gp, gs) = (grid_of("protein"), grid_of("phospho"));
        let same = gp.len() == gs.len()
            && gp
                .iter()
                .zip(&gs)
                .all(|(a, b)| isclose(*a, *b, 1e-9, 1e-12));
        if !gp.is_empty() && !gs.is_empty() && !same {
            return Err(format!(
                "protein is measured at {} min and phospho at {} min; TFOpt needs both at the same times",
                repr_floats(&gp),
                repr_floats(&gs)
            ));
        }
    }
    let mut tables: Vec<(Vec<Row>, Vec<f64>)> = Vec::new();
    let (mut ents, mut gaps) = (Vec::new(), Vec::new());
    for (name, layers) in [("input1", ms.clone()), ("input3", vec!["mrna"])] {
        let grid = layers
            .iter()
            .map(|k| grid_of(k))
            .find(|g| !g.is_empty())
            .unwrap_or_default();
        let mut out = Vec::new();
        for layer in &layers {
            let (series, _, measured) = &parts[*layer];
            for (id, r) in series {
                let mut v: Vec<f64> = r
                    .values
                    .iter()
                    .zip(measured)
                    .filter(|(_, m)| **m)
                    .map(|(x, _)| *x)
                    .collect();
                if !v.iter().all(|x| x.is_finite()) {
                    let missing: Vec<f64> = grid
                        .iter()
                        .zip(&v)
                        .filter(|(_, x)| !x.is_finite())
                        .map(|(t, _)| *t)
                        .collect();
                    let filled = if fill_gaps && name == "input1" {
                        fill_series(&v, &grid)
                    } else {
                        None
                    };
                    gaps.push(Gap {
                        input: name.into(),
                        label: r.label.clone(),
                        accession: r.accession.clone(),
                        psite: r.psite.clone(),
                        times_min: missing.clone(),
                        filled: filled.is_some(),
                    });
                    match filled {
                        Some(f) => v = f,
                        None => {
                            left.push((
                                name.into(),
                                r.label.clone(),
                                INCOMPLETE.into(),
                                format!(
                                    "no value at {} min",
                                    missing
                                        .iter()
                                        .map(|t| format_time(*t))
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                ),
                            ));
                            continue;
                        }
                    }
                }
                let n = record[*layer]["series"].as_u64().unwrap() + 1;
                record.get_mut(*layer).unwrap()["series"] = json!(n);
                ents.push(Entity {
                    table: name.into(),
                    input: r.label.clone(),
                    id: id.clone(),
                    gene: r.gene.clone(),
                });
                out.push(Row {
                    gene_id: r.accession.clone(),
                    psite: if name == "input1" {
                        r.psite.clone()
                    } else {
                        String::new()
                    },
                    values: v,
                });
            }
        }
        if out.is_empty() {
            let first = left
                .iter()
                .find(|x| x.0 == name)
                .map(|x| format!(" (first: {}, {})", x.1, x.3))
                .unwrap_or_default();
            return Err(format!(
                "{}: no usable series in {}{first}. If the rows hold gene names, run phoskintime study map {}",
                file_name(&l.data),
                layers.join(" and "),
                l.root.display()
            ));
        }
        tables.push((out, grid));
    }
    let mut decl = Vec::new();
    for layers in [ms.clone(), vec!["mrna"]] {
        let d: Vec<&Value> = layers.iter().map(|k| &declared[*k]).collect();
        decl.push(if d.iter().all(|x| *x == d[0]) {
            d[0].clone()
        } else {
            json!({"time_unit": "min", "value_type": "mixed", "baseline": null})
        });
    }
    let mut files: Vec<(String, PathBuf)> = vec![("data".into(), l.data.clone())];
    if let Some(c) = &l.config {
        files.push(("config".into(), c.clone()));
    }
    if let Some(m) = &l.mechanism {
        files.push(("mechanism".into(), m.clone()));
    }
    if crate::vfs::is_file(&l.root.join(SETTINGS)) {
        files.push(("settings".into(), l.root.join(SETTINGS)));
    }
    if table.is_some() {
        files.push(("ids".into(), l.root.join(IDS)));
        files.push(("ids_input".into(), l.root.join(IDS_INPUT)));
    }
    for (layer, src) in &l.layers {
        if let (Source::Bundle { path, .. }, Some(b)) = (src, &all[layer].bundle) {
            for name in &b.files {
                files.push((format!("bundle {layer} {name}"), path.join(name)));
            }
        }
    }
    let mut sha = serde_json::Map::new();
    for (_, p) in &files {
        let rel = p
            .strip_prefix(&l.root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/");
        sha.insert(rel, json!(sha256(p)?));
    }
    let storage = l
        .study
        .get("network_storage")
        .map(|v| Val::from_toml(v).py_str())
        .unwrap_or_else(|| "copy".into());
    let study = json!({"name": l.name, "condition": condition, "conditions": found, "layers": record,
                       "network_storage": storage, "files_sha256": sha});
    let unresolved = left
        .into_iter()
        .map(|(table, input, status, reason)| Unresolved {
            table,
            input,
            status,
            reason,
        })
        .collect();
    let sources = files
        .into_iter()
        .filter(|(k, _)| k == "data" || k == "ids")
        .collect();
    let input3 = tables.pop().unwrap();
    let input1 = tables.pop().unwrap();
    let decl3 = decl.pop().unwrap();
    let decl1 = decl.pop().unwrap();
    let mut p = assemble(
        input1,
        input3,
        &network_of(&l)?,
        [decl1, decl3],
        ents,
        unresolved,
        None,
        Some(study),
        sources,
        l.network.clone(),
        gaps,
    )?;
    warnings.append(&mut p.warnings);
    p.warnings = warnings;
    Ok(p)
}
