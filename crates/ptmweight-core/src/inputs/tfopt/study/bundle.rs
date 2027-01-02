//! A layer read from a ptmcurve bundle (TFOpt 0.4.0 `processing/study.py`: `_bundle_rows`, `_bundle_ids`,
//! `_reference_time`), by PhosKinTime's `read_ptmcurve` rules: the raw observations of `observations.csv` with
//! `used = true`, never the smooth curve; `metadata.json` `dataset` declares `time_unit` and `value_type`; the
//! reference time of an intensity is `contrasts.csv` `ref_time`, else `metadata.json` `statistics.ref_time` (null:
//! each series' first time). Each row's id is its `ptm_id` (a site layer) or `protein` (format 3), else `ids.csv` in
//! the bundle (format 2), else `site_id` itself; a row without one is left out and listed. A technical replicate is
//! the replicate `<replicate>.<tech>`.
//!
//! The CSV files are read as text: where pandas would infer a column's type first, the texts TFOpt then compares
//! (`used` as true/1/yes, `_clean`ed ids) are those of the usual spellings; `time` and `value` are parsed as floats,
//! a cell that is not one dropped as `pd.to_numeric(errors="coerce")` drops it.
use std::collections::HashMap;
use std::path::Path;

use serde_json::{json, Value};

use super::{
    format_time, is_accession, is_numbered_isoform, parse_id, ptm, read_text_csv, repr_str,
    Declaration, LayerRows, Record, Val, IDS, STATUSES,
};

/// ptmcurve bundle formats read (ptmcurve 0.4.0 writes 2, 0.5.0 writes 3).
const BUNDLE_FORMATS: [i64; 2] = [2, 3];
const BUNDLE_FILES: [&str; 4] = ["observations.csv", "metadata.json", "contrasts.csv", IDS];

/// A per-series reference time: ((canonical id or site_id, condition), time), in the order Python's dict keeps.
pub(super) type PerSeries = Vec<((String, String), f64)>;

/// What a bundle declares and records beside its rows.
#[derive(Debug, Clone)]
pub(super) struct BundleInfo {
    /// `time_unit`, `value_type` and a single `baseline` (a time or "first") as `metadata.json` gives them.
    pub declared: Declaration,
    /// The baseline per series (`contrasts.csv` with several `ref_time`s), keyed by canonical id.
    pub per_series: Option<PerSeries>,
    /// The `ptmcurve` record of the layer.
    pub record: Value,
    /// The bundle's files present, of `BUNDLE_FILES`.
    pub files: Vec<String>,
}

/// A JSON value as Python holds it after `json.loads`.
fn json_val(v: Option<&Value>) -> Val {
    match v {
        None | Some(Value::Null) => Val::None,
        Some(Value::String(s)) => Val::Str(s.clone()),
        Some(Value::Bool(b)) => Val::Bool(*b),
        Some(Value::Number(n)) => match n.as_i64() {
            Some(i) => Val::Int(i),
            None => Val::Float(n.as_f64().unwrap_or(f64::NAN)),
        },
        Some(other) => Val::Str(other.to_string()),
    }
}

fn clean(s: &str) -> String {
    Val::Str(s.to_string()).clean()
}

/// Python's repr of a list of strings.
fn repr_list(v: &[String]) -> String {
    format!(
        "[{}]",
        v.iter().map(|s| repr_str(s)).collect::<Vec<_>>().join(", ")
    )
}

/// A CSV read as text: its header and rows.
struct Csv {
    cols: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Csv {
    fn read(path: &Path) -> Result<Csv, String> {
        let (cols, rows) = read_text_csv(path)?;
        Ok(Csv { cols, rows })
    }
    fn col(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|c| c == name)
    }
    fn lacks(&self, need: &[&str]) -> Vec<String> {
        let mut v: Vec<String> = need
            .iter()
            .filter(|c| self.col(c).is_none())
            .map(|c| c.to_string())
            .collect();
        v.sort();
        v
    }
}

/// The reference time of a bundle's values.
enum Reference {
    None,
    /// One time, "first", or a NaN time (then no declaration).
    One(Val),
    /// Per (site_id, condition).
    Per(PerSeries),
}

/// `_reference_time`.
fn reference_time(folder: &Path, meta: &Value, label: &str) -> Result<Reference, String> {
    let con = folder.join("contrasts.csv");
    if crate::vfs::is_file(&con) {
        let c = Csv::read(&con)?;
        let missing: Vec<String> = ["site_id", "condition", "ref_time"]
            .into_iter()
            .filter(|n| c.col(n).is_none())
            .map(String::from)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "Usecols do not match columns, columns expected but not found: {}",
                repr_list(&missing)
            ));
        }
        let (si, ci, ri) = (
            c.col("site_id").unwrap(),
            c.col("condition").unwrap(),
            c.col("ref_time").unwrap(),
        );
        // groupby(["site_id", "condition"]): sorted keys; nunique and first skip NaN
        let mut groups: std::collections::BTreeMap<(String, String), Vec<f64>> = Default::default();
        for r in &c.rows {
            let t = super::super::py::py_float_parse(&r[ri]).unwrap_or(f64::NAN);
            groups
                .entry((r[si].clone(), r[ci].clone()))
                .or_default()
                .push(t);
        }
        let mut firsts = Vec::new();
        for (k, ts) in &groups {
            let mut distinct: Vec<f64> = Vec::new();
            for &t in ts.iter().filter(|t| !t.is_nan()) {
                if !distinct.contains(&t) {
                    distinct.push(t);
                }
            }
            if distinct.len() > 1 {
                return Err(format!(
                    "{label}: contrasts.csv gives a series several ref_time values"
                ));
            }
            firsts.push((k.clone(), distinct.first().copied().unwrap_or(f64::NAN)));
        }
        // set(...): equal times collapse, every NaN stays its own element
        let mut set: Vec<f64> = Vec::new();
        for (_, t) in &firsts {
            if t.is_nan() || !set.contains(t) {
                set.push(*t);
            }
        }
        if set.len() == 1 {
            return Ok(Reference::One(Val::Float(set[0])));
        }
        let mut per: PerSeries = Vec::new();
        for ((sid, cond), t) in firsts {
            let cond = Some(clean(&cond))
                .filter(|c| !c.is_empty())
                .unwrap_or_else(|| "default".into());
            let key = (sid, cond);
            match per.iter_mut().find(|(k, _)| *k == key) {
                Some(e) => e.1 = t,
                None => per.push((key, t)),
            }
        }
        return Ok(Reference::Per(per));
    }
    match meta.get("statistics") {
        Some(Value::Object(stats)) if stats.contains_key("ref_time") => {
            match json_val(stats.get("ref_time")) {
                Val::None => Ok(Reference::One(Val::Str("first".into()))),
                v => Ok(Reference::One(Val::Float(v.to_float()?))),
            }
        }
        _ => Ok(Reference::None),
    }
}

type Ids = (
    HashMap<String, Option<String>>,
    HashMap<String, (String, String)>,
    &'static str,
);

/// `_bundle_ids`: (site_id → canonical id or None, site_id → (status, reason) of those without one, where read).
fn bundle_ids(
    folder: &Path,
    obs: &Csv,
    used: &[usize],
    meta: &Value,
    site: bool,
    label: &str,
) -> Result<Ids, String> {
    let si = obs.col("site_id").unwrap();
    let mut sids: Vec<&String> = Vec::new();
    for &i in used {
        if !sids.contains(&&obs.rows[i][si]) {
            sids.push(&obs.rows[i][si]);
        }
    }
    let mut missing = HashMap::new();
    if obs.col("ptm_id").is_some() {
        let col = if site { "ptm_id" } else { "protein" };
        let ci = obs.col(col).ok_or_else(|| {
            format!(
                "{label}: observations.csv lacks {}",
                repr_list(&[col.into()])
            )
        })?;
        let mut per: HashMap<&String, Vec<String>> = HashMap::new();
        for &i in used {
            let v = clean(&obs.rows[i][ci]);
            let e = per.entry(&obs.rows[i][si]).or_default();
            if !e.contains(&v) {
                e.push(v);
            }
        }
        let why = match meta.get("identifiers").and_then(|x| x.get("unresolved")) {
            Some(Value::Object(o)) if !o.is_empty() => {
                let mut kv: Vec<(&String, &Value)> = o.iter().collect();
                kv.sort_by(|a, b| a.0.cmp(b.0));
                kv.iter()
                    .map(|(k, v)| format!("{k} {}", json_val(Some(v)).py_str()))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
            _ => "not stated".into(),
        };
        let mut out: HashMap<String, Option<String>> = HashMap::new();
        let mut seen: HashMap<String, String> = HashMap::new();
        for sid in sids {
            let mut vals: Vec<String> =
                per[sid].iter().filter(|v| !v.is_empty()).cloned().collect();
            vals.sort();
            if vals.len() > 1 {
                return Err(format!(
                    "{label}: site_id {} has several {col} values {}",
                    repr_str(sid),
                    repr_list(&vals)
                ));
            }
            if vals.is_empty() && !site && is_accession(sid) {
                vals = vec![sid.clone()];
            }
            let v = vals.into_iter().next();
            match &v {
                None => {
                    missing.insert(
                        sid.clone(),
                        (
                            "unresolved".to_string(),
                            format!("no {col} in the bundle (metadata.json identifiers.unresolved: {why})"),
                        ),
                    );
                }
                Some(cid) => {
                    if let Some(prev) = seen.get(cid) {
                        return Err(format!(
                            "{label}: site_ids {} and {} share {col} {}; keep one of them in ptmcurve's input",
                            repr_str(prev),
                            repr_str(sid),
                            repr_str(cid)
                        ));
                    }
                    seen.insert(cid.clone(), sid.clone());
                }
            }
            out.insert(sid.clone(), v);
        }
        return Ok((out, missing, "ptm_id"));
    }
    let ids_file = folder.join(IDS);
    if crate::vfs::is_file(&ids_file) {
        let t = Csv::read(&ids_file)?;
        let mut need = vec!["site_id", "id", "status", "reason"];
        if site {
            need.push("input");
        }
        let lacks = t.lacks(&need);
        if !lacks.is_empty() {
            return Err(format!(
                "{label}: {IDS} lacks {}; it is ptmweave map --key site_id output (ptmweave >= 0.2.1)",
                repr_list(&lacks)
            ));
        }
        let c = |n: &str| t.col(n).unwrap();
        let (tsi, tid, tst, tre) = (c("site_id"), c("id"), c("status"), c("reason"));
        let mut unknown: Vec<String> = t
            .rows
            .iter()
            .map(|r| r[tst].clone())
            .filter(|s| !STATUSES.contains(&s.as_str()))
            .collect();
        unknown.sort();
        if let Some(u) = unknown.first() {
            return Err(format!(
                "{label} {IDS}: unknown status {}; known: {}",
                repr_str(u),
                STATUSES.join(", ")
            ));
        }
        let listed: Vec<&String> = t.rows.iter().map(|r| &r[tsi]).collect();
        let mut absent: Vec<String> = sids
            .iter()
            .filter(|s| !listed.contains(s))
            .map(|s| s.to_string())
            .collect();
        absent.sort();
        absent.dedup();
        let mut extra: Vec<String> = listed
            .iter()
            .filter(|s| !sids.contains(s))
            .map(|s| s.to_string())
            .collect();
        extra.sort();
        extra.dedup();
        let mut dup: Vec<String> = listed
            .iter()
            .enumerate()
            .filter(|(i, s)| listed[..*i].contains(s))
            .map(|(_, s)| s.to_string())
            .collect();
        dup.sort();
        if !(absent.is_empty() && extra.is_empty() && dup.is_empty()) {
            let eg = absent.first().or(extra.first()).or(dup.first()).unwrap();
            return Err(format!(
                "{label}: {IDS} must list every site_id of observations.csv once ({} missing, {} not in the data, {} \
                 repeated; e.g. {})",
                absent.len(),
                extra.len(),
                dup.len(),
                repr_str(eg)
            ));
        }
        let mut out = HashMap::new();
        for r in &t.rows {
            let id = clean(&r[tid]);
            let ok = r[tst] == "ok" && !id.is_empty();
            let input = t.col("input").map(|i| r[i].clone()).unwrap_or_default();
            let iso =
                site && ok && is_numbered_isoform(input.trim().split(' ').next().unwrap_or(""));
            out.insert(r[tsi].clone(), (ok && !iso).then_some(id));
            if iso {
                missing.insert(
                    r[tsi].clone(),
                    (
                        "isoform".into(),
                        "a site on a numbered isoform has no id".into(),
                    ),
                );
            } else if !ok {
                let status = if r[tst] != "ok" {
                    r[tst].clone()
                } else {
                    "unknown".into()
                };
                missing.insert(r[tsi].clone(), (status, clean(&r[tre])));
            }
        }
        return Ok((out, missing, "ids.csv"));
    }
    Ok((
        sids.into_iter()
            .map(|s| (s.clone(), Some(s.clone())))
            .collect(),
        missing,
        "site_id",
    ))
}

/// A series' key: (site_id, condition, replicate).
type Group = (String, String, String);

/// `_bundle_rows`: the raw observations of a ptmcurve bundle as the rows of a sheet, one record per (site_id,
/// condition, replicate), one column per time; with what the bundle declares and its record.
pub(super) fn bundle_rows(
    name: &str,
    folder: &Path,
    filter: &[(String, toml::Value)],
    site: bool,
) -> Result<LayerRows, String> {
    let label = format!("ptmcurve bundle {name}");
    for f in ["observations.csv", "metadata.json"] {
        if !crate::vfs::is_file(&folder.join(f)) {
            return Err(format!("{label}: {f} not found"));
        }
    }
    let mpath = folder.join("metadata.json");
    let text =
        crate::vfs::read_to_string(&mpath).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let meta: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", mpath.display()))?;
    let fv = json_val(meta.get("format_version"));
    let known = match fv {
        Val::Int(i) => BUNDLE_FORMATS.contains(&i),
        Val::Float(x) => BUNDLE_FORMATS.iter().any(|&f| f as f64 == x),
        Val::Bool(b) => BUNDLE_FORMATS.contains(&i64::from(b)),
        _ => false,
    };
    if !known {
        return Err(format!(
            "{label}: format_version {}; TFOpt reads ptmcurve bundle formats {} (ptmcurve 0.4.0 to 0.5.x)",
            fv.py_repr(),
            BUNDLE_FORMATS.map(|f| f.to_string()).join(", ")
        ));
    }
    let ds = match meta.get("dataset") {
        Some(Value::Object(o)) => o.clone(),
        _ => serde_json::Map::new(),
    };
    let mut declared: Declaration = HashMap::new();
    declared.insert("time_unit".into(), json_val(ds.get("time_unit")));
    declared.insert("value_type".into(), json_val(ds.get("value_type")));
    let reference = reference_time(folder, &meta, &label)?;
    let obs = Csv::read(&folder.join("observations.csv"))?;
    let lacks = obs.lacks(&["site_id", "condition", "replicate", "time", "value", "used"]);
    if !lacks.is_empty() {
        return Err(format!(
            "{label}: observations.csv lacks {}",
            repr_list(&lacks)
        ));
    }
    let col = |n: &str| obs.col(n).unwrap();
    let (si, ci, ri, ti, vi, ui) = (
        col("site_id"),
        col("condition"),
        col("replicate"),
        col("time"),
        col("value"),
        col("used"),
    );
    let n_all = obs.rows.len();
    let used: Vec<usize> = (0..n_all)
        .filter(|&i| ["true", "1", "yes"].contains(&obs.rows[i][ui].trim().to_lowercase().as_str()))
        .collect();
    let n_used = used.len();
    let (id_of, missing, ids_from) = bundle_ids(folder, &obs, &used, &meta, site, &label)?;
    let id = |i: usize| id_of[&obs.rows[i][si]].clone();
    // the kind of each id, in order of appearance
    let mut kinds: Vec<(String, (bool, String))> = Vec::new();
    for &i in &used {
        if let Some(cid) = id(i) {
            if kinds.iter().any(|(c, _)| *c == cid) {
                continue;
            }
            let (_, psite, kind) = parse_id(&cid).map_err(|_| {
                format!(
                    "{label}: the id {} (from {ids_from}) is not a canonical id; TFOpt joins only on \
                     PROTEIN-RESIDUE-POSITION-PTM",
                    repr_str(&cid)
                )
            })?;
            kinds.push((cid, (!psite.is_empty(), kind.unwrap_or_default())));
        }
    }
    let mut other: Vec<String> = kinds
        .iter()
        .filter(|(_, (s, _))| *s != site)
        .map(|(c, _)| c.clone())
        .collect();
    other.sort();
    if let Some(first) = other.first() {
        return Err(format!(
            "{label}: {} {} in a bundle of a {} layer (e.g. {}); a bundle holds one kind",
            other.len(),
            if site { "protein ids" } else { "site ids" },
            if site { "site" } else { "protein" },
            repr_str(first)
        ));
    }
    let kind_of = |cid: &Option<String>| -> String {
        cid.as_ref()
            .and_then(|c| kinds.iter().find(|(k, _)| k == c))
            .map(|(_, (_, p))| p.clone())
            .unwrap_or_default()
    };
    // a cell of the frame TFOpt filters: the file's columns, then `id` and `ptm` (derived)
    let cell = |i: usize, name: &str| -> Option<Val> {
        match name {
            "id" => Some(id(i).map_or(Val::None, Val::Str)),
            "ptm" => Some(Val::Str(kind_of(&id(i)))),
            _ => obs.col(name).map(|c| Val::Str(obs.rows[i][c].clone())),
        }
    };
    let mut rows = used;
    for (column, want) in filter {
        let cname = column.trim().to_lowercase().replace(' ', "_");
        if cname != "id" && cname != "ptm" && obs.col(&cname).is_none() {
            return Err(format!(
                "{label}: where names the column {}, which the bundle does not have",
                repr_str(column)
            ));
        }
        let text = |v: &Val| if cname == "ptm" { ptm(v) } else { v.clean() };
        let wanted: Vec<String> = match want {
            toml::Value::Array(a) => a.iter().map(|w| text(&Val::from_toml(w))).collect(),
            w => vec![text(&Val::from_toml(w))],
        };
        rows.retain(|&i| wanted.contains(&text(&cell(i, &cname).unwrap())));
    }
    let tech_col = obs.col("tech_replicate");
    let tech = |i: usize| tech_col.map(|c| clean(&obs.rows[i][c])).unwrap_or_default();
    let tech_replicates = rows.iter().any(|&i| !tech(i).is_empty());
    // (row, site_id, condition, replicate, time, value), rows without a time or a value dropped
    let mut kept = Vec::new();
    for &i in &rows {
        let r = &obs.rows[i];
        let (rep, t) = (clean(&r[ri]), tech(i));
        let rep = if t.is_empty() {
            rep
        } else {
            format!("{rep}.{t}")
        };
        let cond = Some(clean(&r[ci]))
            .filter(|c| !c.is_empty())
            .unwrap_or_else(|| "default".into());
        let time = super::super::py::py_float_parse(&r[ti]).unwrap_or(f64::NAN);
        let value = super::super::py::py_float_parse(&r[vi]).unwrap_or(f64::NAN);
        if time.is_nan() || value.is_nan() {
            continue;
        }
        kept.push((i, r[si].clone(), cond, rep, time, value));
    }
    let mut grid: Vec<f64> = Vec::new();
    for k in &kept {
        if !grid.contains(&k.4) {
            grid.push(k.4);
        }
    }
    grid.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let times: Vec<String> = grid.iter().map(|&t| format_time(t)).collect();
    // groupby(["site_id", "condition", "replicate"], sort=False): groups in order of appearance
    let mut groups: Vec<(Group, Vec<(f64, f64)>)> = Vec::new();
    for (_, sid, cond, rep, t, v) in &kept {
        let key = (sid.clone(), cond.clone(), rep.clone());
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some(g) => g.1.push((*t, *v)),
            None => groups.push((key, vec![(*t, *v)])),
        }
    }
    let mut records = Vec::new();
    let mut values = Vec::new();
    let mut miss = Vec::new();
    for ((sid, cond, rep), tv) in &groups {
        if tv
            .iter()
            .enumerate()
            .any(|(j, (t, _))| tv[..j].iter().any(|(u, _)| u == t))
        {
            return Err(format!(
                "{label}: site_id {} has two values at one time in condition {}, replicate {}",
                repr_str(sid),
                repr_str(cond),
                repr_str(rep)
            ));
        }
        let cid = id_of[sid].clone();
        let mut rec: Record = HashMap::new();
        rec.insert("ptm_id".into(), Val::Str(cid.clone().unwrap_or_default()));
        rec.insert("condition".into(), Val::Str(cond.clone()));
        rec.insert("replicate".into(), Val::Str(rep.clone()));
        rec.insert("site_id".into(), Val::Str(sid.clone()));
        miss.push(cid.is_none().then(|| missing[sid].clone()));
        records.push(rec);
        values.push(
            grid.iter()
                .map(|g| {
                    Val::Float(
                        tv.iter()
                            .find(|(t, _)| t == g)
                            .map_or(f64::NAN, |(_, v)| *v),
                    )
                })
                .collect(),
        );
    }
    let per_series = match reference {
        Reference::None => None,
        Reference::One(v) => {
            declared.insert("baseline".into(), v);
            None
        }
        // contrasts.csv is keyed by site_id; the rows by canonical id
        Reference::Per(per) => {
            let mut out: PerSeries = Vec::new();
            for ((sid, cond), t) in per {
                if let Some(Some(cid)) = id_of.get(&sid) {
                    let key = (cid.clone(), cond);
                    match out.iter_mut().find(|(k, _)| *k == key) {
                        Some(e) => e.1 = t,
                        None => out.push((key, t)),
                    }
                }
            }
            Some(out)
        }
    };
    let mut without: Vec<&String> = missing.keys().collect();
    without.sort();
    let files: Vec<String> = BUNDLE_FILES
        .iter()
        .filter(|n| crate::vfs::is_file(&folder.join(n)))
        .map(|n| n.to_string())
        .collect();
    let record = json!({
        "bundle": name, "package_version": meta.get("version").cloned().unwrap_or(Value::Null),
        "format_version": meta.get("format_version").cloned().unwrap_or(Value::Null), "rows": n_all,
        "rows_used": n_used, "rows_layer": kept.len(), "tech_replicates": tech_replicates, "curves_read": false,
        "ids_from": ids_from, "site_ids_without_id": without, "files": files,
    });
    Ok(LayerRows {
        numbers: (2..records.len() + 2).collect(),
        records,
        times,
        values,
        label,
        missing: miss,
        bundle: Some(BundleInfo {
            declared,
            per_series,
            record,
            files,
        }),
    })
}
