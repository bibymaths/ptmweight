//! A layer read from the raw observations of a ptmcurve bundle (`_bundle_layer` of `kinopt/inputs/study.py`).
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use toml::Table;

use super::ids::{is_accession, parse_id, read_text_table, TextTable, STATUSES};
use super::study::{
    declaration, filter_rows, fold_changes, json_cell, Entity, LayerRead, LayerRow, Raw,
    BUNDLE_FORMATS, DEFAULT_CONDITION, IDS,
};
use super::text::{
    fmt_g, py_json_repr, py_list_repr, py_parse_float, py_str_repr, text as cell_text, Cell,
};
use super::timecols::unit_factor;
use super::InputError;

fn err<T>(m: impl Into<String>) -> Result<T, InputError> {
    Err(InputError(m.into()))
}

fn txt(s: &str) -> String {
    cell_text(&Cell::Str(s.to_string()))
}

/// `_numbered_isoform`: the entity written as `ACC-n` (also `sp|ACC-n|NAME`, `ACC-n|NAME`), or None.
fn numbered_isoform(text: &str) -> Option<String> {
    let t = txt(text);
    let word = t.split(' ').next().unwrap_or("");
    let parts: Vec<&str> = word.split('|').collect();
    let word = if parts.len() == 3 && (parts[0] == "sp" || parts[0] == "tr") {
        parts[1]
    } else {
        parts[0]
    };
    let (acc, iso) = word.rsplit_once('-')?;
    (!acc.is_empty()
        && !iso.is_empty()
        && iso.bytes().all(|b| b.is_ascii_digit())
        && is_accession(acc))
    .then(|| word.to_string())
}

fn is_protein_id(t: &str) -> bool {
    parse_id(t).is_ok_and(|i| i.site.is_none())
}

type Ids = (
    HashMap<String, Option<String>>,
    HashMap<String, (String, String)>,
    &'static str,
);

fn bundle_ids(
    folder: &Path,
    obs: &TextTable,
    sids: &[String],
    meta: &Value,
    site: bool,
    label: &str,
) -> Result<Ids, InputError> {
    let mut missing = HashMap::new();
    let sid_col = obs.col("site_id").unwrap();
    if obs.col("ptm_id").is_some() {
        let col = if site { "ptm_id" } else { "protein" };
        let ci = obs
            .col(col)
            .ok_or_else(|| InputError(format!("study: {label}: observations.csv lacks {col}")))?;
        let mut per: HashMap<&String, BTreeSet<String>> = HashMap::new();
        for r in &obs.rows {
            per.entry(&r[sid_col]).or_default().insert(txt(&r[ci]));
        }
        let unresolved = meta.get("identifiers").and_then(|i| i.get("unresolved"));
        let why = match unresolved {
            Some(Value::Object(o)) if !o.is_empty() => o
                .iter()
                .map(|(k, v)| format!("{k} {}", json_cell(v).py_str()))
                .collect::<Vec<_>>()
                .join(", "),
            _ => "not stated".into(),
        };
        let mut out: HashMap<String, Option<String>> = HashMap::new();
        for sid in sids {
            let mut vals: Vec<String> =
                per[sid].iter().filter(|v| !v.is_empty()).cloned().collect();
            if vals.len() > 1 {
                return err(format!(
                    "study: {label}: site_id {} has several {col} values {}",
                    py_str_repr(sid),
                    py_list_repr(&vals)
                ));
            }
            if vals.is_empty() && !site && is_protein_id(sid) {
                vals = vec![sid.clone()];
            }
            let v = vals.into_iter().next();
            if v.is_none() {
                missing.insert(
                    sid.clone(),
                    (
                        "unresolved".to_string(),
                        format!(
                            "no {col} in the bundle (metadata.json identifiers.unresolved: {why})"
                        ),
                    ),
                );
            }
            out.insert(sid.clone(), v);
        }
        let mut seen: HashMap<&String, &String> = HashMap::new();
        for sid in sids {
            if let Some(cid) = &out[sid] {
                if let Some(prev) = seen.get(cid) {
                    return err(format!(
                        "study: {label}: site_ids {} and {} share {col} {} (multiplicity variants); keep one of them in \
                         ptmcurve's input",
                        py_str_repr(prev),
                        py_str_repr(sid),
                        py_str_repr(cid)
                    ));
                }
                seen.insert(cid, sid);
            }
        }
        return Ok((out, missing, "ptm_id"));
    }
    let path = folder.join(IDS);
    if crate::vfs::is_file(&path) {
        let t = read_text_table(&path, &format!("study: {label}: {IDS}"))?;
        let need: Vec<String> = ["id", "reason", "site_id", "status"]
            .into_iter()
            .filter(|c| t.col(c).is_none())
            .map(String::from)
            .collect();
        if !need.is_empty() {
            return err(format!(
                "study: {label}: {IDS} lacks {}; it is ptmweave map --key site_id output (ptmweave >= 0.2.1)",
                py_list_repr(&need)
            ));
        }
        let g = |r: &Vec<String>, c: &str| r[t.col(c).unwrap()].clone();
        let unknown: BTreeSet<String> = t
            .rows
            .iter()
            .map(|r| g(r, "status"))
            .filter(|s| !STATUSES.contains(&s.as_str()))
            .collect();
        if let Some(u) = unknown.iter().next() {
            return err(format!(
                "study: {label} {IDS}: ptmweave status {} is not part of the id contract (known: {})",
                py_str_repr(u),
                STATUSES.join(", ")
            ));
        }
        let listed: Vec<String> = t.rows.iter().map(|r| g(r, "site_id")).collect();
        let mut once = BTreeSet::new();
        let mut dup: Vec<String> = listed
            .iter()
            .filter(|s| !once.insert(*s))
            .cloned()
            .collect();
        dup.sort();
        let have: BTreeSet<&String> = listed.iter().collect();
        let want: BTreeSet<&String> = sids.iter().collect();
        let absent: Vec<&String> = want.difference(&have).copied().collect();
        let extra: Vec<&String> = have.difference(&want).copied().collect();
        if !dup.is_empty() || !absent.is_empty() || !extra.is_empty() {
            let e = absent
                .first()
                .or(extra.first())
                .copied()
                .or(dup.first())
                .unwrap();
            return err(format!(
                "study: {label}: {IDS} must list every site_id of observations.csv once ({} missing, {} not in the \
                 data, {} repeated; e.g. {})",
                absent.len(),
                extra.len(),
                dup.len(),
                py_str_repr(e)
            ));
        }
        if site && t.col("input").is_none() {
            return err(format!(
                "study: {label}: {IDS} lacks the column input (the entity as written), needed to find sites on \
                 numbered isoforms; it is ptmweave map --key site_id output (ptmweave >= 0.2.1)"
            ));
        }
        let mut out = HashMap::new();
        for r in &t.rows {
            let (sid, status) = (g(r, "site_id"), g(r, "status"));
            let ok = status == "ok" && !txt(&g(r, "id")).is_empty();
            let iso = if site && ok {
                numbered_isoform(&t.col("input").map_or(String::new(), |c| r[c].clone()))
            } else {
                None
            };
            out.insert(sid.clone(), (ok && iso.is_none()).then(|| txt(&g(r, "id"))));
            if let Some(iso) = iso {
                missing.insert(
                    sid,
                    (
                        "isoform".into(),
                        format!(
                            "site on numbered isoform {iso}: -1 need not be the canonical sequence, so it has no \
                             canonical id (as ptmcurve 0.5.0)"
                        ),
                    ),
                );
            } else if !ok {
                missing.insert(sid, (status, txt(&g(r, "reason"))));
            }
        }
        return Ok((out, missing, IDS));
    }
    Ok((
        sids.iter().map(|s| (s.clone(), Some(s.clone()))).collect(),
        missing,
        "site_id",
    ))
}

/// `_bundle_reference`: the reference time and where it was read (`contrasts.csv`, else `metadata.json`).
fn bundle_reference(
    folder: &Path,
    meta: &Value,
    label: &str,
) -> Result<(Option<Value>, Option<&'static str>), InputError> {
    let con = folder.join("contrasts.csv");
    if crate::vfs::is_file(&con) {
        let c = read_text_table(&con, &format!("study: {label}: contrasts.csv"))?;
        let (Some(s), Some(k), Some(rt)) =
            (c.col("site_id"), c.col("condition"), c.col("ref_time"))
        else {
            return err(format!(
                "study: {label}: contrasts.csv lacks site_id, condition or ref_time"
            ));
        };
        let mut groups: Vec<((String, String), Vec<f64>)> = Vec::new();
        for r in &c.rows {
            let key = (r[s].clone(), r[k].clone());
            let v = py_parse_float(&r[rt]).unwrap_or(f64::NAN);
            match groups.iter_mut().find(|(g, _)| *g == key) {
                Some((_, vs)) => vs.push(v),
                None => groups.push((key, vec![v])),
            }
        }
        let mut times: Vec<f64> = Vec::new();
        for (_, vs) in &groups {
            let distinct: BTreeSet<u64> = vs
                .iter()
                .filter(|v| !v.is_nan())
                .map(|v| v.to_bits())
                .collect();
            if distinct.len() > 1 {
                return err(format!(
                    "study: {label}: contrasts.csv gives a series several ref_time values"
                ));
            }
            let first = vs.iter().copied().find(|v| !v.is_nan()).unwrap_or(f64::NAN);
            if first.is_nan() || !times.contains(&first) {
                times.push(first);
            }
        }
        if times.len() > 1 {
            let mut sorted = times.clone();
            sorted.sort_by(f64::total_cmp);
            return err(format!(
                "study: {label}: contrasts.csv gives the series different reference times ({}); KinOpt fits one \
                 reference time",
                sorted.iter().map(|x| fmt_g(*x)).collect::<Vec<_>>().join(", ")
            ));
        }
        let t = times.first().copied().unwrap_or(f64::NAN);
        return Ok((Some(json!(t)), Some("contrasts.csv")));
    }
    if let Some(Value::Object(stats)) = meta.get("statistics") {
        if let Some(rt) = stats.get("ref_time") {
            let v = match rt {
                Value::Null => json!("first"),
                other => json!(json_cell(other).to_numeric()),
            };
            return Ok((Some(v), Some("metadata.json statistics.ref_time")));
        }
    }
    Ok((None, None))
}

/// `_bundle_layer`: the layer, and the files read.
pub fn bundle_layer(
    folder: &Path,
    value: &str,
    site: bool,
    filter: &Table,
    config: &HashMap<String, Raw>,
) -> Result<(LayerRead, Vec<PathBuf>), InputError> {
    let label = format!("bundle {value}");
    let (obs_path, meta_path) = (
        folder.join("observations.csv"),
        folder.join("metadata.json"),
    );
    for f in [&obs_path, &meta_path] {
        if !crate::vfs::is_file(&f) {
            return err(format!(
                "study: {label}: {} not found",
                f.file_name().unwrap().to_string_lossy()
            ));
        }
    }
    let meta: Value = crate::vfs::read_to_string(&meta_path)
        .map_err(|e| e.to_string())
        .and_then(|t| serde_json::from_str(&t).map_err(|e| e.to_string()))
        .map_err(|e| InputError(format!("study: {label}: cannot read metadata.json: {e}")))?;
    let fv = meta.get("format_version").cloned().unwrap_or(Value::Null);
    if !fv.as_i64().is_some_and(|v| BUNDLE_FORMATS.contains(&v)) {
        return err(format!(
            "study: {label}: format_version {}; KinOpt reads ptmcurve bundle formats {} (ptmcurve 0.4.0–0.5.x)",
            py_json_repr(&fv),
            BUNDLE_FORMATS.map(|v| v.to_string()).join(", ")
        ));
    }
    let ds = meta.get("dataset").cloned().unwrap_or(Value::Null);
    let mut declared: HashMap<String, Raw> = HashMap::new();
    declared.insert(
        "time_unit".into(),
        Raw::Json(ds.get("time_unit").cloned().unwrap_or(Value::Null)),
    );
    declared.insert(
        "value_type".into(),
        Raw::Json(ds.get("value_type").cloned().unwrap_or(Value::Null)),
    );
    let (reference, ref_from) = bundle_reference(folder, &meta, &label)?;
    if let Some(r) = reference {
        declared.insert("baseline".into(), Raw::Json(r));
    }
    let decl = declaration(&label, &declared, config, "metadata.json")?;
    let obs_all = read_text_table(&obs_path, &format!("study: {label}: observations.csv"))?;
    let need: Vec<String> = ["condition", "replicate", "site_id", "time", "used", "value"]
        .into_iter()
        .filter(|c| obs_all.col(c).is_none())
        .map(String::from)
        .collect();
    if !need.is_empty() {
        return err(format!(
            "study: {label}: observations.csv lacks {}",
            py_list_repr(&need)
        ));
    }
    let n_all = obs_all.rows.len();
    let uc = obs_all.col("used").unwrap();
    let mut obs = TextTable {
        header: obs_all.header.clone(),
        rows: Vec::new(),
    };
    for r in &obs_all.rows {
        if ["true", "1", "yes"].contains(&r[uc].trim().to_lowercase().as_str()) {
            obs.rows.push(r.clone());
        }
    }
    let n_used = obs.rows.len();
    let sc = obs.col("site_id").unwrap();
    let mut sids: Vec<String> = Vec::new();
    for r in &obs.rows {
        if !sids.contains(&r[sc]) {
            sids.push(r[sc].clone());
        }
    }
    let (id_of, missing, ids_from) = bundle_ids(folder, &obs, &sids, &meta, site, &label)?;
    let gone: Vec<bool> = obs
        .rows
        .iter()
        .map(|r| missing.contains_key(&r[sc]))
        .collect();
    let bad: BTreeSet<&String> = id_of
        .values()
        .flatten()
        .filter(|c| parse_id(c).is_err())
        .collect();
    if let Some(b) = bad.iter().next() {
        let hint = match ids_from {
            "site_id" => "a format 2 bundle has no ptm_id: put ids.csv (ptmweave map --key site_id) in the bundle \
                          folder, or smooth again with ptmcurve >= 0.5.0 (format 3)"
                .to_string(),
            "ptm_id" => "fix the bundle's ptm_id".to_string(),
            _ => format!("fix {IDS}"),
        };
        return err(format!(
            "study: {label}: {} id(s) from {ids_from} are not canonical ids (e.g. {}); {hint}",
            bad.len(),
            py_str_repr(b)
        ));
    }
    let rows_without_id = gone.iter().filter(|g| **g).count();
    obs.rows = obs
        .rows
        .into_iter()
        .zip(&gone)
        .filter(|(_, g)| !**g)
        .map(|(r, _)| r)
        .collect();
    let other: BTreeSet<&String> = obs
        .rows
        .iter()
        .map(|r| id_of[&r[sc]].as_ref().unwrap())
        .filter(|c| parse_id(c).unwrap().site.is_some() != site)
        .collect();
    if let Some(o) = other.iter().next() {
        return err(format!(
            "study: {label}: {} {} in a bundle of a {} layer (e.g. {}); a bundle holds one kind",
            other.len(),
            if site { "protein ids" } else { "site ids" },
            if site { "site" } else { "protein" },
            py_str_repr(o)
        ));
    }
    obs.header.push("id".into());
    obs.header.push("ptm".into());
    for r in obs.rows.iter_mut() {
        let id = id_of[&r[sc]].clone().unwrap();
        let ptm = parse_id(&id).unwrap().ptm().unwrap_or("").to_string();
        r.push(id);
        r.push(ptm);
    }
    let all: Vec<usize> = (0..obs.rows.len()).collect();
    let keep = filter_rows(
        &obs.header,
        &all,
        &|r, c| Cell::Str(obs.rows[r][c].clone()),
        filter,
        &label,
    )?;
    let col = |n: &str| obs.col(n);
    let (cc, rc, tc, vc, ic) = (
        col("condition").unwrap(),
        col("replicate").unwrap(),
        col("time").unwrap(),
        col("value").unwrap(),
        col("id").unwrap(),
    );
    let tech = col("tech_replicate");
    let sigma = col("sigma");
    struct Ob {
        key: (String, String, String),
        time: f64,
        value: f64,
    }
    let mut obs_rows: Vec<Ob> = Vec::new();
    let (mut any_tech, mut sigma_present) = (false, false);
    for &r in &keep {
        let row = &obs.rows[r];
        let t = tech.map_or(String::new(), |c| txt(&row[c]));
        any_tech |= !t.is_empty();
        let rep = txt(&row[rc]);
        let replicate = if t.is_empty() {
            rep
        } else {
            format!("{rep}.{t}")
        };
        let condition = match txt(&row[cc]) {
            c if c.is_empty() => DEFAULT_CONDITION.to_string(),
            c => c,
        };
        let time = py_parse_float(&row[tc]).unwrap_or(f64::NAN);
        let value = py_parse_float(&row[vc]).unwrap_or(f64::NAN);
        if time.is_nan() || value.is_nan() {
            continue;
        }
        if let Some(c) = sigma {
            sigma_present |= py_parse_float(&row[c]).is_some_and(f64::is_finite);
        }
        obs_rows.push(Ob {
            key: (row[ic].clone(), condition, replicate),
            time,
            value,
        });
    }
    let mut seen_pairs = BTreeSet::new();
    for o in &obs_rows {
        if !seen_pairs.insert((o.key.clone(), o.time.to_bits())) {
            return err(format!(
                "study: {label}: {} has several values at time {} in condition {} replicate {}",
                o.key.0,
                fmt_g(o.time),
                py_str_repr(&o.key.1),
                py_str_repr(&o.key.2)
            ));
        }
    }
    let mut order: Vec<(String, String, String)> = Vec::new();
    for o in &obs_rows {
        if !order.contains(&o.key) {
            order.push(o.key.clone());
        }
    }
    let mut times: Vec<f64> = Vec::new();
    for o in &obs_rows {
        if !times.contains(&o.time) {
            times.push(o.time);
        }
    }
    times.sort_by(f64::total_cmp);
    let mut wide = vec![vec![f64::NAN; times.len()]; order.len()];
    for o in &obs_rows {
        let i = order.iter().position(|k| *k == o.key).unwrap();
        let j = times.iter().position(|t| *t == o.time).unwrap();
        wide[i][j] = o.value;
    }
    let (values, usable) = fold_changes(&wide, &times, &decl, &label)?;
    let factor = unit_factor(&decl.time_unit).map_err(InputError)?;
    let minutes: Vec<f64> = times.iter().map(|t| t * factor).collect();
    let rows: Vec<LayerRow> = order
        .iter()
        .zip(values)
        .map(|((id, condition, replicate), v)| LayerRow {
            e: Entity {
                label: id.clone(),
                id: Some(id.clone()),
                gene: String::new(),
                status: "ok".into(),
                reason: String::new(),
            },
            condition: condition.clone(),
            replicate: replicate.clone(),
            state: String::new(),
            values: v,
        })
        .collect();
    let mut without: Vec<&String> = missing.keys().collect();
    without.sort();
    let record = json!({
        "bundle": value, "package_version": meta.get("version").cloned().unwrap_or(Value::Null),
        "format_version": fv, "rows": n_all, "rows_used": n_used, "rows_layer": obs_rows.len(),
        "tech_replicates": any_tech, "sigma_present": sigma_present, "sigma_used": false,
        "noise_sd_present": obs.col("noise_sd").is_some(), "curves_read": false, "series_baseline_read": false,
        "reference_time_from": ref_from, "ids_from": ids_from, "rows_without_id": rows_without_id,
        "site_ids_without_id": without, "identifiers": meta.get("identifiers").cloned().unwrap_or(Value::Null),
    });
    let files: Vec<PathBuf> = [
        obs_path,
        meta_path,
        folder.join("contrasts.csv"),
        folder.join(IDS),
    ]
    .into_iter()
    .filter(|f| crate::vfs::is_file(&f))
    .collect();
    Ok((
        LayerRead {
            source_label: label,
            decl,
            rows,
            minutes,
            usable,
            bundle_record: Some(record),
        },
        files,
    ))
}
