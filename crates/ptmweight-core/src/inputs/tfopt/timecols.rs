//! Time columns of input1 and input3 (TFOpt `processing/timecols.py`): every time column is named by its time, in
//! the declared `time_unit` (s, min or h); the model works in minutes.
use std::path::Path;

use super::py::{fmt_g, py_float_parse, repr_floats, repr_str, Val};
use crate::config::py_float;

/// `UNIT_NAMES`: the declared units and their spellings.
const UNIT_NAMES: [(&str, &[&str]); 3] = [
    ("s", &["s", "sec", "second", "seconds"]),
    ("min", &["min", "mins", "minute", "minutes"]),
    ("h", &["h", "hr", "hour", "hours"]),
];
const RTOL: f64 = 1e-9;

/// `unit_name`: the canonical name of a declared time unit.
pub fn unit_name(v: &Val) -> Result<&'static str, String> {
    if !matches!(v, Val::None) {
        let text = v.py_str().trim().to_lowercase();
        if let Some((unit, _)) = UNIT_NAMES.iter().find(|(_, a)| a.contains(&text.as_str())) {
            return Ok(unit);
        }
    }
    Err(format!(
        "time_unit must be declared as one of s, min, h, got {}; no unit is assumed",
        v.py_repr()
    ))
}

/// `to_minutes`, for a canonical unit (seconds are divided by 60, so 240 s is exactly 4 min).
pub fn to_minutes(t: f64, unit: &str) -> f64 {
    match unit {
        "s" => t / 60.0,
        "h" => t * 60.0,
        _ => t,
    }
}

/// `parse_time_header`: the time a header names (a finite number), or None.
pub fn parse_time_header(name: &str) -> Option<f64> {
    let s = name.trim();
    if s.is_empty() {
        return None;
    }
    py_float_parse(s).filter(|v| v.is_finite())
}

/// `format_time`: an integer without a decimal point, else Python's repr.
pub fn format_time(t: f64) -> String {
    if t.fract() == 0.0 && t.is_finite() {
        if t == 0.0 {
            "0".into()
        } else {
            format!("{t:.0}")
        }
    } else {
        py_float(t)
    }
}

/// `check_header`: refuse a CSV whose header names a column twice (cells stripped, BOM ignored).
pub fn check_header(path: &Path) -> Result<(), String> {
    let text = crate::vfs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .from_reader(text.as_bytes());
    let cells: Vec<String> = match rdr.records().next() {
        Some(r) => r
            .map_err(|e| format!("{}: {e}", path.display()))?
            .iter()
            .map(|c| c.trim().to_string())
            .collect(),
        None => Vec::new(),
    };
    let mut twice: Vec<&String> = cells
        .iter()
        .filter(|c| cells.iter().filter(|d| d == c).count() > 1)
        .collect();
    twice.sort();
    twice.dedup();
    if twice.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{}: column(s) {} appear more than once in the header",
            path.display(),
            twice
                .iter()
                .map(|c| repr_str(c))
                .collect::<Vec<_>>()
                .join(", ")
        ))
    }
}

fn is_positional(c: &str) -> bool {
    // ^x\d+(_.*)?$ , case-insensitive
    let b = c.trim().as_bytes();
    if b.len() < 2 || !(b[0] == b'x' || b[0] == b'X') {
        return false;
    }
    let digits = b[1..].iter().take_while(|c| c.is_ascii_digit()).count();
    digits > 0 && (b.len() == 1 + digits || b[1 + digits] == b'_')
}

/// `time_columns`: the labels of the time columns (every column that is not an identifier), checked; with a grid
/// (minutes) the columns must be exactly these times.
pub fn time_columns(
    columns: &[String],
    ids: &[&str],
    grid: Option<&[f64]>,
    time_unit: &str,
    what: &str,
) -> Result<Vec<String>, String> {
    let cols: Vec<String> = columns
        .iter()
        .filter(|c| !ids.contains(&c.as_str()))
        .cloned()
        .collect();
    if cols.is_empty() {
        return Err(format!("{what}: no time columns"));
    }
    let positional: Vec<&String> = cols.iter().filter(|c| is_positional(c)).collect();
    if let (Some(first), Some(last)) = (positional.first(), positional.last()) {
        return Err(format!(
            "{what}: time columns are named by position ({first}..{last}). A time column is named by its time \
             (0, 0.5, 4). Convert the file once with: phoskintime convert-times {what}.csv --times <one time per \
             column, e.g. 0,0.5,4> --out {what}_times.csv"
        ));
    }
    let times: Vec<Option<f64>> = cols.iter().map(|c| parse_time_header(c)).collect();
    let bad: Vec<&str> = cols
        .iter()
        .zip(&times)
        .filter(|(_, t)| t.is_none())
        .map(|(c, _)| c.as_str())
        .take(5)
        .collect();
    if !bad.is_empty() {
        return Err(format!(
            "{what}: column(s) {} are neither an identifier nor a time; a time column is named by its time (0, 0.5, 4)",
            bad.join(", ")
        ));
    }
    let times: Vec<f64> = times.into_iter().map(Option::unwrap).collect();
    if let Some(g) = grid {
        if cols.len() != g.len() {
            return Err(format!(
                "{what} has {} time columns; expected {}",
                cols.len(),
                g.len()
            ));
        }
    }
    unit_name(&Val::Str(time_unit.into()))?;
    for w in times.windows(2) {
        if w[1] == w[0] {
            return Err(format!(
                "{what}: two columns of time {}; each time has one column",
                fmt_g(w[0])
            ));
        }
        if w[1] < w[0] {
            return Err(format!(
                "{what}: time columns are not sorted by time ({} before {})",
                fmt_g(w[0]),
                fmt_g(w[1])
            ));
        }
    }
    if let Some(g) = grid {
        let unit = unit_name(&Val::Str(time_unit.into()))?;
        let same = times
            .iter()
            .zip(g)
            .all(|(&t, &m)| super::py::isclose(to_minutes(t, unit), m, RTOL, 1e-12));
        if !same {
            return Err(format!(
                "{what}: the time columns {} ({time_unit}) are not the configured time points {} (min)",
                repr_floats(&times),
                repr_floats(g)
            ));
        }
    }
    Ok(cols)
}
