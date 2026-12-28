//! Time columns named by their time (`kinopt/local/utils/timecols.py`).
use super::text::{fmt_g, py_parse_float};
use crate::config::py_float;

/// `parse_time_header`: the finite number a header names, or None.
pub fn parse_time_header(name: &str) -> Option<f64> {
    let s = name.trim();
    if s.is_empty() {
        return None;
    }
    py_parse_float(s).filter(|v| v.is_finite())
}

/// `format_time`: `4` for whole numbers, else the shortest text that reads back as the same float.
pub fn format_time(t: f64) -> String {
    if t.is_finite() && t.fract() == 0.0 {
        format!("{t:.0}")
    } else {
        py_float(t)
    }
}

/// `unit_factor`: minutes per unit.
pub fn unit_factor(unit: &str) -> Result<f64, String> {
    match unit {
        "min" => Ok(1.0),
        "h" => Ok(60.0),
        "s" => Ok(1.0 / 60.0),
        _ => Err(format!(
            "time_unit must be declared as one of min, h, s; got {}",
            super::text::py_str_repr(unit)
        )),
    }
}

/// `_X`: `x1`, `X2_a`, … (positional headers of KinOpt up to 0.11).
fn positional(s: &str) -> bool {
    let s = s.trim();
    let Some(rest) = s.strip_prefix(['x', 'X']) else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && (rest.len() == digits || rest.as_bytes()[digits] == b'_')
}

/// `time_columns`: the labels of the time columns, in time order.
pub fn time_columns(columns: &[String], what: &str) -> Result<Vec<String>, String> {
    let xs: Vec<&String> = columns.iter().filter(|c| positional(c)).collect();
    if !xs.is_empty() {
        let shown: Vec<&str> = xs.iter().take(3).map(|s| s.as_str()).collect();
        return Err(format!(
            "{what}: the columns {}{} are positional and do not say which time they are. Name each column by its \
             time (0, 0.5, 4, ...); `phoskintime convert-times` renames them from a list of times.",
            shown.join(", "),
            if xs.len() > 3 { ", ..." } else { "" }
        ));
    }
    let named: Vec<(&String, f64)> = columns
        .iter()
        .filter_map(|c| parse_time_header(c).map(|v| (c, v)))
        .collect();
    if named.is_empty() {
        return Err(format!(
            "{what}: no time columns (a time column's header is its time, e.g. 0, 0.5, 4)"
        ));
    }
    for w in named.windows(2) {
        let (a, b) = (w[0].1, w[1].1);
        if b == a {
            return Err(format!(
                "{what}: two columns of time {}; each time has one column",
                fmt_g(a)
            ));
        }
        if b < a {
            return Err(format!(
                "{what}: time columns are not sorted by time ({} before {})",
                fmt_g(a),
                fmt_g(b)
            ));
        }
    }
    Ok(named.into_iter().map(|(c, _)| c.clone()).collect())
}

/// `column_minutes`.
pub fn column_minutes(labels: &[String], unit: &str) -> Result<Vec<f64>, String> {
    let f = unit_factor(unit)?;
    Ok(labels
        .iter()
        .map(|c| parse_time_header(c).unwrap() * f)
        .collect())
}

/// Python's `math.isclose`.
pub fn isclose(a: f64, b: f64, rel: f64, abs: f64) -> bool {
    a == b || (a - b).abs() <= (rel * b.abs().max(a.abs())).max(abs)
}

/// `check_grid`: refuse times that are not the configured `time_points` (relative 1e-9).
pub fn check_grid(minutes: &[f64], grid: &[f64], what: &str) -> Result<(), String> {
    if grid.len() != minutes.len()
        || minutes
            .iter()
            .zip(grid)
            .any(|(a, b)| !isclose(*a, *b, 1e-9, 1e-12))
    {
        let shown: Vec<f64> = minutes
            .iter()
            .map(|m| py_parse_float(&fmt_g(*m)).unwrap())
            .collect();
        return Err(format!(
            "{what}: its times {} (min) are not the configured time_points {} (min); time_points is an optional \
             check, remove it to use the headers",
            super::text::py_float_list(&shown),
            super::text::py_float_list(grid)
        ));
    }
    Ok(())
}
