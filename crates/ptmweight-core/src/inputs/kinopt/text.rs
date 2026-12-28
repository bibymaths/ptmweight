//! What the Python tool's text handling does, where the port depends on it: Python's `repr`, `float()` and `{:g}`,
//! pandas' cells (`dtype=object`, its default NA strings), and NumPy's summation order.
use std::fmt::Write as _;

use crate::config::py_float;

/// pandas' default NA strings (`pandas._libs.parsers.STR_NA_VALUES`, pandas 3.1), applied by `read_excel` and by
/// `read_csv` without `keep_default_na=False`.
pub const NA_STRINGS: [&str; 19] = [
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
];

/// One cell as pandas holds it with `dtype=object`.
#[derive(Debug, Clone, PartialEq)]
pub enum Cell {
    Empty,
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl Cell {
    /// A string cell after pandas' NA conversion.
    pub fn from_str_na(s: &str) -> Cell {
        if NA_STRINGS.contains(&s) {
            Cell::Empty
        } else {
            Cell::Str(s.to_string())
        }
    }

    /// `str(value)` (NaN for an empty cell).
    pub fn py_str(&self) -> String {
        match self {
            Cell::Empty => "nan".into(),
            Cell::Str(s) => s.clone(),
            Cell::Int(i) => i.to_string(),
            Cell::Float(x) => float_str(*x),
            Cell::Bool(b) => py_bool(*b).into(),
        }
    }

    /// `repr(value)`.
    pub fn py_repr(&self) -> String {
        match self {
            Cell::Str(s) => py_str_repr(s),
            other => other.py_str(),
        }
    }

    pub fn is_na(&self) -> bool {
        matches!(self, Cell::Empty)
    }

    /// `pd.to_numeric(value, errors="coerce")`.
    pub fn to_numeric(&self) -> f64 {
        match self {
            Cell::Empty => f64::NAN,
            Cell::Str(s) => py_parse_float(s).unwrap_or(f64::NAN),
            Cell::Int(i) => *i as f64,
            Cell::Float(x) => *x,
            Cell::Bool(b) => f64::from(u8::from(*b)),
        }
    }
}

/// `str(x)` of a float that pandas' Excel reader may have turned into an int (whole numbers are ints there).
fn float_str(x: f64) -> String {
    if x.is_finite() && x.fract() == 0.0 {
        format!("{x:.0}")
    } else {
        py_float(x)
    }
}

pub fn py_bool(b: bool) -> &'static str {
    if b {
        "True"
    } else {
        "False"
    }
}

/// KinOpt's `blank`: None, NaN or text that is empty after stripping.
pub fn blank(c: &Cell) -> bool {
    match c {
        Cell::Empty => true,
        Cell::Float(x) => x.is_nan(),
        other => other.py_str().trim().is_empty(),
    }
}

/// KinOpt's `_text` (study.py): stripped text, "" for blank, "nan", "None" and "NaN".
pub fn text(c: &Cell) -> String {
    if blank(c) {
        return String::new();
    }
    let s = c.py_str();
    let s = s.trim();
    if ["nan", "None", "NaN"].contains(&s) {
        String::new()
    } else {
        s.to_string()
    }
}

/// KinOpt's `_label`: `_text`, lower case, spaces as underscores.
pub fn label(c: &Cell) -> String {
    text(c).to_lowercase().replace(' ', "_")
}

/// Python's `repr` of a string.
pub fn py_str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr` of a list of strings.
pub fn py_list_repr(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| py_str_repr(s))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Python's `repr` of a JSON value read by `json.loads`.
pub fn py_json_repr(v: &serde_json::Value) -> String {
    use serde_json::Value;
    match v {
        Value::Null => "None".into(),
        Value::Bool(b) => py_bool(*b).into(),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) if !n.is_f64() => i.to_string(),
            (_, Some(x)) => py_float(x),
            _ => n.to_string(),
        },
        Value::String(s) => py_str_repr(s),
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(py_json_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(o) => format!(
            "{{{}}}",
            o.iter()
                .map(|(k, v)| format!("{}: {}", py_str_repr(k), py_json_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `repr` of a TOML value read by `tomllib`.
pub fn py_toml_repr(v: &toml::Value) -> String {
    use toml::Value;
    match v {
        Value::String(s) => py_str_repr(s),
        Value::Integer(i) => i.to_string(),
        Value::Float(x) => py_float(*x),
        Value::Boolean(b) => py_bool(*b).into(),
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(py_toml_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Table(t) => format!(
            "{{{}}}",
            t.iter()
                .map(|(k, v)| format!("{}: {}", py_str_repr(k), py_toml_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Value::Datetime(d) => d.to_string(),
    }
}

/// Python's `str` of a TOML value.
pub fn py_toml_str(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => s.clone(),
        other => py_toml_repr(other),
    }
}

/// `json.dumps` of a list of strings (ASCII, `", "` between items), as KinOpt keys the study's ids.
pub fn py_json_dumps_strs(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, s) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        py_json_str(&mut out, s);
    }
    out.push(']');
    out
}

/// A JSON string as `json.dumps` writes it (`ensure_ascii`).
fn py_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for u in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{:04x}", u);
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `json.dumps(v, sort_keys=True)`: one line, `", "` and `": "` separators (KinOpt's `config_sha256`).
pub fn py_json_dumps_sorted(v: &serde_json::Value) -> String {
    use serde_json::Value;
    let mut out = String::new();
    match v {
        Value::Array(a) => {
            out.push('[');
            out.push_str(
                &a.iter()
                    .map(py_json_dumps_sorted)
                    .collect::<Vec<_>>()
                    .join(", "),
            );
            out.push(']');
        }
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            out.push('{');
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json_str(&mut out, k);
                out.push_str(": ");
                out.push_str(&py_json_dumps_sorted(&o[*k]));
            }
            out.push('}');
        }
        scalar => out.push_str(&py_json_dumps(scalar)),
    }
    out
}

/// `json.dumps(v, indent=2)`: ASCII, floats as `repr`, `", "`-free item separators at line ends.
pub fn py_json_dumps(v: &serde_json::Value) -> String {
    py_json_dumps_indent(v, 2)
}

/// `json.dumps(v, indent=n)`.
pub fn py_json_dumps_indent(v: &serde_json::Value, indent: usize) -> String {
    fn go(out: &mut String, v: &serde_json::Value, depth: usize, indent: usize) {
        use serde_json::Value;
        let pad = |out: &mut String, d: usize| {
            out.push('\n');
            out.push_str(&" ".repeat(d * indent));
        };
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => match (n.as_i64(), n.as_f64()) {
                (Some(i), _) if !n.is_f64() => out.push_str(&i.to_string()),
                (_, Some(x)) => out.push_str(&py_float(x)),
                _ => out.push_str(&n.to_string()),
            },
            Value::String(s) => py_json_str(out, s),
            Value::Array(a) if a.is_empty() => out.push_str("[]"),
            Value::Object(o) if o.is_empty() => out.push_str("{}"),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    go(out, x, depth + 1, indent);
                }
                pad(out, depth);
                out.push(']');
            }
            Value::Object(o) => {
                out.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    pad(out, depth + 1);
                    py_json_str(out, k);
                    out.push_str(": ");
                    go(out, x, depth + 1, indent);
                }
                pad(out, depth);
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    go(&mut out, v, 0, indent);
    out
}

/// Python's `float(s)` for text: surrounding whitespace, underscores between digits, `inf`, `nan`.
pub fn py_parse_float(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let body = s.strip_prefix(['+', '-']).unwrap_or(s);
    let lower = body.to_ascii_lowercase();
    if ["inf", "infinity", "nan"].contains(&lower.as_str()) {
        let v = if lower == "nan" {
            f64::NAN
        } else {
            f64::INFINITY
        };
        return Some(if s.starts_with('-') { -v } else { v });
    }
    // Digits, at most one point, an exponent; underscores only between two digits.
    let b = body.as_bytes();
    let mut clean = String::with_capacity(s.len());
    if s.starts_with('-') {
        clean.push('-');
    }
    let (mut seen_digit, mut seen_point, mut seen_exp) = (false, false, false);
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'0'..=b'9' => {
                seen_digit = true;
                clean.push(c as char);
            }
            b'_' => {
                let ok = i > 0
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(|n| n.is_ascii_digit());
                if !ok {
                    return None;
                }
            }
            b'.' if !seen_point && !seen_exp => {
                seen_point = true;
                clean.push('.');
            }
            b'e' | b'E' if seen_digit && !seen_exp => {
                seen_exp = true;
                clean.push('e');
            }
            b'+' | b'-' if i > 0 && matches!(b[i - 1], b'e' | b'E') => clean.push(c as char),
            _ => return None,
        }
    }
    if !seen_digit {
        return None;
    }
    clean.parse::<f64>().ok()
}

/// Python's `format(x, "g")`.
pub fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".into()
        } else {
            "0".into()
        };
    }
    let e = format!("{x:.5e}");
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if (-4..6).contains(&exp) {
        let s = format!("{:.*}", (5 - exp) as usize, x);
        strip_zeros(&s)
    } else {
        format!(
            "{}e{}{:02}",
            strip_zeros(m),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

fn strip_zeros(s: &str) -> String {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s.to_string()
    }
}

/// NumPy's pairwise summation (`pairwise_sum` of `loops_utils.h`), the inner loop of `np.add.reduce`.
fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - (n % 8) {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

/// `np.sum` of a contiguous float64 array: the first value, plus the pairwise sum of the others.
pub fn np_sum(a: &[f64]) -> f64 {
    match a.split_first() {
        None => 0.0,
        Some((first, rest)) => *first + pairwise(rest),
    }
}

/// pandas' Kahan sum of `group_mean` (NaN skipped), divided by the count; NaN without values.
pub fn kahan_mean(a: &[f64]) -> f64 {
    let (mut sum, mut comp, mut n) = (0.0f64, 0.0f64, 0u64);
    for &v in a {
        if v.is_nan() {
            continue;
        }
        n += 1;
        let y = v - comp;
        let t = sum + y;
        comp = t - sum - y;
        if comp.is_nan() {
            comp = 0.0;
        }
        sum = t;
    }
    if n == 0 {
        f64::NAN
    } else {
        sum / n as f64
    }
}

/// A NumPy array printed as a list of Python floats (`[0.0, 1.5]`).
pub fn py_float_list(v: &[f64]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|x| py_float(*x))
            .collect::<Vec<_>>()
            .join(", ")
    )
}
