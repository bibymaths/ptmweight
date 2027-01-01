//! The few Python behaviours TFOpt's messages and parsing rely on: `str`, `repr`, `float(text)`, `'%g'` and
//! `numpy.isclose`.
use crate::config::py_float;

/// A cell or setting value as Python holds it (pandas cell, TOML value).
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    /// `None` (an empty cell).
    None,
    /// A string.
    Str(String),
    /// An int.
    Int(i64),
    /// A float.
    Float(f64),
    /// A bool.
    Bool(bool),
}

impl Val {
    /// Python's `str(v)` (`None`, `nan`, `1.0`, `True`).
    pub fn py_str(&self) -> String {
        match self {
            Val::None => "None".into(),
            Val::Str(s) => s.clone(),
            Val::Int(i) => i.to_string(),
            Val::Float(x) => py_float(*x),
            Val::Bool(b) => (if *b { "True" } else { "False" }).into(),
        }
    }

    /// Python's `repr(v)`.
    pub fn py_repr(&self) -> String {
        match self {
            Val::Str(s) => repr_str(s),
            other => other.py_str(),
        }
    }

    /// pandas' notna: not None and not NaN.
    pub fn is_na(&self) -> bool {
        matches!(self, Val::None) || matches!(self, Val::Float(x) if x.is_nan())
    }

    /// TFOpt study `_clean`: the stripped text, "" for a missing value or the texts nan, None, NaN.
    pub fn clean(&self) -> String {
        if self.is_na() {
            return String::new();
        }
        let text = self.py_str().trim().to_string();
        if ["nan", "None", "NaN"].contains(&text.as_str()) {
            String::new()
        } else {
            text
        }
    }

    /// Python's `float(v)`, with its message.
    pub fn to_float(&self) -> Result<f64, String> {
        match self {
            Val::None => {
                Err("float() argument must be a string or a real number, not 'NoneType'".into())
            }
            Val::Str(s) => py_float_parse(s)
                .ok_or_else(|| format!("could not convert string to float: {}", repr_str(s))),
            Val::Int(i) => Ok(*i as f64),
            Val::Float(x) => Ok(*x),
            Val::Bool(b) => Ok(if *b { 1.0 } else { 0.0 }),
        }
    }

    /// The value of a TOML setting (an array or table as its TOML text).
    pub fn from_toml(v: &toml::Value) -> Val {
        match v {
            toml::Value::String(s) => Val::Str(s.clone()),
            toml::Value::Integer(i) => Val::Int(*i),
            toml::Value::Float(x) => Val::Float(*x),
            toml::Value::Boolean(b) => Val::Bool(*b),
            other => Val::Str(other.to_string()),
        }
    }
}

/// Python's `repr` of a str.
pub fn repr_str(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(q);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == q => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(q);
    out
}

/// Python's `repr` of a list of floats: `[0.0, 0.5]`.
pub fn repr_floats(v: &[f64]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(|x| py_float(*x))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Python's `repr` of a tuple of str.
pub fn repr_tuple(v: &[String]) -> String {
    format!(
        "({})",
        v.iter().map(|s| repr_str(s)).collect::<Vec<_>>().join(", ")
    )
}

/// Python's `float(text)`: surrounding whitespace, `_` between digits, `inf`, `nan`.
pub fn py_float_parse(text: &str) -> Option<f64> {
    let s = text.trim();
    if s.contains('_') {
        let b = s.as_bytes();
        for (i, &c) in b.iter().enumerate() {
            if c == b'_'
                && !(i > 0
                    && i + 1 < b.len()
                    && b[i - 1].is_ascii_digit()
                    && b[i + 1].is_ascii_digit())
            {
                return None;
            }
        }
        return s.replace('_', "").parse().ok();
    }
    s.parse().ok()
}

/// Python's `format(x, 'g')` (6 significant digits).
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
    let sci = format!("{x:.5e}");
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if (-4..6).contains(&exp) {
        strip(&format!("{:.*}", (5 - exp) as usize, x))
    } else {
        format!(
            "{}e{}{:02}",
            strip(mant),
            if exp < 0 { '-' } else { '+' },
            exp.abs()
        )
    }
}

/// `numpy.isclose(a, b, rtol, atol)`: |a − b| ≤ atol + rtol·|b|.
pub fn isclose(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    if a == b {
        return true;
    }
    (a - b).abs() <= atol + rtol * b.abs()
}
