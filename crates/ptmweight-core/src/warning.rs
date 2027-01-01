//! Warnings: every change to the input, and every setting that is not used, is reported (CLAUDE.md rule 10).
use serde::Serialize;

/// One event that lands in the manifest.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Warning {
    /// Short machine-readable kind, e.g. `unknown_setting`, `dropped_edge`.
    pub code: &'static str,
    /// The message, for people.
    pub message: String,
}

impl Warning {
    /// A warning of kind `code`.
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

/// Python's `format(v, "g")`: 6 significant digits, trailing zeros removed, exponent with at least two digits.
pub fn py_g(v: f64) -> String {
    py_gp(v, 6)
}

/// Python's `format(v, ".<p>g")`.
pub fn py_gp(v: f64, p: usize) -> String {
    let p = p.max(1) as i32;
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf" } else { "-inf" }.into();
    }
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let sci = format!("{v:.*e}", (p - 1) as usize);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if (-4..p).contains(&exp) {
        strip(&format!("{v:.*}", (p - 1 - exp) as usize))
    } else {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", strip(mant), exp.abs())
    }
}
