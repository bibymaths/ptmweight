//! Declared value types and their conversion to linear fold changes (`kinopt/inputs/values.py`).
use super::text::py_str_repr;
use super::timecols::parse_time_header;
use super::InputError;

pub const VALUE_TYPES: [&str; 4] = ["linear_fc", "log2_fc", "intensity", "log2_intensity"];

/// `value_type_name`: aliases resolved (`fc`, `fold_change`, `log2_ratio`).
pub fn value_type_name(v: &str) -> Result<&'static str, InputError> {
    let name = match v {
        "fc" | "fold_change" => "linear_fc",
        "log2_ratio" => "log2_fc",
        other => other,
    };
    VALUE_TYPES.into_iter().find(|t| *t == name).ok_or_else(|| {
        InputError(format!(
            "value_type must be declared as one of {}; got {}",
            VALUE_TYPES.join(", "),
            py_str_repr(v)
        ))
    })
}

/// A declared baseline: none, `"first"`, or a value as written (its `str` and its `repr`).
#[derive(Debug, Clone, PartialEq)]
pub enum Baseline {
    None,
    Given { text: String, repr: String },
}

impl Baseline {
    fn declared(&self) -> bool {
        matches!(self, Baseline::Given { text, .. } if !text.is_empty())
    }
}

/// The converted values, the rows with a baseline value, and the reference time.
type Converted = (Vec<Vec<f64>>, Vec<bool>, Option<f64>);

/// `to_linear_fc`: `(converted, usable, reference)`.
pub fn to_linear_fc(
    x: &[Vec<f64>],
    labels: &[String],
    vt: &str,
    baseline: &Baseline,
) -> Result<Converted, InputError> {
    let vt = value_type_name(vt)?;
    let (out, usable, reference) = if vt == "linear_fc" || vt == "log2_fc" {
        if baseline.declared() {
            return Err(InputError(format!(
                "baseline is for intensities; value_type {vt} is already relative to a reference"
            )));
        }
        let out = if vt == "linear_fc" {
            x.to_vec()
        } else {
            x.iter()
                .map(|r| r.iter().map(|v| v.exp2()).collect())
                .collect()
        };
        (out, vec![true; x.len()], None)
    } else {
        if !baseline.declared() {
            return Err(InputError(format!(
                "value_type {vt} needs a baseline: the reference time in time_unit, or \"first\""
            )));
        }
        let Baseline::Given { text, repr } = baseline else {
            unreachable!()
        };
        let times: Vec<Option<f64>> = labels.iter().map(|c| parse_time_header(c)).collect();
        let reference = if text == "first" {
            times[0]
        } else {
            parse_time_header(text)
        };
        let at = reference.and_then(|r| times.iter().position(|t| *t == Some(r)));
        let Some(at) = at else {
            return Err(InputError(format!(
                "baseline {repr} is not a time of input1 ({})",
                labels.join(", ")
            )));
        };
        let lin: Vec<Vec<f64>> = if vt == "intensity" {
            x.to_vec()
        } else {
            x.iter()
                .map(|r| r.iter().map(|v| v.exp2()).collect())
                .collect()
        };
        let mut usable = Vec::with_capacity(x.len());
        let out = lin
            .iter()
            .map(|r| {
                let base = r[at];
                let ok = base.is_finite() && base != 0.0;
                usable.push(ok);
                if ok {
                    r.iter().map(|v| v / base).collect()
                } else {
                    vec![f64::NAN; r.len()]
                }
            })
            .collect();
        (out, usable, reference)
    };
    let negative = out
        .iter()
        .zip(&usable)
        .any(|(r, u)| *u && r.iter().any(|v| *v < 0.0));
    if negative {
        return Err(InputError(format!(
            "value_type {vt}: input1 has negative values, which a {} cannot be; log2 fold changes are value_type \
             log2_fc",
            if reference.is_none() { "fold change" } else { "intensity" }
        )));
    }
    Ok((out, usable, reference))
}
