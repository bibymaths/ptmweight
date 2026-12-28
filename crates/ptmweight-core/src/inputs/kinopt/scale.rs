//! `apply_scaling` of `kinopt/local/utils/iodata.py`, with scikit-learn's `MinMaxScaler` arithmetic.
use super::InputError;

/// `MinMaxScaler().fit_transform` of one feature: `x * scale + min`, `scale = 1 / range` (range 1 below 10 eps).
fn min_max(col: &mut [f64]) {
    let finite: Vec<f64> = col.iter().copied().filter(|v| !v.is_nan()).collect();
    let (lo, hi) = match finite.split_first() {
        None => (f64::NAN, f64::NAN),
        Some((first, rest)) => rest
            .iter()
            .fold((*first, *first), |(l, h), v| (l.min(*v), h.max(*v))),
    };
    let mut range = hi - lo;
    if range < 10.0 * f64::EPSILON {
        range = 1.0;
    }
    let scale = 1.0 / range;
    let min = 0.0 - lo * scale;
    for v in col.iter_mut() {
        *v *= scale;
        *v += min;
    }
}

/// Scale each column (time) of `rows[..][cols]` across the rows.
fn min_max_columns(rows: &mut [Vec<f64>], cols: std::ops::Range<usize>) {
    for j in cols {
        let mut col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
        min_max(&mut col);
        for (r, v) in rows.iter_mut().zip(col) {
            r[j] = v;
        }
    }
}

/// `apply_scaling(df, cols, method, split_point, seg_points)` on the series (rows × times).
pub fn apply_scaling(
    rows: &mut [Vec<f64>],
    method: &str,
    split_point: i64,
    seg_points: Option<&[i64]>,
) -> Result<(), InputError> {
    let n = rows.first().map_or(0, Vec::len);
    match method {
        "min_max" => rows.iter_mut().for_each(|r| min_max(r)),
        "log" => rows
            .iter_mut()
            .for_each(|r| r.iter_mut().for_each(|v| *v = v.ln())),
        "temporal" => {
            if !(0 < split_point && split_point < n as i64) {
                return Err(InputError(format!(
                    "split_point {split_point} does not split the {n} time points of input1"
                )));
            }
            let sp = split_point as usize;
            min_max_columns(rows, 0..sp);
            min_max_columns(rows, sp..n);
        }
        "segmented" => {
            let seg = seg_points.unwrap_or(&[]);
            if seg.is_empty() {
                return Err(InputError("Segment points must be provided.".into()));
            }
            if seg[0] != 0 || seg[seg.len() - 1] != n as i64 || seg.windows(2).any(|w| w[0] >= w[1])
            {
                return Err(InputError(format!(
                    "segment_points [{}] must increase from 0 to {n}, the number of time points of input1",
                    seg.iter().map(i64::to_string).collect::<Vec<_>>().join(", ")
                )));
            }
            for w in seg.windows(2) {
                min_max_columns(rows, w[0] as usize..w[1] as usize);
            }
        }
        "slope" => {
            for r in rows.iter_mut() {
                let d: Vec<f64> = (0..n)
                    .map(|j| if j == 0 { 0.0 } else { r[j] - r[j - 1] })
                    .collect();
                *r = d
                    .into_iter()
                    .map(|v| if v.is_nan() { 0.0 } else { v })
                    .collect();
            }
            min_max_columns(rows, 0..n);
        }
        "cumulative" => {
            for r in rows.iter_mut() {
                let mut acc = 0.0;
                for v in r.iter_mut() {
                    if !v.is_nan() {
                        acc += *v;
                        *v = acc;
                    }
                }
            }
            min_max_columns(rows, 0..n);
        }
        _ => {}
    }
    Ok(())
}
