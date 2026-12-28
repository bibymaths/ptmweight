//! SciPy's `PchipInterpolator` (1.18.1, `scipy/interpolate/_cubic.py`), extrapolating, operation for operation:
//! the derivatives of `_find_derivatives` with the end conditions of `_edge_case`, the polynomial coefficients of
//! `CubicHermiteSpline`, and the evaluation order of `PPoly` (`evaluate_poly1`). TFOpt `prepare`/`tfseries` and
//! KinOpt `drive` use it.

/// A PCHIP interpolant.
#[derive(Debug, Clone, PartialEq)]
pub struct Pchip {
    x: Vec<f64>,
    /// Per interval: c0 s³ + c1 s² + c2 s + c3, with s = x − x_i.
    c: Vec<[f64; 4]>,
}

fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        v // 0 (and NaN as numpy keeps it)
    }
}

fn edge_case(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if sign(d) != sign(m0) {
        0.0
    } else if sign(m0) != sign(m1) && d.abs() > 3.0 * m0.abs() {
        3.0 * m0
    } else {
        d
    }
}

impl Pchip {
    /// `x` strictly increasing and finite, `y` finite, at least 2 points.
    pub fn new(x: &[f64], y: &[f64]) -> Result<Self, String> {
        let n = x.len();
        if n < 2 || y.len() != n {
            return Err(format!(
                "PCHIP needs at least 2 points and as many values ({n} times, {} values)",
                y.len()
            ));
        }
        if x.iter().chain(y).any(|v| !v.is_finite()) {
            return Err("PCHIP needs finite times and values".into());
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err("PCHIP needs strictly increasing times".into());
        }
        let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
        let m: Vec<f64> = (0..n - 1).map(|k| (y[k + 1] - y[k]) / h[k]).collect();
        let mut d = vec![0.0; n];
        if n == 2 {
            d[0] = m[0];
            d[1] = m[0];
        } else {
            for k in 1..n - 1 {
                let (m0, m1) = (m[k - 1], m[k]);
                if sign(m1) != sign(m0) || m1 == 0.0 || m0 == 0.0 {
                    continue;
                }
                let w1 = 2.0 * h[k] + h[k - 1];
                let w2 = h[k] + 2.0 * h[k - 1];
                let whmean = (w1 / m0 + w2 / m1) / (w1 + w2);
                d[k] = 1.0 / whmean;
            }
            d[0] = edge_case(h[0], h[1], m[0], m[1]);
            d[n - 1] = edge_case(h[n - 2], h[n - 3], m[n - 2], m[n - 3]);
        }
        let c = (0..n - 1)
            .map(|i| {
                let dx = h[i];
                let slope = (y[i + 1] - y[i]) / dx;
                let t = (d[i] + d[i + 1] - 2.0 * slope) / dx;
                [t / dx, (slope - d[i]) / dx - t, d[i], y[i]]
            })
            .collect();
        Ok(Self { x: x.to_vec(), c })
    }

    /// The value at `xv`; outside the grid the end polynomials are extrapolated.
    pub fn eval(&self, xv: f64) -> f64 {
        let n = self.x.len();
        // PPoly's find_interval: the last interval holds x[-1] and everything right of it; the first everything left.
        let i = if xv < self.x[0] {
            0
        } else {
            self.x[..n - 1]
                .partition_point(|&t| t <= xv)
                .saturating_sub(1)
                .min(n - 2)
        };
        let s = xv - self.x[i];
        let c = &self.c[i];
        let mut res = 0.0;
        let mut z = 1.0;
        for kp in 0..4 {
            res += c[3 - kp] * z;
            if kp < 3 {
                z *= s;
            }
        }
        res
    }
}
