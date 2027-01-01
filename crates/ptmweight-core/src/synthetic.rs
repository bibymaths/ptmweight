//! Synthetic layers with a known α(t) (task 9f, gate A8).
//!
//! ACCEPTANCE A8 fixes: 12 targets, 6 regulators, 10 times, a known piecewise-linear α(t) with one switching edge per
//! target, noise σ = 0.01 of the range. A [`Design`] holds the rest. Two designs:
//!
//! - [`r97`], fixed before A8 was first run (ruling R97): every target regulated by all 6 regulators (72 edges), the
//!   series X_j(t) = 1 + 0.6·sin(ω_j·τ + φ_j), ω_j = 0.4 + 0.25·j, φ_j = 1.1·j; it fails the recoverability rule of
//!   R104 and A8 on it fails (kept for the record and for the benches);
//! - [`layer`], the A8 layer since R104, chosen by that rule (see [`design`]).
//!
//! In both: times 0, 1, 2, 4, 8, 15, 30, 60, 120, 240 (minutes), τ = ln(1 + t); each regulator one series (no β to
//! fit), no baseline; each target's switching edge rises linearly from `lo` to `hi` between the times of index s and
//! s + len (R97: s = 2 + (k mod 4), len = 3), constant before and after, and its other edges share 1 − α_switch(t) equally, so
//! α(t) stays on the simplex; y_k(t) = Σ_j α_kj(t) X_j(t) (> 0), plus N(0, σ²) noise with σ = noise·(max y − min y)
//! over all targets and times, drawn by SplitMix from `seed` (key [9, 0, 0, 0]), target-major.
use crate::problem::LayerSpec;
use crate::rng::SplitMix;

/// The times, in minutes (A8).
pub const TIMES: [f64; 10] = [0.0, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0];
/// The number of targets (A8).
pub const N_TARGETS: usize = 12;
/// The number of regulators (A8).
pub const N_REGULATORS: usize = 6;
/// The noise σ as a fraction of the range of the noiseless y (A8).
pub const NOISE: f64 = 0.01;

/// The free choices of a synthetic layer.
#[derive(Debug, Clone)]
pub struct Design {
    /// X_j(tₘ) per regulator.
    pub series: Vec<Vec<f64>>,
    /// Per target: its regulators in edge order, the index (in that order) of its switching edge, and the time
    /// indices (s, s + len) its ramp runs between.
    pub edges: Vec<(Vec<usize>, usize, usize, usize)>,
    /// The switching edge's α before its ramp.
    pub lo: f64,
    /// The switching edge's α after its ramp.
    pub hi: f64,
    /// σ as a fraction of the range of the noiseless y.
    pub noise: f64,
    /// How the ramp's steps are spaced.
    pub ramp: Ramp,
}

/// The spacing of a ramp's steps between its bends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ramp {
    /// Equal steps per time index (R97).
    Index,
    /// Steps proportional to Δτₘ², τ = ln(1 + t): linear in the coordinate F_α = Σ (Δα/Δτ)² measures, where the
    /// ramp has no curvature for the penalty between its bends (R105).
    Penalty,
}

/// A synthetic layer and its truth.
#[derive(Debug, Clone)]
pub struct Synthetic {
    /// The layer, with the noisy observed series.
    pub layer: LayerSpec,
    /// α_kj(tₘ): per target, per edge (the target's regulators in order), per time.
    pub alpha: Vec<Vec<Vec<f64>>>,
    /// The switching edge of each target (its index among the target's edges).
    pub switching: Vec<usize>,
    /// The noise σ drawn with (`noise` × the range of the noiseless y).
    pub sigma: f64,
}

impl Synthetic {
    /// The number of edges.
    pub fn n_edges(&self) -> usize {
        self.alpha.iter().map(|a| a.len()).sum()
    }
}

fn tau() -> Vec<f64> {
    TIMES.iter().map(|&x| libm::log1p(x)).collect()
}

fn ramp(m: usize, s: usize, len: usize, lo: f64, hi: f64, kind: Ramp) -> f64 {
    let f = if m <= s {
        0.0
    } else if m >= s + len {
        1.0
    } else {
        match kind {
            Ramp::Index => (m - s) as f64 / len as f64,
            Ramp::Penalty => {
                let t = tau();
                let w = |i: usize| (t[i + 1] - t[i]).powi(2);
                (s..m).map(w).sum::<f64>() / (s..s + len).map(w).sum::<f64>()
            }
        }
    };
    lo + (hi - lo) * f
}

/// The R97 design (A8's first layer).
pub fn r97_design() -> Design {
    let series = (0..N_REGULATORS)
        .map(|j| {
            let (w, p) = (0.4 + 0.25 * j as f64, 1.1 * j as f64);
            tau()
                .iter()
                .map(|&s| 1.0 + 0.6 * (w * s + p).sin())
                .collect()
        })
        .collect();
    Design {
        series,
        edges: (0..N_TARGETS)
            .map(|k| ((0..N_REGULATORS).collect(), k % N_REGULATORS, 2 + k % 4, 3))
            .collect(),
        lo: 0.05,
        hi: 0.55,
        noise: NOISE,
        ramp: Ramp::Index,
    }
}

/// The R97 layer.
pub fn r97(seed: u64) -> Synthetic {
    build(&r97_design(), seed)
}

/// The A8 design (R104, R105), chosen by R104's rule (condition number 9.2; on the noiseless layer the front's
/// free end gives α back to rounding with both presets):
///
/// - regulators 0 and 1 are only switching edges, X₀ = 0.8 + 0.3·τ/τ₉ and X₁ = 2.0 + 0.3·sin τ;
/// - regulators 2-5 are only the other edges, X_b = 1.4 + 0.5·c(τ)·g_b(τ)/max|c·g_b|, c(τ) = (τ − τ₂)(τ − τ₅)(τ − τ₈),
///   g = sin 0.9τ, cos 1.7τ, τ − 2.7, (τ − 2.7)² − 2: they differ everywhere but at the times of index 2, 5 and 8,
///   where the ramps bend, so the true α(t) passes the KKT test of the smoothest exact fit (R105);
/// - target k: regulators (k mod 2, then three of 2-5, the k mod 4-th of {2,3,4}, {2,3,5}, {2,4,5}, {3,4,5}), the
///   first switching, its ramp from index 2 to 5, 5 to 8 or 2 to 8 (k mod 3), steps ∝ Δτ² ([`Ramp::Penalty`]);
/// - 48 edges, so the top quartile is the 12 switching edges exactly.
pub fn design() -> Design {
    let tau = tau();
    let (t2, t5, t8, tm) = (tau[2], tau[5], tau[8], tau[9]);
    let c = |s: f64| (s - t2) * (s - t5) * (s - t8);
    let g: [fn(f64) -> f64; 4] = [
        |s| (0.9 * s).sin(),
        |s| (1.7 * s).cos(),
        |s| s - 2.7,
        |s| (s - 2.7).powi(2) - 2.0,
    ];
    let mut series: Vec<Vec<f64>> = vec![
        tau.iter().map(|&s| 0.8 + 0.3 * s / tm).collect(),
        tau.iter().map(|&s| 2.0 + 0.3 * s.sin()).collect(),
    ];
    for gb in g {
        let raw: Vec<f64> = tau.iter().map(|&s| c(s) * gb(s)).collect();
        let mx = raw.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        series.push(raw.iter().map(|v| 1.4 + 0.5 * v / mx).collect());
    }
    let others = [[2, 3, 4], [2, 3, 5], [2, 4, 5], [3, 4, 5]];
    let ramps = [(2, 3), (5, 3), (2, 6)];
    Design {
        series,
        edges: (0..N_TARGETS)
            .map(|k| {
                let o = others[k % 4];
                let (s, len) = ramps[k % 3];
                (vec![k % 2, o[0], o[1], o[2]], 0, s, len)
            })
            .collect(),
        lo: 0.05,
        hi: 0.55,
        noise: NOISE,
        ramp: Ramp::Penalty,
    }
}

/// The A8 layer (R104).
pub fn layer(seed: u64) -> Synthetic {
    build(&design(), seed)
}

/// The layer of a design.
pub fn build(d: &Design, seed: u64) -> Synthetic {
    let t = TIMES.len();
    let nr = d.series.len();
    let mut alpha = Vec::with_capacity(d.edges.len());
    let mut switching = Vec::with_capacity(d.edges.len());
    let mut clean = Vec::with_capacity(d.edges.len());
    for (regs, sw, s, len) in &d.edges {
        let (s, len) = (*s, *len);
        let others = (regs.len() - 1) as f64;
        let a: Vec<Vec<f64>> = (0..regs.len())
            .map(|i| {
                (0..t)
                    .map(|m| {
                        let r = ramp(m, s, len, d.lo, d.hi, d.ramp);
                        if i == *sw {
                            r
                        } else {
                            (1.0 - r) / others
                        }
                    })
                    .collect()
            })
            .collect();
        clean.push(
            (0..t)
                .map(|m| {
                    regs.iter()
                        .enumerate()
                        .map(|(i, &j)| a[i][m] * d.series[j][m])
                        .sum::<f64>()
                })
                .collect::<Vec<f64>>(),
        );
        alpha.push(a);
        switching.push(*sw);
    }
    let (lo, hi) = clean
        .iter()
        .flatten()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let sigma = d.noise * (hi - lo);
    let mut rng = SplitMix::new(seed, [9, 0, 0, 0]);
    let observed = clean
        .iter()
        .map(|row| row.iter().map(|&v| v + sigma * rng.normal()).collect())
        .collect();
    Synthetic {
        layer: LayerSpec {
            times: TIMES.to_vec(),
            targets: (0..d.edges.len()).map(|k| format!("T{k}")).collect(),
            observed,
            regulators: (0..nr).map(|j| format!("R{j}")).collect(),
            components: (0..nr)
                .map(|j| vec![(format!("R{j}"), d.series[j].clone())])
                .collect(),
            edges: d.edges.iter().map(|e| e.0.clone()).collect(),
            baseline_share: false,
        },
        alpha,
        switching,
        sigma,
    }
}

/// R104 (a): the largest 2-norm condition number over the targets of the simplex-reduced design, the T × (n−1)
/// matrix with columns X_j − X_n of the target's n regulators (∞ when singular).
pub fn condition(d: &Design) -> f64 {
    d.edges
        .iter()
        .map(|(regs, ..)| {
            let n = regs.len();
            let last = &d.series[regs[n - 1]];
            let cols: Vec<Vec<f64>> = regs[..n - 1]
                .iter()
                .map(|&j| d.series[j].iter().zip(last).map(|(a, b)| a - b).collect())
                .collect();
            // the Gram matrix's eigenvalues by cyclic Jacobi
            let p = cols.len();
            let mut g: Vec<Vec<f64>> = (0..p)
                .map(|a| {
                    (0..p)
                        .map(|b| cols[a].iter().zip(&cols[b]).map(|(x, y)| x * y).sum())
                        .collect()
                })
                .collect();
            for _ in 0..100 {
                let off: f64 = (0..p)
                    .flat_map(|a| (0..p).filter(move |&b| b != a).map(move |b| (a, b)))
                    .map(|(a, b)| g[a][b] * g[a][b])
                    .sum();
                if off < 1e-30 {
                    break;
                }
                for a in 0..p {
                    for b in a + 1..p {
                        if g[a][b].abs() < 1e-300 {
                            continue;
                        }
                        let th = (g[b][b] - g[a][a]) / (2.0 * g[a][b]);
                        let tn = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                        let tn = if th == 0.0 { 1.0 } else { tn };
                        let c = 1.0 / (tn * tn + 1.0).sqrt();
                        let s = tn * c;
                        for row in g.iter_mut() {
                            let (ga, gb) = (row[a], row[b]);
                            row[a] = c * ga - s * gb;
                            row[b] = s * ga + c * gb;
                        }
                        for r in 0..p {
                            let (ga, gb) = (g[a][r], g[b][r]);
                            g[a][r] = c * ga - s * gb;
                            g[b][r] = s * ga + c * gb;
                        }
                    }
                }
            }
            let ev: Vec<f64> = (0..p).map(|a| g[a][a]).collect();
            let (mn, mx) = ev
                .iter()
                .fold((f64::INFINITY, 0.0f64), |(a, b), &v| (a.min(v), b.max(v)));
            if mn <= 0.0 {
                f64::INFINITY
            } else {
                (mx / mn).sqrt()
            }
        })
        .fold(0.0, f64::max)
}
