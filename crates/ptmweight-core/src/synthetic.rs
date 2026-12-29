//! Synthetic layers with a known α(t) (task 9f, gate A8).
//!
//! ACCEPTANCE A8 fixes: 12 targets, 6 regulators, 10 times, a known piecewise-linear α(t) with one switching edge per
//! target, noise σ = 0.01 of the range. The rest is fixed here, before A8 was first run (ruling R97):
//!
//! - times 0, 1, 2, 4, 8, 15, 30, 60, 120, 240 (minutes);
//! - every target is regulated by all 6 regulators (72 edges), so that the 12 switching edges can rank in the top
//!   quartile (18) of the edges' variation at all; each regulator has one series (no β to fit) and no baseline;
//! - regulator j's series X_j(t) = 1 + 0.6·sin(ω_j·τ + φ_j), τ = ln(1 + t/1), ω_j = 0.4 + 0.25·j, φ_j = 1.1·j;
//! - target k's switching edge is regulator k mod 6; its α rises linearly from 0.05 to 0.55 between the times of
//!   index s_k and s_k + 3, s_k = 2 + (k mod 4), and is constant before and after; the other five edges have the
//!   static share 0.19 scaled by (1 − α_switch(t))/0.95, so α(t) stays on the simplex at every t;
//! - y_k(t) = Σ_j α_kj(t) X_j(t) (exact in every transform's range: y > 0), plus N(0, σ²) noise with σ = 0.01·(max y −
//!   min y) over all targets and times, drawn by SplitMix from `seed` (key [9, 0, 0, 0]), target-major.
use crate::problem::LayerSpec;
use crate::rng::SplitMix;

pub const TIMES: [f64; 10] = [0.0, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0, 120.0, 240.0];
pub const N_TARGETS: usize = 12;
pub const N_REGULATORS: usize = 6;
pub const NOISE: f64 = 0.01;

/// A synthetic layer and its truth.
#[derive(Debug, Clone)]
pub struct Synthetic {
    pub layer: LayerSpec,
    /// α_kj(tₘ): per target, per edge (the target's regulators in order), per time.
    pub alpha: Vec<Vec<Vec<f64>>>,
    /// The switching edge of each target (its index among the target's edges).
    pub switching: Vec<usize>,
    pub sigma: f64,
}

fn ramp(m: usize, s: usize) -> f64 {
    let f = if m <= s {
        0.0
    } else if m >= s + 3 {
        1.0
    } else {
        (m - s) as f64 / 3.0
    };
    0.05 + 0.5 * f
}

/// The A8 layer.
pub fn layer(seed: u64) -> Synthetic {
    let t = TIMES.len();
    let tau: Vec<f64> = TIMES.iter().map(|&x| libm::log1p(x)).collect();
    let x: Vec<Vec<f64>> = (0..N_REGULATORS)
        .map(|j| {
            let (w, p) = (0.4 + 0.25 * j as f64, 1.1 * j as f64);
            tau.iter().map(|&s| 1.0 + 0.6 * (w * s + p).sin()).collect()
        })
        .collect();
    let mut alpha = Vec::with_capacity(N_TARGETS);
    let mut switching = Vec::with_capacity(N_TARGETS);
    let mut clean = Vec::with_capacity(N_TARGETS);
    for k in 0..N_TARGETS {
        let (sw, s) = (k % N_REGULATORS, 2 + k % 4);
        let a: Vec<Vec<f64>> = (0..N_REGULATORS)
            .map(|j| {
                (0..t)
                    .map(|m| {
                        let r = ramp(m, s);
                        if j == sw {
                            r
                        } else {
                            0.19 * (1.0 - r) / 0.95
                        }
                    })
                    .collect()
            })
            .collect();
        clean.push(
            (0..t)
                .map(|m| (0..N_REGULATORS).map(|j| a[j][m] * x[j][m]).sum::<f64>())
                .collect::<Vec<f64>>(),
        );
        alpha.push(a);
        switching.push(sw);
    }
    let (lo, hi) = clean
        .iter()
        .flatten()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let sigma = NOISE * (hi - lo);
    let mut rng = SplitMix::new(seed, [9, 0, 0, 0]);
    let observed = clean
        .iter()
        .map(|row| row.iter().map(|&v| v + sigma * rng.normal()).collect())
        .collect();
    Synthetic {
        layer: LayerSpec {
            times: TIMES.to_vec(),
            targets: (0..N_TARGETS).map(|k| format!("T{k}")).collect(),
            observed,
            regulators: (0..N_REGULATORS).map(|j| format!("R{j}")).collect(),
            components: (0..N_REGULATORS)
                .map(|j| vec![(format!("R{j}"), x[j].clone())])
                .collect(),
            edges: (0..N_TARGETS)
                .map(|_| (0..N_REGULATORS).collect())
                .collect(),
            baseline_share: false,
        },
        alpha,
        switching,
        sigma,
    }
}
