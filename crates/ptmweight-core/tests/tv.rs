//! ACCEPTANCE amendment 10, "Prox (unit test, phase 1)", on generated problems.

use ptmweight_core::rng::SplitMix;
use ptmweight_core::smooth::project::{check_block, prox_project_with, Scratch};
use ptmweight_core::smooth::tv::{prox_tv, tv_value, TvResult, TvRows, TvState};

const PROBLEMS: u64 = 200;
/// Fewer for (iii): the independent solve costs seconds per problem.
const REFERENCE_PROBLEMS: u64 = 40;
const MAX_ITER: usize = 200_000;

struct Problem {
    /// (first parameter, entries) of each block.
    blocks: Vec<(usize, usize)>,
    lo: f64,
    hi: f64,
    c: f64,
    a: f64,
    v: Vec<f64>,
    tv: TvRows,
}

fn pick(r: &mut SplitMix, lo: usize, hi: usize) -> usize {
    lo + (r.next_u64() % (hi - lo + 1) as u64) as usize
}

/// 1-3 blocks of 2-5 entries, each entry one TV row; 4-8 times; variation weights in [1e-3, 10] (log-uniform).
/// Bounds and L1 weight cycle through their four combinations.
fn problem(seed: u64) -> Problem {
    let mut r = SplitMix::new(seed, [10, 0, 0, 0]);
    let (lo, hi) = [(0.0, 1.0), (0.1, 2.0)][(seed % 2) as usize];
    let c = [0.0, 0.3][(seed / 2 % 2) as usize];
    let t = pick(&mut r, 4, 8);
    let mut blocks = Vec::new();
    let mut p = 0;
    for _ in 0..pick(&mut r, 1, 3) {
        let n = pick(&mut r, 2, 5);
        check_block(n, lo, hi).unwrap();
        blocks.push((p, n));
        p += n;
    }
    let a = 10f64.powf(r.range(-1.0, 0.5));
    let v = (0..p * t).map(|_| r.range(-0.5, 1.5)).collect();
    let inv_dtau: Vec<f64> = (0..t - 1).map(|_| r.range(0.5, 2.0)).collect();
    let rows = (0..p)
        .map(|i| (i * t, 2e-3 * 2500f64.powf(r.uniform())))
        .collect();
    Problem {
        blocks,
        lo,
        hi,
        c,
        a,
        v,
        tv: TvRows { t, inv_dtau, rows },
    }
}

impl Problem {
    /// The block prox-projection of every block at every time (x parameter-major with `t` times).
    fn primal_t(&self, t: usize, z: &[f64], s: f64, y: &mut [f64]) {
        let mut scratch = Scratch::default();
        for &(p0, n) in &self.blocks {
            let mut x = vec![0.0; n];
            for m in 0..t {
                let v: Vec<f64> = (p0..p0 + n).map(|p| z[p * t + m]).collect();
                prox_project_with(&v, self.lo, self.hi, self.c * s, &mut x, &mut scratch);
                for (k, &xk) in x.iter().enumerate() {
                    y[(p0 + k) * t + m] = xk;
                }
            }
        }
    }

    fn primal(&self, z: &[f64], s: f64, y: &mut [f64]) {
        self.primal_t(self.tv.t, z, s, y)
    }

    fn solve(&self, tv: &TvRows, tol: f64, state: &mut TvState) -> (Vec<f64>, TvResult) {
        let primal = |z: &[f64], s: f64, y: &mut [f64]| self.primal(z, s, y);
        let hval = |x: &[f64]| self.c * x.iter().map(|x| x.abs()).sum::<f64>();
        let mut x = vec![0.0; self.v.len()];
        let res = prox_tv(
            &self.v, self.a, tv, 1.0, &primal, &hval, tol, MAX_ITER, state, &mut x,
        );
        (x, res)
    }

    /// Projected gradient ascent on the dual, step 1/‖K‖² = 1/4, 2·10⁵ iterations from u = 0.
    fn reference(&self) -> Vec<f64> {
        let (t, d) = (self.tv.t, self.tv.t - 1);
        let mut u = vec![0.0f64; self.tv.rows.len() * d];
        let (mut z, mut x) = (self.v.clone(), vec![0.0; self.v.len()]);
        for it in 0..=200_000 {
            z.copy_from_slice(&self.v);
            for (r, &(i, _)) in self.tv.rows.iter().enumerate() {
                for m in 0..d {
                    z[i + m] += u[r * d + m];
                    z[i + m + 1] -= u[r * d + m];
                }
            }
            self.primal_t(t, &z, self.a, &mut x);
            if it == 200_000 {
                break;
            }
            for (r, &(i, f)) in self.tv.rows.iter().enumerate() {
                for m in 0..d {
                    let w = f * self.tv.inv_dtau[m];
                    let k = r * d + m;
                    u[k] = (u[k] + 0.25 * (x[i + m + 1] - x[i + m])).clamp(-w, w);
                }
            }
        }
        x
    }

    /// (iv): gap ≥ 0 (−1e-14 allowed for rounding), block sums 1 to 1e-12, bounds exactly.
    fn check(&self, x: &[f64], res: TvResult) {
        assert!(res.gap >= -1e-14, "gap {}", res.gap);
        let t = self.tv.t;
        for &(p0, n) in &self.blocks {
            for m in 0..t {
                let s: f64 = (p0..p0 + n).map(|p| x[p * t + m]).sum();
                assert!((s - 1.0).abs() <= 1e-12, "block sum {s}");
            }
        }
        assert!(x.iter().all(|&x| x >= self.lo && x <= self.hi));
    }
}

fn dist(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Worst error, iterations and gap over the problems, printed with `--nocapture`.
#[derive(Default)]
struct Worst {
    err: f64,
    iterations: usize,
    gap: f64,
}

impl Worst {
    fn add(&mut self, err: f64, res: TvResult) {
        self.err = self.err.max(err);
        self.iterations = self.iterations.max(res.iterations);
        self.gap = self.gap.max(res.gap);
    }

    fn done(&self, case: &str, tol: f64) {
        println!(
            "{case}: worst error {:e}, iterations {}, gap {:e}",
            self.err, self.iterations, self.gap
        );
        assert!(self.err <= tol, "{case}: {:e} > {tol:e}", self.err);
    }
}

#[test]
fn zero_weights_are_the_block_projection() {
    let mut worst = Worst::default();
    for seed in 0..PROBLEMS {
        let mut p = problem(seed);
        p.tv.rows.iter_mut().for_each(|r| r.1 = 0.0);
        let (x, res) = p.solve(&p.tv, 1e-13, &mut TvState::default());
        p.check(&x, res);
        let mut want = vec![0.0; x.len()];
        p.primal(&p.v, p.a, &mut want);
        worst.add(dist(&x, &want), res);
    }
    worst.done("(i)", 1e-12);
}

/// Rows constant, x_m = y: Σ_m ½‖y − v_m‖² + a·Σ_m g(y) = T(½‖y − v̄‖² + a g(y)) + const, so y = primal(v̄, a).
/// Amendment 10 says a/T; on these bounds (x ≥ 0, block sums 1) g's L1 part is constant and both give the same
/// point, so both are checked.
#[test]
fn large_weights_give_the_projected_time_mean() {
    let (mut worst, mut as_written) = (Worst::default(), Worst::default());
    for seed in 0..PROBLEMS {
        let mut p = problem(seed);
        p.tv.rows.iter_mut().for_each(|r| r.1 = 1e3);
        let (x, res) = p.solve(&p.tv, 1e-13, &mut TvState::default());
        p.check(&x, res);
        let t = p.tv.t;
        let mean: Vec<f64> =
            p.v.chunks(t)
                .map(|r| r.iter().sum::<f64>() / t as f64)
                .collect();
        for (s, worst) in [(p.a, &mut worst), (p.a / t as f64, &mut as_written)] {
            let mut y = vec![0.0; mean.len()];
            p.primal_t(1, &mean, s, &mut y);
            let want: Vec<f64> = y.iter().flat_map(|&y| vec![y; t]).collect();
            worst.add(dist(&x, &want), res);
        }
    }
    worst.done("(ii) a", 1e-12);
    as_written.done("(ii) a/T", 1e-12);
}

#[test]
fn agrees_with_dual_projected_gradient() {
    let mut worst = Worst::default();
    let mut warm = Worst::default();
    for seed in 0..REFERENCE_PROBLEMS {
        let p = problem(seed);
        let mut state = TvState::default();
        let (x, res) = p.solve(&p.tv, 1e-10, &mut state);
        p.check(&x, res);
        let want = p.reference();
        worst.add(dist(&x, &want), res);
        // warm start from the returned dual
        let (x, res) = p.solve(&p.tv, 1e-10, &mut state);
        p.check(&x, res);
        warm.add(dist(&x, &want), res);
    }
    worst.done("(iii)", 1e-9);
    warm.done("(iii) warm", 1e-9);
}

#[test]
fn tv_value_is_the_weighted_variation() {
    for seed in 0..PROBLEMS {
        let p = problem(seed);
        let mut want = 0.0;
        for &(i, f) in &p.tv.rows {
            for m in 0..p.tv.t - 1 {
                want += f * p.tv.inv_dtau[m] * (p.v[i + m + 1] - p.v[i + m]).abs();
            }
        }
        let got = tv_value(&p.v, &p.tv);
        assert!((got - want).abs() <= 1e-12 * want.max(1.0), "{got} {want}");
    }
}

/// R113: `tv1d`, the exact prox of a weighted 1-D total variation, argmin ½Σ(yₘ − uₘ)² + Σ wₘ|yₘ₊₁ − yₘ|, checked
/// by its optimality conditions: zₘ = Σ_{i≤m}(uᵢ − yᵢ) satisfies |zₘ| ≤ wₘ, zₘ = −wₘ·sign(yₘ₊₁ − yₘ) where y jumps,
/// and Σ(u − y) = 0. Rows of 1 to 30 times, weights with zeros, ties in u.
#[test]
fn tv1d_meets_its_optimality_conditions() {
    use ptmweight_core::smooth::tv::tv1d;
    for seed in 0..2000u64 {
        let mut r = SplitMix::new(seed, [11, 0, 0, 0]);
        let n = pick(&mut r, 1, 30);
        let scale = 10f64.powf(r.range(-3.0, 3.0));
        let u: Vec<f64> = (0..n)
            .map(|_| {
                if r.uniform() < 0.2 {
                    scale
                } else {
                    scale * r.range(-2.0, 2.0)
                }
            })
            .collect();
        let w: Vec<f64> = (0..n.saturating_sub(1))
            .map(|_| {
                if r.uniform() < 0.15 {
                    0.0
                } else {
                    scale * r.range(0.0, 1.5)
                }
            })
            .collect();
        let mut y = vec![0.0; n];
        tv1d(&u, &w, &mut y);
        let tol = 1e-12 * scale * n as f64;
        let mut z = 0.0;
        for m in 0..n {
            z += u[m] - y[m];
            if m + 1 == n {
                assert!(z.abs() <= tol, "seed {seed}: Σ(u − y) = {z:e}");
                break;
            }
            assert!(
                z.abs() <= w[m] + tol,
                "seed {seed}, m {m}: |z| {z:e} > w {:e}",
                w[m]
            );
            let dy = y[m + 1] - y[m];
            if dy.abs() > tol {
                assert!(
                    (z + w[m] * dy.signum()).abs() <= tol,
                    "seed {seed}, m {m}: jump {dy:e} with z {z:e}, w {:e}",
                    w[m]
                );
            }
        }
    }
}

/// R113: weights far above the data (the λ_max bisection's 1e10) fuse every difference: y is the mean of u to the
/// rounding of u, not of w.
#[test]
fn tv1d_with_huge_weights_is_the_mean() {
    use ptmweight_core::smooth::tv::tv1d;
    for seed in 0..200u64 {
        let mut r = SplitMix::new(seed, [13, 0, 0, 0]);
        let n = pick(&mut r, 2, 20);
        let u: Vec<f64> = (0..n).map(|_| r.range(-1.0, 1.0)).collect();
        let w: Vec<f64> = (0..n - 1).map(|_| 1e10 * r.range(0.5, 2.0)).collect();
        let mut y = vec![0.0; n];
        tv1d(&u, &w, &mut y);
        let mean = u.iter().sum::<f64>() / n as f64;
        for &v in &y {
            assert!((v - mean).abs() <= 1e-14, "seed {seed}: {v} vs mean {mean}");
        }
    }
}
