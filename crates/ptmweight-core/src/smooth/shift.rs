//! The smooth solve (spec §6 with the owner amendment R34): SPG on Θ alternated with the common-shift step, an SPG
//! run on the shift d that moves a time-varying group by the same amount at every t (θ(t) ← θ(t) + d). F_α and F_β
//! are unchanged along d, so its BB step is not pinned near 1/λ as the full step is at large λ.
//!
//! The shift variables z: per time-varying block (α ∪ {b} per target; β per regulator when β varies) its d, with
//! Σd = 0, lo − minₜ θ(t) ≤ d ≤ hi − maxₜ θ(t) and, for β with an L1 weight c, the term c Σₜ |θ(t) + d| (kinks at
//! −θ(t)), all handled by `project::prox_shift`; each shared β block (vary = alpha) is its own block in z. The
//! gradient of d is Σₜ ∇_θ(t) Φ.
//!
//! Alternation (ruling R36): full SPG for up to `SHIFT_CHUNK` iterations; if it has not stopped, one shift SPG run
//! of up to `SHIFT_CHUNK` iterations; repeat until full SPG stops or `max_iter` iterations of both are spent. The
//! result is the last full SPG run's, so its pg and tol are the A9 test at the returned point.
use crate::smooth::objective::{Block, Coord, Domain, SmoothObjective, SmoothWorkspace, Vary};
use crate::smooth::spg::{spg, spg_tol, SpgResult, SpgStatus, Stop};

/// Iterations of one full SPG run, and at most of one shift run, between switches (ruling R36).
pub const SHIFT_CHUNK: usize = 2000;

/// The shift domain at x and the map from z to Θ: (true, i) = shift of the row starting at i, (false, i) = shared
/// entry i.
fn shift_domain(so: &SmoothObjective, x: &[f64]) -> (Domain, Vec<(bool, usize)>) {
    let t = so.n_times();
    let shared0 = so.objective().layer().n_alpha() * t;
    let is_shared = |i: usize| so.vary() == Vary::Alpha && i >= shared0;
    let mut map: Vec<(bool, usize)> = Vec::new();
    let mut blocks = Vec::new();
    for b in so.blocks() {
        let i0 = b.idx[0];
        let idx: Vec<usize> = (map.len()..map.len() + b.idx.len()).collect();
        if is_shared(i0) {
            map.extend(b.idx.iter().map(|&i| (false, i)));
            blocks.push(Block {
                idx,
                coord: None,
                ..b.clone()
            });
        } else if i0 % t == 0 {
            let (mut lo, mut hi, mut kinks) = (Vec::new(), Vec::new(), Vec::new());
            for &i in &b.idx {
                let row = &x[i..i + t];
                lo.push(b.lo - row.iter().copied().fold(f64::INFINITY, f64::min));
                hi.push(b.hi - row.iter().copied().fold(f64::NEG_INFINITY, f64::max));
                if b.c > 0.0 {
                    kinks.extend(row.iter().map(|&v| -v));
                }
            }
            map.extend(b.idx.iter().map(|&i| (true, i)));
            let coord = Some(Coord {
                lo,
                hi,
                sum: 0.0,
                kinks,
            });
            blocks.push(Block {
                idx,
                lo: 0.0,
                hi: 0.0,
                c: b.c,
                coord,
            });
        }
    }
    let mut d = Domain::from_blocks(map.len(), blocks);
    d.scale = so.domain().scale();
    (d, map)
}

/// One shift SPG run from x on the objective `value` (Φ, or the gap fill's augmented Lagrangian; both depend on Θ
/// through F_fit and F_var only); returns the new Θ and the iterations.
fn shift_step<F>(
    so: &SmoothObjective,
    x: &[f64],
    value: &mut F,
    max_iter: usize,
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, usize)
where
    F: FnMut(&[f64], Option<&mut [f64]>, &mut SmoothWorkspace) -> f64,
{
    let t = so.n_times();
    let (dom, map) = shift_domain(so, x);
    let z0: Vec<f64> = map
        .iter()
        .map(|&(row, i)| if row { 0.0 } else { x[i] })
        .collect();
    let build = |z: &[f64], xs: &mut [f64]| {
        xs.copy_from_slice(x);
        for (k, &(row, i)) in map.iter().enumerate() {
            if row {
                for m in 0..t {
                    xs[i + m] = x[i + m] + z[k];
                }
            } else {
                xs[i] = z[k];
            }
        }
    };
    let (mut xs, mut gx) = (x.to_vec(), vec![0.0; x.len()]);
    let r = spg(
        &dom,
        &z0,
        |z, g, sw| {
            build(z, &mut xs);
            let v = value(&xs, g.is_some().then_some(&mut gx[..]), sw);
            if let Some(g) = g {
                for (k, &(row, i)) in map.iter().enumerate() {
                    g[k] = if row {
                        gx[i..i + t].iter().sum()
                    } else {
                        gx[i]
                    };
                }
            }
            v
        },
        max_iter,
        sw,
    );
    let mut out = x.to_vec();
    build(&r.x, &mut out);
    // θ(t) + d is feasible per t up to rounding: project once (step 0)
    let mut p = out.clone();
    so.prox(&out, 0.0, &mut p, sw);
    (p, r.iterations)
}

/// Minimise `value` (Φ = f + h; `value(x, grad)` writes ∇f) from x0 by SPG alternated with the shift step, at most
/// `max_iter` iterations of both; `stop` is the λ-relative stop of polished points (R34).
pub fn smooth_solve<F>(
    so: &SmoothObjective,
    x0: &[f64],
    mut value: F,
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult
where
    F: FnMut(&[f64], Option<&mut [f64]>, &mut SmoothWorkspace) -> f64,
{
    let mut x = x0.to_vec();
    let mut total = 0;
    loop {
        let budget = SHIFT_CHUNK.min(max_iter - total);
        let mut r = spg_tol(so.domain(), &x, &mut value, budget, stop, sw);
        total += r.iterations.max(1);
        if r.status == SpgStatus::Converged || total >= max_iter {
            r.iterations = total;
            return r;
        }
        let (xs, k) = shift_step(so, &r.x, &mut value, SHIFT_CHUNK.min(max_iter - total), sw);
        total += k.max(1);
        x = xs;
        if total >= max_iter {
            // the budget ends on a shift run: report the full test at its point
            let mut r = spg_tol(so.domain(), &x, &mut value, 0, stop, sw);
            r.iterations = total;
            if r.status != SpgStatus::Converged {
                r.status = SpgStatus::MaxIter;
            }
            return r;
        }
    }
}

impl SmoothObjective {
    /// The smooth solve of Φ_λ from x0 (`smooth_solve`, SPG_MAXITER, the A9 stop).
    pub fn solve(&self, x0: &[f64], lam: (f64, f64), sw: &mut SmoothWorkspace) -> SpgResult {
        smooth_solve(
            self,
            x0,
            |x, g, sw| self.eval(x, lam, g, sw).phi,
            crate::smooth::spg::SPG_MAXITER,
            None,
            sw,
        )
    }
}
