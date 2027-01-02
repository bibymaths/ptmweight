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
use crate::smooth::objective::{
    Block, Coord, Domain, SmoothObjective, SmoothWorkspace, Variation, Vary,
};
use crate::smooth::spg::{spg_tol, Fns, Merit, SpgResult, SpgStatus, Stop};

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
fn shift_step<M: Merit>(
    so: &SmoothObjective,
    x: &[f64],
    merit: &mut M,
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, usize) {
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
    // the step dz of the shift as a step of Θ: d on every t of a row, on the entry of a shared β
    let spread = |dz: &[f64], dx: &mut [f64]| {
        dx.iter_mut().for_each(|v| *v = 0.0);
        for (k, &(row, i)) in map.iter().enumerate() {
            if row {
                dx[i..i + t].iter_mut().for_each(|v| *v = dz[k]);
            } else {
                dx[i] = dz[k];
            }
        }
    };
    let (mut xs, mut gx) = (x.to_vec(), vec![0.0; x.len()]);
    let (mut xd, mut dx) = (x.to_vec(), vec![0.0; x.len()]);
    let merit = std::cell::RefCell::new(merit);
    let r = spg_tol(
        &dom,
        &z0,
        Fns(
            |z: &[f64], g: Option<&mut [f64]>, sw: &mut SmoothWorkspace| {
                build(z, &mut xs);
                let v = merit
                    .borrow_mut()
                    .value(&xs, g.is_some().then_some(&mut gx[..]), sw);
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
            |z: &[f64], dz: &[f64], sw: &mut SmoothWorkspace| {
                build(z, &mut xd);
                spread(dz, &mut dx);
                merit.borrow_mut().delta(&xd, &dx, sw)
            },
        ),
        max_iter,
        stop,
        sw,
    );
    let mut out = x.to_vec();
    build(&r.x, &mut out);
    // θ(t) + d is feasible per t up to rounding: project once (step 0)
    let mut p = out.clone();
    so.prox(&out, 0.0, &mut p, sw);
    (p, r.iterations)
}

/// Minimise `value` (Φ = f + h; `value(x, grad)` writes ∇f) over `dom` (`so.domain_for(λ)`: Θ's blocks, in L1 with
/// the variation in h; the shift step leaves that variation unchanged, so its domain has none) from x0 by SPG
/// alternated with the shift step, at most `max_iter` iterations of both; `stop` is the λ-relative stop of polished
/// points (R34).
pub fn smooth_solve<M: Merit>(
    so: &SmoothObjective,
    dom: &Domain,
    x0: &[f64],
    mut merit: M,
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult {
    let mut x = x0.to_vec();
    let mut total = 0;
    loop {
        let budget = SHIFT_CHUNK.min(max_iter - total);
        let mut r = spg_tol(dom, &x, &mut merit, budget, stop, sw);
        total += r.iterations.max(1);
        if r.status == SpgStatus::Converged || total >= max_iter {
            r.iterations = total;
            return r;
        }
        let (xs, k) = shift_step(
            so,
            &r.x,
            &mut merit,
            SHIFT_CHUNK.min(max_iter - total),
            None,
            sw,
        );
        total += k.max(1);
        // neither run moved θ: the next SPG run would start from the same point. Stop on SPG's verdict (in L1 its pg
        // there may differ run to run only by the inexact prox; repeating it spun to max_iter, minutes a point)
        if r.iterations == 0 && k == 0 && xs == r.x {
            r.iterations = total;
            return r;
        }
        x = xs;
        if total >= max_iter {
            // the budget ends on a shift run: report the full test at its point
            let mut r = spg_tol(dom, &x, &mut merit, 0, stop, sw);
            r.iterations = total;
            if r.status != SpgStatus::Converged {
                r.status = SpgStatus::MaxIter;
            }
            return r;
        }
    }
}

/// One shift SPG run of Φ_λ from x (at most `SHIFT_CHUNK` iterations): the new Θ and the iterations.
pub fn shift_run(
    so: &SmoothObjective,
    x: &[f64],
    lam: (f64, f64),
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, usize) {
    shift_step(so, x, &mut so.merit(lam), SHIFT_CHUNK, None, sw)
}

/// Iteration cap of the refined static solve.
pub const REFINE_STATIC_MAXITER: usize = 20_000;
/// The refined static solve's stop: pg ≤ this·‖∇F(θ_static)‖∞ (scale-free).
pub const REFINE_STATIC_REL: f64 = 1e-14;

/// R107 (`weight_time_numerics = "refined"`): the static solution polished to the limit of its projected gradient.
/// From x, the static solution tiled over t, SPG on the common shift of every row at λ = 0 minimises the static
/// objective itself (a shift of a tiled row keeps it tiled; the shared β are their own entries), until pg ≤
/// `REFINE_STATIC_REL`·‖∇F(x)‖∞, the line search fails, or `REFINE_STATIC_MAXITER` iterations: SLSQP's stop is on F, which resolves θ only to
/// about √ε, so two scalings of the same problem stop apart (A14 data ×10). Returns the polished Θ (tiled) and the
/// iterations.
pub fn refine_static(
    so: &SmoothObjective,
    x: &[f64],
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, usize) {
    // the scale of the stop: ‖∇F‖∞ at the start, fixed (S4's S of the static problem)
    let mut g = vec![0.0; x.len()];
    so.eval(x, (0.0, 0.0), Some(&mut g), sw);
    let s = g.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let tol = REFINE_STATIC_REL * s;
    let stop: &dyn Fn(&[f64]) -> f64 = &|_| tol;
    shift_step(
        so,
        x,
        &mut so.merit((0.0, 0.0)),
        REFINE_STATIC_MAXITER,
        Some(stop),
        sw,
    )
}

/// The smooth solve of Φ_λ (`smooth_solve`), then the projected Newton refinement where it reached the iteration
/// limit (spec §6, R65). `iterations` counts SPG and shift iterations, `newton_iterations` Newton's. Only Φ solves
/// are refined, not the augmented Lagrangian's inner solves of fills, and only at the iteration limit, not after a
/// failed line search (ruling R81). In L1 (`solve_l1`): SPG alternated with the fused-group Newton step (phase 3).
pub fn solve_phi(
    so: &SmoothObjective,
    x0: &[f64],
    lam: (f64, f64),
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult {
    let dom = so.domain_for(lam);
    if dom.tv().is_some() {
        return solve_l1(so, &dom, x0, lam, max_iter, stop, sw);
    }
    let r = smooth_solve(so, &dom, x0, so.merit(lam), max_iter, stop, sw);
    if r.status != SpgStatus::MaxIter || so.variation_kind() == Variation::L1 {
        return r;
    }
    let nr = crate::smooth::newton::refine(so, &r.x, lam, stop, sw);
    SpgResult {
        iterations: r.iterations,
        evaluations: r.evaluations + nr.evaluations,
        ..nr
    }
}

/// L1 variation: SPG runs of L1_SPG_CHUNK iterations (with the shift step, `smooth_solve`) alternated with the
/// fused-group Newton step (`smooth::fused`) until SPG's KKT test passes, `max_iter` iterations of all are spent, or
/// `L1_STILL_ROUNDS` rounds in a row leave x unchanged.
/// The verdict is always SPG's test, at the last point. Measured on the TFOpt 2-D fixture's points (AMD EPYC 7451):
/// runs of 200 → 2.6-11 s a point, 50 → 1.0-6.9 s, 20 → 1.1-3.4 s (SPG identifies the structure in a few
/// iterations; each costs a prox).
pub const L1_SPG_CHUNK: usize = 20;
/// In L1, the solve ends after this many rounds in a row (an SPG run and a Newton step each) that leave x the same
/// to the bit: later rounds repeat them (R112).
pub const L1_STILL_ROUNDS: usize = 10;

fn solve_l1(
    so: &SmoothObjective,
    dom: &crate::smooth::objective::Domain,
    x0: &[f64],
    lam: (f64, f64),
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult {
    let mut x = x0.to_vec();
    let (mut total, mut newton, mut evaluations, mut still) = (0, 0, 0, 0);
    loop {
        let budget = L1_SPG_CHUNK.min(max_iter - total);
        let mut r = smooth_solve(so, dom, &x, so.merit(lam), budget, stop, sw);
        total += r.iterations;
        evaluations += r.evaluations;
        if r.status == SpgStatus::Converged || total >= max_iter {
            if r.status != SpgStatus::Converged && total >= max_iter {
                r.status = SpgStatus::MaxIter;
            }
            r.iterations = total;
            r.evaluations = evaluations;
            r.newton_iterations = newton;
            return r;
        }
        let f = crate::smooth::fused::fused_newton(
            so,
            dom,
            &r.x,
            lam,
            crate::smooth::fused::NF_MAXITER,
            stop,
            sw,
        );
        newton += f.iterations;
        total += f.iterations.max(1);
        evaluations += f.evaluations;
        let same = f.x.iter().zip(&x).all(|(a, b)| a.to_bits() == b.to_bits());
        still = if same { still + 1 } else { 0 };
        x = f.x;
        if f.converged || total >= max_iter || still >= L1_STILL_ROUNDS {
            // the verdict at x: SPG's test (no iteration)
            let mut r = smooth_solve(so, dom, &x, so.merit(lam), 0, stop, sw);
            match l1_round_end(
                r.status == SpgStatus::Converged,
                total >= max_iter,
                still >= L1_STILL_ROUNDS,
            ) {
                Some(st) => r.status = st,
                None => continue,
            }
            r.iterations = total;
            r.evaluations += evaluations;
            r.newton_iterations = newton;
            return r;
        }
    }
}

/// The end of an L1 round that stopped on Newton's test, the budget or `L1_STILL_ROUNDS`: the status to return
/// from SPG's verdict at x, or `None` to go on. SPG's verdict passed: converged. Otherwise rounds that no longer move x
/// end as a failed line search and a spent budget as the iteration limit; a Newton test that passed where SPG's does
/// not (the inexact prox's warm start differs between them) goes on, the budget not spent.
fn l1_round_end(spg_converged: bool, spent: bool, still: bool) -> Option<SpgStatus> {
    if spg_converged {
        Some(SpgStatus::Converged)
    } else if still {
        Some(SpgStatus::LineSearch)
    } else if spent {
        Some(SpgStatus::MaxIter)
    } else {
        None
    }
}

impl SmoothObjective {
    /// Φ_λ as a `Merit`: `eval` and `delta`.
    pub fn merit(&self, lam: (f64, f64)) -> impl Merit + '_ {
        Fns(
            move |x: &[f64], g: Option<&mut [f64]>, sw: &mut SmoothWorkspace| {
                self.eval(x, lam, g, sw).phi
            },
            move |x: &[f64], d: &[f64], sw: &mut SmoothWorkspace| self.delta(x, d, lam, sw).phi,
        )
    }

    /// The smooth solve of Φ_λ from x0 (`solve_phi`, SPG_MAXITER, the A9 stop).
    pub fn solve(&self, x0: &[f64], lam: (f64, f64), sw: &mut SmoothWorkspace) -> SpgResult {
        solve_phi(self, x0, lam, crate::smooth::spg::SPG_MAXITER, None, sw)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newton_pass_that_spg_does_not_confirm_goes_on_while_budget_is_left() {
        assert_eq!(l1_round_end(false, false, false), None);
        assert_eq!(l1_round_end(true, false, false), Some(SpgStatus::Converged));
        assert_eq!(l1_round_end(true, true, true), Some(SpgStatus::Converged));
        assert_eq!(l1_round_end(false, true, false), Some(SpgStatus::MaxIter));
        assert_eq!(
            l1_round_end(false, false, true),
            Some(SpgStatus::LineSearch)
        );
        assert_eq!(l1_round_end(false, true, true), Some(SpgStatus::LineSearch));
    }
}
