//! EXPERIMENT (not in the spec): the common-shift step for the large-λ stall of SPG. Θ(t) ← Θ(t) + d for every t
//! leaves F_α and F_β unchanged, so Φ along it has the O(1) curvature of F_fit. One step is an SPG run on z: d per
//! time-varying group (Σd = 0, lo − min_t θ(t) ≤ d ≤ hi − max_t θ(t), per coordinate) and the shared β themselves
//! (their own blocks). Groups with an L1 weight that vary over t are kept fixed (the shifted L1 term is not separable).
//! `solve_alternating` alternates full SPG and the shift SPG in chunks until the full pg test passes.
use crate::smooth::objective::{Block, Domain, SmoothObjective, SmoothWorkspace, Vary};
use crate::smooth::spg::{spg, SpgResult, SpgStatus};

/// One SPG run on the common shift from x; returns the new x and its iteration count.
pub fn shift_step(
    so: &SmoothObjective,
    x: &[f64],
    lam: (f64, f64),
    max_iter: usize,
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, usize) {
    let t = so.n_times();
    let shared0 = so.objective().layer().n_alpha() * t;
    let is_shared = |i: usize| so.vary() == Vary::Alpha && i >= shared0;
    // z entry k: (Some(p) = shift of row p, None = shared entry) and its Θ index
    let mut map: Vec<(bool, usize)> = Vec::new();
    let mut blocks = Vec::new();
    for b in so.blocks() {
        let i0 = b.idx[0];
        if is_shared(i0) {
            let idx: Vec<usize> = (map.len()..map.len() + b.idx.len()).collect();
            map.extend(b.idx.iter().map(|&i| (false, i)));
            blocks.push(Block {
                idx,
                coord: None,
                ..b.clone()
            });
        } else if i0 % t == 0 && b.c == 0.0 {
            let (mut lo, mut hi) = (Vec::new(), Vec::new());
            for &i in &b.idx {
                let row = &x[i..i + t];
                lo.push(b.lo - row.iter().copied().fold(f64::INFINITY, f64::min));
                hi.push(b.hi - row.iter().copied().fold(f64::NEG_INFINITY, f64::max));
            }
            let idx: Vec<usize> = (map.len()..map.len() + b.idx.len()).collect();
            map.extend(b.idx.iter().map(|&i| (true, i)));
            blocks.push(Block {
                idx,
                lo: 0.0,
                hi: 0.0,
                c: 0.0,
                coord: Some((lo, hi, 0.0)),
            });
        }
    }
    let nz = map.len();
    let dom = Domain::from_blocks(nz, blocks);
    let z0: Vec<f64> = map
        .iter()
        .map(|&(row, i)| if row { 0.0 } else { x[i] })
        .collect();
    let build = |z: &[f64], xs: &mut Vec<f64>| {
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
            let v = so.eval(&xs, lam, g.is_some().then_some(&mut gx[..]), sw);
            if let Some(g) = g {
                for (k, &(row, i)) in map.iter().enumerate() {
                    g[k] = if row {
                        (0..t).map(|m| gx[i + m]).sum()
                    } else {
                        gx[i]
                    };
                }
            }
            v.phi
        },
        max_iter,
        sw,
    );
    let mut out = x.to_vec();
    build(&r.x, &mut out);
    // the shifted rows are feasible per t up to rounding: project once with step 0
    let mut p = out.clone();
    so.prox(&out, 0.0, &mut p, sw);
    (p, r.iterations)
}

/// Full SPG and the shift step alternated in chunks of `chunk` iterations, at most `max_iter` in all; the result is
/// the last full SPG run's (its pg test is the A9 test), with `iterations` the total of both.
pub fn solve_alternating(
    so: &SmoothObjective,
    x0: &[f64],
    lam: (f64, f64),
    max_iter: usize,
    chunk: usize,
    sw: &mut SmoothWorkspace,
) -> SpgResult {
    let mut x = x0.to_vec();
    let mut total = 0;
    loop {
        let mut r = spg(
            so.domain(),
            &x,
            |x, g, sw| so.eval(x, lam, g, sw).phi,
            chunk.min(max_iter - total),
            sw,
        );
        total += r.iterations;
        if r.status == SpgStatus::Converged || total >= max_iter {
            r.iterations = total;
            if r.status == SpgStatus::MaxIter && total < max_iter {
                r.status = SpgStatus::MaxIter;
            }
            return r;
        }
        let (xs, k) = shift_step(so, &r.x, lam, chunk.min(max_iter - total), sw);
        total += k.max(1);
        x = xs;
        if total >= max_iter {
            r.iterations = total;
            return r;
        }
    }
}
