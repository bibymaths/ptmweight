//! The fused-group Newton step of the L1 variation (`docs/l1-variation.md`, phase 3). SPG on Φ = F_fit + h, h the
//! weighted total variation λ Σ |Δθ|/Δτ plus Σ c|θ| over the blocks, identifies the structure of the solution early
//! (which neighbouring entries of a row are equal, which entries sit on a bound or at the kink of c|θ|) and then
//! crawls: a first-order method on a nonsmooth term. On that structure Φ is smooth, so Newton converges there fast.
//!
//! Per iteration, at x with ∇F_fit = g and the unit prox-gradient point px = P(x − g) (`pg_test`), ε = min(PN_EPS,
//! pg):
//! - **fixed**: an entry within ε of lo, hi or (with c > 0) 0 that px puts there exactly; d_i = that value − x_i;
//! - **fused**: a pair θ_m, θ_m+1 of a variation row with |Δ| ≤ ε; d_m+1 − d_m = −Δ (the pair equal after the step);
//! - **sums**: Σ d = 1 − Σ x over each block.
//!
//! On these equalities A d = r the model ½dᵀ∇²F_fit d + ∇Φᵀd, ∇Φ = g + the variation's gradient on the pairs that are
//! not fused (sign of Δ fixed) + c·sign(x) on the entries that are not fixed, is minimised: d = d₀ + z, d₀ = Aᵀ(AAᵀ)⁻¹r
//! the least-norm solution, z ∈ null(A) by conjugate gradients on P∇²F_fit P (P = I − Aᵀ(AAᵀ)⁻¹A, one Cholesky per
//! group of entries tied by the equalities; rows dependent on others dropped). Negative curvature: z = −P∇Φ. The arc
//! x(s) = P_C(x + s·d), s = 1, ½, …, is accepted at the Armijo decrease of Φ (`delta`, the variation included).
//! Near the end that decrease (about pg·|d|) falls below what Φ resolves, and Armijo rejects good steps: so the full
//! step is also accepted when it at least halves pg (`NF_PROGRESS`) with Φ at most `SELECT_REL`·|Φ| above its value
//! at x, i.e. a point of the same minimum to the resolution starts are compared at (R85, R111).
//!
//! The step only proposes points: the solve's verdict stays SPG's KKT test (`pg_test`), at the prox's accuracy.
use crate::smooth::front::SELECT_REL;
use crate::smooth::newton::{hess_vec, PN_ARMIJO, PN_EPS, PN_MAX_HALVING};
use crate::smooth::objective::{Domain, SmoothObjective, SmoothWorkspace};
use crate::smooth::spg::{pg_test, Stop};

/// At most this many Newton iterations a call.
pub const NF_MAXITER: usize = 50;
/// A call ends when an iteration leaves pg above this times its value before: on the right structure Newton
/// converges fast; slow progress means the structure is wrong, and SPG goes on.
const NF_PROGRESS: f64 = 0.5;
/// CG: at most this many iterations, relative residual NF_CG_TOL.
const NF_CG_MAXITER: usize = 500;
const NF_CG_TOL: f64 = 1e-10;
/// A row of the Cholesky factor of AAᵀ whose pivot is below this times the largest diagonal entry is dependent.
const NF_DEP: f64 = 1e-12;

/// One linear equality aᵀd = r (sparse a).
struct Eq {
    a: Vec<(usize, f64)>,
    r: f64,
}

/// The equalities split into groups that share no entry, each with the Cholesky factor of its AAᵀ.
struct System {
    eqs: Vec<Eq>,
    groups: Vec<Group>,
}

struct Group {
    rows: Vec<usize>,
    /// Lower Cholesky factor (row-major, k × k); a dependent row is all zero.
    l: Vec<f64>,
    dep: Vec<bool>,
}

impl System {
    fn new(n: usize, eqs: Vec<Eq>) -> System {
        // union-find over the entries through the equalities
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut a: usize) -> usize {
            while p[a] != a {
                p[a] = p[p[a]];
                a = p[a];
            }
            a
        }
        for e in &eqs {
            let a0 = e.a[0].0;
            for &(i, _) in &e.a[1..] {
                let (x, y) = (find(&mut parent, a0), find(&mut parent, i));
                if x != y {
                    parent[x.max(y)] = x.min(y);
                }
            }
        }
        let mut gid = vec![usize::MAX; n];
        let mut rows_of: Vec<Vec<usize>> = Vec::new();
        for (k, e) in eqs.iter().enumerate() {
            let root = find(&mut parent, e.a[0].0);
            if gid[root] == usize::MAX {
                gid[root] = rows_of.len();
                rows_of.push(Vec::new());
            }
            rows_of[gid[root]].push(k);
        }
        let groups = rows_of
            .into_iter()
            .map(|rows| {
                let k = rows.len();
                let mut g = vec![0.0; k * k];
                for (p, &a) in rows.iter().enumerate() {
                    for (q, &b) in rows.iter().enumerate().take(p + 1) {
                        let v = dot_sparse(&eqs[a].a, &eqs[b].a);
                        g[p * k + q] = v;
                        g[q * k + p] = v;
                    }
                }
                let (l, dep) = cholesky_dep(g, k);
                Group { rows, l, dep }
            })
            .collect();
        System { eqs, groups }
    }

    /// μ = (AAᵀ)⁻¹ b per group (dependent rows: μ = 0).
    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let mut mu = vec![0.0; self.eqs.len()];
        for g in &self.groups {
            let k = g.rows.len();
            let mut y: Vec<f64> = g.rows.iter().map(|&r| b[r]).collect();
            for i in 0..k {
                if g.dep[i] {
                    y[i] = 0.0;
                    continue;
                }
                let mut s = y[i];
                for j in 0..i {
                    s -= g.l[i * k + j] * y[j];
                }
                y[i] = s / g.l[i * k + i];
            }
            for i in (0..k).rev() {
                if g.dep[i] {
                    y[i] = 0.0;
                    continue;
                }
                let mut s = y[i];
                for j in i + 1..k {
                    s -= g.l[j * k + i] * y[j];
                }
                y[i] = s / g.l[i * k + i];
            }
            for (p, &r) in g.rows.iter().enumerate() {
                mu[r] = y[p];
            }
        }
        mu
    }

    /// Aᵀμ added to out.
    fn add_at(&self, mu: &[f64], out: &mut [f64]) {
        for (e, &m) in self.eqs.iter().zip(mu) {
            if m != 0.0 {
                for &(i, a) in &e.a {
                    out[i] += a * m;
                }
            }
        }
    }

    /// v ← (I − Aᵀ(AAᵀ)⁻¹A) v.
    fn project(&self, v: &mut [f64]) {
        let av: Vec<f64> = self
            .eqs
            .iter()
            .map(|e| e.a.iter().map(|&(i, a)| a * v[i]).sum())
            .collect();
        let mu = self.solve(&av);
        let mut corr = vec![0.0; v.len()];
        self.add_at(&mu, &mut corr);
        for (vi, c) in v.iter_mut().zip(corr) {
            *vi -= c;
        }
    }

    /// The least-norm d with A d = r.
    fn particular(&self, n: usize) -> Vec<f64> {
        let r: Vec<f64> = self.eqs.iter().map(|e| e.r).collect();
        let mu = self.solve(&r);
        let mut d = vec![0.0; n];
        self.add_at(&mu, &mut d);
        d
    }
}

fn dot_sparse(a: &[(usize, f64)], b: &[(usize, f64)]) -> f64 {
    let mut s = 0.0;
    for &(i, x) in a {
        for &(j, y) in b {
            if i == j {
                s += x * y;
            }
        }
    }
    s
}

/// Cholesky of a symmetric positive semi-definite k × k matrix, a row whose pivot falls below NF_DEP times the
/// largest diagonal entry marked dependent (its column of L zero).
fn cholesky_dep(g: Vec<f64>, k: usize) -> (Vec<f64>, Vec<bool>) {
    let dmax = (0..k).fold(0.0f64, |m, i| m.max(g[i * k + i]));
    let mut l = vec![0.0; k * k];
    let mut dep = vec![false; k];
    for j in 0..k {
        let mut d = g[j * k + j];
        for p in 0..j {
            d -= l[j * k + p] * l[j * k + p];
        }
        if d <= NF_DEP * dmax {
            dep[j] = true;
            continue;
        }
        let ljj = d.sqrt();
        l[j * k + j] = ljj;
        for i in j + 1..k {
            let mut s = g[i * k + j];
            for p in 0..j {
                s -= l[i * k + p] * l[j * k + p];
            }
            l[i * k + j] = s / ljj;
        }
    }
    (l, dep)
}

/// What one call did.
pub struct FusedResult {
    pub x: Vec<f64>,
    pub iterations: usize,
    /// The last KKT test passed (pg ≤ the stop).
    pub converged: bool,
    pub evaluations: usize,
}

/// Newton iterations on the fused structure from x0 (feasible), at most `max_iter` (module doc). Stops at the KKT
/// test, at an arc search that fails, or at the limit.
pub fn fused_newton(
    so: &SmoothObjective,
    dom: &Domain,
    x0: &[f64],
    lam: (f64, f64),
    max_iter: usize,
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> FusedResult {
    let n = x0.len();
    let tv = dom
        .tv()
        .expect("the fused Newton step is for the L1 variation");
    let (lo, hi, c) = (dom.lower(), dom.upper(), dom.l1_weights());
    let mut x = x0.to_vec();
    let mut g = vec![0.0; n];
    let mut phi = so.eval(&x, lam, Some(&mut g), sw).phi;
    let mut evaluations = 1;
    let (mut buf, mut px) = (vec![0.0; n], vec![0.0; n]);
    let (mut xp, mut gp, mut gm) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut gs, mut bs, mut ps) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut it = 0;
    let mut pg_prev = f64::INFINITY;
    loop {
        let (pg, tol) = pg_test(dom, &x, &g, &mut buf, &mut px, sw);
        let stop_tol = stop.map_or(tol, |st| st(&x).min(tol));
        if pg <= stop_tol || it >= max_iter || pg > NF_PROGRESS * pg_prev {
            return FusedResult {
                x,
                iterations: it,
                converged: pg <= stop_tol,
                evaluations,
            };
        }
        pg_prev = pg;
        let eps = PN_EPS.min(pg);
        let mut eqs = Vec::new();
        let mut fixed = vec![false; n];
        for i in 0..n {
            let at = if c[i] > 0.0 && x[i].abs() <= eps && px[i] == 0.0 {
                Some(0.0)
            } else if x[i] - lo[i] <= eps && px[i] == lo[i] {
                Some(lo[i])
            } else if hi[i] - x[i] <= eps && px[i] == hi[i] {
                Some(hi[i])
            } else {
                None
            };
            if let Some(v) = at {
                fixed[i] = true;
                eqs.push(Eq {
                    a: vec![(i, 1.0)],
                    r: v - x[i],
                });
            }
        }
        // ∇Φ of the model: g, the variation on the pairs not fused, c·sign(x) on the entries not fixed
        let mut ge = g.clone();
        for &(s0, l) in &tv.rows {
            for (m, &inv) in tv.inv_dtau.iter().enumerate().take(tv.t - 1) {
                let (i, j) = (s0 + m, s0 + m + 1);
                let dx = x[j] - x[i];
                if dx.abs() <= eps {
                    eqs.push(Eq {
                        a: vec![(i, -1.0), (j, 1.0)],
                        r: -dx,
                    });
                } else {
                    let w = l * inv * dx.signum();
                    ge[j] += w;
                    ge[i] -= w;
                }
            }
        }
        for i in 0..n {
            if c[i] > 0.0 && !fixed[i] {
                let s = if x[i] != 0.0 { x[i] } else { px[i] };
                ge[i] += c[i] * s.signum();
            }
        }
        for b in dom.blocks() {
            eqs.push(Eq {
                a: b.idx.iter().map(|&i| (i, 1.0)).collect(),
                r: 1.0 - b.idx.iter().map(|&i| x[i]).sum::<f64>(),
            });
        }
        let sys = System::new(n, eqs);
        let d0 = sys.particular(n);
        // CG on z ∈ null(A): ∇²F_fit z = −P(∇Φ + ∇²F_fit d₀)
        let mut hd = vec![0.0; n];
        evaluations += hess_vec(
            so,
            &x,
            &d0,
            (0.0, 0.0),
            &mut hd,
            &mut xp,
            &mut gp,
            &mut gm,
            sw,
        );
        let mut r: Vec<f64> = (0..n).map(|i| -(ge[i] + hd[i])).collect();
        sys.project(&mut r);
        let mut z = vec![0.0; n];
        let mut p = r.clone();
        let mut rr: f64 = r.iter().map(|v| v * v).sum();
        let rr0 = rr;
        let mut neg = false;
        let mut hp = vec![0.0; n];
        for _ in 0..NF_CG_MAXITER {
            if rr <= NF_CG_TOL * NF_CG_TOL * rr0 || rr == 0.0 {
                break;
            }
            evaluations += hess_vec(
                so,
                &x,
                &p,
                (0.0, 0.0),
                &mut hp,
                &mut xp,
                &mut gp,
                &mut gm,
                sw,
            );
            sys.project(&mut hp);
            let php: f64 = p.iter().zip(&hp).map(|(a, b)| a * b).sum();
            if php <= 0.0 {
                neg = true;
                break;
            }
            let a = rr / php;
            for i in 0..n {
                z[i] += a * p[i];
                r[i] -= a * hp[i];
            }
            let rr1: f64 = r.iter().map(|v| v * v).sum();
            for i in 0..n {
                p[i] = r[i] + rr1 / rr * p[i];
            }
            rr = rr1;
        }
        if neg && z.iter().all(|&v| v == 0.0) {
            z = ge.iter().map(|v| -v).collect();
            sys.project(&mut z);
        }
        let d: Vec<f64> = (0..n).map(|i| d0[i] + z[i]).collect();
        // the projected Armijo arc on Φ (the variation included)
        let (mut s, mut accepted, mut accepted_on_pg) = (1.0, false, false);
        let (mut xs, mut step) = (vec![0.0; n], vec![0.0; n]);
        for _ in 0..PN_MAX_HALVING {
            for i in 0..n {
                buf[i] = x[i] + s * d[i];
            }
            dom.prox(&buf, 0.0, &mut xs, sw);
            let mut gd = 0.0;
            for i in 0..n {
                step[i] = xs[i] - x[i];
                gd += ge[i] * step[i];
            }
            let dv = so.delta(&x, &step, lam, sw).phi;
            evaluations += 1;
            if gd < 0.0 && dv <= PN_ARMIJO * gd {
                accepted = true;
                break;
            }
            // the full step on its pg (R111): Φ within SELECT_REL, pg at least halved
            if s == 1.0 && dv <= SELECT_REL * phi.abs() {
                so.eval(&xs, lam, Some(&mut gs), sw);
                evaluations += 1;
                let (pg_s, _) = pg_test(dom, &xs, &gs, &mut bs, &mut ps, sw);
                if pg_s <= NF_PROGRESS * pg {
                    accepted_on_pg = true;
                    break;
                }
            }
            s *= 0.5;
        }
        it += 1;
        if accepted_on_pg {
            x.copy_from_slice(&xs);
            g.copy_from_slice(&gs);
            phi = so.eval(&x, lam, None, sw).phi;
            evaluations += 1;
            continue;
        }
        if !accepted {
            return FusedResult {
                x,
                iterations: it,
                converged: false,
                evaluations,
            };
        }
        x.copy_from_slice(&xs);
        phi = so.eval(&x, lam, Some(&mut g), sw).phi;
        evaluations += 1;
    }
}
