//! Projected Newton refinement (spec §6, owner decision R65): a two-metric projected Newton method (Bertsekas 1982;
//! Gafni and Bertsekas 1984) that continues from SPG's iterate where SPG reached its iteration limit.
//!
//! Per iteration, at x with ∇Φ = ∇f + c·sign(x) (the L1 part as in `pg_test`):
//! - **ε-active set**, ε = min(PN_EPS, ‖P(x − ∇Φ) − x‖∞): a coordinate within ε of a bound (or, with an L1 weight, of
//!   its kink at 0) that the unit projected-gradient step P(x − ∇Φ) puts on that bound (kink; at the kink to rounding,
//!   `at_kink`, R91). It is held out of the
//!   Newton system; its step is the move onto the bound (kink), d_i = bound − x_i (ruling R68: without the move a
//!   coordinate held at distance δ ≤ ε keeps pg ≥ δ and the stop is never reached).
//! - **Free set**: the other coordinates. A block whose entries are all ε-active keeps the one of the largest move
//!   free (ruling R68); a block with one free coordinate takes the step that keeps its sum (minus the active moves); on the others d_F = d₀ + z, d₀ spreading minus the active moves
//!   evenly over the block's free coordinates and z in the null space of each block's sum.
//! - **Newton system** (∇²F_fit + λ_α∇²F_α + λ_β∇²F_β) z = −(∇Φ + H(d_A + d₀)) on the null space, by preconditioned
//!   conjugate gradients (at most the number of free coordinates; relative residual PN_CG_TOL in the preconditioned
//!   norm): ∇²F_α, ∇²F_β exact (the weighted path Laplacians of `variation`), ∇²F_fit·v by central differences of the
//!   analytic gradient with step PN_HV_STEP·max(1, ‖x‖∞)/‖v‖∞. Preconditioner: M = λ_α∇²F_α + λ_β∇²F_β + D, D the
//!   Gauss–Newton diagonal of the data term (`SmoothObjective::gn_diag`) plus PN_DIAG_FLOOR·max diag(M) (ruling R69),
//!   applied exactly on the null space: M restricted to the free set is tridiagonal per parameter row and the sums
//!   couple the rows of one target (or regulator) at each t, so y = M⁻¹(r − Aᵀμ) with (A M⁻¹ Aᵀ) μ = A M⁻¹ r, a
//!   T × T (or 1 × 1) system per group. CG meeting negative curvature (pᵀHp ≤ 0) falls back to z = −∇Φ projected on
//!   the null space.
//! - **Orthant at the L1 kink** (owner decisions R87, R89, R91; OWL-QN): an L1 entry takes the orthant ξ = sign(x),
//!   at x = 0 the side P(x − ∇Φ) moves it to, and 0 where P keeps it at the kink (`at_kink`; ε-active); ∇Φ above
//!   uses c·ξ. An entry within ε of the kink whose Newton step leaves its orthant is held at 0 (ε-active) and the
//!   system re-solved. The arc is P_ξ(x + s·d), the exact projection onto box ∩ sum ∩ orthant, the orthant one more
//!   bound per entry ([0, hi] for ξ = +1, [lo, 0] for ξ = −1; `orthant_project`).
//! - **Projected Armijo arc** x(s) = P(x + s·d), s = 1, ½, …, accepted when ΔΦ ≤ PN_ARMIJO·∇Φᵀ(x(s) − x), ΔΦ from
//!   S3's exact differences (`SmoothObjective::delta`). No acceptable s after PN_MAX_HALVING halvings: one shift
//!   SPG run (the common-shift step, as for SPG), then Newton again; a second failure in a row ends the refinement.
//!
//! At most PN_MAXITER iterations; the stop is SPG's (pg ≤ SPG_PG_TOL·max(S, ‖∇Φ‖∞), or the λ-relative stop where it
//! is tighter). Deterministic scalar code over the existing gradient kernels.
use crate::smooth::objective::{SmoothObjective, SmoothWorkspace, Vary};
use crate::smooth::project::prox_shift;
use crate::smooth::shift::shift_run;
use crate::smooth::spg::{pg_test, SpgResult, SpgStatus, Stop};

/// At most this many Newton iterations (spec §6).
pub const PN_MAXITER: usize = 200;
/// The ε of the ε-active set is min(PN_EPS, pg).
pub const PN_EPS: f64 = 1e-3;
/// Relative residual of CG.
pub const PN_CG_TOL: f64 = 1e-10;
/// Step of the central-difference Hessian-vector product, times max(1, ‖x‖∞).
pub const PN_HV_STEP: f64 = 1e-5;
/// Armijo constant of the arc search.
pub const PN_ARMIJO: f64 = 1e-4;
/// Halvings of the arc search before it fails.
pub const PN_MAX_HALVING: usize = 60;
/// The preconditioner's diagonal gets this times its largest diagonal entry (ruling R69).
pub const PN_DIAG_FLOOR: f64 = 1e-10;

/// P_ξ of the Armijo arc on the blocks with an L1 weight (R87, OWL-QN): an entry that leaves its orthant ξ is set
/// to 0 and the block's box/sum projection keeps it there, i.e. the projection of v onto {Σx = 1, lo ≤ x ≤ hi,
/// ξᵢxᵢ ≥ 0}: the orthant as one more bound per entry (ξᵢ = 0: no bound). The current iterate lies in that set, so
/// it is not empty. Blocks without an L1 weight keep `out` (their box/sum projection).
fn orthant_project(so: &SmoothObjective, v: &[f64], xi: &[f64], out: &mut [f64]) {
    for b in so.blocks() {
        if b.c == 0.0 || b.coord.is_some() {
            continue;
        }
        let vb: Vec<f64> = b.idx.iter().map(|&i| v[i]).collect();
        let lo: Vec<f64> = b
            .idx
            .iter()
            .map(|&i| if xi[i] > 0.0 { b.lo.max(0.0) } else { b.lo })
            .collect();
        let hi: Vec<f64> = b
            .idx
            .iter()
            .map(|&i| if xi[i] < 0.0 { b.hi.min(0.0) } else { b.hi })
            .collect();
        let mut xb = vec![0.0; vb.len()];
        prox_shift(&vb, &lo, &hi, 1.0, &[], 0.0, &mut xb);
        for (&i, &y) in b.idx.iter().zip(&xb) {
            out[i] = y;
        }
    }
}

/// The structure of Θ the preconditioner uses: rows (a parameter's entries in time order, or one shared entry) and
/// groups (rows tied by blocks).
struct Layout {
    rows: Vec<Vec<usize>>,
    /// λ of the row's Laplacian: 0 none, 1 λ_α, 2 λ_β.
    kind: Vec<u8>,
    block_of: Vec<usize>,
    /// Per group: its rows and its blocks.
    groups: Vec<(Vec<usize>, Vec<usize>)>,
}

fn layout(so: &SmoothObjective) -> Layout {
    let n = so.n_vars();
    let t = so.n_times();
    let na = so.n_alpha_params();
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut kind = Vec::new();
    let mut row_of = vec![0usize; n];
    let mut i = 0;
    while i < n {
        if so.is_shared(i) {
            row_of[i] = rows.len();
            rows.push(vec![i]);
            kind.push(0);
            i += 1;
        } else {
            let p = i / t;
            row_of[i..i + t].iter_mut().for_each(|r| *r = rows.len());
            rows.push((i..i + t).collect());
            kind.push(if p < na {
                1
            } else if so.vary() == Vary::AlphaBeta {
                2
            } else {
                0
            });
            i += t;
        }
    }
    let blocks = so.blocks();
    let mut block_of = vec![0usize; n];
    for (b, blk) in blocks.iter().enumerate() {
        for &i in &blk.idx {
            block_of[i] = b;
        }
    }
    // union-find over rows through blocks
    let mut parent: Vec<usize> = (0..rows.len()).collect();
    fn find(p: &mut [usize], mut a: usize) -> usize {
        while p[a] != a {
            p[a] = p[p[a]];
            a = p[a];
        }
        a
    }
    for blk in blocks {
        let r0 = row_of[blk.idx[0]];
        for &i in &blk.idx[1..] {
            let (a, b) = (find(&mut parent, r0), find(&mut parent, row_of[i]));
            if a != b {
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut gid = vec![usize::MAX; rows.len()];
    let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
    for r in 0..rows.len() {
        let root = find(&mut parent, r);
        if gid[root] == usize::MAX {
            gid[root] = groups.len();
            groups.push((Vec::new(), Vec::new()));
        }
        groups[gid[root]].0.push(r);
    }
    for (b, blk) in blocks.iter().enumerate() {
        let root = find(&mut parent, row_of[blk.idx[0]]);
        groups[gid[root]].1.push(b);
    }
    Layout {
        rows,
        kind,
        block_of,
        groups,
    }
}

/// The preconditioner at one iterate: per row the tridiagonal M on its free entries (factored), per group the
/// Cholesky factor of A M⁻¹ Aᵀ over its blocks with free entries.
struct Precond {
    /// Per row: the free entries (in time order) and the Thomas factors (diagonal of U, sub-diagonal multipliers,
    /// super-diagonal).
    free: Vec<Vec<usize>>,
    diag: Vec<Vec<f64>>,
    mult: Vec<Vec<f64>>,
    sup: Vec<Vec<f64>>,
    /// Per group: its blocks' local numbers (usize::MAX: not in the system) and the Cholesky factor (row-major).
    local: Vec<Vec<usize>>,
    chol: Vec<Vec<f64>>,
    k: Vec<usize>,
}

/// Thomas solve of a factored tridiagonal system in place.
fn thomas(diag: &[f64], mult: &[f64], sup: &[f64], r: &mut [f64]) {
    let n = r.len();
    for i in 1..n {
        r[i] -= mult[i - 1] * r[i - 1];
    }
    if n > 0 {
        r[n - 1] /= diag[n - 1];
    }
    for i in (0..n.saturating_sub(1)).rev() {
        r[i] = (r[i] - sup[i] * r[i + 1]) / diag[i];
    }
}

/// Dense Cholesky in place (row-major n × n); a non-positive pivot is replaced by a tiny positive one.
fn cholesky(a: &mut [f64], n: usize) {
    let scale = (0..n)
        .fold(0.0f64, |m, i| m.max(a[i * n + i].abs()))
        .max(f64::MIN_POSITIVE);
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= a[j * n + k] * a[j * n + k];
        }
        let d = if d > 1e-300 { d } else { 1e-14 * scale };
        let l = d.sqrt();
        a[j * n + j] = l;
        for i in j + 1..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= a[i * n + k] * a[j * n + k];
            }
            a[i * n + j] = s / l;
        }
    }
}

fn chol_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

impl Precond {
    fn new(
        so: &SmoothObjective,
        lay: &Layout,
        inset: &[bool],
        dgn: &[f64],
        lam: (f64, f64),
    ) -> Self {
        let t = so.n_times();
        let dt = so.dtau();
        let w: Vec<f64> = dt.iter().map(|d| 1.0 / (d * d)).collect();
        // the full diagonal of M, for the floor
        let lam_of = |k: u8| match k {
            1 => lam.0,
            2 => lam.1,
            _ => 0.0,
        };
        let lap_diag = |m: usize| {
            let mut s = 0.0;
            if m > 0 {
                s += w[m - 1];
            }
            if m + 1 < t {
                s += w[m];
            }
            2.0 * s
        };
        let mut dmax = 0.0f64;
        for (r, row) in lay.rows.iter().enumerate() {
            let l = lam_of(lay.kind[r]);
            for (m, &i) in row.iter().enumerate() {
                let lp = if row.len() > 1 { l * lap_diag(m) } else { 0.0 };
                dmax = dmax.max(lp + dgn[i]);
            }
        }
        let floor = PN_DIAG_FLOOR * dmax.max(f64::MIN_POSITIVE);
        let nr = lay.rows.len();
        let (mut free, mut diag, mut mult, mut sup) = (
            vec![Vec::new(); nr],
            vec![Vec::new(); nr],
            vec![Vec::new(); nr],
            vec![Vec::new(); nr],
        );
        for (r, row) in lay.rows.iter().enumerate() {
            let l = lam_of(lay.kind[r]);
            let pos: Vec<usize> = (0..row.len()).filter(|&m| inset[row[m]]).collect();
            let n = pos.len();
            let mut d = vec![0.0; n];
            let mut e = vec![0.0; n.saturating_sub(1)];
            for (q, &m) in pos.iter().enumerate() {
                let lp = if row.len() > 1 { l * lap_diag(m) } else { 0.0 };
                d[q] = lp + dgn[row[m]] + floor;
                if q + 1 < n && pos[q + 1] == m + 1 {
                    e[q] = -2.0 * l * w[m];
                }
            }
            // Thomas factorisation (M is symmetric diagonally dominant)
            let mut mu = vec![0.0; n.saturating_sub(1)];
            for q in 1..n {
                mu[q - 1] = e[q - 1] / d[q - 1];
                d[q] -= mu[q - 1] * e[q - 1];
            }
            free[r] = pos.iter().map(|&m| row[m]).collect();
            diag[r] = d;
            mult[r] = mu;
            sup[r] = e;
        }
        let mut p = Precond {
            free,
            diag,
            mult,
            sup,
            local: Vec::new(),
            chol: Vec::new(),
            k: Vec::new(),
        };
        let nb = so.blocks().len();
        let mut loc_all = vec![usize::MAX; nb];
        for (rows, blocks) in &lay.groups {
            let mut k = 0;
            let mut local = Vec::with_capacity(blocks.len());
            for &b in blocks {
                if so.blocks()[b].idx.iter().any(|&i| inset[i]) {
                    loc_all[b] = k;
                    local.push(k);
                    k += 1;
                } else {
                    local.push(usize::MAX);
                }
            }
            // S = Σ_rows A_row M_row⁻¹ A_rowᵀ
            let mut s = vec![0.0; k * k];
            for &r in rows {
                let n = p.free[r].len();
                for a in 0..n {
                    let mut col = vec![0.0; n];
                    col[a] = 1.0;
                    thomas(&p.diag[r], &p.mult[r], &p.sup[r], &mut col);
                    let ba = loc_all[lay.block_of[p.free[r][a]]];
                    for (bq, &v) in p.free[r].iter().zip(&col) {
                        let bb = loc_all[lay.block_of[*bq]];
                        s[ba * k + bb] += v;
                    }
                }
            }
            cholesky(&mut s, k);
            p.local.push(local);
            p.chol.push(s);
            p.k.push(k);
        }
        p
    }

    /// y = the constrained preconditioner applied to r (both full length; entries outside the free set are 0).
    fn apply(&self, lay: &Layout, r: &[f64], y: &mut [f64]) {
        y.iter_mut().for_each(|v| *v = 0.0);
        for (g, (rows, gblocks)) in lay.groups.iter().enumerate() {
            let k = self.k[g];
            if k == 0 {
                continue;
            }
            let mut loc = std::collections::BTreeMap::new();
            for (q, &b) in gblocks.iter().enumerate() {
                if self.local[g][q] != usize::MAX {
                    loc.insert(b, self.local[g][q]);
                }
            }
            let mut tvec = vec![0.0; k];
            let mut bufs: Vec<Vec<f64>> = Vec::with_capacity(rows.len());
            for &rr in rows {
                let mut v: Vec<f64> = self.free[rr].iter().map(|&i| r[i]).collect();
                thomas(&self.diag[rr], &self.mult[rr], &self.sup[rr], &mut v);
                for (&i, &vi) in self.free[rr].iter().zip(&v) {
                    tvec[loc[&lay.block_of[i]]] += vi;
                }
                bufs.push(v);
            }
            chol_solve(&self.chol[g], k, &mut tvec);
            for (&rr, _) in rows.iter().zip(&bufs) {
                let mut v: Vec<f64> = self.free[rr]
                    .iter()
                    .map(|&i| r[i] - tvec[loc[&lay.block_of[i]]])
                    .collect();
                thomas(&self.diag[rr], &self.mult[rr], &self.sup[rr], &mut v);
                for (&i, &vi) in self.free[rr].iter().zip(&v) {
                    y[i] = vi;
                }
            }
        }
    }
}

/// v minus its mean over the free entries of each block (the Euclidean projection on the null space of the sums;
/// the residual of CG is kept there, as the block multipliers in ∇Φ are O(1) where its null-space part is small).
fn project_null(so: &SmoothObjective, inset: &[bool], v: &mut [f64]) {
    for b in so.blocks() {
        let (mut s, mut k) = (0.0, 0usize);
        for &i in &b.idx {
            if inset[i] {
                s += v[i];
                k += 1;
            }
        }
        if k > 0 {
            let m = s / k as f64;
            for &i in &b.idx {
                if inset[i] {
                    v[i] -= m;
                }
            }
        }
    }
}

/// H·v = ∇²F_fit·v (central differences of the analytic gradient) + λ_α∇²F_α·v + λ_β∇²F_β·v (exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn hess_vec(
    so: &SmoothObjective,
    x: &[f64],
    v: &[f64],
    lam: (f64, f64),
    out: &mut [f64],
    xp: &mut [f64],
    gp: &mut [f64],
    gm: &mut [f64],
    sw: &mut SmoothWorkspace,
) -> usize {
    let vn = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    out.iter_mut().for_each(|o| *o = 0.0);
    if vn == 0.0 {
        return 0;
    }
    let xn = x.iter().fold(0.0f64, |m, a| m.max(a.abs()));
    let h = PN_HV_STEP * xn.max(1.0) / vn;
    for i in 0..x.len() {
        xp[i] = x[i] + h * v[i];
    }
    so.eval(xp, (0.0, 0.0), Some(gp), sw);
    for i in 0..x.len() {
        xp[i] = x[i] - h * v[i];
    }
    so.eval(xp, (0.0, 0.0), Some(gm), sw);
    so.variation(v, lam, Some(out));
    for i in 0..x.len() {
        out[i] += (gp[i] - gm[i]) / (2.0 * h);
    }
    2
}

/// R91: an L1 entry is at the kink when its value after the projection is 0 to rounding, |β| ≤ ε_mach·max(1,
/// ‖θ‖∞) (`theta_inf` = ‖θ‖∞). The one test of the ε-active set, A9's free set (R86) and A14's (R88).
pub fn at_kink(beta: f64, theta_inf: f64) -> bool {
    beta.abs() <= crate::smooth::scale::EPS_MACH * theta_inf.max(1.0)
}

/// The orthant ξ of each L1 entry (R87) and ∇Φ with c·ξ for the L1 part, from px = P(x − g) (`pg_test`'s output):
/// sign(x), at x = 0 the side P(x − ∇Φ) moves it to (sign of −(the minimum-norm subgradient)), 0 where P keeps it
/// on 0 (ε-active; `at_kink`, R91).
fn orthant(c: &[f64], x: &[f64], g: &[f64], px: &[f64], xi: &mut [f64], ge: &mut [f64]) {
    let xn = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..x.len() {
        xi[i] = if c[i] == 0.0 {
            0.0
        } else if x[i] != 0.0 {
            x[i].signum()
        } else if !at_kink(px[i], xn) {
            px[i].signum()
        } else {
            0.0
        };
        ge[i] = g[i] + c[i] * xi[i];
    }
}

/// The ε-active set at x (module doc; `held`: kink entries held at 0, R87), the fixed moves d (active entries onto
/// their bound or kink, d₀ on the free ones) and the free set of the Newton system (`inset`: free entries in blocks
/// with at least two of them). ε = min(PN_EPS, pg): an entry that P(x − ∇Φ) puts on its bound is at distance ≤ pg
/// from it (pg is the largest move of that step), so the test against PN_EPS alone is the same set without the
/// rounding of comparing a distance with the pg it defines.
fn active_set(
    so: &SmoothObjective,
    x: &[f64],
    px: &[f64],
    held: &[bool],
) -> (Vec<f64>, Vec<bool>, Vec<bool>) {
    let n = x.len();
    let dom = so.domain();
    let (lo, hi, c) = (dom.lower(), dom.upper(), dom.l1_weights());
    let eps = PN_EPS;
    let xn = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut d = vec![0.0; n];
    let mut active = vec![false; n];
    for i in 0..n {
        if x[i] - lo[i] <= eps && px[i] == lo[i] {
            active[i] = true;
            d[i] = lo[i] - x[i];
        } else if hi[i] - x[i] <= eps && px[i] == hi[i] {
            active[i] = true;
            d[i] = hi[i] - x[i];
        } else if c[i] > 0.0 && x[i].abs() <= eps && (at_kink(px[i], xn) || held[i]) {
            active[i] = true;
            d[i] = -x[i];
        }
    }
    // the free set and d₀
    let mut inset = vec![false; n];
    for b in so.blocks() {
        // a block with every entry ε-active keeps one free: the entry of the largest move (ties: the first),
        // whose step then keeps the sum (ruling R68)
        if b.idx.iter().all(|&i| active[i]) {
            let k =
                b.idx.iter().copied().fold(
                    b.idx[0],
                    |k, i| {
                        if d[i].abs() > d[k].abs() {
                            i
                        } else {
                            k
                        }
                    },
                );
            active[k] = false;
        }
        let free: Vec<usize> = b.idx.iter().copied().filter(|&i| !active[i]).collect();
        let moved: f64 = b.idx.iter().filter(|&&i| active[i]).map(|&i| d[i]).sum();
        match free.len() {
            0 => unreachable!("every block keeps a free entry"),
            1 => d[free[0]] = -moved,
            k => {
                for &i in &free {
                    d[i] = -moved / k as f64;
                    inset[i] = true;
                }
            }
        }
    }
    (d, active, inset)
}

/// Scratch of the Hessian-vector products.
struct HvBuf {
    xp: Vec<f64>,
    gp: Vec<f64>,
    gm: Vec<f64>,
}

/// Projected PCG for H z = r on the null space of the block sums over `inset` (r projected first; module doc). The
/// result, whether CG met pᵀHp ≤ 0, whether it reached the relative residual PN_CG_TOL, and the evaluations used.
#[allow(clippy::too_many_arguments)]
fn pcg(
    so: &SmoothObjective,
    lay: &Layout,
    x: &[f64],
    lam: (f64, f64),
    inset: &[bool],
    dgn: &[f64],
    mut r: Vec<f64>,
    hb: &mut HvBuf,
    sw: &mut SmoothWorkspace,
) -> (Vec<f64>, bool, bool, usize) {
    let n = x.len();
    let mut evaluations = 0;
    let pre = Precond::new(so, lay, inset, dgn, lam);
    let mut z = vec![0.0; n];
    let mut y = vec![0.0; n];
    project_null(so, inset, &mut r);
    pre.apply(lay, &r, &mut y);
    let mut p = y.clone();
    let mut rz: f64 = (0..n).map(|i| r[i] * y[i]).sum();
    let rz0 = rz;
    let nfree = inset.iter().filter(|&&f| f).count();
    let mut neg = false;
    let mut reached = false;
    let mut q = vec![0.0; n];
    for _ in 0..nfree {
        if rz <= (PN_CG_TOL * PN_CG_TOL) * rz0 || rz <= 0.0 {
            reached = true;
            break;
        }
        evaluations += hess_vec(
            so, x, &p, lam, &mut q, &mut hb.xp, &mut hb.gp, &mut hb.gm, sw,
        );
        let pq: f64 = (0..n).filter(|&i| inset[i]).map(|i| p[i] * q[i]).sum();
        if pq <= 0.0 {
            neg = true;
            break;
        }
        let a = rz / pq;
        for i in 0..n {
            if inset[i] {
                z[i] += a * p[i];
                r[i] -= a * q[i];
            }
        }
        project_null(so, inset, &mut r);
        pre.apply(lay, &r, &mut y);
        let rz1: f64 = (0..n).map(|i| r[i] * y[i]).sum();
        let beta = rz1 / rz;
        rz = rz1;
        for i in 0..n {
            p[i] = y[i] + beta * p[i];
        }
    }
    if !neg && !reached {
        reached = rz <= (PN_CG_TOL * PN_CG_TOL) * rz0 || rz <= 0.0;
    }
    (z, neg, reached, evaluations)
}

/// The free set of the refinement at x (the entries the ε-active test leaves free, in blocks with at least two of
/// them; R86, R88), the set A9's multipliers and A14's sensitivities are taken on, and the orthant ξ of each entry
/// (R87; 0 off the L1 blocks).
pub fn free_set(
    so: &SmoothObjective,
    x: &[f64],
    lam: (f64, f64),
    sw: &mut SmoothWorkspace,
) -> (Vec<bool>, Vec<f64>) {
    let n = x.len();
    let mut g = vec![0.0; n];
    so.eval(x, lam, Some(&mut g), sw);
    let (mut buf, mut px) = (vec![0.0; n], vec![0.0; n]);
    pg_test(so.domain(), x, &g, &mut buf, &mut px, sw);
    let (mut xi, mut ge) = (vec![0.0; n], vec![0.0; n]);
    orthant(so.domain().l1_weights(), x, &g, &px, &mut xi, &mut ge);
    (active_set(so, x, &px, &vec![false; n]).2, xi)
}

/// w = H⁻¹P_N v on the null space N of the block sums over `free` (H = ∇²Φ_λ as in the refinement), by its PCG
/// (amendment 8, R88); `None` where CG meets pᵀHp ≤ 0 or does not reach PN_CG_TOL (curvature not certified).
pub fn sensitivity(
    so: &SmoothObjective,
    x: &[f64],
    lam: (f64, f64),
    free: &[bool],
    v: &[f64],
    sw: &mut SmoothWorkspace,
) -> Option<Vec<f64>> {
    let n = x.len();
    let lay = layout(so);
    let mut dgn = vec![0.0; n];
    so.gn_diag(x, &mut dgn, sw);
    let r: Vec<f64> = (0..n).map(|i| if free[i] { v[i] } else { 0.0 }).collect();
    let mut hb = HvBuf {
        xp: vec![0.0; n],
        gp: vec![0.0; n],
        gm: vec![0.0; n],
    };
    let (z, neg, reached, _) = pcg(so, &lay, x, lam, free, &dgn, r, &mut hb, sw);
    (!neg && reached).then_some(z)
}

/// Continue the minimisation of Φ_λ from x0 by projected Newton (module doc). `iterations` of the result counts
/// Newton iterations, `evaluations` gradient and difference evaluations.
pub fn refine(
    so: &SmoothObjective,
    x0: &[f64],
    lam: (f64, f64),
    stop: Stop,
    sw: &mut SmoothWorkspace,
) -> SpgResult {
    let n = x0.len();
    let lay = layout(so);
    let dom = so.domain();
    let c = dom.l1_weights();
    let mut x = vec![0.0; n];
    so.prox(x0, 0.0, &mut x, sw);
    let mut g = vec![0.0; n];
    let mut phi = so.eval(&x, lam, Some(&mut g), sw).phi;
    let mut evaluations = 1;
    let (mut buf, mut px) = (vec![0.0; n], vec![0.0; n]);
    let mut hb = HvBuf {
        xp: vec![0.0; n],
        gp: vec![0.0; n],
        gm: vec![0.0; n],
    };
    let mut ge = vec![0.0; n];
    let mut xi = vec![0.0; n];
    let mut dgn = vec![0.0; n];
    let mut fails = 0;
    let mut it = 0;
    loop {
        let (pg, tol) = pg_test(dom, &x, &g, &mut buf, &mut px, sw);
        let stop_tol = stop.map_or(tol, |st| st(&x).min(tol));
        let done = |x: &[f64], phi: f64, it: usize, ev: usize, st: SpgStatus| SpgResult {
            x: x.to_vec(),
            phi,
            pg,
            tol,
            stop_tol,
            iterations: it,
            evaluations: ev,
            newton_iterations: it,
            status: st,
        };
        if pg <= stop_tol {
            return done(&x, phi, it, evaluations, SpgStatus::Converged);
        }
        if it >= PN_MAXITER {
            return done(&x, phi, it, evaluations, SpgStatus::MaxIter);
        }
        // the orthant ξ and ∇Φ with c·ξ (R87)
        orthant(c, &x, &g, &px, &mut xi, &mut ge);
        let mut held = vec![false; n];
        let (mut d, mut neg);
        loop {
            let (d0, active, inset) = active_set(so, &x, &px, &held);
            d = d0;
            // rhs = −(∇Φ + H d_fixed) on the free set
            let mut hd = vec![0.0; n];
            evaluations += hess_vec(
                so, &x, &d, lam, &mut hd, &mut hb.xp, &mut hb.gp, &mut hb.gm, sw,
            );
            let mut r = vec![0.0; n];
            for i in 0..n {
                if inset[i] {
                    r[i] = -(ge[i] + hd[i]);
                }
            }
            so.gn_diag(&x, &mut dgn, sw);
            evaluations += 1;
            let (mut z, ng, _, ev) = pcg(so, &lay, &x, lam, &inset, &dgn, r, &mut hb, sw);
            evaluations += ev;
            neg = ng;
            if neg {
                // −∇Φ on the null space of the free set
                z = vec![0.0; n];
                for b in so.blocks() {
                    let free: Vec<usize> = b.idx.iter().copied().filter(|&i| inset[i]).collect();
                    if free.is_empty() {
                        continue;
                    }
                    let m: f64 = free.iter().map(|&i| ge[i]).sum::<f64>() / free.len() as f64;
                    for &i in &free {
                        z[i] = -(ge[i] - m);
                    }
                }
            }
            for i in 0..n {
                d[i] += z[i];
            }
            // an entry within ε of the kink whose step leaves its orthant is held at 0 and the system solved again
            // (R87: OWL-QN keeps such an entry at 0; the re-solve keeps the block sums of the other entries' step)
            let mut more = false;
            for i in 0..n {
                if c[i] > 0.0 && !active[i] && x[i].abs() <= PN_EPS && (x[i] + d[i]) * xi[i] < 0.0 {
                    held[i] = true;
                    more = true;
                }
            }
            if !more {
                break;
            }
        }
        // the projected Armijo arc on S3 differences
        let mut s = 1.0;
        let mut accepted = None;
        let mut xs = vec![0.0; n];
        let mut step = vec![0.0; n];
        for _ in 0..PN_MAX_HALVING {
            for i in 0..n {
                buf[i] = x[i] + s * d[i];
            }
            so.prox(&buf, 0.0, &mut xs, sw);
            orthant_project(so, &buf, &xi, &mut xs);
            let mut gd = 0.0;
            for i in 0..n {
                step[i] = xs[i] - x[i];
                gd += ge[i] * step[i];
            }
            let dv = so.delta(&x, &step, lam, sw).phi;
            evaluations += 1;
            if gd < 0.0 && dv <= PN_ARMIJO * gd {
                accepted = Some(dv);
                break;
            }
            s *= 0.5;
        }
        it += 1;
        match accepted {
            Some(dv) => {
                fails = 0;
                let _ = dv;
                x.copy_from_slice(&xs);
            }
            None => {
                fails += 1;
                if fails >= 2 {
                    let (pg, tol) = pg_test(dom, &x, &g, &mut buf, &mut px, sw);
                    let stop_tol = stop.map_or(tol, |st| st(&x).min(tol));
                    return SpgResult {
                        x,
                        phi,
                        pg,
                        tol,
                        stop_tol,
                        iterations: it,
                        evaluations,
                        newton_iterations: it,
                        status: SpgStatus::LineSearch,
                    };
                }
                let (xn, k) = shift_run(so, &x, lam, sw);
                evaluations += k;
                x = xn;
            }
        }
        phi = so.eval(&x, lam, Some(&mut g), sw).phi;
        evaluations += 1;
    }
}
