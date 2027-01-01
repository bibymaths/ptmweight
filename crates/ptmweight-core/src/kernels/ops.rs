//! The hot operations of spec §7, for every kernel. The arithmetic runs through the kernel's primitives
//! (`Kernel::{mul, axpy, dot4, sum4, resid_square}`); everything else is shared scalar code, so the kernels can only
//! differ in those primitives, and they are bit-identical by construction (spec §7: element-wise IEEE 754, reductions
//! over t in 4 accumulators by t mod 4 combined as (s0 + s1) + (s2 + s3), rows in order, no FMA, libm per lane).
//!
//! Rows have `tp` values (a multiple of `W`); padded entries are masked by a zero time weight in `resid`.
// The signatures are those of spec §7; the explicit lane loops fix the reduction order.
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]
use super::{Kernel, Rho};
use crate::config::Transform;

/// `act`: Aⱼ = Σₛ βⱼₛ Xⱼₛ, components in order (the first one sets the row).
pub fn act(k: Kernel, x: &[f64], comp_ptr: &[usize], beta: &[f64], tp: usize, a: &mut [f64]) {
    for j in 0..comp_ptr.len() - 1 {
        let row = &mut a[j * tp..(j + 1) * tp];
        let (c0, c1) = (comp_ptr[j], comp_ptr[j + 1]);
        let (b0, x0) = (beta[c0], &x[c0 * tp..(c0 + 1) * tp]);
        k.mul(row, b0, x0);
        for c in c0 + 1..c1 {
            k.axpy(row, beta[c], &x[c * tp..(c + 1) * tp]);
        }
    }
}

/// `pred`: zₖ = bₖ + Σⱼ αₖⱼ Aⱼ (edges in order; bₖ = 0 without a baseline share).
pub fn pred(
    k: Kernel,
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    alpha: &[f64],
    b: Option<&[f64]>,
    tp: usize,
    z: &mut [f64],
) {
    for i in 0..edge_ptr.len() - 1 {
        let row = &mut z[i * tp..(i + 1) * tp];
        let b0 = b.map_or(0.0, |b| b[i]);
        row.iter_mut().for_each(|v| *v = b0);
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            k.axpy(row, alpha[e], &a[edge_reg[e] * tp..(edge_reg[e] + 1) * tp]);
        }
    }
}

/// ŷ = g(z) and, when asked, g′(z) (JAX: clip′(0) = 0.5, softplus′ = σ).
pub fn transform(_k: Kernel, z: &[f64], tr: Transform, yhat: &mut [f64], gp: Option<&mut [f64]>) {
    match tr {
        Transform::None => yhat.copy_from_slice(z),
        Transform::Clip => {
            for (y, &v) in yhat.iter_mut().zip(z) {
                *y = if v > 0.0 { v } else { 0.0 };
            }
        }
        Transform::Softplus => {
            for (y, &v) in yhat.iter_mut().zip(z) {
                // logaddexp(0, z) = max(z, 0) + log1p(exp(-|z|))
                *y = (if v > 0.0 { v } else { 0.0 }) + libm::log1p(libm::exp(-v.abs()));
            }
        }
    }
    if let Some(gp) = gp {
        match tr {
            Transform::None => gp.iter_mut().for_each(|g| *g = 1.0),
            Transform::Clip => {
                for (g, &v) in gp.iter_mut().zip(z) {
                    *g = if v > 0.0 {
                        1.0
                    } else if v < 0.0 {
                        0.0
                    } else {
                        0.5
                    };
                }
            }
            Transform::Softplus => {
                for (g, &v) in gp.iter_mut().zip(z) {
                    *g = 1.0 / (1.0 + libm::exp(-v));
                }
            }
        }
    }
}

/// g″(z) (R116): none and clip 0 (clip's kink has measure zero), softplus σ(z)(1 − σ(z)).
pub fn transform_second(z: &[f64], tr: Transform, out: &mut [f64]) {
    for (o, &v) in out.iter_mut().zip(z) {
        *o = match tr {
            Transform::None | Transform::Clip => 0.0,
            Transform::Softplus => {
                let s = 1.0 / (1.0 + libm::exp(-v));
                s * (1.0 - s)
            }
        };
    }
}

/// Δŷ = g(z + Δz) − g(z) without forming g (spec §6 S3): none Δz; clip Δz where z and z + Δz are both > 0, 0
/// where both are ≤ 0, else max(z + Δz, 0) − max(z, 0); softplus log1p(σ(z)·expm1(Δz)) for |Δz| ≤ 1 (from
/// ln((1 + e^{z+Δz})/(1 + e^z))), else the plain difference, whose size is then of order 1 or more (ruling R74).
pub fn transform_delta(z: &[f64], dz: &[f64], tr: Transform, out: &mut [f64]) {
    let sp = |v: f64| (if v > 0.0 { v } else { 0.0 }) + libm::log1p(libm::exp(-v.abs()));
    for ((o, &v), &e) in out.iter_mut().zip(z).zip(dz) {
        let v1 = v + e;
        *o = match tr {
            Transform::None => e,
            Transform::Clip => {
                if v > 0.0 && v1 > 0.0 {
                    e
                } else if v <= 0.0 && v1 <= 0.0 {
                    0.0
                } else {
                    (if v1 > 0.0 { v1 } else { 0.0 }) - (if v > 0.0 { v } else { 0.0 })
                }
            }
            Transform::Softplus => {
                if e.abs() <= 1.0 {
                    libm::log1p(libm::expm1(e) / (1.0 + libm::exp(-v)))
                } else {
                    sp(v1) - sp(v)
                }
            }
        };
    }
}

/// The S3 difference of `resid`: per target, Σₜ wₜ (ρ(d − Δŷ) − ρ(d)), d = y − ŷ, into `rows` (`Rho::delta`; the
/// square by its kernel).
pub fn resid_delta(
    k: Kernel,
    y: &[f64],
    yhat: &[f64],
    dyhat: &[f64],
    w: &[f64],
    rho: Rho,
    tp: usize,
    rows: &mut [f64],
) {
    for (i, out) in rows.iter_mut().enumerate() {
        let r = i * tp..(i + 1) * tp;
        let (yi, hi, ei) = (&y[r.clone()], &yhat[r.clone()], &dyhat[r]);
        *out = if rho == Rho::Square {
            k.resid_delta_square(yi, hi, ei, w)
        } else {
            let mut s = [0.0f64; 4];
            for c in 0..yi.len() / 4 {
                for l in 0..4 {
                    let t = 4 * c + l;
                    s[l] += w[t] * rho.delta(yi[t] - hi[t], -ei[t]);
                }
            }
            (s[0] + s[1]) + (s[2] + s[3])
        };
    }
}

/// `resid`: per target, Σₜ wₜ ρ(dₖ(t)) with d = y − ŷ (4 accumulators), into `rows`; with `q`, also
/// q = ∂F/∂ŷ = −wₜ ρ′(d) · inv_c.
pub fn resid(
    k: Kernel,
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    rho: Rho,
    inv_c: f64,
    tp: usize,
    rows: &mut [f64],
    mut q: Option<&mut [f64]>,
) {
    for (i, out) in rows.iter_mut().enumerate() {
        let (yi, hi) = (&y[i * tp..(i + 1) * tp], &yhat[i * tp..(i + 1) * tp]);
        let qi = q.as_deref_mut().map(|q| &mut q[i * tp..(i + 1) * tp]);
        *out = if rho == Rho::Square {
            k.resid_square(yi, hi, w, inv_c, qi)
        } else {
            resid_row(yi, hi, w, rho, inv_c, qi)
        };
    }
}

/// One row of `resid` for any ρ, scalar (libm per lane, as spec §7 has it).
pub fn resid_row(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    rho: Rho,
    inv_c: f64,
    mut q: Option<&mut [f64]>,
) -> f64 {
    let mut s = [0.0f64; 4];
    for c in 0..y.len() / 4 {
        for l in 0..4 {
            let i = 4 * c + l;
            let d = y[i] - yhat[i];
            let (r, dr) = rho.eval(d);
            s[l] += w[i] * r;
            if let Some(q) = q.as_deref_mut() {
                q[i] = -(w[i] * dr) * inv_c;
            }
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// `back_alpha`: ∂F/∂αₖⱼ = Σₜ rₖ(t) Aⱼ(t); with a baseline share, ∂F/∂bₖ = Σₜ rₖ(t).
pub fn back_alpha(
    k: Kernel,
    r: &[f64],
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    g_alpha: &mut [f64],
    g_b: Option<&mut [f64]>,
) {
    for i in 0..edge_ptr.len() - 1 {
        let ri = &r[i * tp..(i + 1) * tp];
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            g_alpha[e] = k.dot4(ri, &a[edge_reg[e] * tp..(edge_reg[e] + 1) * tp]);
        }
    }
    if let Some(g_b) = g_b {
        for (i, g) in g_b.iter_mut().enumerate() {
            *g = k.sum4(&r[i * tp..(i + 1) * tp]);
        }
    }
}

/// `back_u`: uⱼ = Σₖ αₖⱼ rₖ, targets and edges in order.
pub fn back_u(
    k: Kernel,
    r: &[f64],
    alpha: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    u: &mut [f64],
) {
    u.iter_mut().for_each(|v| *v = 0.0);
    for i in 0..edge_ptr.len() - 1 {
        let ri = &r[i * tp..(i + 1) * tp];
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            k.axpy(
                &mut u[edge_reg[e] * tp..(edge_reg[e] + 1) * tp],
                alpha[e],
                ri,
            );
        }
    }
}

/// `back_beta`: ∂F/∂βⱼₛ = Σₜ uⱼ(t) Xⱼₛ(t) for every component.
pub fn back_beta(
    k: Kernel,
    u: &[f64],
    x: &[f64],
    comp_ptr: &[usize],
    tp: usize,
    g_comp: &mut [f64],
) {
    for j in 0..comp_ptr.len() - 1 {
        let uj = &u[j * tp..(j + 1) * tp];
        for c in comp_ptr[j]..comp_ptr[j + 1] {
            g_comp[c] = k.dot4(uj, &x[c * tp..(c + 1) * tp]);
        }
    }
}

// The smooth mode (spec §6, §7): the same operations with a per-t weight row in place of a scalar weight. Weight
// rows have `tp` values like the series; their padding is 0.

/// `act` with per-t β: Aⱼ = Σₛ βⱼₛ ⊙ Xⱼₛ (`beta`: one row per component).
pub fn act_t(k: Kernel, x: &[f64], comp_ptr: &[usize], beta: &[f64], tp: usize, a: &mut [f64]) {
    for j in 0..comp_ptr.len() - 1 {
        let row = &mut a[j * tp..(j + 1) * tp];
        let (c0, c1) = (comp_ptr[j], comp_ptr[j + 1]);
        k.vmul(
            row,
            &beta[c0 * tp..(c0 + 1) * tp],
            &x[c0 * tp..(c0 + 1) * tp],
        );
        for c in c0 + 1..c1 {
            k.vaxpy(row, &beta[c * tp..(c + 1) * tp], &x[c * tp..(c + 1) * tp]);
        }
    }
}

/// `pred` with per-t α and b: zₖ = bₖ + Σⱼ αₖⱼ ⊙ Aⱼ (`alpha`: one row per edge; `b`: one row per target).
pub fn pred_t(
    k: Kernel,
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    alpha: &[f64],
    b: Option<&[f64]>,
    tp: usize,
    z: &mut [f64],
) {
    for i in 0..edge_ptr.len() - 1 {
        let row = &mut z[i * tp..(i + 1) * tp];
        match b {
            Some(b) => row.copy_from_slice(&b[i * tp..(i + 1) * tp]),
            None => row.iter_mut().for_each(|v| *v = 0.0),
        }
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            let j = edge_reg[e];
            k.vaxpy(row, &alpha[e * tp..(e + 1) * tp], &a[j * tp..(j + 1) * tp]);
        }
    }
}

/// `back_alpha` per t: ∂F/∂αₖⱼ(t) = rₖ(t) Aⱼ(t); with a baseline share, ∂F/∂bₖ(t) = rₖ(t).
pub fn back_alpha_t(
    k: Kernel,
    r: &[f64],
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    g_alpha: &mut [f64],
    g_b: Option<&mut [f64]>,
) {
    for i in 0..edge_ptr.len() - 1 {
        let ri = &r[i * tp..(i + 1) * tp];
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            let j = edge_reg[e];
            k.vmul(
                &mut g_alpha[e * tp..(e + 1) * tp],
                ri,
                &a[j * tp..(j + 1) * tp],
            );
        }
    }
    if let Some(g_b) = g_b {
        g_b.copy_from_slice(&r[..g_b.len()]);
    }
}

/// `back_u` with per-t α: uⱼ = Σₖ αₖⱼ ⊙ rₖ, targets and edges in order.
pub fn back_u_t(
    k: Kernel,
    r: &[f64],
    alpha: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    u: &mut [f64],
) {
    u.iter_mut().for_each(|v| *v = 0.0);
    for i in 0..edge_ptr.len() - 1 {
        let ri = &r[i * tp..(i + 1) * tp];
        for e in edge_ptr[i]..edge_ptr[i + 1] {
            let j = edge_reg[e];
            k.vaxpy(
                &mut u[j * tp..(j + 1) * tp],
                &alpha[e * tp..(e + 1) * tp],
                ri,
            );
        }
    }
}

/// `back_beta` per t: ∂F/∂βⱼₛ(t) = uⱼ(t) Xⱼₛ(t), one row per component.
pub fn back_beta_t(
    k: Kernel,
    u: &[f64],
    x: &[f64],
    comp_ptr: &[usize],
    tp: usize,
    g_comp: &mut [f64],
) {
    for j in 0..comp_ptr.len() - 1 {
        let uj = &u[j * tp..(j + 1) * tp];
        for c in comp_ptr[j]..comp_ptr[j + 1] {
            k.vmul(
                &mut g_comp[c * tp..(c + 1) * tp],
                uj,
                &x[c * tp..(c + 1) * tp],
            );
        }
    }
}
