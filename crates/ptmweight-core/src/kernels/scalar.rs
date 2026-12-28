//! The scalar reference of the hot operations (spec §7). Every SIMD kernel is bit-identical to these: element-wise
//! operations in IEEE 754, every reduction over t in 4 accumulators by t mod 4 combined as (s0 + s1) + (s2 + s3),
//! reductions over rows sequential in row order, no FMA, libm for transcendental functions.
//!
//! Rows have `tp` values (a multiple of `W`); padded entries are masked by a zero time weight in `resid`.
use super::Rho;
use crate::config::Transform;

/// Σₜ v(t) in the 4-accumulator order.
#[inline]
pub fn sum4(v: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    for c in v.as_chunks::<4>().0 {
        for l in 0..4 {
            s[l] += c[l];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// Σₜ a(t)·b(t) in the 4-accumulator order.
#[inline]
pub fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for l in 0..4 {
            s[l] += ca[l] * cb[l];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// `act`: Aⱼ = Σₛ βⱼₛ Xⱼₛ, components in order (the first one sets the row).
pub fn act(x: &[f64], comp_ptr: &[usize], beta: &[f64], tp: usize, a: &mut [f64]) {
    for j in 0..comp_ptr.len() - 1 {
        let row = &mut a[j * tp..(j + 1) * tp];
        let (c0, c1) = (comp_ptr[j], comp_ptr[j + 1]);
        let (b0, x0) = (beta[c0], &x[c0 * tp..(c0 + 1) * tp]);
        for t in 0..tp {
            row[t] = b0 * x0[t];
        }
        for c in c0 + 1..c1 {
            let (b, xc) = (beta[c], &x[c * tp..(c + 1) * tp]);
            for t in 0..tp {
                row[t] += b * xc[t];
            }
        }
    }
}

/// `pred`: zₖ = bₖ + Σⱼ αₖⱼ Aⱼ (edges in order; bₖ = 0 without a baseline share).
pub fn pred(
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    alpha: &[f64],
    b: Option<&[f64]>,
    tp: usize,
    z: &mut [f64],
) {
    for k in 0..edge_ptr.len() - 1 {
        let row = &mut z[k * tp..(k + 1) * tp];
        let b0 = b.map_or(0.0, |b| b[k]);
        row.iter_mut().for_each(|v| *v = b0);
        for e in edge_ptr[k]..edge_ptr[k + 1] {
            let (al, aj) = (alpha[e], &a[edge_reg[e] * tp..(edge_reg[e] + 1) * tp]);
            for t in 0..tp {
                row[t] += al * aj[t];
            }
        }
    }
}

/// ŷ = g(z) and, when asked, g′(z) (JAX: clip′(0) = 0.5, softplus′ = σ).
pub fn transform(z: &[f64], tr: Transform, yhat: &mut [f64], gp: Option<&mut [f64]>) {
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

/// `resid`: per target, Σₜ wₜ ρ(dₖ(t)) with d = y − ŷ (4 accumulators), into `rows`; with `q`, also
/// q = ∂F/∂ŷ = −wₜ ρ′(d) · inv_c.
#[allow(clippy::too_many_arguments)] // the kernel signature of spec §7, shared by every implementation
pub fn resid(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    rho: Rho,
    inv_c: f64,
    tp: usize,
    rows: &mut [f64],
    mut q: Option<&mut [f64]>,
) {
    for (k, out) in rows.iter_mut().enumerate() {
        let mut s = [0.0f64; 4];
        for c in 0..tp / 4 {
            for l in 0..4 {
                let i = k * tp + 4 * c + l;
                let d = y[i] - yhat[i];
                let (r, dr) = rho.eval(d);
                s[l] += w[4 * c + l] * r;
                if let Some(q) = q.as_deref_mut() {
                    q[i] = -(w[4 * c + l] * dr) * inv_c;
                }
            }
        }
        *out = (s[0] + s[1]) + (s[2] + s[3]);
    }
}

/// `back_alpha`: ∂F/∂αₖⱼ = Σₜ rₖ(t) Aⱼ(t); with a baseline share, ∂F/∂bₖ = Σₜ rₖ(t).
pub fn back_alpha(
    r: &[f64],
    a: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    g_alpha: &mut [f64],
    g_b: Option<&mut [f64]>,
) {
    for k in 0..edge_ptr.len() - 1 {
        let rk = &r[k * tp..(k + 1) * tp];
        for e in edge_ptr[k]..edge_ptr[k + 1] {
            g_alpha[e] = dot4(rk, &a[edge_reg[e] * tp..(edge_reg[e] + 1) * tp]);
        }
    }
    if let Some(g_b) = g_b {
        for (k, g) in g_b.iter_mut().enumerate() {
            *g = sum4(&r[k * tp..(k + 1) * tp]);
        }
    }
}

/// `back_u`: uⱼ = Σₖ αₖⱼ rₖ, targets and edges in order.
pub fn back_u(
    r: &[f64],
    alpha: &[f64],
    edge_ptr: &[usize],
    edge_reg: &[usize],
    tp: usize,
    u: &mut [f64],
) {
    u.iter_mut().for_each(|v| *v = 0.0);
    for k in 0..edge_ptr.len() - 1 {
        let rk = &r[k * tp..(k + 1) * tp];
        for e in edge_ptr[k]..edge_ptr[k + 1] {
            let (al, uj) = (alpha[e], &mut u[edge_reg[e] * tp..(edge_reg[e] + 1) * tp]);
            for t in 0..tp {
                uj[t] += al * rk[t];
            }
        }
    }
}

/// `back_beta`: ∂F/∂βⱼₛ = Σₜ uⱼ(t) Xⱼₛ(t) for every component.
pub fn back_beta(u: &[f64], x: &[f64], comp_ptr: &[usize], tp: usize, g_comp: &mut [f64]) {
    for j in 0..comp_ptr.len() - 1 {
        let uj = &u[j * tp..(j + 1) * tp];
        for c in comp_ptr[j]..comp_ptr[j + 1] {
            g_comp[c] = dot4(uj, &x[c * tp..(c + 1) * tp]);
        }
    }
}
