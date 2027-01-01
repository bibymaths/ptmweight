//! Scalar primitives: the reference every SIMD kernel matches bit for bit.
// The explicit lane loops fix the reduction order (lane l = t mod 4).
#![allow(clippy::needless_range_loop)]

/// dst = a·x.
pub fn mul(dst: &mut [f64], a: f64, x: &[f64]) {
    for (d, &v) in dst.iter_mut().zip(x) {
        *d = a * v;
    }
}

/// dst += a·x (a product then a sum: no FMA).
pub fn axpy(dst: &mut [f64], a: f64, x: &[f64]) {
    for (d, &v) in dst.iter_mut().zip(x) {
        *d += a * v;
    }
}

/// dst = a ⊙ x (per-t weights, smooth mode)
pub fn vmul(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, &w), &v) in dst.iter_mut().zip(a).zip(x) {
        *d = w * v;
    }
}

/// dst += a ⊙ x
pub fn vaxpy(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, &w), &v) in dst.iter_mut().zip(a).zip(x) {
        *d += w * v;
    }
}

/// Σₜ a(t)·b(t): 4 accumulators by t mod 4, combined as (s0 + s1) + (s2 + s3).
pub fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for l in 0..4 {
            s[l] += ca[l] * cb[l];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// Σₜ v(t), in the same order.
pub fn sum4(v: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    for c in v.as_chunks::<4>().0 {
        for l in 0..4 {
            s[l] += c[l];
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// One row of `resid` for ρ = d²: Σₜ wₜ d², and q = −(wₜ · 2d) · inv_c.
pub fn resid_square(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    inv_c: f64,
    mut q: Option<&mut [f64]>,
) -> f64 {
    let mut s = [0.0f64; 4];
    for c in 0..y.len() / 4 {
        for l in 0..4 {
            let i = 4 * c + l;
            let d = y[i] - yhat[i];
            s[l] += w[i] * (d * d);
            if let Some(q) = q.as_deref_mut() {
                q[i] = -(w[i] * (2.0 * d)) * inv_c;
            }
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}

/// One row of the S3 difference for ρ = d² (spec §6 S3): Σₜ wₜ (ρ(d′) − ρ(d)) with d = y − ŷ, d′ = d − Δŷ, as
/// wₜ·(Δŷ·(Δŷ − 2d)) = wₜ·(d′ − d)(d′ + d), never forming ρ.
pub fn resid_delta_square(y: &[f64], yhat: &[f64], dyhat: &[f64], w: &[f64]) -> f64 {
    let mut s = [0.0f64; 4];
    for c in 0..y.len() / 4 {
        for l in 0..4 {
            let i = 4 * c + l;
            let d = y[i] - yhat[i];
            let e = dyhat[i];
            s[l] += w[i] * (e * (e - 2.0 * d));
        }
    }
    (s[0] + s[1]) + (s[2] + s[3])
}
