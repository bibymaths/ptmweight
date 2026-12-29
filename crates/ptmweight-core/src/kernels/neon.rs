//! NEON primitives (2 × float64x2: lanes t mod 4 = 0, 1 and 2, 3), bit-identical to `scalar`.
use core::arch::aarch64::*;

#[inline]
#[target_feature(enable = "neon")]
fn hsum(lo: float64x2_t, hi: float64x2_t) -> f64 {
    let s = [
        vgetq_lane_f64::<0>(lo),
        vgetq_lane_f64::<1>(lo),
        vgetq_lane_f64::<0>(hi),
        vgetq_lane_f64::<1>(hi),
    ];
    (s[0] + s[1]) + (s[2] + s[3])
}

#[target_feature(enable = "neon")]
pub fn mul(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = vdupq_n_f64(a);
    for (d, v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: both chunks hold 2 f64.
        unsafe { vst1q_f64(d.as_mut_ptr(), vmulq_f64(av, vld1q_f64(v.as_ptr()))) };
    }
}

#[target_feature(enable = "neon")]
pub fn axpy(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = vdupq_n_f64(a);
    for (d, v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: both chunks hold 2 f64. vmulq then vaddq: two roundings, as the scalar reference.
        unsafe {
            let p = vmulq_f64(av, vld1q_f64(v.as_ptr()));
            vst1q_f64(d.as_mut_ptr(), vaddq_f64(vld1q_f64(d.as_ptr()), p));
        }
    }
}

#[target_feature(enable = "neon")]
pub fn vmul(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<2>().0)
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: the chunks hold 2 f64.
        unsafe {
            vst1q_f64(
                d.as_mut_ptr(),
                vmulq_f64(vld1q_f64(w.as_ptr()), vld1q_f64(v.as_ptr())),
            )
        };
    }
}

#[target_feature(enable = "neon")]
pub fn vaxpy(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<2>().0)
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: the chunks hold 2 f64. vmulq then vaddq: two roundings, as the scalar reference.
        unsafe {
            let p = vmulq_f64(vld1q_f64(w.as_ptr()), vld1q_f64(v.as_ptr()));
            vst1q_f64(d.as_mut_ptr(), vaddq_f64(vld1q_f64(d.as_ptr()), p));
        }
    }
}

#[target_feature(enable = "neon")]
pub fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let (mut lo, mut hi) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        // SAFETY: both chunks hold 4 f64.
        unsafe {
            lo = vaddq_f64(
                lo,
                vmulq_f64(vld1q_f64(ca.as_ptr()), vld1q_f64(cb.as_ptr())),
            );
            hi = vaddq_f64(
                hi,
                vmulq_f64(vld1q_f64(ca.as_ptr().add(2)), vld1q_f64(cb.as_ptr().add(2))),
            );
        }
    }
    hsum(lo, hi)
}

#[target_feature(enable = "neon")]
pub fn sum4(v: &[f64]) -> f64 {
    let (mut lo, mut hi) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
    for c in v.as_chunks::<4>().0 {
        // SAFETY: the chunk holds 4 f64.
        unsafe {
            lo = vaddq_f64(lo, vld1q_f64(c.as_ptr()));
            hi = vaddq_f64(hi, vld1q_f64(c.as_ptr().add(2)));
        }
    }
    hsum(lo, hi)
}

#[target_feature(enable = "neon")]
pub fn resid_square(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    inv_c: f64,
    mut q: Option<&mut [f64]>,
) -> f64 {
    let (two, ic) = (vdupq_n_f64(2.0), vdupq_n_f64(inv_c));
    let mut acc = [vdupq_n_f64(0.0), vdupq_n_f64(0.0)];
    for c in 0..y.len() / 4 {
        for (h, a) in acc.iter_mut().enumerate() {
            let i = 4 * c + 2 * h;
            // SAFETY: rows hold tp (a multiple of 4) values; i + 2 <= tp.
            unsafe {
                let d = vsubq_f64(
                    vld1q_f64(y.as_ptr().add(i)),
                    vld1q_f64(yhat.as_ptr().add(i)),
                );
                let wv = vld1q_f64(w.as_ptr().add(i));
                *a = vaddq_f64(*a, vmulq_f64(wv, vmulq_f64(d, d)));
                if let Some(q) = q.as_deref_mut() {
                    let g = vnegq_f64(vmulq_f64(wv, vmulq_f64(two, d)));
                    vst1q_f64(q.as_mut_ptr().add(i), vmulq_f64(g, ic));
                }
            }
        }
    }
    hsum(acc[0], acc[1])
}

#[target_feature(enable = "neon")]
pub fn resid_delta_square(y: &[f64], yhat: &[f64], dyhat: &[f64], w: &[f64]) -> f64 {
    let two = vdupq_n_f64(2.0);
    let mut acc = [vdupq_n_f64(0.0), vdupq_n_f64(0.0)];
    for c in 0..y.len() / 4 {
        for (h, a) in acc.iter_mut().enumerate() {
            let i = 4 * c + 2 * h;
            // SAFETY: rows hold tp (a multiple of 4) values; i + 2 <= tp.
            unsafe {
                let d = vsubq_f64(
                    vld1q_f64(y.as_ptr().add(i)),
                    vld1q_f64(yhat.as_ptr().add(i)),
                );
                let e = vld1q_f64(dyhat.as_ptr().add(i));
                let wv = vld1q_f64(w.as_ptr().add(i));
                let t = vmulq_f64(e, vsubq_f64(e, vmulq_f64(two, d)));
                *a = vaddq_f64(*a, vmulq_f64(wv, t));
            }
        }
    }
    hsum(acc[0], acc[1])
}
