//! simd128 primitives (2 × f64x2: lanes t mod 4 = 0, 1 and 2, 3), bit-identical to `scalar`.
use core::arch::wasm32::*;

/// SAFETY (callers): `p` points at 2 readable f64.
#[inline]
unsafe fn ld(p: *const f64) -> v128 {
    unsafe { v128_load(p as *const v128) }
}

/// SAFETY (callers): `p` points at 2 writable f64.
#[inline]
unsafe fn st(p: *mut f64, v: v128) {
    unsafe { v128_store(p as *mut v128, v) }
}

#[inline]
fn hsum(lo: v128, hi: v128) -> f64 {
    let s = [
        f64x2_extract_lane::<0>(lo),
        f64x2_extract_lane::<1>(lo),
        f64x2_extract_lane::<0>(hi),
        f64x2_extract_lane::<1>(hi),
    ];
    (s[0] + s[1]) + (s[2] + s[3])
}

#[target_feature(enable = "simd128")]
pub fn mul(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = f64x2_splat(a);
    for (d, v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: both chunks hold 2 f64.
        unsafe { st(d.as_mut_ptr(), f64x2_mul(av, ld(v.as_ptr()))) };
    }
}

#[target_feature(enable = "simd128")]
pub fn axpy(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = f64x2_splat(a);
    for (d, v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: both chunks hold 2 f64. vmulq then vaddq: two roundings, as the scalar reference.
        unsafe {
            let p = f64x2_mul(av, ld(v.as_ptr()));
            st(d.as_mut_ptr(), f64x2_add(ld(d.as_ptr()), p));
        }
    }
}

#[target_feature(enable = "simd128")]
pub fn vmul(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<2>().0)
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: the chunks hold 2 f64.
        unsafe { st(d.as_mut_ptr(), f64x2_mul(ld(w.as_ptr()), ld(v.as_ptr()))) };
    }
}

#[target_feature(enable = "simd128")]
pub fn vaxpy(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<2>().0)
        .zip(x.as_chunks::<2>().0)
    {
        // SAFETY: the chunks hold 2 f64. mul then add: two roundings, as the scalar reference.
        unsafe {
            let p = f64x2_mul(ld(w.as_ptr()), ld(v.as_ptr()));
            st(d.as_mut_ptr(), f64x2_add(ld(d.as_ptr()), p));
        }
    }
}

#[target_feature(enable = "simd128")]
pub fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let (mut lo, mut hi) = (f64x2_splat(0.0), f64x2_splat(0.0));
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        // SAFETY: both chunks hold 4 f64.
        unsafe {
            lo = f64x2_add(lo, f64x2_mul(ld(ca.as_ptr()), ld(cb.as_ptr())));
            hi = f64x2_add(
                hi,
                f64x2_mul(ld(ca.as_ptr().add(2)), ld(cb.as_ptr().add(2))),
            );
        }
    }
    hsum(lo, hi)
}

#[target_feature(enable = "simd128")]
pub fn sum4(v: &[f64]) -> f64 {
    let (mut lo, mut hi) = (f64x2_splat(0.0), f64x2_splat(0.0));
    for c in v.as_chunks::<4>().0 {
        // SAFETY: the chunk holds 4 f64.
        unsafe {
            lo = f64x2_add(lo, ld(c.as_ptr()));
            hi = f64x2_add(hi, ld(c.as_ptr().add(2)));
        }
    }
    hsum(lo, hi)
}

#[target_feature(enable = "simd128")]
pub fn resid_square(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    inv_c: f64,
    mut q: Option<&mut [f64]>,
) -> f64 {
    let (two, ic) = (f64x2_splat(2.0), f64x2_splat(inv_c));
    let mut acc = [f64x2_splat(0.0), f64x2_splat(0.0)];
    for c in 0..y.len() / 4 {
        for (h, a) in acc.iter_mut().enumerate() {
            let i = 4 * c + 2 * h;
            // SAFETY: rows hold tp (a multiple of 4) values; i + 2 <= tp.
            unsafe {
                let d = f64x2_sub(ld(y.as_ptr().add(i)), ld(yhat.as_ptr().add(i)));
                let wv = ld(w.as_ptr().add(i));
                *a = f64x2_add(*a, f64x2_mul(wv, f64x2_mul(d, d)));
                if let Some(q) = q.as_deref_mut() {
                    let g = f64x2_neg(f64x2_mul(wv, f64x2_mul(two, d)));
                    st(q.as_mut_ptr().add(i), f64x2_mul(g, ic));
                }
            }
        }
    }
    hsum(acc[0], acc[1])
}

#[target_feature(enable = "simd128")]
pub fn resid_delta_square(y: &[f64], yhat: &[f64], dyhat: &[f64], w: &[f64]) -> f64 {
    let two = f64x2_splat(2.0);
    let mut acc = [f64x2_splat(0.0), f64x2_splat(0.0)];
    for c in 0..y.len() / 4 {
        for (h, a) in acc.iter_mut().enumerate() {
            let i = 4 * c + 2 * h;
            // SAFETY: rows hold tp (a multiple of 4) values; i + 2 <= tp.
            unsafe {
                let d = f64x2_sub(ld(y.as_ptr().add(i)), ld(yhat.as_ptr().add(i)));
                let e = ld(dyhat.as_ptr().add(i));
                let wv = ld(w.as_ptr().add(i));
                let t = f64x2_mul(e, f64x2_sub(e, f64x2_mul(two, d)));
                *a = f64x2_add(*a, f64x2_mul(wv, t));
            }
        }
    }
    hsum(acc[0], acc[1])
}
