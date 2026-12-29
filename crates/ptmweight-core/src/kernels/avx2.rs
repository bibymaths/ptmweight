//! AVX2 primitives (f64x4), bit-identical to `scalar`: the same IEEE operations in the same order, one lane per
//! accumulator. Only called after `is_x86_feature_detected!("avx2")`.
use core::arch::x86_64::*;

#[inline]
fn hsum(v: __m256d) -> f64 {
    let mut s = [0.0f64; 4];
    // SAFETY: s has room for 4 f64.
    unsafe { _mm256_storeu_pd(s.as_mut_ptr(), v) };
    (s[0] + s[1]) + (s[2] + s[3])
}

#[target_feature(enable = "avx2")]
pub fn mul(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = _mm256_set1_pd(a);
    for (d, v) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<4>().0)
    {
        // SAFETY: both chunks hold 4 f64.
        unsafe {
            _mm256_storeu_pd(
                d.as_mut_ptr(),
                _mm256_mul_pd(av, _mm256_loadu_pd(v.as_ptr())),
            )
        };
    }
}

#[target_feature(enable = "avx2")]
pub fn axpy(dst: &mut [f64], a: f64, x: &[f64]) {
    let av = _mm256_set1_pd(a);
    for (d, v) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(x.as_chunks::<4>().0)
    {
        // SAFETY: both chunks hold 4 f64.
        unsafe {
            let p = _mm256_mul_pd(av, _mm256_loadu_pd(v.as_ptr()));
            _mm256_storeu_pd(
                d.as_mut_ptr(),
                _mm256_add_pd(_mm256_loadu_pd(d.as_ptr()), p),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn vmul(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<4>().0)
        .zip(x.as_chunks::<4>().0)
    {
        // SAFETY: the chunks hold 4 f64.
        unsafe {
            _mm256_storeu_pd(
                d.as_mut_ptr(),
                _mm256_mul_pd(_mm256_loadu_pd(w.as_ptr()), _mm256_loadu_pd(v.as_ptr())),
            )
        };
    }
}

#[target_feature(enable = "avx2")]
pub fn vaxpy(dst: &mut [f64], a: &[f64], x: &[f64]) {
    for ((d, w), v) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(a.as_chunks::<4>().0)
        .zip(x.as_chunks::<4>().0)
    {
        // SAFETY: the chunks hold 4 f64. mul then add: two roundings, as the scalar reference.
        unsafe {
            let p = _mm256_mul_pd(_mm256_loadu_pd(w.as_ptr()), _mm256_loadu_pd(v.as_ptr()));
            _mm256_storeu_pd(
                d.as_mut_ptr(),
                _mm256_add_pd(_mm256_loadu_pd(d.as_ptr()), p),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
pub fn dot4(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = _mm256_setzero_pd();
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        // SAFETY: both chunks hold 4 f64.
        unsafe {
            acc = _mm256_add_pd(
                acc,
                _mm256_mul_pd(_mm256_loadu_pd(ca.as_ptr()), _mm256_loadu_pd(cb.as_ptr())),
            )
        };
    }
    hsum(acc)
}

#[target_feature(enable = "avx2")]
pub fn sum4(v: &[f64]) -> f64 {
    let mut acc = _mm256_setzero_pd();
    for c in v.as_chunks::<4>().0 {
        // SAFETY: the chunk holds 4 f64.
        unsafe { acc = _mm256_add_pd(acc, _mm256_loadu_pd(c.as_ptr())) };
    }
    hsum(acc)
}

#[target_feature(enable = "avx2")]
pub fn resid_square(
    y: &[f64],
    yhat: &[f64],
    w: &[f64],
    inv_c: f64,
    mut q: Option<&mut [f64]>,
) -> f64 {
    let (two, ic, neg) = (
        _mm256_set1_pd(2.0),
        _mm256_set1_pd(inv_c),
        _mm256_set1_pd(-0.0),
    );
    let mut acc = _mm256_setzero_pd();
    for c in 0..y.len() / 4 {
        let i = 4 * c;
        // SAFETY: rows hold tp (a multiple of 4) values; i + 4 <= tp.
        unsafe {
            let d = _mm256_sub_pd(
                _mm256_loadu_pd(y.as_ptr().add(i)),
                _mm256_loadu_pd(yhat.as_ptr().add(i)),
            );
            let wv = _mm256_loadu_pd(w.as_ptr().add(i));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(wv, _mm256_mul_pd(d, d)));
            if let Some(q) = q.as_deref_mut() {
                let g = _mm256_xor_pd(_mm256_mul_pd(wv, _mm256_mul_pd(two, d)), neg); // −(w · 2d), a sign flip
                _mm256_storeu_pd(q.as_mut_ptr().add(i), _mm256_mul_pd(g, ic));
            }
        }
    }
    hsum(acc)
}

#[target_feature(enable = "avx2")]
pub fn resid_delta_square(y: &[f64], yhat: &[f64], dyhat: &[f64], w: &[f64]) -> f64 {
    let two = _mm256_set1_pd(2.0);
    let mut acc = _mm256_setzero_pd();
    for c in 0..y.len() / 4 {
        let i = 4 * c;
        // SAFETY: rows hold tp (a multiple of 4) values; i + 4 <= tp.
        unsafe {
            let d = _mm256_sub_pd(
                _mm256_loadu_pd(y.as_ptr().add(i)),
                _mm256_loadu_pd(yhat.as_ptr().add(i)),
            );
            let e = _mm256_loadu_pd(dyhat.as_ptr().add(i));
            let wv = _mm256_loadu_pd(w.as_ptr().add(i));
            let t = _mm256_mul_pd(e, _mm256_sub_pd(e, _mm256_mul_pd(two, d)));
            acc = _mm256_add_pd(acc, _mm256_mul_pd(wv, t));
        }
    }
    hsum(acc)
}
