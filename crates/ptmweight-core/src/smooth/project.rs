//! The one exact projection of the smooth mode (spec §6): argmin ½‖x − v‖² + c‖x‖₁ s.t. Σx = 1, lo ≤ x ≤ hi, whose
//! solution is xᵢ = clip(soft(vᵢ − τ, c), lo, hi). S(τ) = Σxᵢ(τ) is continuous, piecewise linear and non-increasing;
//! τ is found exactly: binary search over the sorted breakpoints, then the linear piece through the active set.

/// A block of `n` weights in [lo, hi] can sum to 1 (refused otherwise, spec §6).
pub fn check_block(n: usize, lo: f64, hi: f64) -> Result<(), String> {
    if lo > hi || n as f64 * lo > 1.0 || (n as f64) * hi < 1.0 {
        return Err(format!(
            "a block of {n} weights in [{lo}, {hi}] cannot sum to 1"
        ));
    }
    Ok(())
}

#[inline]
fn soft(u: f64, c: f64) -> f64 {
    if u > c {
        u - c
    } else if u < -c {
        u + c
    } else {
        0.0
    }
}

#[inline]
fn value(v: f64, tau: f64, lo: f64, hi: f64, c: f64) -> f64 {
    soft(v - tau, c).clamp(lo, hi)
}

fn mass(v: &[f64], tau: f64, lo: f64, hi: f64, c: f64) -> f64 {
    v.iter().map(|&vi| value(vi, tau, lo, hi, c)).sum()
}

/// Σx with a compensated (Neumaier) sum.
fn exact_sum(x: &[f64]) -> f64 {
    let (mut s, mut e) = (0.0f64, 0.0f64);
    for &v in x {
        let t = s + v;
        e += if s.abs() >= v.abs() {
            (s - t) + v
        } else {
            (v - t) + s
        };
        s = t;
    }
    s + e
}

/// Reusable buffers of `prox_project_with` (no allocation once they have grown).
#[derive(Debug, Clone, Default)]
pub struct Scratch {
    b: Vec<f64>,
    terms: Vec<f64>,
}

/// The prox-projection of `v` into `x` (c = 0: the Euclidean projection). The block must pass `check_block`.
pub fn prox_project(v: &[f64], lo: f64, hi: f64, c: f64, x: &mut [f64]) {
    prox_project_with(v, lo, hi, c, x, &mut Scratch::default())
}

/// `prox_project` with caller-owned buffers.
pub fn prox_project_with(v: &[f64], lo: f64, hi: f64, c: f64, x: &mut [f64], s: &mut Scratch) {
    let n = v.len();
    debug_assert!(check_block(n, lo, hi).is_ok() && c >= 0.0);
    let b = &mut s.b;
    b.clear();
    for &vi in v {
        for k in [hi + c, hi - c, c, -c, lo + c, lo - c] {
            b.push(vi - k);
        }
    }
    b.sort_by(f64::total_cmp);
    b.dedup();
    // S(b[0]) = n·hi ≥ 1 and S(b[last]) = n·lo ≤ 1: first j with S(b[j]) ≤ 1
    let (mut l, mut r) = (0usize, b.len() - 1);
    if mass(v, b[0], lo, hi, c) <= 1.0 {
        r = 0;
    }
    while l < r {
        let m = (l + r) / 2;
        if mass(v, b[m], lo, hi, c) <= 1.0 {
            r = m;
        } else {
            l = m + 1;
        }
    }
    let j = r;
    let tau = if j == 0 || mass(v, b[j], lo, hi, c) == 1.0 {
        b[j]
    } else {
        // the linear piece on (b[j−1], b[j]): S(τ) = C + Σ_active (vᵢ − c·sgn uᵢ − τ)
        let (a, z) = (b[j - 1], b[j]);
        let mid = 0.5 * (a + z);
        let terms = &mut s.terms;
        terms.clear();
        let mut na = 0usize;
        for &vi in v {
            let u = vi - mid;
            let s = soft(u, c);
            if u.abs() > c && s > lo && s < hi {
                terms.push(vi);
                if c != 0.0 {
                    terms.push(if u > 0.0 { -c } else { c });
                }
                na += 1;
            } else {
                terms.push(s.clamp(lo, hi));
            }
        }
        terms.push(-1.0);
        if na == 0 {
            // S is flat at 1 on this piece (every weight at a bound or 0; rounding put its ends at 1 ± ulp)
            mid
        } else {
            (exact_sum(terms) / na as f64).clamp(a, z)
        }
    };
    for (xi, &vi) in x.iter_mut().zip(v) {
        *xi = value(vi, tau, lo, hi, c);
    }
    // the sum to within an ulp: move the residual onto the coordinate with the most room
    for _ in 0..3 {
        let res = 1.0 - exact_sum(x);
        if res == 0.0 {
            break;
        }
        let k = (0..n)
            .filter(|&i| x[i] + res >= lo && x[i] + res <= hi)
            .max_by(|&p, &q| {
                let room = |i: usize| (x[i] - lo).min(hi - x[i]);
                room(p).total_cmp(&room(q))
            });
        match k {
            Some(k) => x[k] += res,
            None => break,
        }
    }
}

/// argmin ½‖x − v‖² s.t. Σx = `sum`, loᵢ ≤ xᵢ ≤ hiᵢ (per-coordinate bounds, no L1 term): xᵢ = clip(vᵢ − τ, loᵢ, hiᵢ)
/// with τ found exactly as in `prox_project_with` (sorted breakpoints, then the linear piece). Needs Σlo ≤ sum ≤ Σhi.
/// Used by the common-shift step (EXPERIMENT).
pub fn project_box_sum(v: &[f64], lo: &[f64], hi: &[f64], sum: f64, x: &mut [f64]) {
    let n = v.len();
    let at = |tau: f64, i: usize| (v[i] - tau).clamp(lo[i], hi[i]);
    let mass = |tau: f64| exact_sum(&(0..n).map(|i| at(tau, i)).collect::<Vec<_>>());
    let mut b: Vec<f64> = (0..n).flat_map(|i| [v[i] - hi[i], v[i] - lo[i]]).collect();
    b.sort_by(f64::total_cmp);
    b.dedup();
    let (mut l, mut r) = (0usize, b.len() - 1);
    if mass(b[0]) <= sum {
        r = 0;
    }
    while l < r {
        let m = (l + r) / 2;
        if mass(b[m]) <= sum {
            r = m;
        } else {
            l = m + 1;
        }
    }
    let j = r;
    let tau = if j == 0 || mass(b[j]) == sum {
        b[j]
    } else {
        let (a, z) = (b[j - 1], b[j]);
        let mid = 0.5 * (a + z);
        let mut terms = Vec::with_capacity(n + 1);
        let mut na = 0usize;
        for i in 0..n {
            let u = v[i] - mid;
            if u > lo[i] && u < hi[i] {
                terms.push(v[i]);
                na += 1;
            } else {
                terms.push(u.clamp(lo[i], hi[i]));
            }
        }
        terms.push(-sum);
        if na == 0 {
            mid
        } else {
            (exact_sum(&terms) / na as f64).clamp(a, z)
        }
    };
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = at(tau, i);
    }
}
