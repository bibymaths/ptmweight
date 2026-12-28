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

/// The prox of one coordinate of the common-shift step: argmin_d ½(d − u)² + w Σₜ |d − kₜ| (w ≥ 0, `k` sorted).
/// With j of the kinks below d the optimality condition is d = u − w(2j − T); otherwise d sits on a kink.
fn prox_kinks(u: f64, k: &[f64], w: f64) -> f64 {
    if w == 0.0 || k.is_empty() {
        return u;
    }
    let t = k.len() as f64;
    let mut j = 0;
    loop {
        // region j: between k[j−1] and k[j]
        let d = u - w * (2.0 * j as f64 - t);
        let above = j == 0 || d > k[j - 1];
        let below = j == k.len() || d < k[j];
        if above && below {
            return d;
        }
        if !below {
            // u is past region j; is it on the kink k[j]? (the interval of u mapped to k[j])
            let jn = j + 1;
            let d_next = u - w * (2.0 * jn as f64 - t);
            if d_next <= k[j] {
                return k[j];
            }
            j = jn;
        } else {
            return k[j - 1];
        }
    }
}

/// The values of u at which `prox_kinks(u, k, w)`, clipped to [lo, hi], changes its piece: the ends of the
/// intervals of u mapped onto each kink, lo and hi.
fn kink_breaks(k: &[f64], w: f64, lo: f64, hi: f64, out: &mut Vec<f64>) {
    let t = k.len() as f64;
    let below = |y: f64| k.iter().filter(|&&kt| kt < y).count() as f64;
    let at = |y: f64| k.iter().filter(|&&kt| kt == y).count() as f64;
    for y in k.iter().copied().chain([lo, hi]) {
        let (nb, na) = (below(y), at(y));
        out.push(y + w * (2.0 * nb - t));
        out.push(y + w * (2.0 * (nb + na) - t));
    }
}

/// The exact prox-projection of the common-shift step (spec §6, owner amendment R34): argmin ½‖x − v‖² +
/// w Σᵢ Σₜ |xᵢ − kᵢₜ| s.t. Σx = `sum`, loᵢ ≤ xᵢ ≤ hiᵢ, with `kinks` the T values kᵢₜ of each coordinate (row-major,
/// empty when w = 0). xᵢ(τ) = clip(prox_kinks(vᵢ − τ), loᵢ, hiᵢ) is continuous and non-increasing in τ, piecewise
/// linear between the breakpoints vᵢ − (kink_breaks): τ is found by a binary search over the sorted breakpoints,
/// then on the linear piece through its ends; the residual of the sum then goes onto the smallest feasible coordinate.
/// Needs Σlo ≤ sum ≤ Σhi.
pub fn prox_shift(
    v: &[f64],
    lo: &[f64],
    hi: &[f64],
    sum: f64,
    kinks: &[f64],
    w: f64,
    x: &mut [f64],
) {
    let n = v.len();
    let t = if n == 0 || kinks.is_empty() {
        0
    } else {
        kinks.len() / n
    };
    let mut ks: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut r = kinks[i * t..(i + 1) * t].to_vec();
            r.sort_by(f64::total_cmp);
            r
        })
        .collect();
    let w = if t == 0 { 0.0 } else { w };
    if w == 0.0 {
        ks.iter_mut().for_each(|r| r.clear());
    }
    let at = |tau: f64, i: usize| prox_kinks(v[i] - tau, &ks[i], w).clamp(lo[i], hi[i]);
    let mass = |tau: f64| exact_sum(&(0..n).map(|i| at(tau, i)).collect::<Vec<_>>());
    let mut b = Vec::new();
    let mut ub = Vec::new();
    for i in 0..n {
        ub.clear();
        kink_breaks(&ks[i], w, lo[i], hi[i], &mut ub);
        b.extend(ub.iter().map(|u| v[i] - u));
    }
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
    let sj = mass(b[j]);
    let tau = if j == 0 || sj == sum {
        b[j]
    } else {
        // S is linear on [b[j−1], b[j]]: S(τ) = S(a) − na·(τ − a), na the coordinates free inside it
        let (a, z) = (b[j - 1], b[j]);
        let mid = 0.5 * (a + z);
        let mut terms = Vec::with_capacity(n + 2);
        let mut na = 0usize;
        for i in 0..n {
            let y = at(mid, i);
            let free = y > lo[i] && y < hi[i] && !ks[i].contains(&y);
            if free {
                // y = vᵢ − τ − w(2j − T): the value at τ = a
                terms.push(at(a, i).max(lo[i]).min(hi[i]));
                na += 1;
            } else {
                terms.push(y);
            }
        }
        if na == 0 {
            mid
        } else {
            terms.push(-sum);
            (a + exact_sum(&terms) / na as f64).clamp(a, z)
        }
    };
    for (i, xi) in x.iter_mut().enumerate() {
        *xi = at(tau, i);
    }
    for _ in 0..3 {
        let res = sum - exact_sum(x);
        if res == 0.0 {
            break;
        }
        // the smallest feasible coordinate takes the residual with the least rounding
        let k = (0..n)
            .filter(|&i| x[i] + res >= lo[i] && x[i] + res <= hi[i])
            .min_by(|&p, &q| x[p].abs().total_cmp(&x[q].abs()));
        match k {
            Some(k) => x[k] += res,
            None => break,
        }
    }
}
