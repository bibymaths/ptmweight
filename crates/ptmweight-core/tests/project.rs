//! Gate A10: the exact (prox-)projection onto {Σx = 1, lo ≤ x ≤ hi} (spec §6). proptest: feasible to 1e-15 (sum,
//! measured with a compensated sum) and exactly within bounds; idempotent; equal to an independent bisection on τ
//! within 1e-12 (ACCEPTANCE amendment 2; the distance to basin SLSQP is recorded). With an L1 weight c the SLSQP
//! form is the split x = p − n, p, n ≥ 0, min ½‖p − n − v‖² + cΣ(p + n).
//! The common-shift prox (R34, `prox_shift`: Σx = s, per-coordinate bounds, w Σᵢ Σₜ |xᵢ − kᵢₜ|) is checked the same
//! way against a nested bisection (outer on τ, inner on the scalar subgradient), with the same tolerances.
#![cfg(not(target_arch = "wasm32"))]
use basin::{
    BoxBounds, Constrained, ConstraintSet, CostFunction, DenseMatrix, Executor, Gradient,
    LinearBlock, Slsqp, State,
};
use proptest::prelude::*;
use ptmweight_core::smooth::project::{check_block, prox_project, prox_shift};
use std::convert::Infallible;

fn neumaier(v: &[f64]) -> f64 {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for &x in v {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
    }
    s + c
}

struct Direct<'a> {
    v: &'a [f64],
}
impl CostFunction for Direct<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok(x.iter()
            .zip(self.v)
            .map(|(a, b)| 0.5 * (a - b) * (a - b))
            .sum())
    }
}
impl Gradient for Direct<'_> {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        Ok(x.iter().zip(self.v).map(|(a, b)| a - b).collect())
    }
}

struct Split<'a> {
    v: &'a [f64],
    c: f64,
}
impl CostFunction for Split<'_> {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, z: &Vec<f64>) -> Result<f64, Infallible> {
        let n = self.v.len();
        Ok((0..n)
            .map(|i| {
                let d = z[i] - z[n + i] - self.v[i];
                0.5 * d * d + self.c * (z[i] + z[n + i])
            })
            .sum())
    }
}
impl Gradient for Split<'_> {
    type Gradient = Vec<f64>;
    fn gradient(&self, z: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let n = self.v.len();
        let mut g = vec![0.0; 2 * n];
        for i in 0..n {
            let d = z[i] - z[n + i] - self.v[i];
            g[i] = d + self.c;
            g[n + i] = -d + self.c;
        }
        Ok(g)
    }
}

/// The QP by basin SLSQP (accuracy 1e-15), from the midpoint of the box: c = 0 directly in x (Hessian I), c > 0 in
/// the split form.
fn slsqp(v: &[f64], lo: f64, hi: f64, c: f64) -> Vec<f64> {
    let n = v.len();
    if c == 0.0 {
        let set = ConstraintSet::new()
            .with_bounds(BoxBounds::new(Some(vec![lo; n]), Some(vec![hi; n])))
            .with_linear_equalities(LinearBlock::new(
                DenseMatrix::from_row_slice(1, n, &vec![1.0; n]),
                vec![1.0],
            ));
        let r = Executor::from_start(
            Constrained::new(Direct { v }, set),
            Slsqp::new().with_absolute_accuracy_tolerance(0.0),
            vec![0.5 * (lo + hi); n],
        )
        .max_iter(1000)
        .run_with_solver()
        .unwrap();
        return r.state.param().clone();
    }
    let (plo, phi) = (lo.max(0.0), hi.max(0.0));
    let (nlo, nhi) = ((-hi).max(0.0), (-lo).max(0.0));
    let lower: Vec<f64> = (0..2 * n).map(|i| if i < n { plo } else { nlo }).collect();
    let upper: Vec<f64> = (0..2 * n).map(|i| if i < n { phi } else { nhi }).collect();
    let row: Vec<f64> = (0..2 * n).map(|i| if i < n { 1.0 } else { -1.0 }).collect();
    let set = ConstraintSet::new()
        .with_bounds(BoxBounds::new(Some(lower.clone()), Some(upper.clone())))
        .with_linear_equalities(LinearBlock::new(
            DenseMatrix::from_row_slice(1, 2 * n, &row),
            vec![1.0],
        ));
    let x0: Vec<f64> = lower
        .iter()
        .zip(&upper)
        .map(|(a, b)| 0.5 * (a + b))
        .collect();
    let r = Executor::from_start(
        Constrained::new(Split { v, c }, set),
        Slsqp::new().with_absolute_accuracy_tolerance(1e-15),
        x0,
    )
    .max_iter(1000)
    .run_with_solver()
    .unwrap();
    let z = r.state.param();
    (0..n).map(|i| z[i] - z[n + i]).collect()
}

/// (sum error, idempotence error, max diff to the bisection reference, max diff to basin SLSQP); Err if a check fails.
fn check(v: &[f64], lo: f64, hi: f64, c: f64) -> Result<(f64, f64, f64, f64), String> {
    let n = v.len();
    let mut x = vec![0.0; n];
    prox_project(v, lo, hi, c, &mut x);
    let sum_err = (neumaier(&x) - 1.0).abs();
    if sum_err > 1e-15 {
        return Err(format!("sum {sum_err}"));
    }
    if !x.iter().all(|&xi| xi >= lo && xi <= hi) {
        return Err(format!("bounds {x:?}"));
    }
    let mut idem = 0.0f64;
    if c == 0.0 {
        let mut y = vec![0.0; n];
        prox_project(&x, lo, hi, 0.0, &mut y);
        idem = x
            .iter()
            .zip(&y)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        if idem > 1e-15 {
            return Err(format!("idempotent {idem}"));
        }
    }
    // amendment 2: the reference is an independent bisection on τ; the SLSQP distance is information
    let b = bisection(v, lo, hi, c);
    let dbis = x
        .iter()
        .zip(&b)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    if dbis > 1e-12 {
        return Err(format!(
            "bisection {dbis}: v {v:?} lo {lo} hi {hi} c {c}\nx {x:?}\nb {b:?}"
        ));
    }
    let q = slsqp(v, lo, hi, c);
    let diff = x
        .iter()
        .zip(&q)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    Ok((sum_err, idem, dbis, diff))
}

/// τ by 200 bisection steps on S(τ) = Σ clip(soft(vᵢ − τ, c), lo, hi) = 1 (independent of the breakpoint search).
fn bisection(v: &[f64], lo: f64, hi: f64, c: f64) -> Vec<f64> {
    let x = |tau: f64| -> Vec<f64> {
        v.iter()
            .map(|&vi| {
                let u = vi - tau;
                let s = if u > c {
                    u - c
                } else if u < -c {
                    u + c
                } else {
                    0.0
                };
                s.clamp(lo, hi)
            })
            .collect()
    };
    let (mut a, mut b) = (
        v.iter().cloned().fold(f64::INFINITY, f64::min) - hi - c - 1.0,
        v.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - lo + c + 1.0,
    );
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if x(m).iter().sum::<f64>() > 1.0 {
            a = m
        } else {
            b = m
        }
    }
    x(0.5 * (a + b))
}

/// The reference of `prox_shift`: τ by 200 bisection steps on Σxᵢ(τ) = s, each xᵢ(τ) = clip(dᵢ, loᵢ, hiᵢ) with dᵢ the
/// root of d − u + w Σₜ sgn(d − kᵢₜ) ∋ 0 by 200 bisection steps (u = vᵢ − τ).
fn shift_bisection(v: &[f64], lo: &[f64], hi: &[f64], sum: f64, k: &[f64], w: f64) -> Vec<f64> {
    let n = v.len();
    let t = k.len().checked_div(n).unwrap_or(0);
    let scalar = |i: usize, u: f64| -> f64 {
        let kt = &k[i * t..(i + 1) * t];
        // φ(d) = d − u + w Σ sgn(d − k) is non-decreasing; the root of its subdifferential
        let phi = |d: f64| {
            d - u
                + w * kt
                    .iter()
                    .map(|&q| (d - q).signum() * ((d != q) as u8 as f64))
                    .sum::<f64>()
        };
        let (mut a, mut b) = (u - w * t as f64 - 1.0, u + w * t as f64 + 1.0);
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if phi(m) > 0.0 {
                b = m
            } else {
                a = m
            }
        }
        (0.5 * (a + b)).clamp(lo[i], hi[i])
    };
    let x = |tau: f64| -> Vec<f64> { (0..n).map(|i| scalar(i, v[i] - tau)).collect() };
    let span = v
        .iter()
        .chain(k)
        .chain(lo)
        .chain(hi)
        .fold(0.0f64, |m, z| m.max(z.abs()));
    let (mut a, mut b) = (
        -2.0 * span - w * t as f64 - 1.0,
        2.0 * span + w * t as f64 + 1.0,
    );
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if x(m).iter().sum::<f64>() > sum {
            a = m
        } else {
            b = m
        }
    }
    x(0.5 * (a + b))
}

/// A shift-prox case from a seed: n coordinates, t kinks each, Σx = 0 (the shift's), bounds lo ≤ 0 ≤ hi (the
/// shift's) or general (any per-coordinate bounds, moved together so that Σlo ≤ 0 ≤ Σhi). The sum target is 0 as in
/// use: a measured sum is rounded to ulp(s), so the absolute 1e-15 rule is only meaningful for |s| < 8.
fn shift_case(
    seed: u64,
    n: usize,
    t: usize,
    general: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let r = vector(seed, 3 * n + n * t);
    let v = r[..n].to_vec();
    let (lo, hi): (Vec<f64>, Vec<f64>) = if general {
        let (lo, hi): (Vec<f64>, Vec<f64>) = (0..n)
            .map(|i| (r[n + i] / 2.0, r[n + i] / 2.0 + (r[2 * n + i].abs() / 2.0)))
            .unzip();
        let mid = (lo.iter().sum::<f64>() + hi.iter().sum::<f64>()) / (2 * n) as f64;
        (
            lo.iter().map(|l| l - mid).collect(),
            hi.iter().map(|h| h - mid).collect(),
        )
    } else {
        (0..n)
            .map(|i| (-r[n + i].abs() / 2.0, r[2 * n + i].abs() / 2.0))
            .unzip()
    };
    let k: Vec<f64> = r[3 * n..3 * n + n * t].iter().map(|z| z / 4.0).collect();
    (v, lo, hi, 0.0, k)
}

/// (sum error, idempotence error, max diff to the reference); Err if a check fails.
fn check_shift(
    v: &[f64],
    lo: &[f64],
    hi: &[f64],
    sum: f64,
    k: &[f64],
    w: f64,
) -> Result<(f64, f64, f64), String> {
    let n = v.len();
    let mut x = vec![0.0; n];
    prox_shift(v, lo, hi, sum, k, w, &mut x);
    let sum_err = (neumaier(&x) - sum).abs();
    if sum_err > 1e-15 {
        return Err(format!("sum {sum_err}"));
    }
    if !(0..n).all(|i| x[i] >= lo[i] && x[i] <= hi[i]) {
        return Err(format!("bounds {x:?}"));
    }
    // idempotence of the projection (w = 0)
    let mut y = vec![0.0; n];
    prox_shift(&x, lo, hi, sum, k, 0.0, &mut y);
    let idem = x
        .iter()
        .zip(&y)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    if w == 0.0 && idem > 1e-15 {
        return Err(format!("idempotent {idem}"));
    }
    let b = shift_bisection(v, lo, hi, sum, k, w);
    let d = x
        .iter()
        .zip(&b)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    if d > 1e-12 {
        return Err(format!(
            "bisection {d}: v {v:?} lo {lo:?} hi {hi:?} sum {sum} k {k:?} w {w}\nx {x:?}\nb {b:?}"
        ));
    }
    Ok((sum_err, if w == 0.0 { idem } else { 0.0 }, d))
}

fn vector(seed: u64, n: usize) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64 * 12.0 - 6.0
        })
        .collect()
}

fn bounds() -> impl Strategy<Value = (f64, f64)> {
    prop_oneof![
        Just((0.0, 1.0)),
        Just((-4.0, 4.0)),
        (-3.0..0.0f64, 0.1..3.0f64),
        (-1.0..1.0f64, 0.0..2.0f64).prop_map(|(a, w)| (a, a + w)),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]
    #[test]
    fn shift_prox_is_exact(n in 1usize..20, t in 1usize..9, w in prop_oneof![Just(0.0), 0.0..0.5f64],
                           general in any::<bool>(), seed in any::<u64>()) {
        let (v, lo, hi, sum, k) = shift_case(seed, n, t, general);
        let r = check_shift(&v, &lo, &hi, sum, &k, w);
        prop_assert!(r.is_ok(), "{}", r.unwrap_err());
    }

    #[test]
    fn projection_is_exact((lo, hi) in bounds(), n in 1usize..40, c in prop_oneof![Just(0.0), 0.0..0.5f64],
                           seed in any::<u64>()) {
        prop_assume!(check_block(n, lo, hi).is_ok());
        let r = check(&vector(seed, n), lo, hi, c);
        prop_assert!(r.is_ok(), "{}", r.unwrap_err());
    }
}

/// The gate's record: a fixed sweep (every bound kind, n ∈ 1..40, with and without L1), worst cases to the result
/// file.
#[test]
fn gate_a10() {
    let kinds = [
        (0.0, 1.0),
        (-4.0, 4.0),
        (-0.5, 2.0),
        (0.01, 0.9),
        (-2.0, 0.6),
    ];
    let (mut cases, mut sum, mut idem, mut diff, mut failures) =
        (0, 0.0f64, 0.0f64, 0.0f64, Vec::new());
    let (mut qp, mut qp_slsqp, mut prox, mut prox_slsqp) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (kind, &(lo, hi)) in kinds.iter().enumerate() {
        for n in 1..40usize {
            if check_block(n, lo, hi).is_err() {
                continue;
            }
            for (ci, c) in [0.0, 0.05, 0.4].into_iter().enumerate() {
                for rep in 0..5u64 {
                    let seed = (kind as u64) << 40 | (n as u64) << 20 | (ci as u64) << 8 | rep;
                    cases += 1;
                    match check(&vector(seed, n), lo, hi, c) {
                        Ok((s, i, d, q)) => {
                            sum = sum.max(s);
                            idem = idem.max(i);
                            diff = diff.max(d);
                            if c == 0.0 {
                                qp = qp.max(d);
                                qp_slsqp = qp_slsqp.max(q);
                            } else {
                                prox = prox.max(d);
                                prox_slsqp = prox_slsqp.max(q);
                            }
                        }
                        Err(e) => failures.push(format!("c={c}: {e}")),
                    }
                }
            }
        }
    }
    // the common-shift prox (R34): shift bounds and general bounds, n < 20, T ∈ 1..8, w ∈ {0, 0.05, 0.4}
    let (mut s_cases, mut s_sum, mut s_idem, mut s_diff, mut s_fail) =
        (0, 0.0f64, 0.0f64, 0.0f64, Vec::new());
    for general in [false, true] {
        for n in 1..20usize {
            for t in 1..9usize {
                for (wi, w) in [0.0, 0.05, 0.4].into_iter().enumerate() {
                    for rep in 0..3u64 {
                        let seed = 1 << 60
                            | (general as u64) << 50
                            | (n as u64) << 30
                            | (t as u64) << 20
                            | (wi as u64) << 8
                            | rep;
                        let (v, lo, hi, sum, k) = shift_case(seed, n, t, general);
                        s_cases += 1;
                        match check_shift(&v, &lo, &hi, sum, &k, w) {
                            Ok((a, b, c)) => {
                                s_sum = s_sum.max(a);
                                s_idem = s_idem.max(b);
                                s_diff = s_diff.max(c);
                            }
                            Err(e) => s_fail.push(format!("shift w={w}: {e}")),
                        }
                    }
                }
            }
        }
    }
    failures.extend(s_fail.iter().cloned());
    let out = serde_json::json!({
        "gate": "A10", "cases": cases,
        "shift_prox": {"cases": s_cases, "failures": s_fail.len(), "max_sum_error": s_sum,
            "max_idempotence_error": s_idem, "max_diff_vs_bisection": s_diff,
            "note": "prox_shift (R34): sum s, per-coordinate bounds, w sum_t |x - k_t|; reference: nested bisection"}, "failures": failures.len(),
        "max_sum_error": sum, "max_idempotence_error": idem, "max_diff": diff,
        "projection_c0_max_diff_vs_bisection": qp,
        "projection_c0_max_diff_vs_slsqp_info": qp_slsqp,
        "prox_c_pos_max_diff_vs_bisection": prox,
        "prox_c_pos_max_diff_vs_split_slsqp_info": prox_slsqp,
        "note": "reference: independent bisection on tau (ACCEPTANCE amendment 2); SLSQP distances are information",
        "tolerances": {"sum": 1e-15, "idempotence": 1e-15, "bisection": 1e-12},
        "status": if failures.is_empty() { "pass" } else { "fail" },
        "first_failures": failures.iter().take(5).collect::<Vec<_>>(),
    });
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../gates/results");
    std::fs::write(
        format!("{dir}/a10_projection.json"),
        serde_json::to_string_pretty(&out).unwrap(),
    )
    .unwrap();
    assert!(failures.is_empty(), "{out}");
}

#[test]
fn refuses_blocks_that_cannot_sum_to_one() {
    assert!(check_block(3, 0.0, 1.0).is_ok());
    assert!(check_block(1, 0.0, 1.0).is_ok());
    assert!(check_block(3, 0.4, 1.0).is_err());
    assert!(check_block(3, -4.0, 0.3).is_err());
    assert_eq!(
        check_block(2, 0.6, 4.0).unwrap_err(),
        "a block of 2 weights in [0.6, 4] cannot sum to 1"
    );
}

#[test]
fn zero_dimensional_cases() {
    let mut x = vec![0.0; 1];
    prox_project(&[7.0], 0.0, 1.0, 0.3, &mut x);
    assert_eq!(x, [1.0]);
    let mut x = vec![0.0; 4];
    prox_project(&[9.0, -3.0, 0.2, 0.1], 0.25, 1.0, 0.0, &mut x);
    assert_eq!(x, [0.25; 4]);
}
