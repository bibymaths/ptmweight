//! Gate A10: the exact (prox-)projection onto {Σx = 1, lo ≤ x ≤ hi} (spec §6). proptest: feasible to 1e-15 (sum,
//! measured with a compensated sum) and exactly within bounds; idempotent; equal to the QP solution by basin SLSQP
//! within 1e-12. With an L1 weight c the QP is the split form x = p − n, p, n ≥ 0, min ½‖p − n − v‖² + cΣ(p + n).
#![cfg(not(target_arch = "wasm32"))]
use basin::{
    BoxBounds, Constrained, ConstraintSet, CostFunction, DenseMatrix, Executor, Gradient,
    LinearBlock, Slsqp, State,
};
use proptest::prelude::*;
use ptmweight_core::smooth::project::{check_block, prox_project};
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

/// (sum error, idempotence error, max diff to the reference, max diff to split-form SLSQP when c > 0); Err if a check fails.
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
    let q = slsqp(v, lo, hi, c);
    let diff = x
        .iter()
        .zip(&q)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    if c == 0.0 {
        // the projection is a QP: SLSQP is the reference (A10 as written)
        if diff > 1e-12 {
            let b = bisection(v, lo, hi, 0.0);
            let dbis = x
                .iter()
                .zip(&b)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            let off = q
                .iter()
                .zip(&x)
                .filter(|(_, &xi)| xi == lo || xi == hi)
                .fold(0.0f64, |m, (qi, xi)| m.max((qi - xi).abs()));
            return Err(format!(
                "QP {diff} (vs bisection {dbis}; SLSQP off its active bounds by {off}): \
                 v {v:?} lo {lo} hi {hi}\nx {x:?}\nq {q:?}"
            ));
        }
        return Ok((sum_err, idem, diff, 0.0));
    }
    // L1 prox (R15): the split-form SLSQP reaches ~1e-9 only (singular Hessian along p + n); the reference is an
    // independent bisection on τ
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
    let (mut qp, mut prox, mut prox_slsqp) = (0.0f64, 0.0f64, 0.0f64);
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
    let out = serde_json::json!({
        "gate": "A10", "cases": cases, "failures": failures.len(),
        "max_sum_error": sum, "max_idempotence_error": idem, "max_diff": diff,
        "projection_c0_max_diff_vs_slsqp": qp,
        "prox_c_pos_max_diff_vs_bisection": prox,
        "prox_c_pos_max_diff_vs_split_slsqp_info": prox_slsqp,
        "note": "c > 0 (L1 prox) is not a QP; its reference is bisection on tau (ruling R15, owner to confirm)",
        "tolerances": {"sum": 1e-15, "idempotence": 1e-15, "slsqp_c0": 1e-12, "bisection_c_pos": 1e-12},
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
