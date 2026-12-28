//! Pins basin's SLSQP against SciPy 1.18.1 on a two-kinase, one-site KinOpt-shaped problem (measured 2026-12-28):
//! SciPy SLSQP (ftol 1e-12) from x0 = 0.5: x = [0.95176843, 0.04823157, 0.49816507, 0.50183493, 4, -3],
//! f = 1.3683043651047156e-3, multipliers [0.02550867, 0.02427834, 0.00139008].
//! basin at the same accuracy reaches the same point; its equality multipliers have the opposite sign.
//! At basin's default accuracy (1e-6) it stops at x = [1, 0, ...], f = 2.497e-3, which is not a KKT point.
use basin::{
    BoxBounds, Constrained, ConstraintSet, CostFunction, DenseMatrix, Executor, Gradient,
    LinearBlock, Slsqp, State,
};
use std::convert::Infallible;

struct Toy;
const Y: [f64; 5] = [1.0, 1.4, 2.1, 1.7, 1.2];
const P: [[f64; 5]; 2] = [[1.0, 1.2, 1.5, 1.4, 1.1], [1.0, 0.9, 1.1, 1.3, 1.2]];
const S: [[f64; 5]; 2] = [[1.0, 1.8, 2.6, 2.0, 1.3], [1.0, 1.1, 0.8, 0.9, 1.0]];
fn act(x: &[f64], j: usize, t: usize) -> f64 {
    x[2 + 2 * j] * P[j][t] + x[3 + 2 * j] * S[j][t]
}

impl CostFunction for Toy {
    type Param = Vec<f64>;
    type Output = f64;
    type Error = Infallible;
    fn cost(&self, x: &Vec<f64>) -> Result<f64, Infallible> {
        Ok((0..5)
            .map(|t| {
                let d = Y[t] - (x[0] * act(x, 0, t) + x[1] * act(x, 1, t));
                d * d
            })
            .sum::<f64>()
            / 5.0)
    }
}
impl Gradient for Toy {
    type Gradient = Vec<f64>;
    fn gradient(&self, x: &Vec<f64>) -> Result<Vec<f64>, Infallible> {
        let mut g = vec![0.0; 6];
        for t in 0..5 {
            let (a1, a2) = (act(x, 0, t), act(x, 1, t));
            let r = -2.0 * (Y[t] - (x[0] * a1 + x[1] * a2)) / 5.0;
            g[0] += r * a1;
            g[1] += r * a2;
            g[2] += r * x[0] * P[0][t];
            g[3] += r * x[0] * S[0][t];
            g[4] += r * x[1] * P[1][t];
            g[5] += r * x[1] * S[1][t];
        }
        Ok(g)
    }
}

fn solve(acc: Option<f64>) -> (Vec<f64>, f64, Vec<f64>) {
    let eq = DenseMatrix::from_row_slice(
        3,
        6,
        &[
            1., 1., 0., 0., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0., 0., 0., 1., 1.,
        ],
    );
    let set = ConstraintSet::new()
        .with_bounds(BoxBounds::new(
            Some(vec![0., 0., -4., -4., -4., -4.]),
            Some(vec![1., 1., 4., 4., 4., 4.]),
        ))
        .with_linear_equalities(LinearBlock::new(eq, vec![1.0; 3]));
    let solver = match acc {
        Some(a) => Slsqp::new().with_absolute_accuracy_tolerance(a),
        None => Slsqp::new(),
    };
    let r = Executor::from_start(Constrained::new(Toy, set), solver, vec![0.5; 6])
        .max_iter(ptmweight_core::SLSQP_MAXITER)
        .run_with_solver()
        .unwrap();
    let m = r
        .solver
        .equality_multipliers()
        .map(|m| m.to_vec())
        .unwrap_or_default();
    (
        r.state.param().clone(),
        r.state.current_record().unwrap().cost.unwrap(),
        m,
    )
}

#[test]
fn matches_scipy_at_kinopt_accuracy() {
    let (x, f, m) = solve(Some(ptmweight_core::KINOPT_SLSQP_ACCURACY));
    let xs = [0.95176843, 0.04823157, 0.49816507, 0.50183493, 4.0, -3.0];
    for (a, b) in x.iter().zip(xs) {
        assert!((a - b).abs() < 1e-6, "{x:?}");
    }
    assert!(
        (f - 1.3683043651047156e-3).abs() / 1.3683043651047156e-3 < 1e-9,
        "{f}"
    );
    let ms = [0.02550867, 0.02427834, 0.00139008];
    for (a, b) in m.iter().zip(ms) {
        assert!(
            (-a - b).abs() < 1e-6,
            "sign convention: basin = -SciPy: {m:?}"
        );
    }
}

#[test]
fn default_accuracy_stops_short() {
    let (_, f, _) = solve(None);
    assert!(
        f > 2e-3,
        "if basin's default now converges, re-measure and update this test: {f}"
    );
}
