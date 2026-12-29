//! Gate A4 (native part): every kernel this machine runs is bit-identical to the scalar reference, on every kernel
//! output and on the objective and gradient. proptest over T ∈ 1..40, random sparsity, all losses and transforms.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use common::{feasible_theta, layer};
use proptest::prelude::*;
use ptmweight_core::config::{FitMode, WeightTimeConfig};
use ptmweight_core::config::{KinoptLoss, TfoptLoss, Transform};
use ptmweight_core::kernels::{ops, Kernel, Rho};
use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
use ptmweight_core::problem::Layer;
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::solve::Geometry;

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn others() -> Vec<Kernel> {
    Kernel::available()
        .into_iter()
        .filter(|k| *k != Kernel::Scalar)
        .collect()
}

#[test]
fn this_machine_has_a_simd_kernel() {
    // On x86_64 with AVX2 (the gate machine) the comparison must not be vacuous.
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        assert!(others().contains(&Kernel::Avx2));
    }
    // NEON is part of every aarch64 target: the comparison there must include it
    #[cfg(target_arch = "aarch64")]
    assert!(others().contains(&Kernel::Neon));
    assert_eq!(Kernel::parse("auto").unwrap(), Kernel::auto());
    assert!(Kernel::parse("avx512").is_err());
}

const RHOS: [Rho; 7] = [
    Rho::Square,
    Rho::Abs,
    Rho::SoftL1Half,
    Rho::CauchyHalf,
    Rho::SoftL1,
    Rho::Cauchy,
    Rho::Arctan,
];

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

    #[test]
    fn ops_are_bit_identical(seed in 0u64..u64::MAX, t in 1usize..40, nt in 1usize..9, nr in 1usize..7,
                             rho in 0usize..7, tr in 0usize..3, bs in any::<bool>()) {
        let spec = layer(seed, nt, nr, t, bs);
        let l = Layer::new(spec.clone()).unwrap();
        let th = feasible_theta(&spec, seed ^ 0x55);
        let tp = l.tp;
        let n_edges = l.edge_reg.len();
        let mut beta = vec![1.0; l.component_names.len()];
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 > 1 {
                beta[c0..c1].copy_from_slice(&th[l.beta_ptr[j]..l.beta_ptr[j + 1]]);
            }
        }
        let transform = [Transform::None, Transform::Clip, Transform::Softplus][tr];
        let mut w = vec![0.0; tp];
        w[..t].iter_mut().enumerate().for_each(|(i, v)| *v = 0.5 + i as f64 * 0.1);
        let run = |k: Kernel| {
            let mut a = vec![0.0; nr * tp];
            ops::act(k, &l.x, &l.comp_ptr, &beta, tp, &mut a);
            let mut z = vec![0.0; nt * tp];
            let b = bs.then(|| &th[n_edges..n_edges + nt]);
            ops::pred(k, &a, &l.edge_ptr, &l.edge_reg, &th[..n_edges], b, tp, &mut z);
            let (mut yhat, mut gp) = (vec![0.0; nt * tp], vec![0.0; nt * tp]);
            ops::transform(k, &z, transform, &mut yhat, Some(&mut gp));
            let (mut rows, mut q) = (vec![0.0; nt], vec![0.0; nt * tp]);
            ops::resid(k, &l.y, &yhat, &w, RHOS[rho], 0.37, tp, &mut rows, Some(&mut q));
            let (mut ga, mut gb) = (vec![0.0; n_edges], vec![0.0; nt]);
            ops::back_alpha(k, &q, &a, &l.edge_ptr, &l.edge_reg, tp, &mut ga, bs.then_some(&mut gb[..]));
            let mut u = vec![0.0; nr * tp];
            ops::back_u(k, &q, &th[..n_edges], &l.edge_ptr, &l.edge_reg, tp, &mut u);
            let mut gc = vec![0.0; l.component_names.len()];
            ops::back_beta(k, &u, &l.x, &l.comp_ptr, tp, &mut gc);
            [a, z, yhat, gp, rows, q, ga, gb, u, gc].map(|v| bits(&v))
        };
        let want = run(Kernel::Scalar);
        for k in others() {
            prop_assert_eq!(&run(k), &want, "kernel {:?}", k);
        }
    }

    #[test]
    fn time_resolved_ops_are_bit_identical(seed in 0u64..u64::MAX, t in 1usize..40, nt in 1usize..9,
                                           nr in 1usize..7, bs in any::<bool>()) {
        let spec = layer(seed, nt, nr, t, bs);
        let l = Layer::new(spec.clone()).unwrap();
        let tp = l.tp;
        let (n_edges, nc) = (l.edge_reg.len(), l.component_names.len());
        let mut r = common::Rng(seed ^ 0x77);
        // per-t weight rows, 0 on the padding
        let mut rows = |n: usize, lo: f64, hi: f64| {
            let mut v = vec![0.0; n * tp];
            for i in 0..n {
                for m in 0..t {
                    v[i * tp + m] = r.range(lo, hi);
                }
            }
            v
        };
        let beta = rows(nc, -1.5, 1.5);
        let alpha = rows(n_edges, 0.0, 1.0);
        let b = rows(nt, 0.0, 1.0);
        let q = rows(nt, -2.0, 2.0);
        let run = |k: Kernel| {
            let mut a = vec![0.0; nr * tp];
            ops::act_t(k, &l.x, &l.comp_ptr, &beta, tp, &mut a);
            let mut z = vec![0.0; nt * tp];
            ops::pred_t(k, &a, &l.edge_ptr, &l.edge_reg, &alpha, bs.then_some(&b[..]), tp, &mut z);
            let (mut ga, mut gb) = (vec![0.0; n_edges * tp], vec![0.0; nt * tp]);
            ops::back_alpha_t(k, &q, &a, &l.edge_ptr, &l.edge_reg, tp, &mut ga, bs.then_some(&mut gb[..]));
            let mut u = vec![0.0; nr * tp];
            ops::back_u_t(k, &q, &alpha, &l.edge_ptr, &l.edge_reg, tp, &mut u);
            let mut gc = vec![0.0; nc * tp];
            ops::back_beta_t(k, &u, &l.x, &l.comp_ptr, tp, &mut gc);
            [a, z, ga, gb, u, gc].map(|v| bits(&v))
        };
        let want = run(Kernel::Scalar);
        for k in others() {
            prop_assert_eq!(&run(k), &want, "kernel {:?}", k);
        }
    }

    #[test]
    fn objective_is_bit_identical(seed in 0u64..u64::MAX, t in 1usize..40, loss in 0usize..12, tr in 0usize..3,
                                  pen in 0usize..4) {
        let kin = [KinoptLoss::Base, KinoptLoss::Weighted, KinoptLoss::Softl1, KinoptLoss::Cauchy, KinoptLoss::Arctan];
        let loss = if loss < 5 { LossKind::Kinopt(kin[loss]) } else { LossKind::Tfopt(TfoptLoss::from_code(loss as i64 - 5).unwrap()) };
        let set = ObjectiveSettings {
            loss,
            transform: [Transform::None, Transform::Clip, Transform::Softplus][tr],
            alpha_uniform: (pen & 1 == 1).then_some(0.3),
            beta_uniform: (pen & 2 == 2).then_some(0.2),
            derivative: (pen == 3 && t >= 3).then_some(0.1),
            alpha_prior: None,
        };
        let spec = layer(seed, 5, 4, t, false);
        let th = feasible_theta(&spec, seed ^ 0xAA);
        let run = |k: Kernel| {
            let obj = match Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()) {
                Ok(o) => o.with_kernel(k),
                Err(_) => return None, // a refused setting (e.g. weighted loss on identical sites) is the same for all
            };
            let mut ws = obj.workspace();
            let mut g = vec![0.0; th.len()];
            let f = obj.value_grad(&th, &mut g, &mut ws);
            Some((f.to_bits(), bits(&g), obj.value(&th, &mut ws).to_bits()))
        };
        let want = run(Kernel::Scalar);
        for k in others() {
            prop_assert_eq!(&run(k), &want, "kernel {:?}", k);
        }
    }

    #[test]
    fn smooth_objective_is_bit_identical(seed in 0u64..u64::MAX, t in 4usize..40, loss in 0usize..12,
                                         tr in 0usize..3, pen in 0usize..4, vary_beta in any::<bool>(),
                                         bs in any::<bool>()) {
        let kin = [KinoptLoss::Base, KinoptLoss::Weighted, KinoptLoss::Softl1, KinoptLoss::Cauchy, KinoptLoss::Arctan];
        let loss = if loss < 5 { LossKind::Kinopt(kin[loss]) } else { LossKind::Tfopt(TfoptLoss::from_code(loss as i64 - 5).unwrap()) };
        let set = ObjectiveSettings {
            loss,
            transform: [Transform::None, Transform::Clip, Transform::Softplus][tr],
            alpha_uniform: (pen & 1 == 1 && !bs).then_some(0.3),
            beta_uniform: (pen & 2 == 2).then_some(0.2),
            derivative: (pen == 3).then_some(0.1),
            alpha_prior: None,
        };
        let spec = layer(seed, 5, 4, t, bs);
        let wt = WeightTimeConfig { mode: FitMode::Smooth, vary: if vary_beta { "alpha_beta" } else { "alpha" }.into(),
                                    ..Default::default() };
        let run = |k: Kernel| {
            let obj = match Objective::new(Layer::new(spec.clone()).unwrap(), set.clone()) {
                Ok(o) => o.with_kernel(k),
                Err(_) => return None,
            };
            let g = Geometry::new(obj.layer(), -4.0, 4.0);
            let so = SmoothObjective::new(obj, &g, &wt).unwrap();
            // a feasible point between two tiled feasible θ
            let (a, b) = (so.tile(&feasible_theta(&spec, seed ^ 1)), so.tile(&feasible_theta(&spec, seed ^ 2)));
            let mut r = common::Rng(seed ^ 3);
            let x: Vec<f64> = a.iter().zip(&b).map(|(u, v)| u + r.next() * (v - u)).collect();
            let mut y = vec![0.0; x.len()];
            let mut sw = so.workspace();
            so.prox(&x, 0.0, &mut y, &mut sw);
            let mut gr = vec![0.0; y.len()];
            let v = so.eval(&y, (0.3, 0.7), Some(&mut gr), &mut sw);
            // S3: the difference ΔΦ along a step towards another feasible point
            let d: Vec<f64> = a.iter().zip(&y).map(|(u, v)| 1e-3 * (u - v)).collect();
            let dv = so.delta(&y, &d, (0.3, 0.7), &mut sw);
            Some(([v.phi, v.fit, v.f_alpha, v.f_beta, dv.phi, dv.fit, dv.f_alpha, dv.f_beta].map(f64::to_bits),
                  bits(&gr)))
        };
        let want = run(Kernel::Scalar);
        for k in others() {
            prop_assert_eq!(&run(k), &want, "kernel {:?}", k);
        }
    }
}
