//! Gate A4 (wasm part): simd128 is bit-identical to the scalar reference, under Node (wasm-bindgen-test-runner).
//! Same checks as tests/kernels.rs, over fixed seeds (T ∈ 1..40, all losses and transforms).
#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#![allow(clippy::needless_range_loop)]
mod common;

use common::{feasible_theta, layer};
use ptmweight_core::config::{FitMode, WeightTimeConfig};
use ptmweight_core::config::{KinoptLoss, TfoptLoss, Transform};
use ptmweight_core::kernels::Kernel;
use ptmweight_core::objective::{LossKind, Objective, ObjectiveSettings};
use ptmweight_core::problem::Layer;
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::solve::Geometry;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
fn simd128_objective_and_gradient_are_bit_identical() {
    assert!(Kernel::available().contains(&Kernel::Simd128));
    let kin = [
        KinoptLoss::Base,
        KinoptLoss::Weighted,
        KinoptLoss::Softl1,
        KinoptLoss::Cauchy,
        KinoptLoss::Arctan,
    ];
    let mut checked = 0;
    for t in 1..40usize {
        for loss in 0..12usize {
            for tr in 0..3usize {
                let loss = if loss < 5 {
                    LossKind::Kinopt(kin[loss])
                } else {
                    LossKind::Tfopt(TfoptLoss::from_code(loss as i64 - 5).unwrap())
                };
                let set = ObjectiveSettings {
                    loss,
                    transform: [Transform::None, Transform::Clip, Transform::Softplus][tr],
                    alpha_uniform: None,
                    beta_uniform: Some(0.2),
                    derivative: (t >= 3).then_some(0.1),
                    alpha_prior: None,
                };
                let seed = (t * 131 + tr) as u64;
                let spec = layer(seed, 6, 4, t, t % 2 == 0);
                let th = feasible_theta(&spec, seed ^ 7);
                let run = |k: Kernel| {
                    let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone())
                        .ok()?
                        .with_kernel(k);
                    let mut ws = obj.workspace();
                    let mut g = vec![0.0; th.len()];
                    let f = obj.value_grad(&th, &mut g, &mut ws);
                    Some((
                        f.to_bits(),
                        g.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    ))
                };
                assert_eq!(
                    run(Kernel::Simd128),
                    run(Kernel::Scalar),
                    "T = {t}, {set:?}"
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 39 * 12 * 3);
}

#[wasm_bindgen_test]
fn simd128_smooth_objective_and_gradient_are_bit_identical() {
    let kin = [
        KinoptLoss::Base,
        KinoptLoss::Weighted,
        KinoptLoss::Softl1,
        KinoptLoss::Cauchy,
        KinoptLoss::Arctan,
    ];
    let mut checked = 0;
    for t in 4..40usize {
        for loss in 0..12usize {
            for tr in 0..3usize {
                for vary in ["alpha", "alpha_beta"] {
                    let loss = if loss < 5 {
                        LossKind::Kinopt(kin[loss])
                    } else {
                        LossKind::Tfopt(TfoptLoss::from_code(loss as i64 - 5).unwrap())
                    };
                    let set = ObjectiveSettings {
                        loss,
                        transform: [Transform::None, Transform::Clip, Transform::Softplus][tr],
                        alpha_uniform: None,
                        beta_uniform: Some(0.2),
                        derivative: Some(0.1),
                        alpha_prior: None,
                    };
                    let seed = (t * 131 + tr) as u64;
                    let spec = layer(seed, 6, 4, t, t % 2 == 0);
                    let wt = WeightTimeConfig {
                        mode: FitMode::Smooth,
                        vary: vary.into(),
                        ..Default::default()
                    };
                    let run = |k: Kernel| {
                        let obj = Objective::new(Layer::new(spec.clone()).unwrap(), set.clone())
                            .ok()?
                            .with_kernel(k);
                        let g = Geometry::new(obj.layer(), -4.0, 4.0);
                        let so = SmoothObjective::new(obj, &g, &wt).unwrap();
                        let (a, b) = (
                            so.tile(&feasible_theta(&spec, seed ^ 7)),
                            so.tile(&feasible_theta(&spec, seed ^ 8)),
                        );
                        let x: Vec<f64> = a
                            .iter()
                            .zip(&b)
                            .enumerate()
                            .map(|(i, (u, v))| u + ((i % 7) as f64 / 7.0) * (v - u))
                            .collect();
                        let mut y = vec![0.0; x.len()];
                        let mut sw = so.workspace();
                        so.prox(&x, 0.0, &mut y, &mut sw);
                        let mut gr = vec![0.0; y.len()];
                        let v = so.eval(&y, (0.3, 0.7), Some(&mut gr), &mut sw);
                        // S3: the difference ΔΦ along a step towards another feasible point
                        let d: Vec<f64> = a.iter().zip(&y).map(|(u, v)| 1e-3 * (u - v)).collect();
                        let dv = so.delta(&y, &d, (0.3, 0.7), &mut sw);
                        Some((
                            [
                                v.phi, v.fit, v.f_alpha, v.f_beta, dv.phi, dv.fit, dv.f_alpha,
                                dv.f_beta,
                            ]
                            .map(f64::to_bits),
                            gr.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        ))
                    };
                    assert_eq!(
                        run(Kernel::Simd128),
                        run(Kernel::Scalar),
                        "T = {t}, {vary}, {set:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 36 * 12 * 3 * 2);
}
