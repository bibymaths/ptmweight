//! R116: ∇²F_fit·v exact (forward-over-reverse through the layer: the activity and the prediction are linear in β
//! and in α, b; ρ″ and g″ in closed form; the penalties' gradient affine). The central difference of the analytic
//! gradient it replaces carries ε·‖∇F‖/h of noise (measured: curvature −1e-10 to −1e-7 against a largest 8e-2 on the
//! TFOpt loss-0 front, R115). Two checks: symmetry uᵀHv = vᵀHu to 1e-14 (the difference misses it by its noise), and
//! agreement with the difference to its truncation error.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::objective::SmoothObjective;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn so_of(fit: StaticFit, wt: &ptmweight_core::config::WeightTimeConfig) -> SmoothObjective {
    SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt).unwrap()
}

fn kin(extra: &str) -> SmoothObjective {
    let text = format!(
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &fixtures().join("kinopt/smooth_files")).unwrap();
    so_of(
        kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap(),
        &cfg.weight_time,
    )
}

fn tf(extra: &str) -> SmoothObjective {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &fixtures().join("tfopt/smooth_files")).unwrap();
    so_of(tfopt_fit(&cfg, inputs.layer).unwrap(), &cfg.weight_time)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

#[test]
fn the_fit_hessian_vector_product_is_exact() {
    let cases = [
        ("kinopt base", kin("loss_type = \"base\"")),
        ("kinopt weighted, alpha_beta", kin("weight_time_vary = \"alpha_beta\"")),
        ("kinopt softl1, derivative", kin("loss_type = \"softl1\"\nderivative_strength = 0.1")),
        ("kinopt cauchy, softplus", kin("loss_type = \"cauchy\"\nprediction_transform = \"softplus\"")),
        ("kinopt arctan, alpha_uniform", kin("loss_type = \"arctan\"\nalpha_uniform_strength = 0.2")),
        ("tfopt 0 clip, alpha_beta", tf("loss_type = 0\nweight_time_vary = \"alpha_beta\"")),
        ("tfopt 0 none, alpha_beta", tf("loss_type = 0\nprediction_transform = \"none\"\nweight_time_vary = \"alpha_beta\"")),
        ("tfopt 2 softplus", tf("loss_type = 2\nprediction_transform = \"softplus\"")),
        ("tfopt 3 none", tf("loss_type = 3\nprediction_transform = \"none\"")),
        ("tfopt 4 clip, beta_uniform", tf("loss_type = 4\nbeta_uniform_strength = 0.3")),
        ("tfopt 5 softplus, alpha_beta", tf("loss_type = 5\nprediction_transform = \"softplus\"\nweight_time_vary = \"alpha_beta\"")),
        ("tfopt 6 none", tf("loss_type = 6\nprediction_transform = \"none\"")),
    ];
    for (name, so) in cases {
        let n = so.n_vars();
        let mut sw = so.workspace();
        let x0: Vec<f64> = (0..n)
            .map(|i| {
                let (lo, hi) = (so.lower()[i], so.upper()[i]);
                lo + (0.3 + 0.4 * ((i * 7 % 11) as f64 / 11.0)) * (hi - lo)
            })
            .collect();
        let mut x = vec![0.0; n];
        so.prox(&x0, 0.0, &mut x, &mut sw);
        let mut g = vec![0.0; n];
        so.eval(&x, (0.0, 0.0), Some(&mut g), &mut sw);
        let mut r = common::Rng(23);
        for _ in 0..4 {
            let u: Vec<f64> = (0..n).map(|_| r.next() - 0.5).collect();
            let v: Vec<f64> = (0..n).map(|_| r.next() - 0.5).collect();
            let (mut hu, mut hv) = (vec![0.0; n], vec![0.0; n]);
            so.hess_fit_vec(&x, &u, &mut hu, &mut sw);
            so.hess_fit_vec(&x, &v, &mut hv, &mut sw);
            let scale = norm(&u) * norm(&hv) + norm(&v) * norm(&hu);
            let asym = (dot(&u, &hv) - dot(&v, &hu)).abs() / scale;
            // the central difference, step 1e-5/‖v‖∞ (truncation ~h²‖∇³F‖, rounding ε‖∇F‖/h)
            let vn = v.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            let h = 1e-5 / vn;
            let (mut gp, mut gm) = (vec![0.0; n], vec![0.0; n]);
            let xp: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a + h * b).collect();
            let xm: Vec<f64> = x.iter().zip(&v).map(|(a, b)| a - h * b).collect();
            so.eval(&xp, (0.0, 0.0), Some(&mut gp), &mut sw);
            so.eval(&xm, (0.0, 0.0), Some(&mut gm), &mut sw);
            let fd_err = (0..n)
                .map(|i| ((gp[i] - gm[i]) / (2.0 * h) - hv[i]).abs())
                .fold(0.0f64, f64::max);
            let hn = hv.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            let gn = g.iter().fold(0.0f64, |m, a| m.max(a.abs()));
            eprintln!(
                "{name:32} asymmetry {asym:.2e}, |Hv - difference| {fd_err:.2e} (|Hv| {hn:.2e})"
            );
            assert!(asym <= 1e-14, "{name}: uᵀHv − vᵀHu = {asym:e} relative");
            assert!(
                fd_err <= 1e-5 * hn.max(gn),
                "{name}: {fd_err:e} from the difference"
            );
        }
    }
}
