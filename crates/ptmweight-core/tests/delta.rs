//! Spec §6 S3: ΔΦ = Φ(θ + t·d) − Φ(θ) by per-term differences agrees with an exact reference where the
//! subtraction Φ(θ + t·d) − Φ(θ) loses all digits.
//!
//! Reference (our choice): the Taylor expansion t·∇Φᵀd + ½t²·dᵀ∇²Φd, ∇Φ the analytic gradient (gate A2) and ∇²Φd
//! its central difference with step 1e-4 along d. For t ≤ 1e-9 the dropped third-order term is ≲ 1e-12 of the
//! first (measured: 3e-10 at t = 1e-7, so t = 1e-7 is not used), and the difference step's error (~1e-8 of the second-order term) ~t·1e-8 of it, so the reference holds
//! to about 1e-14 relative. (num-dual or a compensated evaluation would each need a second, generic copy of the
//! objective.) d is chosen with dᵢ ∂ᵢΦ ≥ 0 so that ∇Φᵀd has no cancellation of its own. No L1 term (TFOpt losses 5
//! and 6 are left out: |β| has no Taylor expansion at β = 0).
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

#[test]
fn delta_matches_the_taylor_reference_where_subtraction_fails() {
    let cases = [
        ("kinopt weighted", kin("weight_time_vary = \"alpha_beta\"")),
        (
            "kinopt softl1, derivative",
            kin("loss_type = \"softl1\"\nderivative_strength = 0.1"),
        ),
        (
            "kinopt cauchy, softplus",
            kin("loss_type = \"cauchy\"\nprediction_transform = \"softplus\""),
        ),
        (
            "kinopt arctan, alpha_uniform",
            kin("loss_type = \"arctan\"\nalpha_uniform_strength = 0.2"),
        ),
        (
            "tfopt 0 clip",
            tf("loss_type = 0\nweight_time_vary = \"alpha_beta\""),
        ),
        (
            "tfopt 2 softplus",
            tf("loss_type = 2\nprediction_transform = \"softplus\""),
        ),
        (
            "tfopt 3 none",
            tf("loss_type = 3\nprediction_transform = \"none\""),
        ),
        (
            "tfopt 4 clip, beta_uniform",
            tf("loss_type = 4\nbeta_uniform_strength = 0.3"),
        ),
    ];
    let lam = (0.7, 0.4);
    for (name, so) in cases {
        let n = so.n_vars();
        let mut sw = so.workspace();
        // an interior point: the midpoint of the box, projected
        let x0: Vec<f64> = (0..n)
            .map(|i| {
                let (lo, hi) = (so.lower()[i], so.upper()[i]);
                lo + (0.3 + 0.4 * ((i * 7 % 11) as f64 / 11.0)) * (hi - lo)
            })
            .collect();
        let mut x = vec![0.0; n];
        so.prox(&x0, 0.0, &mut x, &mut sw);
        let mut g = vec![0.0; n];
        let phi = so.eval(&x, lam, Some(&mut g), &mut sw).phi;
        let mut r = common::Rng(17);
        let d: Vec<f64> = g.iter().map(|gi| gi.signum() * (0.5 + r.next())).collect();
        let h = 1e-4;
        let (mut gp, mut gm) = (vec![0.0; n], vec![0.0; n]);
        let xp: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + h * b).collect();
        let xm: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a - h * b).collect();
        so.eval(&xp, lam, Some(&mut gp), &mut sw);
        so.eval(&xm, lam, Some(&mut gm), &mut sw);
        let gd: f64 = g.iter().zip(&d).map(|(a, b)| a * b).sum();
        let dhd: f64 = (0..n).map(|i| d[i] * (gp[i] - gm[i]) / (2.0 * h)).sum();
        // t_ulp: the step whose ΔΦ is an eighth of an ulp of Φ, where the subtraction keeps no digit
        let t_ulp = f64::EPSILON * phi.abs() / gd.abs() / 8.0;
        for t in [1e-9, 1e-11, 1e-13, t_ulp] {
            let reference = t * gd + 0.5 * t * t * dhd;
            let td: Vec<f64> = d.iter().map(|v| t * v).collect();
            let dv = so.delta(&x, &td, lam, &mut sw).phi;
            let x1: Vec<f64> = x.iter().zip(&td).map(|(a, b)| a + b).collect();
            let sub = so.eval(&x1, lam, None, &mut sw).phi - phi;
            let (e_delta, e_sub) = (
                (dv - reference).abs() / reference.abs(),
                (sub - reference).abs() / reference.abs(),
            );
            eprintln!(
                "{name:32} t {t:e}: delta rel err {e_delta:.2e}, subtraction rel err {e_sub:.2e}"
            );
            assert!(
                e_delta <= 1e-8,
                "{name} t = {t:e}: ΔΦ {dv:e} vs reference {reference:e}"
            );
            if t == t_ulp {
                assert!(
                    e_sub >= 0.5,
                    "{name}: the subtraction kept digits at t_ulp ({e_sub:e})"
                );
            }
        }
    }
}
