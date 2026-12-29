//! Spec §6 S1, S5, S6 and ACCEPTANCE amendment 5: the scales C_α, C_β (exact), C_fit (power iteration), ‖∇²F‖∞ of
//! PG_FLOOR, and the time reference τ = ln(1 + t/t₁), against dense references on small invented problems.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt;
use ptmweight_core::presets::kinopt_fit;
use ptmweight_core::smooth::objective::{time_coordinate, SmoothObjective, Vary};
use ptmweight_core::smooth::scale::{hess_inf, laplacian_max_eig, scales};
use ptmweight_core::solve::solve_static;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// The kinopt smooth fixture: the smooth objective and the static solution.
fn kin(extra: &str) -> (SmoothObjective, Vec<f64>) {
    let text = format!(
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 4\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &fixtures().join("kinopt/smooth_files")).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    (so, sol.selected().x.clone())
}

/// Eigenvalues of a symmetric matrix by cyclic Jacobi rotations (the dense reference).
fn jacobi_eigs(mut a: Vec<f64>, n: usize) -> Vec<f64> {
    for _ in 0..100 {
        let off: f64 = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i * n + j] * a[i * n + j])
            .sum();
        if off < 1e-30 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (akp, akq) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let (apk, aqk) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
            }
        }
    }
    (0..n).map(|i| a[i * n + i]).collect()
}

/// The tangent projector P (minus the mean over each block's free coordinates; 0 on fixed ones), dense.
fn projector(so: &SmoothObjective) -> Vec<f64> {
    let n = so.n_vars();
    let mut p = vec![0.0; n * n];
    let (lo, hi) = (so.lower(), so.upper());
    for b in so.blocks() {
        let f: Vec<usize> = b.idx.iter().copied().filter(|&i| lo[i] < hi[i]).collect();
        if f.len() < 2 {
            continue;
        }
        let m = f.len() as f64;
        for &i in &f {
            for &j in &f {
                p[i * n + j] = if i == j { 1.0 - 1.0 / m } else { -1.0 / m };
            }
        }
    }
    p
}

fn mul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut c = vec![0.0; n * n];
    for i in 0..n {
        for k in 0..n {
            let aik = a[i * n + k];
            if aik != 0.0 {
                for j in 0..n {
                    c[i * n + j] += aik * b[k * n + j];
                }
            }
        }
    }
    c
}

/// The dense Hessian of the variation with weights lam (exact: the gradient is linear, H e_i = ∇F(e_i)).
fn var_hessian(so: &SmoothObjective, lam: (f64, f64)) -> Vec<f64> {
    let n = so.n_vars();
    let mut h = vec![0.0; n * n];
    let mut g = vec![0.0; n];
    for i in 0..n {
        let mut e = vec![0.0; n];
        e[i] = 1.0;
        g.iter_mut().for_each(|v| *v = 0.0); // `variation` adds into the gradient
        so.variation(&e, lam, Some(&mut g));
        for j in 0..n {
            h[j * n + i] = g[j];
        }
    }
    h
}

fn max_proj_eig(so: &SmoothObjective, h: &[f64]) -> f64 {
    let n = so.n_vars();
    let p = projector(so);
    let php = mul(&mul(&p, h, n), &p, n);
    jacobi_eigs(php, n)
        .into_iter()
        .fold(f64::NEG_INFINITY, f64::max)
}

#[test]
fn laplacian_eigenvalue_matches_dense() {
    for w in [
        vec![1.0, 2.0, 3.0],
        vec![0.01, 5.0, 0.3, 7.0, 1e-3],
        vec![1e4, 1.0, 1e-4, 3.0, 2.0, 8.0],
    ] {
        let t = w.len() + 1;
        let mut l = vec![0.0; t * t];
        for (m, &wm) in w.iter().enumerate() {
            l[m * t + m] += wm;
            l[(m + 1) * t + m + 1] += wm;
            l[m * t + m + 1] -= wm;
            l[(m + 1) * t + m] -= wm;
        }
        let dense = jacobi_eigs(l, t).into_iter().fold(0.0, f64::max);
        let got = laplacian_max_eig(&w);
        assert!((got - dense).abs() <= 1e-12 * dense, "{got} vs {dense}");
    }
}

#[test]
fn c_alpha_c_beta_and_hessian_norm_match_dense() {
    for (extra, vary) in [
        ("", Vary::Alpha),
        ("weight_time_vary = \"alpha_beta\"", Vary::AlphaBeta),
    ] {
        let (so, theta) = kin(extra);
        let sc = scales(&so, &theta);
        let ha = var_hessian(&so, (1.0, 0.0));
        let ca = max_proj_eig(&so, &ha);
        assert!(
            (sc.c_alpha - ca).abs() <= 1e-10 * ca,
            "C_α {} vs dense {ca}",
            sc.c_alpha
        );
        // ‖∇²F_α‖∞: the max absolute row sum of the dense Hessian
        let n = so.n_vars();
        let row_inf = |h: &[f64]| {
            (0..n)
                .map(|i| (0..n).map(|j| h[i * n + j].abs()).sum::<f64>())
                .fold(0.0, f64::max)
        };
        assert!((sc.hess_inf_alpha - row_inf(&ha)).abs() <= 1e-12 * row_inf(&ha));
        assert_eq!(hess_inf(&so), sc.hess_inf_alpha);
        if vary == Vary::AlphaBeta {
            let hb = var_hessian(&so, (0.0, 1.0));
            let cb = max_proj_eig(&so, &hb);
            assert!(
                (sc.c_beta - cb).abs() <= 1e-10 * cb,
                "C_β {} vs dense {cb}",
                sc.c_beta
            );
            assert!((sc.hess_inf_beta - row_inf(&hb)).abs() <= 1e-12 * row_inf(&hb));
        } else {
            assert_eq!((sc.c_beta, sc.hess_inf_beta), (0.0, 0.0));
        }
    }
}

/// C_fit by power iteration against the largest eigenvalue of P H P, H the dense central-difference Hessian of
/// F_fit at the static point (symmetrised). The power iteration stops at a relative change ≤ 1e-6 per step, so its
/// eigenvalue is compared within 1e-4 relative.
#[test]
fn c_fit_matches_dense_fd_hessian() {
    for extra in ["", "loss_type = \"base\"\nweight_time_metric = \"linear\""] {
        let (so, theta) = kin(extra);
        let sc = scales(&so, &theta);
        let x = so.tile(&theta);
        let n = x.len();
        let mut sw = so.workspace();
        let (mut gp, mut gm) = (vec![0.0; n], vec![0.0; n]);
        let h_step = 1e-5;
        let mut h = vec![0.0; n * n];
        for i in 0..n {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[i] += h_step;
            xm[i] -= h_step;
            so.eval(&xp, (0.0, 0.0), Some(&mut gp), &mut sw);
            so.eval(&xm, (0.0, 0.0), Some(&mut gm), &mut sw);
            for j in 0..n {
                h[j * n + i] = (gp[j] - gm[j]) / (2.0 * h_step);
            }
        }
        for i in 0..n {
            for j in 0..i {
                let m = 0.5 * (h[i * n + j] + h[j * n + i]);
                (h[i * n + j], h[j * n + i]) = (m, m);
            }
        }
        let dense = max_proj_eig(&so, &h);
        let rel = (sc.c_fit - dense).abs() / dense;
        eprintln!(
            "C_fit {} dense {dense} rel {rel:e} steps {}",
            sc.c_fit, sc.power_steps
        );
        assert!(rel <= 1e-4, "C_fit {} vs dense {dense}", sc.c_fit);
    }
}

#[test]
fn log1p_time_reference_is_unit_free() {
    let t = [0.0, 5.0, 10.0, 30.0, 60.0, 120.0];
    let tau = time_coordinate(&t, "log1p");
    // t₁ = 5: τ = ln(1 + t/5)
    for (a, &ti) in tau.iter().zip(&t) {
        assert_eq!(*a, libm::log1p(ti / 5.0));
    }
    for c in [1.0 / 60.0, 3.0, 60.0] {
        let ts: Vec<f64> = t.iter().map(|x| x * c).collect();
        for (a, b) in time_coordinate(&ts, "log1p").iter().zip(&tau) {
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b.abs(), "{a} vs {b}");
        }
    }
    // a first time other than 0: t₁ is the difference from it
    let tau2 = time_coordinate(&[10.0, 12.0, 20.0, 40.0], "log1p");
    assert_eq!(tau2[1], libm::log1p(12.0 / 2.0));
    assert_eq!(time_coordinate(&t, "linear"), t.to_vec());
}

#[test]
fn pg_floor_formula() {
    let (so, theta) = kin("");
    let sc = scales(&so, &theta);
    let x = so.tile(&theta);
    let xi = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let lam = (123.0, 0.0);
    assert_eq!(
        sc.pg_floor(&x, lam),
        f64::EPSILON * xi * (123.0 * sc.hess_inf_alpha)
    );
    assert!(sc.degenerate().is_none());
}
