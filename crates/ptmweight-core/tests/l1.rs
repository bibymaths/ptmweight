//! `weight_time_variation = "l1"` (spec §6, ACCEPTANCE amendment 10): the F¹ terms, their S3 differences and the
//! λ-dependent domain. The proximal step itself is `smooth::tv`'s.
#![cfg(not(target_arch = "wasm32"))]
mod common;

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt;
use ptmweight_core::presets::kinopt_fit;
use ptmweight_core::smooth::objective::{SmoothObjective, Variation, Vary};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn kin(extra: &str) -> SmoothObjective {
    let text = format!(
        "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n{extra}"
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &fixtures().join("kinopt/smooth_files")).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap()
}

const L1: &str = "weight_time_variation = \"l1\"\n";
const AB: &str = "weight_time_vary = \"alpha_beta\"\n";

/// A point of Θ with no special structure (not feasible; the F terms need no feasibility).
fn point(so: &SmoothObjective, seed: u64) -> Vec<f64> {
    let mut r = common::Rng(seed);
    (0..so.n_vars()).map(|_| r.range(-1.0, 1.0)).collect()
}

/// The first index of every α/b row, and of every β row that varies.
fn rows(so: &SmoothObjective) -> (Vec<usize>, Vec<usize>) {
    let l = so.objective().layer();
    let start = |p: usize| so.index(p, Some(0));
    let alpha = (0..l.n_alpha()).map(start).collect();
    let beta = match so.vary() {
        Vary::AlphaBeta => (l.n_alpha()..l.n_params()).map(start).collect(),
        Vary::Alpha => Vec::new(),
    };
    (alpha, beta)
}

/// Σ_rows Σ_m f(x[m+1] − x[m], Δτ_m).
fn sum(so: &SmoothObjective, x: &[f64], rows: &[usize], f: impl Fn(f64, f64) -> f64) -> f64 {
    let mut s = 0.0;
    for &r in rows {
        for (m, &dt) in so.dtau().iter().enumerate() {
            s += f(x[r + m + 1] - x[r + m], dt);
        }
    }
    s
}

#[test]
fn f1_is_the_weighted_total_variation_and_has_no_gradient() {
    for extra in [L1.to_string(), format!("{L1}{AB}")] {
        let so = kin(&extra);
        assert_eq!(so.variation_kind(), Variation::L1);
        let x = point(&so, 3);
        let mut g = vec![0.0; x.len()];
        let (fa, fb) = so.variation(&x, (0.7, 0.4), Some(&mut g));
        assert!(g.iter().all(|&v| v == 0.0));
        let (ra, rb) = rows(&so);
        assert_eq!(fa, sum(&so, &x, &ra, |v, dt| v.abs() / dt));
        assert_eq!(fb, sum(&so, &x, &rb, |v, dt| v.abs() / dt));
        assert!(fa > 0.0 && (fb > 0.0) == (so.vary() == Vary::AlphaBeta));
    }
}

#[test]
fn l2_is_the_weighted_sum_of_squares() {
    let so = kin(AB);
    assert_eq!(so.variation_kind(), Variation::L2);
    let x = point(&so, 3);
    let (fa, fb) = so.variation(&x, (0.0, 0.0), None);
    let (ra, rb) = rows(&so);
    let sq = |v: f64, dt: f64| (v / dt) * (v / dt);
    assert_eq!(fa, sum(&so, &x, &ra, sq));
    assert_eq!(fb, sum(&so, &x, &rb, sq));
}

/// In L1, eval and delta still report Φ with λF¹ (SPG's merit), and the gradient is F_fit's alone.
#[test]
fn l1_eval_and_delta_report_phi_with_the_variation() {
    let so = kin(&format!("{L1}{AB}"));
    let n = so.n_vars();
    let mut sw = so.workspace();
    let x = so.tile(&vec![0.25; so.objective().layer().n_params()]);
    let x: Vec<f64> = x
        .iter()
        .zip(point(&so, 5))
        .map(|(a, b)| a + 0.05 * b)
        .collect();
    let d: Vec<f64> = point(&so, 7).iter().map(|v| 1e-3 * v).collect();
    let x1: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
    let lam = (0.7, 0.4);
    let (mut g, mut g0) = (vec![0.0; n], vec![0.0; n]);
    let v = so.eval(&x, lam, Some(&mut g), &mut sw);
    let v0 = so.eval(&x, (0.0, 0.0), Some(&mut g0), &mut sw);
    assert_eq!(g, g0);
    assert_eq!(v.phi, v.fit + lam.0 * v.f_alpha + lam.1 * v.f_beta);
    assert_eq!(v.fit, v0.fit);
    let dv = so.delta(&x, &d, lam, &mut sw);
    let v1 = so.eval(&x1, lam, None, &mut sw);
    assert!((dv.phi - (v1.phi - v.phi)).abs() <= 1e-12 * v.phi.abs().max(1.0));
}

#[test]
fn l1_variation_delta_is_the_difference_of_two_variations() {
    let so = kin(&format!("{L1}{AB}"));
    // dyadic entries, so that x + d and every difference are exact
    let dyadic = |seed: u64, scale: f64| -> Vec<f64> {
        point(&so, seed)
            .iter()
            .map(|v| (v * 1024.0).round() / 1024.0 * scale)
            .collect()
    };
    let (x, d) = (dyadic(11, 1.0), dyadic(13, 0.125));
    let x1: Vec<f64> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
    let (a0, b0) = so.variation(&x, (0.0, 0.0), None);
    let (a1, b1) = so.variation(&x1, (0.0, 0.0), None);
    let (da, db) = so.variation_delta(&x, &d);
    assert!(
        (da - (a1 - a0)).abs() <= 1e-14 * a0.max(a1),
        "{da} {}",
        a1 - a0
    );
    assert!(
        (db - (b1 - b0)).abs() <= 1e-14 * b0.max(b1),
        "{db} {}",
        b1 - b0
    );
}

#[test]
fn domain_for_adds_the_variation_rows_only_in_l1() {
    let lam = (0.7, 0.4);
    let l2 = kin(AB);
    let dom = l2.domain_for(lam);
    assert!(matches!(dom, Cow::Borrowed(_)));
    assert_eq!(*dom, *l2.domain());
    assert!(dom.tv().is_none());

    for extra in [L1.to_string(), format!("{L1}{AB}")] {
        let so = kin(&extra);
        let dom = so.domain_for(lam);
        let tv = dom.tv().expect("TV rows");
        assert_eq!(tv.t, so.n_times());
        let inv: Vec<f64> = so.dtau().iter().map(|d| 1.0 / d).collect();
        assert_eq!(tv.inv_dtau, inv);
        let (ra, rb) = rows(&so);
        let want: Vec<(usize, f64)> = ra
            .iter()
            .map(|&r| (r, lam.0))
            .chain(rb.iter().map(|&r| (r, lam.1)))
            .collect();
        assert_eq!(tv.rows, want);
        // the blocks are the plain domain's; no penalty, no rows
        assert_eq!(dom.blocks(), so.domain().blocks());
        assert!(so.domain_for((0.0, 0.0)).tv().is_none());
    }
}

/// Step 0 is the projection onto the blocks: no variation term, no call to the TV prox.
#[test]
fn l1_prox_at_step_zero_is_the_projection() {
    let so = kin(&format!("{L1}{AB}"));
    let mut sw = so.workspace();
    let v = point(&so, 17);
    let (mut a, mut b) = (vec![0.0; v.len()], vec![0.0; v.len()]);
    so.domain_for((0.7, 0.4)).prox(&v, 0.0, &mut a, &mut sw);
    so.domain().prox(&v, 0.0, &mut b, &mut sw);
    assert_eq!(a, b);
}

#[test]
fn l1_h_adds_the_weighted_variation() {
    let so = kin(&format!("{L1}{AB}"));
    let x = point(&so, 19);
    let lam = (0.7, 0.4);
    let (fa, fb) = so.variation(&x, lam, None);
    let want = so.domain().h(&x) + lam.0 * fa + lam.1 * fb;
    assert!((so.domain_for(lam).h(&x) - want).abs() <= 1e-12 * want);
}

#[test]
fn l1_solve_does_not_increase_phi_and_passes_the_prox_gradient_test() {
    let so = kin(&format!("{L1}{AB}"));
    let mut sw = so.workspace();
    let x0 = so.tile(&vec![0.25; so.objective().layer().n_params()]);
    let lam = (1e-2, 1e-2);
    let mut p = vec![0.0; x0.len()];
    so.prox(&x0, 0.0, &mut p, &mut sw);
    let before = so.eval(&p, lam, None, &mut sw).phi;
    let r = so.solve(&p, lam, &mut sw);
    assert!(r.phi <= before);
    let (pg, tol) = so.kkt(&r.x, lam, &mut sw);
    assert!(pg <= tol, "{pg:e} > {tol:e}");
}

/// TFOpt fixture, L1, 1-D front: no start ends on a failed line search at the iteration limit. Before the fix,
/// SPG's first line search failed at a point whose pg (≈4e-10) sat at the inexact prox's noise against a tolerance
/// of 2e-10, the shift step returned the same θ without an iteration, and the pair repeated until the limit
/// (10⁵ iterations, minutes a point).
#[test]
fn l1_tfopt_front_solves_do_not_repeat_a_run_that_cannot_move() {
    use ptmweight_core::config::TfoptConfig;
    use ptmweight_core::inputs::tfopt;
    use ptmweight_core::presets::tfopt_fit;
    use ptmweight_core::smooth::front::{front, FrontSettings};
    use ptmweight_core::smooth::spg::SpgStatus;
    use ptmweight_core::solve::solve_static;
    let dir = fixtures().join("tfopt/smooth_files");
    let text = "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
                value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n\
                weight_time_variation = \"l1\"\n";
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &dir).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so =
        SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    let s = FrontSettings::tfopt(&cfg);
    let f = front(&mut so, &best.x, best.kkt.passed, &s, None);
    let spun: Vec<(f64, usize)> = f
        .points
        .iter()
        .flat_map(|p| p.starts.iter().map(move |st| (p.lambda_hat_alpha, st)))
        .filter(|(_, st)| st.status == SpgStatus::LineSearch && st.iterations >= s.max_iter)
        .map(|(h, st)| (h, st.iterations))
        .collect();
    assert!(spun.is_empty(), "starts spun to the limit: {spun:?}");
}

/// TFOpt fixture, L1, λ̂_α = 1e-3 (the front's low end), from the polished static point: SPG alone took 23 220
/// iterations (a first-order method on the total variation near its fused structure). The fused-group Newton step
/// (`smooth::fused`) converges in a small fraction of that, to the same KKT test.
#[test]
fn l1_solve_at_the_low_end_converges_by_the_fused_newton_step() {
    use ptmweight_core::config::TfoptConfig;
    use ptmweight_core::inputs::tfopt;
    use ptmweight_core::presets::tfopt_fit;
    use ptmweight_core::smooth::scale::scales;
    use ptmweight_core::smooth::shift::refine_static;
    use ptmweight_core::smooth::spg::SpgStatus;
    use ptmweight_core::solve::solve_static;
    let dir = fixtures().join("tfopt/smooth_files");
    let text = "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
                value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n\
                weight_time_variation = \"l1\"\n";
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &dir).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let mut so =
        SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    let mut sw = so.workspace();
    let (xt, _) = refine_static(&so, &so.tile(&sol.selected().x), &mut sw);
    let th: Vec<f64> = (0..sol.selected().x.len())
        .map(|p| xt[so.index_at(p, 0)])
        .collect();
    let sc = scales(&so, &th);
    so.set_scales(sc);
    let lam = sc.lambda((1e-3, 0.0));
    let r = so.solve(&xt, lam, &mut sw);
    assert_eq!(r.status, SpgStatus::Converged);
    assert!(r.iterations <= 2000, "{} iterations", r.iterations);
    let (pg, tol) = so.kkt(&r.x, lam, &mut sw);
    assert!(pg <= tol, "{pg:e} > {tol:e}");
}

/// The TFOpt 2-D L1 fixture with the front's scales, and a start captured from its front (λ and x₀ as bits).
fn tfopt_2d_l1_start(
    file: &str,
) -> (
    SmoothObjective,
    ptmweight_core::smooth::objective::SmoothWorkspace,
    (f64, f64),
    Vec<f64>,
) {
    use ptmweight_core::config::TfoptConfig;
    use ptmweight_core::inputs::tfopt;
    use ptmweight_core::presets::tfopt_fit;
    use ptmweight_core::smooth::scale::scales;
    use ptmweight_core::smooth::shift::refine_static;
    use ptmweight_core::solve::solve_static;
    let text = "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
                value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n\
                weight_time_variation = \"l1\"\nweight_time_vary = \"alpha_beta\"\n";
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &fixtures().join("tfopt/smooth_files")).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let mut so =
        SmoothObjective::new(fit.objective.clone(), &fit.geometry, &cfg.weight_time).unwrap();
    let mut sw = so.workspace();
    // the front's scales: from the static point polished by refine_static
    let (xt, _) = refine_static(&so, &so.tile(&sol.selected().x), &mut sw);
    let th: Vec<f64> = (0..sol.selected().x.len())
        .map(|p| xt[so.index_at(p, 0)])
        .collect();
    so.set_scales(scales(&so, &th));
    let text = std::fs::read_to_string(fixtures().join(file)).unwrap();
    let mut lines = text.lines().filter(|l| !l.starts_with('#'));
    let bits = |s: &str| f64::from_bits(u64::from_str_radix(s, 16).unwrap());
    let lam: Vec<f64> = lines.next().unwrap().split(' ').map(bits).collect();
    let x0: Vec<f64> = lines.next().unwrap().split(',').map(bits).collect();
    (so, sw, (lam[0], lam[1]), x0)
}

/// R111: a start of the TFOpt 2-D L1 front (λ̂ = (0.001, 1.0), start 4) whose SPG run reaches pg 3.8e-10 against
/// 1.1e-10 in about 270 iterations and then cannot move: SPG's predicted decrease (about 1e-14) is below the rounding
/// of its prox at that step, and the fused Newton step's Armijo test cannot see a decrease of that size either. The
/// full Newton step reaches pg ≈ 1e-12 with Φ higher by 3e-12 relative. Before R111 the start ran to SPG_MAXITER
/// (100 000 iterations, about an hour); with the step accepted on its pg (Φ within `SELECT_REL`) it converges.
#[test]
fn l1_stalled_start_converges_by_the_newton_step_on_its_pg() {
    use ptmweight_core::smooth::front::SELECT_REL;
    use ptmweight_core::smooth::shift::solve_phi;
    use ptmweight_core::smooth::spg::SpgStatus;
    let (so, mut sw, lam, x0) = tfopt_2d_l1_start("tfopt/l1_stall_start.txt");
    let r = solve_phi(&so, &x0, lam, 3000, None, &mut sw);
    assert_eq!(
        r.status,
        SpgStatus::Converged,
        "{} iterations, pg {:e}",
        r.iterations,
        r.pg
    );
    let (pg, tol) = so.kkt(&r.x, lam, &mut sw);
    assert!(pg <= tol, "{pg:e} > {tol:e}");
    // the minimum the stalled run sat at (Φ = 0.20173873083356), to within SELECT_REL
    let phi = so.eval(&r.x, lam, None, &mut sw).phi;
    assert!(
        (phi - 0.201_738_730_833_56).abs() <= SELECT_REL * phi,
        "Φ {phi}"
    );
}

/// R112: a start of the same front (λ = (7.05e-3, 8.0e-3), start 3) where, from about its 20th round, neither the
/// SPG run nor the Newton step moves x by a bit (pg 9.447e-11 against 9.444e-11): every later round repeats it. It
/// ran to SPG_MAXITER; the solve now ends after `L1_STILL_ROUNDS` such rounds with SPG's verdict at x.
#[test]
fn l1_solve_ends_when_no_round_moves_x() {
    use ptmweight_core::smooth::shift::{solve_phi, L1_SPG_CHUNK, L1_STILL_ROUNDS};
    use ptmweight_core::smooth::spg::SpgStatus;
    let (so, mut sw, lam, x0) = tfopt_2d_l1_start("tfopt/l1_still_start.txt");
    let r = solve_phi(&so, &x0, lam, 3000, None, &mut sw);
    let (pg, tol) = so.kkt(&r.x, lam, &mut sw);
    assert!(pg > tol, "converged: {pg:e} <= {tol:e}");
    assert_ne!(r.status, SpgStatus::Converged);
    assert!(
        r.iterations <= 40 * (L1_SPG_CHUNK + 1) + L1_STILL_ROUNDS * (L1_SPG_CHUNK + 1),
        "{} iterations",
        r.iterations
    );
}

/// R113: the prox of the L1 domain by groups (blocks pinned or uncoupled, pairs exactly by `tv1d`, the rest by
/// Chambolle–Pock) equals the joint Chambolle–Pock prox over all rows, run to 1e-13, on the TFOpt 2-D fixture's
/// domain (one pinned row, three β pairs, two α triples with c|θ|), at steps from 1e-3 to 2e4.
#[test]
fn l1_prox_by_groups_equals_the_joint_prox() {
    use ptmweight_core::rng::SplitMix;
    use ptmweight_core::smooth::project::{prox_project_with, Scratch};
    use ptmweight_core::smooth::tv::{prox_tv, TvState};
    let (so, mut sw, lam, x0) = tfopt_2d_l1_start("tfopt/l1_stall_start.txt");
    let mut worst = 0.0f64;
    for (case, lam) in [lam, (7.05e-3, 8.0e-3), (1e-4, 1e-1)]
        .into_iter()
        .enumerate()
    {
        let dom = so.domain_for(lam);
        let tv = dom.tv().unwrap().clone();
        let primal = |z: &[f64], s: f64, y: &mut [f64]| {
            let mut scratch = Scratch::default();
            for b in dom.blocks() {
                let v: Vec<f64> = b.idx.iter().map(|&i| z[i]).collect();
                let mut x = vec![0.0; v.len()];
                prox_project_with(&v, b.lo, b.hi, s * b.c, &mut x, &mut scratch);
                for (&i, &xi) in b.idx.iter().zip(&x) {
                    y[i] = xi;
                }
            }
        };
        let hval = |x: &[f64]| {
            dom.blocks()
                .iter()
                .map(|b| b.c * b.idx.iter().map(|&i| x[i].abs()).sum::<f64>())
                .sum::<f64>()
        };
        for k in 0..12u64 {
            let mut r = SplitMix::new(k, [12, case as u64, 0, 0]);
            let step = 10f64.powf(r.range(-3.0, 4.3));
            let v: Vec<f64> = x0
                .iter()
                .map(|&x| x + step * 1e-3 * r.range(-1.0, 1.0))
                .collect();
            let mut got = vec![0.0; v.len()];
            dom.prox(&v, step, &mut got, &mut sw);
            let mut want = vec![0.0; v.len()];
            prox_tv(
                &v,
                step,
                &tv,
                step,
                &primal,
                &hval,
                1e-13,
                2_000_000,
                &mut TvState::default(),
                &mut want,
            );
            let err = got
                .iter()
                .zip(&want)
                .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
            worst = worst.max(err / step.max(1.0));
            assert!(
                err <= 1e-9 * step.max(1.0),
                "λ {lam:?}, step {step:e}: {err:e}"
            );
        }
    }
    println!("worst |Δ|/max(1, step): {worst:e}");
}
