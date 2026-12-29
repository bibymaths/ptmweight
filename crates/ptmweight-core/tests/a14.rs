//! Gate A14 (ACCEPTANCE, amendments 6, 7 and 8): the smooth front is scale-free. On the smooth fixtures of both
//! presets, defaults and `vary = "alpha_beta"`: (i) minutes → hours, (ii) the time design ×3, (iii) the observed data
//! ×10 (TFOpt loss 0 and KinOpt base, `prediction_transform = "none"`) give the same front: the same number of
//! points, every point's λ̂ within 1e-6 absolute, u and v within the point's solver-determined tolerance (amendment 8:
//! max(1e-6, tol(run 1) + tol(run 2)), `tolerances`) at every point that passes A9 (the KKT test and, where
//! polished, the multiplier check) in both runs, and the selected point's α(t) and β(t) within 1e-6 absolute; (iv) a
//! layer with no time-varying direction gives the static point alone with its Warning. Writes
//! gates/results/a14_scale_free.json.
//!
//! The selection rule (cv / knee, task 9d) is not built yet: the α(t), β(t) part is `not run` (amendment 7). Points
//! failing A9 in either run are reported with their differences, not compared.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, polish, Front, FrontPoint, FrontSettings};
use ptmweight_core::smooth::newton::{free_set, sensitivity};
use ptmweight_core::smooth::objective::{SmoothObjective, Vary};
use ptmweight_core::solve::solve_static;

const TOL: f64 = 1e-6;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

/// How a variant rewrites the time columns and the values of the input tables.
#[derive(Clone, Copy)]
struct Variant {
    name: &'static str,
    /// Time labels: t ↦ t·time_factor, in `time_unit`.
    time_factor: f64,
    time_unit: &'static str,
    value_factor: f64,
}

const BASE: Variant = Variant {
    name: "base",
    time_factor: 1.0,
    time_unit: "min",
    value_factor: 1.0,
};
const VARIANTS: [Variant; 3] = [
    Variant {
        name: "minutes to hours",
        time_factor: 1.0 / 60.0,
        time_unit: "h",
        value_factor: 1.0,
    },
    Variant {
        name: "time design x3",
        time_factor: 3.0,
        time_unit: "min",
        value_factor: 1.0,
    },
    Variant {
        name: "data x10",
        time_factor: 1.0,
        time_unit: "min",
        value_factor: 10.0,
    },
];

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let p = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &p);
        } else {
            std::fs::copy(e.path(), p).unwrap();
        }
    }
}

/// A CSV with `lead` identifier columns: time labels ×tf, values ×vf.
fn rewrite_csv(path: &Path, lead: usize, v: Variant) {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = String::new();
    for (r, line) in text.lines().enumerate() {
        let cells: Vec<String> = line
            .split(',')
            .enumerate()
            .map(|(c, x)| {
                if c < lead || x.is_empty() {
                    x.to_string()
                } else if r == 0 {
                    format!("{}", x.parse::<f64>().unwrap() * v.time_factor)
                } else {
                    format!("{}", x.parse::<f64>().unwrap() * v.value_factor)
                }
            })
            .collect();
        out += &cells.join(",");
        out += "\n";
    }
    std::fs::write(path, out).unwrap();
}

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-a14-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

/// A front and each point's A9 verdict (the KKT test and, where polished, the multiplier check; λ = ∞: the static
/// KKT verdict).
struct Run {
    front: Front,
    a9: Vec<bool>,
    /// Per point: the amendment 8 tolerances [u, v_α, v_β] and whether its curvature is certified.
    tol: Vec<([f64; 3], bool)>,
}

/// Amendment 8 (R88): a point's own first-order tolerances on u, v_α, v_β. ρ = max(SPG_PG_TOL·max(S, ‖∇Φ‖∞),
/// PG_FLOOR); w_c = H⁻¹P_N∇F_c on the refinement's free set (`sensitivity`); δ_c = ρ‖w_c‖₁ per live component,
/// δ_fit = ρΣ_c λ_c‖w_c‖₁; tol_u = δ_fit/(F_static − F_free), tol_v_c = δ_c/F_c,free (1-D: the one component's δ for
/// v_α and v_β). Not certified (CG meets pᵀHp ≤ 0 or does not reach PN_CG_TOL): no allowance, [0; 3]. λ = ∞: [0; 3].
fn tolerances(so: &SmoothObjective, f: &Front, p: &FrontPoint) -> ([f64; 3], bool) {
    let lam = (p.lambda_alpha, p.lambda_beta);
    if !lam.0.is_finite() {
        return ([0.0; 3], true);
    }
    let mut sw = so.workspace();
    let (free, _) = free_set(so, &p.theta, lam, &mut sw);
    let rho = so
        .kkt(&p.theta, lam, &mut sw)
        .1
        .max(so.pg_floor(&p.theta, lam));
    let live = so.live(&p.theta);
    let lam_c = p.lam_comp(so);
    let n = p.theta.len();
    let mut delta = vec![0.0; so.n_comp()];
    for c in 0..so.n_comp() {
        if !live[c] {
            continue;
        }
        let wt = match (so.vary(), c) {
            (Vary::Alpha, _) => (1.0, 1.0),
            (_, 0) => (1.0, 0.0),
            _ => (0.0, 1.0),
        };
        let mut g = vec![0.0; n];
        so.variation(&p.theta, wt, Some(&mut g));
        match sensitivity(so, &p.theta, lam, &free, &g, &mut sw) {
            Some(w) => delta[c] = rho * w.iter().map(|v| v.abs()).sum::<f64>(),
            None => return ([0.0; 3], false),
        }
    }
    let d_fit: f64 = delta.iter().zip(&lam_c).map(|(d, l)| d * l).sum();
    let r = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
    let (d_a, d_b) = if delta.len() == 1 {
        (delta[0], delta[0])
    } else {
        (delta[0], delta[1])
    };
    (
        [
            r(d_fit, f.f_static - f.free.0),
            r(d_a, f.free.1),
            r(d_b, f.free.2),
        ],
        true,
    )
}

fn smooth(fit: StaticFit, wt: &ptmweight_core::config::WeightTimeConfig, s: FrontSettings) -> Run {
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt).unwrap();
    let front = front(&mut so, &best.x, best.kkt.passed, &s, None);
    let a9 = front
        .points
        .iter()
        .enumerate()
        .map(|(i, p)| {
            p.kkt_status.passed() && (i == 0 || polish(&so, p, &s).is_none_or(|q| q.passed))
        })
        .collect();
    let tol = front
        .points
        .iter()
        .map(|p| tolerances(&so, &front, p))
        .collect();
    Run { front, a9, tol }
}

fn kinopt_front(extra: &str, v: Variant, tag: &str) -> Run {
    let dir = temp(&format!("kin-{tag}"));
    copy_dir(&fixtures().join("kinopt/smooth_files"), &dir);
    rewrite_csv(&dir.join("input1.csv"), 1, v);
    let text = format!(
        "time_unit = \"{}\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}",
        v.time_unit
    );
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &dir).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::kinopt(&cfg));
    std::fs::remove_dir_all(&dir).unwrap();
    f
}

fn tfopt_front(extra: &str, v: Variant, tag: &str) -> Run {
    let dir = temp(&format!("tf-{tag}"));
    copy_dir(&fixtures().join("tfopt/smooth_files"), &dir);
    rewrite_csv(&dir.join("input1.csv"), 3, v);
    rewrite_csv(&dir.join("input3.csv"), 2, v);
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"{}\"\n\
         value_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n{extra}",
        v.time_unit
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = tfopt::read_files(&cfg, &dir).unwrap();
    let fit = tfopt_fit(&cfg, inputs.layer).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::tfopt(&cfg));
    std::fs::remove_dir_all(&dir).unwrap();
    f
}

/// |a − b|, 0 where both are the same infinity.
fn diff(a: f64, b: f64) -> f64 {
    if a == b {
        0.0
    } else {
        (a - b).abs()
    }
}

/// The comparison of two fronts (amendment 7): the same count; max |Δλ̂| over every point; max |Δu|, |Δv| over the
/// points passing A9 in both runs; the points failing A9 in either run, with their differences (reported, not
/// compared); α(t), β(t) at the selected point: not run (no selection yet).
fn compare(a: &Run, b: &Run) -> serde_json::Value {
    let (fa, fb) = (&a.front, &b.front);
    let same = fa.points.len() == fb.points.len();
    let (mut dl, mut du, mut dv) = (0.0f64, 0.0f64, 0.0f64);
    let (mut compared, mut over, mut not_a9) = (0usize, Vec::new(), Vec::new());
    let (mut over_uv, mut uncertified) = (0usize, 0usize);
    if same {
        for (k, (p, q)) in fa.points.iter().zip(&fb.points).enumerate() {
            let pl = diff(p.lambda_hat_alpha, q.lambda_hat_alpha)
                .max(diff(p.lambda_hat_beta, q.lambda_hat_beta));
            let pu = diff(p.u, q.u);
            let pva = diff(p.v_alpha, q.v_alpha);
            let pvb = diff(p.v_beta, q.v_beta);
            let pv = pva.max(pvb);
            // amendment 8: max(1e-6, tol(run 1) + tol(run 2))
            let (ta, tb) = (a.tol[k], b.tol[k]);
            let t: Vec<f64> = (0..3).map(|j| TOL.max(ta.0[j] + tb.0[j])).collect();
            let within_uv = pu <= t[0] && pva <= t[1] && pvb <= t[2];
            let pt = p
                .theta
                .iter()
                .zip(&q.theta)
                .fold(0.0f64, |m, (x, y)| m.max(diff(*x, *y)));
            dl = dl.max(pl);
            let row = serde_json::json!({
                "lambda_hat": [p.lambda_hat_alpha, p.lambda_hat_beta], "source": p.source.as_str(),
                "d_lambda_hat": pl, "d_u": pu, "d_v_alpha": pva, "d_v_beta": pvb, "d_theta_info": pt,
                "tol_u_v": t, "tol_runs": [ta.0, tb.0], "curvature_certified": [ta.1, tb.1],
                "a9_passed": [a.a9[k], b.a9[k]],
            });
            if !(ta.1 && tb.1) {
                uncertified += 1;
            }
            if a.a9[k] && b.a9[k] {
                compared += 1;
                (du, dv) = (du.max(pu), dv.max(pv));
                if pl > TOL || !within_uv {
                    over_uv += usize::from(!within_uv);
                    over.push(row);
                }
            } else {
                not_a9.push(row);
            }
        }
    }
    let pass = same && dl <= TOL && over_uv == 0;
    serde_json::json!({
        "points": [fa.points.len(), fb.points.len()], "same_number_of_points": same,
        "max_abs_lambda_hat": dl, "points_compared_u_v": compared, "max_abs_u": du, "max_abs_v": dv,
        "points_over_tol": over.len(), "points_over_tol_u_v": over_uv,
        "points_curvature_not_certified": uncertified, "over_tol": over,
        "points_failing_a9_reported": not_a9.len(), "failing_a9": not_a9,
        "selected_point_theta": "not run (selection, task 9d)", "pass": pass,
    })
}

#[test]
fn gate_a14() {
    let mut rows = Vec::new();
    let mut fails = Vec::new();
    let mut bases: std::collections::HashMap<String, Run> = Default::default();
    type Build = fn(&str, Variant, &str) -> Run;
    let cases: [(&str, &str, Build, &str); 4] = [
        ("kinopt", "", kinopt_front, "loss_type = \"base\""),
        (
            "kinopt",
            "weight_time_vary = \"alpha_beta\"",
            kinopt_front,
            "loss_type = \"base\"",
        ),
        (
            "tfopt",
            "",
            tfopt_front,
            "loss_type = 0\nprediction_transform = \"none\"",
        ),
        (
            "tfopt",
            "weight_time_vary = \"alpha_beta\"",
            tfopt_front,
            "loss_type = 0\nprediction_transform = \"none\"",
        ),
    ];
    for (k, (preset, extra, build, exact)) in cases.into_iter().enumerate() {
        for v in VARIANTS {
            // (iii) on the settings where F scales exactly by 100
            let settings = if v.value_factor != 1.0 {
                format!("{extra}\n{exact}")
            } else {
                extra.to_string()
            };
            let clock = std::time::Instant::now();
            let a = bases
                .entry(format!("{preset} {settings}"))
                .or_insert_with(|| build(&settings, BASE, &format!("{k}-a")));
            let b = build(&settings, v, &format!("{k}-b"));
            let mut r = compare(a, &b);
            r["preset"] = preset.into();
            r["settings"] = settings.clone().into();
            r["variant"] = v.name.into();
            r["wall_s_info"] = clock.elapsed().as_secs_f64().into();
            if !r["pass"].as_bool().unwrap() {
                fails.push(format!("{preset} [{settings}] {}", v.name));
            }
            eprintln!(
                "{} {} [{}]: points {}, compared {}, over tol {}, failing A9 {}, max |Δλ̂| {:e}, |Δu| {:e}, |Δv| {:e}",
                r["preset"],
                r["variant"],
                settings.replace('\n', " "),
                r["points"],
                r["points_compared_u_v"],
                r["points_over_tol"],
                r["points_failing_a9_reported"],
                r["max_abs_lambda_hat"].as_f64().unwrap(),
                r["max_abs_u"].as_f64().unwrap(),
                r["max_abs_v"].as_f64().unwrap()
            );
            rows.push(r);
        }
    }
    // (iv): one kinase per site and no baseline: no α can vary over t
    let dir = temp("kin-none");
    copy_dir(&fixtures().join("kinopt/smooth_files"), &dir);
    let edges = "source_id,target_id,edge_type,sign,score,evidence_class,source_db,licence\n\
                 P0ZZK1,Q0ZZS1-S-10-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK1,Q0ZZS2-Y-20-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK3,Q0ZZS1-T-11-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n\
                 P0ZZK2,P0ZZK1-S-5-phospho,enzyme->site,1,1.0,curated,inv,CC0-1.0\n";
    std::fs::write(dir.join("network/edges.csv"), edges).unwrap();
    let m = std::fs::read_to_string(dir.join("network/manifest.json")).unwrap();
    std::fs::write(
        dir.join("network/manifest.json"),
        m.replace("\"edges\": 9", "\"edges\": 4"),
    )
    .unwrap();
    let text = "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 8\nweight_time_mode = \"smooth\"\n";
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = kinopt::read_files(&cfg, &dir).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer, inputs.alpha_prior.as_deref()).unwrap();
    let f = smooth(fit, &cfg.weight_time, FrontSettings::kinopt(&cfg)).front;
    std::fs::remove_dir_all(&dir).unwrap();
    let ok4 = f.points.len() == 1 && f.warnings.iter().any(|w| w.code == "smooth_static_only");
    if !ok4 {
        fails.push("no time-varying direction".into());
    }
    let row4 = serde_json::json!({
        "preset": "kinopt", "variant": "no time-varying direction (one kinase per site, no baseline)",
        "points": f.points.len(), "directions": f.scales.directions,
        "warnings": f.warnings.iter().map(|w| w.message.clone()).collect::<Vec<_>>(), "pass": ok4,
    });
    eprintln!("{row4}");
    rows.push(row4);
    let out = serde_json::json!({
        "gate": "A14", "status": if fails.is_empty() { "pass" } else { "fail" },
        "cpu": std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| s.lines()
            .find(|l| l.starts_with("model name")).map(|l| l[l.find(':').unwrap() + 2..].to_string())),
        "rule": "amendments 7, 8: same number of points; every point's lambda_hat within 1e-6 absolute; u, v within \
                 max(1e-6, tol(run 1) + tol(run 2)) at every point passing A9 in both runs (others reported), tol \
                 the point's first-order tolerance of amendment 8 (rho ||w_c||_1, w_c = H^-1 P_N grad F_c, rho = \
                 max(SPG_PG_TOL, PG_FLOOR); 0 where the curvature is not certified); the selected point's \
                 alpha(t), beta(t) within 1e-6 absolute: not run until selection (task 9d); a layer with no \
                 time-varying direction gives the static point alone with its Warning",
        "selected_point_theta": "not run",
        "cases": rows, "failures": fails,
    });
    let path = format!(
        "{}/../../gates/results/a14_scale_free.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::write(path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert!(fails.is_empty(), "A14 fails: {fails:?}");
}
