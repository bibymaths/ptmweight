//! Gate A14 (ACCEPTANCE, amendment 6): the smooth front is scale-free. On the smooth fixtures of both presets,
//! defaults and `vary = "alpha_beta"`: (i) minutes → hours, (ii) the time design ×3, (iii) the observed data ×10
//! (TFOpt loss 0 and KinOpt base, `prediction_transform = "none"`) give the same front: the same number of points,
//! every point's λ̂, u and v within 1e-6 absolute, and α(t), β(t) within 1e-6 absolute; (iv) a layer with no
//! time-varying direction gives the static point alone with its Warning. Writes gates/results/a14_scale_free.json.
//!
//! The selection rule (cv / knee, task 9d) is not built yet, so (i)–(iii) compare Θ = (α(t), β(t)) at every point
//! of the front, which includes whichever point is selected.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use ptmweight_core::config::{KinoptConfig, TfoptConfig};
use ptmweight_core::inputs::{kinopt, tfopt};
use ptmweight_core::presets::{kinopt_fit, tfopt_fit, StaticFit};
use ptmweight_core::smooth::front::{front, Front, FrontSettings};
use ptmweight_core::smooth::objective::SmoothObjective;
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

fn smooth(
    fit: StaticFit,
    wt: &ptmweight_core::config::WeightTimeConfig,
    s: FrontSettings,
) -> Front {
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let best = sol.selected();
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt).unwrap();
    front(&mut so, &best.x, best.kkt.passed, &s)
}

fn kinopt_front(extra: &str, v: Variant, tag: &str) -> Front {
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

fn tfopt_front(extra: &str, v: Variant, tag: &str) -> Front {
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

/// The comparison of two fronts: (same count, max |Δλ̂|, max |Δu|, max |Δv|, max |ΔΘ|).
fn compare(a: &Front, b: &Front) -> serde_json::Value {
    let same = a.points.len() == b.points.len();
    let (mut dl, mut du, mut dv, mut dt) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    // the points over the tolerance, with their λ̂ and whether both runs passed the KKT test there
    let mut over = Vec::new();
    if same {
        for (p, q) in a.points.iter().zip(&b.points) {
            let pl = diff(p.lambda_hat_alpha, q.lambda_hat_alpha)
                .max(diff(p.lambda_hat_beta, q.lambda_hat_beta));
            let pu = diff(p.u, q.u);
            let pv = diff(p.v_alpha, q.v_alpha).max(diff(p.v_beta, q.v_beta));
            let pt = p
                .theta
                .iter()
                .zip(&q.theta)
                .fold(0.0f64, |m, (x, y)| m.max(diff(*x, *y)));
            (dl, du, dv, dt) = (dl.max(pl), du.max(pu), dv.max(pv), dt.max(pt));
            if pl.max(pu).max(pv).max(pt) > TOL {
                over.push(serde_json::json!({
                    "lambda_hat": [p.lambda_hat_alpha, p.lambda_hat_beta], "source": p.source.as_str(),
                    "d_u": pu, "d_v": pv, "d_theta": pt, "kkt_passed": [p.kkt_passed, q.kkt_passed],
                }));
            }
        }
    }
    let pass = same && dl <= TOL && du <= TOL && dv <= TOL && dt <= TOL;
    let not_kkt = over
        .iter()
        .filter(|o| {
            o["kkt_passed"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| !v.as_bool().unwrap())
        })
        .count();
    serde_json::json!({
        "points": [a.points.len(), b.points.len()], "same_number_of_points": same,
        "max_abs_lambda_hat": dl, "max_abs_u": du, "max_abs_v": dv, "max_abs_theta": dt,
        "points_over_tol": over.len(), "over_tol_without_kkt_pass": not_kkt, "over_tol": over, "pass": pass,
    })
}

#[test]
fn gate_a14() {
    let mut rows = Vec::new();
    let mut fails = Vec::new();
    let mut bases: std::collections::HashMap<String, Front> = Default::default();
    type Build = fn(&str, Variant, &str) -> Front;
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
                "{} {} [{}]: over tol {} (no KKT pass {}), max |Δθ| {:e}",
                r["preset"],
                r["variant"],
                settings.replace('\n', " "),
                r["points_over_tol"],
                r["over_tol_without_kkt_pass"],
                r["max_abs_theta"].as_f64().unwrap()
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
    let f = smooth(fit, &cfg.weight_time, FrontSettings::kinopt(&cfg));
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
        "rule": "same number of points; every point's lambda_hat, u, v within 1e-6 absolute; theta (alpha(t), \
                 beta(t)) within 1e-6 absolute at every point (selection not built yet); a layer with no \
                 time-varying direction gives the static point alone with its Warning",
        "cases": rows, "failures": fails,
    });
    let path = format!(
        "{}/../../gates/results/a14_scale_free.json",
        env!("CARGO_MANIFEST_DIR")
    );
    std::fs::write(path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
    assert!(fails.is_empty(), "A14 fails: {fails:?}");
}
