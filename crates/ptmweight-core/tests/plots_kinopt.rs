//! KinOpt's figures (`plots::kinopt`): one golden SVG per kind on invented sheets, every format twice gives the
//! same bytes, and `write_results` writes KinOpt's file set for the invented fixture.
#![cfg(feature = "plots")]
#![cfg(not(target_arch = "wasm32"))]
mod golden;
use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::plots::common::StartRow;
use ptmweight_core::plots::kinopt::stats::norm_ppf;
use ptmweight_core::plots::kinopt::{goodness_of_fit_band, kinopt_plots, pca_groups, Sheets};
use ptmweight_core::plots::PlotFormat;

fn cfg(extra: &str) -> KinoptConfig {
    let text = format!("time_unit = \"min\"\nvalue_type = \"linear_fc\"\nn_starts = 4\n{extra}");
    KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

/// Two proteins (three sites), two kinases, one of them with a protein series (β psite missing).
fn sheets() -> Sheets {
    let times = vec![0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 30.0];
    let curve = |a: f64, b: f64| -> Vec<f64> {
        times
            .iter()
            .enumerate()
            .map(|(i, t)| 1.0 + a * (t / 10.0) + b * ((i as f64) * 1.3).sin())
            .collect()
    };
    let observed = vec![curve(0.8, 0.10), curve(-0.3, 0.20), curve(0.2, 0.05)];
    let estimated = vec![curve(0.7, 0.0), curve(-0.2, 0.0), curve(0.25, 0.02)];
    let residuals = observed
        .iter()
        .zip(&estimated)
        .map(|(o, e)| o.iter().zip(e).map(|(a, b)| a - b).collect())
        .collect();
    Sheets {
        times: times.clone(),
        gene: s(&["GA", "GA", "GB"]),
        psite: s(&["S_1", "T_5", "Y_9"]),
        observed,
        estimated,
        residuals,
        a_gene: s(&["GA", "GA", "GA", "GB"]),
        a_psite: s(&["S_1", "S_1", "T_5", "Y_9"]),
        a_kinase: s(&["K1", "K2", "K1", "K2"]),
        alpha: vec![0.6, 0.4, 1.0, 1.0],
        b_kinase: s(&["K1", "K1", "K2", "K2", "K2"]),
        b_psite: vec![
            None,
            Some("S_3".into()),
            None,
            Some("T_2".into()),
            Some("Y_7".into()),
        ],
        beta: vec![0.8, 0.2, 1.5, -0.7, 0.2],
        starts: (0..6)
            .map(|k| StartRow {
                rank: k + 1,
                fun: 0.5 + 0.1 * (k * k) as f64,
                runtime_s: 0.01 * (k + 1) as f64,
                success: true,
                constr_violation: 0.0,
            })
            .collect(),
    }
}

/// `GA/GA_fit_.svg` → `fit`, `General/PCA_GA.svg` → `PCA`.
fn kind(path: &str) -> String {
    let base = path.rsplit('/').next().unwrap().trim_end_matches(".svg");
    let base = base
        .strip_prefix("GA_")
        .or(base.strip_prefix("GB_"))
        .unwrap_or(base);
    if base.starts_with("PCA_") {
        return "PCA".into();
    }
    base.trim_end_matches('_').to_string()
}

#[test]
fn one_golden_per_kind() {
    let set = kinopt_plots(&cfg(""), &sheets(), &[PlotFormat::Svg]).unwrap();
    let mut seen = Vec::new();
    for (path, svg) in &set.files {
        let k = kind(path);
        if seen.contains(&k) {
            continue;
        }
        // the shared multistart plot has its golden in plots_common
        if k != "multistart_fun_vs_rank_runtime" {
            golden::check(&format!("kinopt_{k}"), svg);
        }
        seen.push(k);
    }
    assert_eq!(
        seen,
        [
            "multistart_fun_vs_rank_runtime",
            "fit",
            "cumulative_residuals",
            "autocorrelation_residuals",
            "histogram_residuals",
            "qqplot_residuals",
            "constraint_residuals",
            "observed_range",
            "Goodness_of_Fit",
            "kld",
            "PCA",
            "distribution_parameters",
            "boxplot_parameters",
            "cdf_parameters",
            "violin_parameters",
            "time_residuals",
            "variance_residuals",
            "error_trends",
            "residual_profiles",
        ]
    );
}

#[test]
fn paths_follow_kinopt_gating_and_report() {
    let names = |extra: &str| -> Vec<String> {
        kinopt_plots(&cfg(extra), &sheets(), &[PlotFormat::Svg])
            .unwrap()
            .files
            .into_iter()
            .map(|f| f.0)
            .collect()
    };
    let all = names("");
    assert_eq!(all.len(), 1 + 2 * 5 + 2 + 2 + 4 + 8);
    assert!(all.contains(&"GA/GA_fit_.svg".to_string()));
    assert!(all.contains(&"General/PCA_K1.svg".to_string()));
    let groups: Vec<String> = pca_groups(&sheets()).into_iter().map(|g| g.0).collect();
    assert_eq!(groups, ["GA", "GB", "K1", "K2"]);
    assert!(names("report = false").contains(&"GA_fit_.svg".to_string()));
    assert_eq!(
        names("plots = false\nfit_analysis = false"),
        [
            "General/constraint_residuals.svg",
            "General/observed_range.svg"
        ]
    );
}

#[test]
fn every_format_twice_gives_the_same_bytes() {
    let all = [PlotFormat::Pdf, PlotFormat::Svg, PlotFormat::Png];
    let a = kinopt_plots(&cfg(""), &sheets(), &all).unwrap();
    let b = kinopt_plots(&cfg(""), &sheets(), &all).unwrap();
    assert_eq!(a.files.len(), 3 * 27);
    for (x, y) in a.files.iter().zip(&b.files) {
        assert_eq!(x.0, y.0);
        assert!(x.1 == y.1, "{} differs between two runs", x.0);
    }
    for (p, bytes) in &a.files {
        let magic: &[u8] = match p.rsplit('.').next().unwrap() {
            "pdf" => b"%PDF",
            "png" => b"\x89PNG",
            _ => b"<svg",
        };
        assert!(bytes.starts_with(magic), "{p}");
    }
}

#[test]
#[allow(clippy::excessive_precision)] // scipy's printed values, verbatim
fn norm_ppf_matches_scipy() {
    // scipy.stats.norm.ppf
    for (p, want) in [
        (0.985, 2.170090377584560),
        (0.975, 1.959963984540054),
        (1.0 / 6.0, -0.967421566101701),
    ] {
        let got = norm_ppf(p);
        assert!(
            (got - want).abs() <= 1e-14 * want.abs(),
            "{p}: {got} vs {want}"
        );
    }
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kinopt/files")
}

#[test]
fn write_results_writes_the_figures() {
    use ptmweight_core::inputs::kinopt::read_files;
    use ptmweight_core::presets::kinopt_fit;
    use ptmweight_core::solve::solve_static;
    let cfg = cfg("");
    let inputs = read_files(&cfg, &fixture()).unwrap();
    let fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let dir = std::env::temp_dir().join(format!("ptmweight-plots-kinopt-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    ptmweight_core::out::kinopt::write_results(
        &dir,
        &cfg,
        &inputs,
        &fit,
        &sol,
        None,
        &ptmweight_core::out::WriteOptions::at("2026-12-28T00:00:00Z"),
    )
    .unwrap();
    let report = ptmweight_core::out::kinopt::kinopt_report(
        &cfg,
        &inputs,
        &fit,
        &sol,
        &ptmweight_core::out::kinopt::RunMeta {
            created_utc: "2026-12-28T00:00:00Z".into(),
            results_dir: None,
        },
    );
    let sh = Sheets::from_report(&report, &inputs.layer.times).unwrap();
    let mut genes = sh.gene.clone();
    genes.dedup();
    let mut want: Vec<String> = vec!["General/multistart_fun_vs_rank_runtime".into()];
    for g in &genes {
        for k in [
            "fit_",
            "cumulative_residuals_",
            "autocorrelation_residuals_",
            "histogram_residuals_",
            "qqplot_residuals_",
        ] {
            want.push(format!("{g}/{g}_{k}"));
        }
    }
    for k in [
        "constraint_residuals",
        "observed_range",
        "Goodness_of_Fit",
        "kld",
    ] {
        want.push(format!("General/{k}"));
    }
    for (g, _) in pca_groups(&sh) {
        want.push(format!("General/PCA_{g}"));
    }
    for k in [
        "distribution_parameters",
        "boxplot_parameters",
        "cdf_parameters",
        "violin_parameters",
        "time_residuals",
        "variance_residuals",
        "error_trends",
        "residual_profiles",
    ] {
        want.push(format!("General/{k}"));
    }
    let mut want: Vec<String> = want
        .iter()
        .flat_map(|w| [format!("{w}.pdf"), format!("{w}.svg")])
        .collect();
    want.sort();
    let mut got = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("svg" | "pdf" | "png")
            ) {
                got.push(
                    p.strip_prefix(&dir)
                        .unwrap()
                        .to_string_lossy()
                        .replace('\\', "/"),
                );
            }
        }
    }
    got.sort();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(got, want);
}

/// A protein-series β (no psite) is a parameter like any other: labelled `β_<kinase>`, in its kinase's group
/// (KinOpt loses it, its label being NaN in pandas: corrected, R32).
#[test]
fn protein_series_beta_is_in_its_kinase_group() {
    let groups = pca_groups(&sheets());
    let labels = |g: &str| -> Vec<String> {
        groups
            .iter()
            .find(|x| x.0 == g)
            .unwrap()
            .1
            .iter()
            .map(|r| r.label.clone())
            .collect()
    };
    assert_eq!(labels("K1"), ["β_K1", "β_K1_S_3"]);
    assert_eq!(labels("K2"), ["β_K2", "β_K2_T_2", "β_K2_Y_7"]);
}

/// The 95 % band is 1.96 × the sample standard deviation of fitted − observed (KinOpt uses the spread of the
/// observed values, which says nothing about the fit: corrected, R32).
#[test]
fn goodness_of_fit_band_is_from_the_residuals() {
    let d = sheets();
    let r: Vec<f64> = (0..d.gene.len())
        .flat_map(|i| (0..d.times.len()).map(move |j| (i, j)))
        .map(|(i, j)| d.estimated[i][j] - d.observed[i][j])
        .collect();
    let n = r.len() as f64;
    let m = r.iter().sum::<f64>() / n;
    let sd = (r.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (n - 1.0)).sqrt();
    let band = goodness_of_fit_band(&d);
    assert!(
        (band - 1.96 * sd).abs() <= 1e-12 * band,
        "{band} vs {}",
        1.96 * sd
    );
}
