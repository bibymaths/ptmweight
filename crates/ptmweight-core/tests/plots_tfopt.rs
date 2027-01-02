//! TFOpt's plots: one golden SVG per plot kind on small invented data, the file set `write_results` writes for the
//! invented fixture (with `plots`, `fit_analysis`, `report` on and off), and determinism in every format.
#![cfg(all(feature = "plots", not(target_arch = "wasm32")))]
mod golden;
use std::path::{Path, PathBuf};

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::{read_files, TfoptInputs};
use ptmweight_core::out::kinopt::RunMeta;
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::out::tfopt::{tfopt_report, write_results};
use ptmweight_core::plots::tfopt::*;
use ptmweight_core::plots::{PlotFormat, PlotSet};
use ptmweight_core::presets::tfopt_fit;
use ptmweight_core::solve::solve_static;

const SVG: &[PlotFormat] = &[PlotFormat::Svg];
const ALL: &[PlotFormat] = &[PlotFormat::Pdf, PlotFormat::Svg, PlotFormat::Png];

fn svg(set: &PlotSet, path: &str) -> Vec<u8> {
    let f = set
        .files
        .iter()
        .find(|f| f.0 == format!("{path}.svg"))
        .unwrap_or_else(|| panic!("{path}.svg not in {:?}", names(set)));
    f.1.clone()
}

fn names(set: &PlotSet) -> Vec<&str> {
    set.files.iter().map(|f| f.0.as_str()).collect()
}

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

const TIMES: [f64; 6] = [0.0, 5.0, 15.0, 30.0, 60.0, 120.0];

fn series(rows: &[&str], f: impl Fn(usize, usize) -> f64) -> Series {
    Series {
        rows: s(rows),
        times: s(&["0", "5", "15", "30", "60", "120"]),
        values: (0..rows.len())
            .map(|i| (0..TIMES.len()).map(|j| f(i, j)).collect())
            .collect(),
    }
}

fn obs() -> Series {
    series(&["G1", "G2", "G3", "G4"], |i, j| {
        1.0 + 0.3 * (i as f64 + 1.0) * (j as f64 * 0.7 + i as f64).sin().abs() * j as f64
    })
}

fn est() -> Series {
    series(&["G1", "G2", "G3", "G4"], |i, j| {
        1.0 + 0.25 * (i as f64 + 1.0) * j as f64 * 0.6
    })
}

/// Observed − estimated, but G2's residuals all ≤ 0 (no residual above its mean |residual|: drawn grey).
fn residuals() -> Series {
    let (o, e) = (obs(), est());
    series(&["G1", "G2", "G3", "G4"], |i, j| {
        let r = o.values[i][j] - e.values[i][j];
        if i == 1 {
            -r.abs()
        } else {
            r
        }
    })
}

fn alpha() -> (Vec<String>, Vec<String>, Vec<f64>) {
    (
        s(&["G1", "G1", "G1", "G2", "G3", "G3", "G4"]),
        s(&["TF1", "TF2", "TF3", "TF1", "TF2", "TF3", "TF3"]),
        vec![0.5, 0.2, 0.3, 1.0, 0.0, 1.0, 1.0],
    )
}

fn beta() -> BetaRows {
    let t = Table::new()
        .col("TF", Col::str(["TF1", "TF1", "TF1", "TF2", "TF3", "TF3"]))
        .col(
            "PSite",
            Col::Str(vec![
                None,
                Some("S_10".into()),
                Some("T_22".into()),
                None,
                None,
                Some("Y_5".into()),
            ]),
        )
        .col(
            "Value",
            Col::F64(vec![
                Some(1.5),
                Some(-2.0),
                Some(0.5),
                None,
                Some(0.8),
                Some(0.2),
            ]),
        );
    BetaRows::of(&t)
}

#[test]
fn beta_rows_are_cleaned_as_plot_beta_barplots_does() {
    let b = beta();
    assert_eq!(b.psite, s(&[BETA0, "S_10", "T_22", BETA0, BETA0, "Y_5"]));
    assert_eq!(b.value[3], 0.0, "a missing base value is 0");
}

#[test]
fn kld_is_scipy_entropy_of_the_normalised_rows() {
    let o = Series {
        rows: s(&["a"]),
        times: s(&["0", "1"]),
        values: vec![vec![1.0, 3.0]],
    };
    let e = Series {
        rows: s(&["a"]),
        times: s(&["0", "1"]),
        values: vec![vec![2.0, 2.0]],
    };
    // 0.25 ln(0.25/0.5) + 0.75 ln(0.75/0.5)
    let want = 0.25 * (0.5f64).ln() + 0.75 * (1.5f64).ln();
    assert!((kld_values(&o, &e)[0] - want).abs() < 1e-15);
}

#[test]
fn model_fit_golden() {
    let (o, e) = (obs(), est());
    let tfs = vec![
        ("TF1".to_string(), vec![1.0, 1.2, 1.5, 1.3, 1.1, 0.9]),
        ("TF2".to_string(), vec![1.0, 0.8, 0.7, 0.9, 1.4, 1.6]),
    ];
    let set = model_fit(
        "G1/G1_model_fit_",
        "G1",
        &TIMES,
        &o.values[0],
        &e.values[0],
        &tfs,
        SVG,
    )
    .unwrap();
    golden::check("tfopt_model_fit", &svg(&set, "G1/G1_model_fit_"));
}

#[test]
fn alpha_distribution_golden() {
    let (m, t, v) = alpha();
    let set = alpha_distribution(&m, &t, &v, SVG).unwrap();
    assert_eq!(
        names(&set),
        [
            "alpha_distribution_G1.svg",
            "alpha_distribution_G2.svg",
            "alpha_distribution_G3.svg",
            "alpha_distribution_G4.svg"
        ]
    );
    golden::check(
        "tfopt_alpha_distribution",
        &svg(&set, "alpha_distribution_G1"),
    );
}

#[test]
fn beta_barplots_golden() {
    let set = beta_barplots(&beta(), SVG).unwrap();
    assert_eq!(
        names(&set),
        [
            "TF_TF1_beta_group.svg",
            "TF_TF2_beta_group.svg",
            "TF_TF3_beta_group.svg"
        ]
    );
    golden::check("tfopt_beta_group", &svg(&set, "TF_TF1_beta_group"));
}

#[test]
fn residual_heatmap_golden() {
    let set = heatmap_abs_residuals(&residuals(), SVG).unwrap();
    golden::check("tfopt_residual_heatmap", &svg(&set, "Residual_Heatmap"));
}

#[test]
fn goodness_of_fit_golden() {
    let set = goodness_of_fit(&obs(), &est(), SVG).unwrap();
    golden::check("tfopt_goodness_of_fit", &svg(&set, "Goodness_of_Fit"));
}

#[test]
fn kld_golden() {
    // G3 estimated 0 where observed > 0: KL inf, a row without a bar
    let mut e = est();
    e.values[2][3] = 0.0;
    let set = kld(&obs(), &e, SVG).unwrap();
    golden::check("tfopt_kld", &svg(&set, "KLD"));
}

#[test]
fn boxplot_golden() {
    let (_, _, v) = alpha();
    let set = boxplot(
        "Box_Plot_Alpha",
        "Distribution of Alpha Values",
        "Alpha Value",
        "mRNA",
        &v,
        SVG,
    )
    .unwrap();
    golden::check("tfopt_box_plot", &svg(&set, "Box_Plot_Alpha"));
}

#[test]
fn ecdf_golden() {
    let set = ecdf("CDF_Beta", "Beta Value", &beta().value, SVG).unwrap();
    golden::check("tfopt_cdf", &svg(&set, "CDF_Beta"));
}

#[test]
fn time_wise_residuals_golden() {
    let set = time_wise_residuals(&residuals(), SVG).unwrap();
    golden::check(
        "tfopt_time_wise_residuals",
        &svg(&set, "Time_Wise_Residuals"),
    );
}

#[test]
fn no_data_plots() {
    let none = Series {
        rows: vec![],
        times: vec![],
        values: vec![],
    };
    for set in [
        heatmap_abs_residuals(&none, SVG).unwrap(),
        goodness_of_fit(&none, &none, SVG).unwrap(),
        kld(&none, &none, SVG).unwrap(),
        boxplot("b", "t", "y", "x", &[f64::NAN], SVG).unwrap(),
        ecdf("c", "x", &[], SVG).unwrap(),
        time_wise_residuals(&none, SVG).unwrap(),
    ] {
        assert!(String::from_utf8_lossy(&set.files[0].1).contains("no data"));
    }
    assert!(alpha_distribution(&[], &[], &[], SVG)
        .unwrap()
        .files
        .is_empty());
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tfopt/example_files/data")
}

fn setup(extra: &str) -> (TfoptConfig, TfoptInputs) {
    let text = format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\nn_starts = 4\n{extra}"
    );
    let cfg = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let inputs = read_files(&cfg, &data()).unwrap();
    (cfg, inputs)
}

/// The plot files under `dir`, relative, sorted.
fn plot_files(dir: &Path) -> Vec<String> {
    fn walk(base: &Path, d: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                walk(base, &p, out);
            } else if matches!(
                p.extension().and_then(|x| x.to_str()),
                Some("svg" | "pdf" | "png")
            ) {
                out.push(p.strip_prefix(base).unwrap().to_string_lossy().to_string());
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort();
    out
}

/// The readout figures of a static run (spec §9), next to the other plots.
const READOUT: [&str; 10] = [
    "regulatory_load_rankings",
    "breadth_vs_load",
    "beta_bound_pressure",
    "dominance_distribution",
    "target_sensitivity",
    "knockout_distribution",
    "activating_suppressing",
    "observed_estimated_auc",
    "network_contribution",
    "network_knockout",
];

/// What TFOpt 0.4.0 writes, per name: the multistart plot, the model fit of every target (in `<target>/` with
/// `report`), and with `fit_analysis` the `Plotter` figures (PCA.png not drawn, R29).
fn expected(inputs: &TfoptInputs, fit_analysis: bool, report: bool) -> Vec<String> {
    let mut stems = vec!["multistart_fun_vs_rank_runtime".to_string()];
    for t in &inputs.targets {
        let g = &t.mrna;
        stems.push(if report {
            format!("{g}/{g}_model_fit_")
        } else {
            format!("{g}_model_fit_")
        });
    }
    if fit_analysis {
        for t in &inputs.targets {
            stems.push(format!("alpha_distribution_{}", t.mrna));
        }
        for tf in &inputs.tfs {
            stems.push(format!("TF_{}_beta_group", tf.tf));
        }
        for n in [
            "Residual_Heatmap",
            "Goodness_of_Fit",
            "KLD",
            "Box_Plot_Alpha",
            "Box_Plot_Beta",
            "CDF_Alpha",
            "CDF_Beta",
            "Time_Wise_Residuals",
        ] {
            stems.push(n.into());
        }
    }
    stems.extend(READOUT.map(|n| format!("tfopt_{n}")));
    let mut out: Vec<String> = stems
        .iter()
        .flat_map(|s| [format!("{s}.pdf"), format!("{s}.svg")])
        .collect();
    out.sort();
    out
}

#[test]
fn write_results_writes_tfopts_plot_files() {
    for (extra, fa, report) in [
        ("", true, true),
        ("fit_analysis = false\n", false, true),
        ("report = false\n", true, false),
        ("plots = false\n", false, false),
    ] {
        let (cfg, inputs) = setup(extra);
        let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap();
        let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
        let dir = std::env::temp_dir().join(format!(
            "ptmweight-plots-tfopt-{}-{}",
            std::process::id(),
            extra.len()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        write_results(
            &dir,
            &cfg,
            &inputs,
            &fit,
            &sol,
            None,
            &ptmweight_core::out::WriteOptions::at("2026-12-28T00:00:00Z"),
        )
        .unwrap();
        let want = if cfg.plots {
            expected(&inputs, fa, report)
        } else {
            vec![]
        };
        assert_eq!(plot_files(&dir), want, "{extra:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// `[plots] top_n` reaches the ranked figures of a run.
#[test]
fn write_results_draws_the_readout_figures_with_top_n() {
    let (mut cfg, inputs) = setup("");
    cfg.plot.top_n = 1;
    let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let dir = std::env::temp_dir().join(format!("ptmweight-plots-topn-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = ptmweight_core::out::WriteOptions::at("2026-12-28T00:00:00Z");
    write_results(&dir, &cfg, &inputs, &fit, &sol, None, &opts).unwrap();
    let svg = std::fs::read_to_string(dir.join("tfopt_regulatory_load_rankings.svg")).unwrap();
    assert!(svg.contains(">Top 1 TFs by"), "{svg}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn every_format_twice_gives_the_same_bytes() {
    let (cfg, inputs) = setup("");
    let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap();
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let meta = RunMeta {
        created_utc: "2026-12-28T00:00:00Z".into(),
        results_dir: None,
    };
    let report = tfopt_report(&cfg, &inputs, &fit, &sol, &meta);
    let a = tfopt_plots(&cfg, &inputs, &report, ALL).unwrap();
    let b = tfopt_plots(&cfg, &inputs, &report, ALL).unwrap();
    assert_eq!(names(&a), names(&b));
    for (x, y) in a.files.iter().zip(&b.files) {
        assert!(x.1 == y.1, "{} differs", x.0);
    }
    for f in &a.files {
        let head: &[u8] = match f.0.rsplit('.').next().unwrap() {
            "pdf" => b"%PDF",
            "png" => b"\x89PNG",
            _ => b"<svg",
        };
        assert!(f.1.starts_with(head), "{}", f.0);
    }
}

/// Every point outside the 95 % band is labelled with its own target (TFOpt labels only the first n flattened
/// points, with the n target names: corrected, owner's decision); a missing value does not remove the band.
#[test]
fn goodness_of_fit_labels_each_outlier_with_its_own_target() {
    let t = s(&["0", "5", "15", "30", "60"]);
    let mut o = Series {
        rows: s(&["A", "B", "C"]),
        times: t.clone(),
        values: vec![vec![1.0; 5]; 3],
    };
    let mut e = o.clone();
    for (i, row) in e.values.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v += 0.01 * (((i * 5 + j) % 3) as f64 - 1.0);
        }
    }
    e.values[2][3] = 3.0; // C at 30 min, flattened index 13
    o.values[0][4] = f64::NAN; // a missing observation
    let out = goodness_of_fit_outliers(&o, &e);
    assert_eq!(out, vec![(1.0, 3.0, "C".to_string())]);
}
