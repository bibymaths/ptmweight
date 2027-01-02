//! Spec §9, direct smooth figures at the selected point: the plotted data (rows, order, values, top_n, degenerate
//! cases) and render smoke tests.
#![cfg(feature = "plots")]

use ptmweight_core::plots::smooth::{smooth_plots, SmoothPlotData};
use ptmweight_core::plots::smooth_selected::{
    alpha_panel, beta_panels, edge_variation, fit_gain, heatmap, obs_vs_est, top_varying,
    BetaSeries, Selected,
};
use ptmweight_core::plots::PlotFormat;

/// Target A: two edges trading weight; target B: one edge, α ≡ 1. Edges are listed B first.
fn data() -> SmoothPlotData {
    let up = vec![0.2, 0.5, 0.8];
    let down = vec![0.8, 0.5, 0.2];
    let one = vec![1.0; 3];
    let band = |d: f64, a: &[Vec<f64>]| -> Vec<Vec<f64>> {
        a.iter()
            .map(|s| s.iter().map(|v| v + d).collect())
            .collect()
    };
    let alpha_t = vec![one, up, down];
    SmoothPlotData {
        times: vec![0.0, 4.0, 60.0],
        edge_target: vec![1, 0, 0],
        edge_regulator: vec!["R0".into(), "R1".into(), "R2".into()],
        alpha_static: vec![1.0, 0.4, 0.6],
        target_label: vec!["A".into(), "B".into()],
        observed: vec![vec![1.0, 2.0, 3.0], vec![1.0, 1.0, 1.0]],
        static_est: vec![vec![2.0, 2.0, 2.0], vec![1.0, 1.0, 1.0]],
        smooth_est: vec![vec![1.0, 2.0, 2.0], vec![1.0, 1.0, 2.0]],
        front_theta: vec![],
        front_log_lambda: vec![],
        front_selected: 0,
        two_d: false,
        seed: 0,
        selected: Selected {
            top_n: 25,
            log_time: true,
            alpha_lo: band(-0.1, &alpha_t),
            alpha_hi: band(0.1, &alpha_t),
            beta: vec![
                BetaSeries {
                    regulator: "R1".into(),
                    component: "S1".into(),
                    beta: vec![0.1, 0.4, 0.9],
                    lo: vec![0.0, 0.3, 0.8],
                    hi: vec![0.2, 0.5, 1.0],
                },
                BetaSeries {
                    regulator: "R1".into(),
                    component: "S2".into(),
                    beta: vec![0.9, 0.6, 0.1],
                    lo: vec![0.8, 0.5, 0.0],
                    hi: vec![1.0, 0.7, 0.2],
                },
                BetaSeries {
                    regulator: "R2".into(),
                    component: "S3".into(),
                    beta: vec![0.5; 3],
                    lo: vec![0.5; 3],
                    hi: vec![0.5; 3],
                },
            ],
            beta_bounds: (-4.0, 4.0),
        },
        alpha_t,
    }
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-12
}

#[test]
fn alpha_panel_holds_the_targets_edges_with_band_and_static() {
    let p = alpha_panel(&data(), 0);
    assert_eq!(p.title, "A");
    let names: Vec<&str> = p.lines.iter().map(|l| l.name.as_str()).collect();
    assert_eq!(names, ["R1", "R2"]);
    assert_eq!(p.lines[0].values, [0.2, 0.5, 0.8]);
    assert!(near(p.lines[0].lo[0], 0.1) && near(p.lines[0].hi[2], 0.9));
    assert_eq!(p.lines[1].reference, Some(0.6));
    assert_eq!(alpha_panel(&data(), 1).lines.len(), 1);
}

#[test]
fn heatmap_rows_are_grouped_by_target_and_centred_on_static() {
    let h = heatmap(&data());
    let rows: Vec<(&str, &str)> = h
        .rows
        .iter()
        .map(|r| (r.target.as_str(), r.regulator.as_str()))
        .collect();
    assert_eq!(rows, [("A", "R1"), ("A", "R2"), ("B", "R0")]);
    assert!(near(h.rows[0].delta[0], -0.2) && near(h.rows[0].delta[2], 0.4));
    assert!(near(h.rows[2].delta[1], 0.0));
    assert!(near(h.max, 0.4));
}

#[test]
fn beta_panels_are_one_per_regulator() {
    let p = beta_panels(&data());
    let titles: Vec<&str> = p.iter().map(|p| p.title.as_str()).collect();
    assert_eq!(titles, ["R1", "R2"]);
    assert_eq!(p[0].lines.len(), 2);
    assert_eq!(p[0].lines[1].name, "S2");
    assert_eq!(p[0].lines[1].reference, None);
    // TFOpt's protein series has no site name
    let mut d = data();
    d.selected.beta[0].component = String::new();
    assert_eq!(beta_panels(&d)[0].lines[0].name, "(protein)");
}

#[test]
fn top_varying_ranks_by_total_variation_and_drops_flat_edges() {
    let mut d = data();
    d.alpha_t[2] = vec![0.8, 0.1, 0.2];
    let tv = edge_variation(&d);
    assert!(near(tv[0], 0.0) && near(tv[1], 0.6) && near(tv[2], 0.8));
    let top = top_varying(&d);
    assert_eq!(top.len(), 2);
    assert_eq!(top[0].0, "R2 – A");
    assert_eq!(top[1].0, "R1 – A");
    d.selected.top_n = 1;
    assert_eq!(top_varying(&d).len(), 1);
    d.alpha_t = vec![vec![0.5; 3]; 3];
    assert!(top_varying(&d).is_empty());
}

#[test]
fn fit_gain_is_the_drop_in_mean_squared_error() {
    let g = fit_gain(&data());
    // A: static (1+0+1)/3, selected (0+0+1)/3; B: static 0, selected 1/3
    assert_eq!(g[0].0, "A");
    assert!(near(g[0].1, 1.0 / 3.0));
    assert_eq!(g[1].0, "B");
    assert!(near(g[1].1, -1.0 / 3.0));
    let mut d = data();
    d.selected.top_n = 1;
    assert_eq!(fit_gain(&d).len(), 1);
}

#[test]
fn obs_vs_est_has_a_point_per_target_and_time() {
    let mut d = data();
    d.observed[1][0] = f64::NAN;
    let p = obs_vs_est(&d);
    assert_eq!(p.len(), 5);
    assert_eq!(p[0], (1.0, 2.0, 1.0));
}

fn render(d: &SmoothPlotData, fmts: &[PlotFormat]) -> Vec<(String, Vec<u8>)> {
    smooth_plots(d, &|n: &str| n.to_string(), fmts)
        .unwrap()
        .files
}

fn text(files: &[(String, Vec<u8>)], name: &str) -> String {
    let (_, b) = files
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("{name} missing"));
    String::from_utf8_lossy(b).to_string()
}

#[test]
fn every_figure_renders_as_svg_and_png_and_is_deterministic() {
    let files = render(&data(), &[PlotFormat::Svg, PlotFormat::Png]);
    for name in [
        "A_alpha_t",
        "B_alpha_t",
        "smooth_alpha_t_panels",
        "smooth_alpha_t_heatmap",
        "smooth_beta_t",
        "smooth_top_varying_edges",
        "A_smooth_fit",
        "B_smooth_fit",
        "smooth_fit_gain",
        "smooth_obs_vs_est",
    ] {
        let svg = text(&files, &format!("{name}.svg"));
        assert!(svg.starts_with("<svg") && svg.ends_with("</svg>"), "{name}");
        assert!(!svg.contains("NaN"), "{name}");
        // the embedded font is a subset: these are the non-ASCII characters it has that the figures use
        let lacking: Vec<char> = svg
            .chars()
            .filter(|c| !c.is_ascii() && !"αβΔ−–".contains(*c))
            .collect();
        assert!(lacking.is_empty(), "{name}: {lacking:?}");
        let png = &files
            .iter()
            .find(|(n, _)| n == &format!("{name}.png"))
            .unwrap()
            .1;
        assert!(png.starts_with(b"\x89PNG"), "{name}");
    }
    // the one-edge target is flat
    assert!(text(&files, "B_alpha_t.svg").contains("no variation"));
    assert!(!text(&files, "A_alpha_t.svg").contains("no variation"));
    // no name is used twice
    let mut names: Vec<&String> = files.iter().map(|f| &f.0).collect();
    names.sort();
    let n = names.len();
    names.dedup();
    assert_eq!(names.len(), n);
    assert_eq!(files, render(&data(), &[PlotFormat::Svg, PlotFormat::Png]));
}

#[test]
fn degenerate_data_say_so() {
    let mut d = data();
    d.alpha_t = vec![vec![1.0; 3]; 3];
    d.alpha_static = vec![1.0; 3];
    d.selected.beta = vec![];
    let files = render(&d, &[PlotFormat::Svg]);
    for name in [
        "smooth_alpha_t_panels",
        "smooth_alpha_t_heatmap",
        "smooth_top_varying_edges",
    ] {
        assert!(
            text(&files, &format!("{name}.svg")).contains("no variation"),
            "{name}"
        );
    }
    assert!(text(&files, "smooth_beta_t.svg").contains("no data"));
    // β shared over t
    let mut d = data();
    for b in &mut d.selected.beta {
        b.beta = vec![0.5; 3];
    }
    let files = render(&d, &[PlotFormat::Svg]);
    assert!(text(&files, "smooth_beta_t.svg").contains("no variation"));
}

#[test]
fn a_very_tall_figure_is_scaled_to_fit_a_page() {
    let mut d = data();
    let n = 2000;
    d.edge_target = (0..n).collect();
    d.edge_regulator = (0..n).map(|i| format!("R{i}")).collect();
    d.alpha_t = (0..n).map(|_| vec![0.2, 0.5, 0.8]).collect();
    d.alpha_static = vec![0.5; n];
    d.target_label = (0..n).map(|i| format!("T{i}")).collect();
    d.observed = vec![vec![1.0; 3]; n];
    d.static_est = d.observed.clone();
    d.smooth_est = d.observed.clone();
    d.selected.alpha_lo = d.alpha_t.clone();
    d.selected.alpha_hi = d.alpha_t.clone();
    let svg = ptmweight_core::plots::smooth_selected::panels_svg(&d);
    let height: f64 = svg.split("height=\"").nth(1).unwrap()[..]
        .split('"')
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(height <= 12_000.0, "{height}");
}
