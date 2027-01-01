//! TFOpt 0.4.0's static plots (`tfopt.api.run` with `plots`): the multistart overlay, the model fit of every target
//! (`local/exporter/plotout.py: plot_estimated_vs_observed`, its matplotlib PNG) and, with `fit_analysis`, the
//! figures of `fitanalysis/helpers/plotter.py: Plotter` in the order `run` calls them. Not drawn (PROGRESS R29):
//! `PCA.png`, the Plotly `<target>_model_fit_.html`, `report.html`.
//!
//! The data are what the Python reads: `Plotter` reads the workbook's sheets, so the figures here are drawn from
//! the same sheets of [`TfoptReport`]; the model fit draws the observed and estimated series and the TF base
//! series of the fit. File names are TFOpt's; with `report` (default) TFOpt moves every root file named
//! `<target>_*` into the folder `<target>/`, and so do the paths here.
//!
//! The original model is attributed to Philomina Lillie Normann; subsequent implementation and architectural
//! improvements are attributed to Abhinav Mishra (TFOpt).
use charton::prelude::*;

use super::common::{multistart_fun_vs_rank_runtime, StartRow};
use super::{finish, finish_chart, finish_no_data, style, theme, ChartonResult};
use super::{formats, PlotFormat, PlotSet, Result};
use crate::config::TfoptConfig;
use crate::inputs::tfopt::TfoptInputs;
use crate::out::kinopt::BASELINE;
use crate::out::table::{Col, Table};
use crate::out::tfopt::TfoptReport;

/// Square figures (matplotlib 6×6 to 12×12 in).
const SQUARE: (u32, u32) = (640, 640);
/// Okabe–Ito vermilion and blue (TFOpt's red, `coral` and `cornflowerblue`).
const VERMILION: &str = style::OKABE_ITO[6];
const BLUE: &str = style::OKABE_ITO[5];
const GREY: &str = "#999999";

/// Every static plot of a TFOpt run, in the order `tfopt.api.run` writes them; empty without `plots`.
pub fn tfopt_plots(
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    report: &TfoptReport,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    formats(fmts)?;
    let mut out = PlotSet::default();
    if !cfg.plots {
        return Ok(out);
    }
    out.extend(multistart_fun_vs_rank_runtime(
        "multistart_fun_vs_rank_runtime",
        &start_rows(&report.multistart_summary),
        fmts,
    )?);
    let obs = Series::of(sheet(report, "Observed")?);
    let est = Series::of(sheet(report, "Estimated")?);
    for (k, gene) in obs.rows.iter().enumerate() {
        out.extend(model_fit(
            &format!("{gene}_model_fit_"),
            gene,
            &inputs.layer.times,
            &obs.values[k],
            &est.values[k],
            &fit_tfs(inputs, k),
            fmts,
        )?);
    }
    if cfg.fit_analysis {
        let res = Series::of(sheet(report, "Residuals")?);
        let alpha = sheet(report, "Alpha Values")?;
        let (a_mrna, a_tf, a_val) = (strs(alpha, "mRNA"), strs(alpha, "TF"), nums(alpha, "Value"));
        let beta = BetaRows::of(sheet(report, "Beta Values")?);
        out.extend(alpha_distribution(&a_mrna, &a_tf, &a_val, fmts)?);
        out.extend(beta_barplots(&beta, fmts)?);
        out.extend(heatmap_abs_residuals(&res, fmts)?);
        out.extend(goodness_of_fit(&obs, &est, fmts)?);
        out.extend(kld(&obs, &est, fmts)?);
        out.extend(boxplot(
            "Box_Plot_Alpha",
            "Distribution of Alpha Values",
            "Alpha Value",
            "mRNA",
            &a_val,
            fmts,
        )?);
        out.extend(boxplot(
            "Box_Plot_Beta",
            "Distribution of Beta Values",
            "Beta Value",
            "Phosphorylation - Residue Position",
            &beta.value,
            fmts,
        )?);
        out.extend(ecdf("CDF_Alpha", "Alpha Value", &a_val, fmts)?);
        out.extend(ecdf("CDF_Beta", "Beta Value", &beta.value, fmts)?);
        out.extend(time_wise_residuals(&res, fmts)?);
    }
    if cfg.report {
        // `for path in out_dir.glob(f'{gene}_*')`: into `<gene>/`, target by target
        for gene in &obs.rows {
            let prefix = format!("{gene}_");
            for (path, _) in out.files.iter_mut() {
                if !path.contains('/') && path.starts_with(&prefix) {
                    *path = format!("{gene}/{path}");
                }
            }
        }
    }
    Ok(out)
}

fn sheet<'a>(report: &'a TfoptReport, name: &str) -> Result<&'a Table> {
    report
        .sheets
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, t)| t)
        .ok_or_else(|| format!("workbook has no sheet {name}"))
}

/// A column as text (missing: "").
fn strs(t: &Table, name: &str) -> Vec<String> {
    match t.get(name) {
        Some(Col::Str(v)) => v.iter().map(|s| s.clone().unwrap_or_default()).collect(),
        Some(Col::I64(v)) => v
            .iter()
            .map(|s| s.map(|x| x.to_string()).unwrap_or_default())
            .collect(),
        _ => vec![String::new(); t.rows()],
    }
}

/// A column as numbers (missing: NaN).
fn nums(t: &Table, name: &str) -> Vec<f64> {
    match t.get(name) {
        Some(Col::F64(v)) => v.iter().map(|x| x.unwrap_or(f64::NAN)).collect(),
        Some(Col::I64(v)) => v.iter().map(|x| x.map_or(f64::NAN, |x| x as f64)).collect(),
        Some(Col::Bool(v)) => v
            .iter()
            .map(|x| x.map_or(f64::NAN, |b| b as u8 as f64))
            .collect(),
        _ => vec![f64::NAN; t.rows()],
    }
}

fn bools(t: &Table, name: &str) -> Vec<bool> {
    match t.get(name) {
        Some(Col::Bool(v)) => v.iter().map(|x| x.unwrap_or(false)).collect(),
        _ => vec![true; t.rows()],
    }
}

/// `plot_multistart_summary_runtime_overlay`'s columns: the violation is `constraint_violation` (its fallback
/// name), a blank one and a blank runtime are 0.
fn start_rows(t: &Table) -> Vec<StartRow> {
    let (rank, fun, rt, ok, cv) = (
        nums(t, "rank"),
        nums(t, "fun"),
        nums(t, "runtime_s"),
        bools(t, "success"),
        nums(t, "constraint_violation"),
    );
    let z = |x: f64| if x.is_nan() { 0.0 } else { x };
    (0..t.rows())
        .map(|i| StartRow {
            rank: rank[i] as i64,
            fun: fun[i],
            runtime_s: z(rt[i]),
            success: ok[i],
            constr_violation: z(cv[i]),
        })
        .collect()
}

/// A series sheet (Residuals, Observed, Estimated): mRNA rows, time columns.
#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    /// The mRNA of each row.
    pub rows: Vec<String>,
    /// The time columns' names.
    pub times: Vec<String>,
    /// Row-major, `rows × times`.
    pub values: Vec<Vec<f64>>,
}

impl Series {
    /// The series sheet `t`.
    pub fn of(t: &Table) -> Series {
        let rows = strs(t, "mRNA");
        let times: Vec<String> = t.columns.iter().skip(1).map(|(n, _)| n.clone()).collect();
        let cols: Vec<Vec<f64>> = times.iter().map(|n| nums(t, n)).collect();
        let values = (0..rows.len())
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect();
        Series {
            rows,
            times,
            values,
        }
    }
}

/// Beta Values after `plot_beta_barplots`' cleaning (which `plot_boxplot_beta` and `plot_cdf_beta` then read): a
/// missing PSite is the TF, a missing value of such a row is 0, and the PSite equal to the TF is `β0`.
pub struct BetaRows {
    /// The TF of each row.
    pub tf: Vec<String>,
    /// The PSite of each row, after the cleaning.
    pub psite: Vec<String>,
    /// β of each row, after the cleaning.
    pub value: Vec<f64>,
}

/// TFOpt's `β₀`: the embedded font has no subscript zero (U+2080), so the label is `β0`.
pub const BETA0: &str = "β0";

impl BetaRows {
    /// The Beta Values sheet `t`, cleaned.
    pub fn of(t: &Table) -> BetaRows {
        let tf = strs(t, "TF");
        let psite: Vec<Option<String>> = match t.get("PSite") {
            Some(Col::Str(v)) => v.clone(),
            _ => vec![None; t.rows()],
        };
        let raw = nums(t, "Value");
        let mut out = BetaRows {
            tf: tf.clone(),
            psite: vec![],
            value: vec![],
        };
        for i in 0..t.rows() {
            let p = psite[i].clone().unwrap_or_else(|| tf[i].clone());
            let base = p == tf[i];
            out.value
                .push(if base && raw[i].is_nan() { 0.0 } else { raw[i] });
            out.psite.push(if base { BETA0.into() } else { p });
        }
        out
    }
}

/// Distinct values in order of appearance.
fn unique(v: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in v {
        if !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

/// A line layer from (x, y) with a fixed colour, dash and opacity.
fn line_layer(
    x: &[f64],
    y: &[f64],
    (xn, yn): (&str, &str),
    color: &'static str,
    dash: &[f64],
    opacity: f64,
    width: f64,
) -> Result<LayeredChart> {
    let ds = Dataset::new().with_column(xn, x.to_vec()).plot()?;
    let ds = ds.with_column(yn, y.to_vec()).plot()?;
    let d = dash.to_vec();
    let ch = Chart::build(ds).plot()?;
    let ch = ch
        .mark_line()
        .plot()?
        .configure_line(|l| {
            l.with_color(color)
                .with_dash(d)
                .with_opacity(opacity)
                .with_stroke_width(width)
        })
        .encode((alt::x(xn), alt::y(yn)));
    Ok(ch.plot()?.into())
}

fn text_layer(
    x: &[f64],
    y: &[f64],
    labels: &[String],
    (xn, yn): (&str, &str),
    size: f64,
) -> Result<LayeredChart> {
    let ds = Dataset::new().with_column(xn, x.to_vec()).plot()?;
    let ds = ds.with_column(yn, y.to_vec()).plot()?;
    let ds = ds.with_column("label", labels.to_vec()).plot()?;
    let ch = Chart::build(ds).plot()?;
    let ch = ch
        .mark_text()
        .plot()?
        .configure_text(|t| t.with_size(size))
        .encode((alt::x(xn), alt::y(yn), alt::text("label")));
    Ok(ch.plot()?.into())
}

fn stack(layers: Vec<LayeredChart>) -> LayeredChart {
    let mut it = layers.into_iter();
    let first = it.next().expect("at least one layer");
    it.fold(first, |c, l| c.and(l))
}

/// Tick labels as matplotlib writes the float times (`str(np.float64)`: `0.0`, `180.0`, `0.1`).
fn float_label(t: f64) -> String {
    crate::config::py_float(t)
}

/// The TFs of each target's model fit, as `plot_estimated_vs_observed` takes them: the target's regulators in α
/// order, each once, with its base series (`tf_protein_matrix`); with `baseline_share` the constant series too.
fn fit_tfs(inputs: &TfoptInputs, k: usize) -> Vec<(String, Vec<f64>)> {
    let l = &inputs.layer;
    let mut tfs: Vec<(String, Vec<f64>)> = Vec::new();
    for &r in &l.edges[k] {
        let name = &l.regulators[r];
        if !tfs.iter().any(|(n, _)| n == name) {
            tfs.push((name.clone(), l.components[r][0].1.clone()));
        }
    }
    if l.baseline_share {
        tfs.push((BASELINE.into(), vec![1.0; l.times.len()]));
    }
    tfs
}

/// A line (and optionally square points) of one named series, coloured by the shared `TFs` scale.
fn series_layer(
    x: &[f64],
    y: &[f64],
    name: &str,
    dash: &[f64],
    opacity: f64,
    width: f64,
    points: bool,
) -> Result<Vec<LayeredChart>> {
    let ds = || -> Result<Dataset> {
        let ds = Dataset::new()
            .with_column("Time (minutes)", x.to_vec())
            .plot()?;
        let ds = ds.with_column("Fold Changes", y.to_vec()).plot()?;
        ds.with_column("TFs", vec![name.to_string(); x.len()])
            .plot()
    };
    let enc = || {
        (
            alt::x("Time (minutes)"),
            alt::y("Fold Changes"),
            alt::color("TFs"),
        )
    };
    let d = dash.to_vec();
    let ch = Chart::build(ds()?)
        .plot()?
        .mark_line()
        .plot()?
        .configure_line(|l| {
            l.with_dash(d)
                .with_opacity(opacity)
                .with_stroke_width(width)
        })
        .encode(enc());
    let mut out: Vec<LayeredChart> = vec![ch.plot()?.into()];
    if points {
        let ch = Chart::build(ds()?)
            .plot()?
            .mark_point()
            .plot()?
            .configure_point(|p| p.with_shape(PointShape::Square).with_size(3.5))
            .encode(enc());
        out.push(ch.plot()?.into());
    }
    Ok(out)
}

/// `plot_estimated_vs_observed` (its PNG) for one target: the first five times (left) and the whole series
/// (right, titled `mRNA: <target>`, x ticks from the fourth time on), each with the observed series (squares), the
/// estimated one and every TF's series (dotted, faint), over the time in minutes; one legend, below.
pub fn model_fit(
    path: &str,
    gene: &str,
    times: &[f64],
    observed: &[f64],
    estimated: &[f64],
    tfs: &[(String, Vec<f64>)],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    formats(fmts)?;
    let title = format!("mRNA: {gene}");
    if times.is_empty() {
        return finish_no_data(path, &title, fmts);
    }
    let names: Vec<String> = tfs.iter().map(|(n, _)| super::clean_label(n)).collect();
    let mut palette: Vec<&'static str> = vec![style::INK, VERMILION];
    let others = [1, 2, 3, 5, 7, 4];
    palette.extend((0..tfs.len()).map(|j| style::OKABE_ITO[others[j % others.len()]]));
    // `n` times, ticks at the times from `first` on
    let panel = |n: usize, first: usize| -> Result<LayeredChart> {
        let x = &times[..n];
        // charton gives the colours in the order the series first appear: observed, estimated, the TFs
        let mut layers = series_layer(x, &observed[..n], "Observed", &[], 1.0, 1.6, true)?;
        layers.extend(series_layer(
            x,
            &estimated[..n],
            "Estimated",
            &[],
            1.0,
            1.6,
            false,
        )?);
        for (j, (_, s)) in tfs.iter().enumerate() {
            layers.extend(series_layer(
                x,
                &s[..n],
                &names[j],
                &[2.0, 2.5],
                0.45,
                1.2,
                false,
            )?);
        }
        let ticks: Vec<(f64, String)> = x[first..].iter().map(|t| (*t, float_label(*t))).collect();
        let pal = palette.clone();
        Ok(stack(layers)
            .with_x_label("Time (minutes)")
            .with_x_ticks(ticks)
            .with_grid(true)
            .configure_theme(move |t| theme(t).with_palette(pal)))
    };
    let left = panel(5.min(times.len()), 0)?.with_y_label("");
    let right = panel(times.len(), 3.min(times.len()))?
        .with_show_legend(false)
        .with_y_label("Fold Changes")
        .with_title(super::clean_label(&title));
    let pal = palette;
    let svg = Composition::hconcat(vec![left, right])
        .with_size(1200, 600)
        .with_legend_position(LegendPosition::Bottom)
        .with_legend_from(0, 0)
        .configure_theme(move |t| theme(t).with_palette(pal))
        .to_svg()
        .plot()?;
    finish(path, svg, fmts)
}

/// `plot_alpha_distribution`: per target (in order of appearance), its α on one line, sorted by value (stable),
/// one marker shape per TF.
pub fn alpha_distribution(
    mrna: &[String],
    tf: &[String],
    value: &[f64],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    const SHAPES: [PointShape; 8] = [
        PointShape::Circle,
        PointShape::Triangle,
        PointShape::Square,
        PointShape::Diamond,
        PointShape::Star,
        PointShape::Pentagon,
        PointShape::Hexagon,
        PointShape::Octagon,
    ];
    let mut out = PlotSet::default();
    for g in unique(mrna) {
        let path = format!("alpha_distribution_{g}");
        let title = format!("mRNA: {g}");
        let mut rows: Vec<(&String, f64)> = (0..mrna.len())
            .filter(|&i| mrna[i] == g)
            .map(|i| (&tf[i], value[i]))
            .collect();
        // pandas sort_values: NaN last
        rows.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
            (false, false) => a.1.partial_cmp(&b.1).unwrap(),
            (x, y) => x.cmp(&y),
        });
        let shown: Vec<(usize, &(&String, f64))> = rows
            .iter()
            .enumerate()
            .filter(|(_, r)| r.1.is_finite())
            .collect();
        if shown.is_empty() {
            out.extend(finish_no_data(&path, &title, fmts)?);
            continue;
        }
        let names: Vec<String> = rows.iter().map(|r| super::clean_label(r.0)).collect();
        let mut layers = Vec::new();
        for (i, r) in &shown {
            let ds = Dataset::new()
                .with_column("Alpha Value", vec![r.1])
                .plot()?;
            let ds = ds.with_column("y", vec![0.0]).plot()?;
            let ds = ds.with_column("TFs", vec![names[*i].clone()]).plot()?;
            let shape = SHAPES[i % SHAPES.len()];
            let ch = Chart::build(ds).plot()?;
            let ch = ch
                .mark_point()
                .plot()?
                .configure_point(|p| p.with_shape(shape).with_size(6.0).with_stroke("#000000"))
                .encode((alt::x("Alpha Value"), alt::y("y"), alt::color("TFs")));
            layers.push(ch.plot()?.into());
        }
        let (lo, hi) = shown
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (_, r)| {
                (a.min(r.1), b.max(r.1))
            });
        let pad = if hi > lo { 0.05 * (hi - lo) } else { 0.05 };
        let chart = stack(layers)
            .with_x_label("Alpha Value")
            .with_y_label("")
            .with_x_domain(lo - pad, hi + pad)
            .with_y_domain(-1.0, 1.0)
            .with_show_y_axis(false);
        out.extend(finish_chart(&path, chart, &title, SQUARE, fmts)?);
    }
    Ok(out)
}

/// `plot_beta_barplots`: per TF (in order of appearance), a bar per PSite (seaborn's estimator, the mean, when a
/// PSite repeats), one colour each.
pub fn beta_barplots(b: &BetaRows, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let mut out = PlotSet::default();
    for tf in unique(&b.tf) {
        let path = format!("TF_{tf}_beta_group");
        let title = format!("Effect of Phosphorylation on Transcription Factor {tf} Activity");
        let idx: Vec<usize> = (0..b.tf.len()).filter(|&i| b.tf[i] == tf).collect();
        let sites = unique(&idx.iter().map(|&i| b.psite[i].clone()).collect::<Vec<_>>());
        let mut labels = Vec::new();
        let mut values = Vec::new();
        for s in &sites {
            let v: Vec<f64> = idx
                .iter()
                .filter(|&&i| &b.psite[i] == s && !b.value[i].is_nan())
                .map(|&i| b.value[i])
                .collect();
            if !v.is_empty() {
                labels.push(super::clean_label(s));
                values.push(v.iter().sum::<f64>() / v.len() as f64);
            }
        }
        if labels.is_empty() {
            out.extend(finish_no_data(&path, &title, fmts)?);
            continue;
        }
        let ds = Dataset::new().with_column("PSite", labels).plot()?;
        let ds = ds.with_column("β", values).plot()?;
        let ch = Chart::build(ds).plot()?;
        let ch = ch
            .mark_bar()
            .plot()?
            .configure_bar(|b| b.with_stroke("#000000").with_stroke_width(0.5))
            .encode((alt::x("PSite"), alt::y("β"), alt::color("PSite")));
        let chart = LayeredChart::from(ch.plot()?)
            .with_x_label("Phosphorylation - Residue Position")
            .with_y_label("β")
            .with_grid(true)
            .with_show_legend(false);
        out.extend(finish_chart(&path, chart, &title, SQUARE, fmts)?);
    }
    Ok(out)
}

/// Height for a chart with one row per target (TFOpt: 12 in, whatever the count).
fn rows_height(n: usize) -> u32 {
    (14 * n as u32 + 200).clamp(SQUARE.1, 4000)
}

/// `plot_heatmap_abs_residuals`: |residual|, targets top to bottom in sheet order, times left to right, viridis.
pub fn heatmap_abs_residuals(r: &Series, fmts: &[PlotFormat]) -> Result<PlotSet> {
    const PATH: &str = "Residual_Heatmap";
    const TITLE: &str = "Absolute Residuals";
    if r.rows.is_empty() || r.times.is_empty() {
        return finish_no_data(PATH, TITLE, fmts);
    }
    let rows: Vec<String> = r.rows.iter().map(|s| super::clean_label(s)).collect();
    let (mut x, mut y, mut v) = (vec![], vec![], vec![]);
    // the first target at the top, as seaborn draws it: charton puts the first category it meets at the bottom
    for (i, row) in r.values.iter().enumerate().rev() {
        for (j, val) in row.iter().enumerate() {
            x.push(r.times[j].clone());
            y.push(rows[i].clone());
            v.push(val.abs());
        }
    }
    let ds = Dataset::new().with_column("Time Points", x).plot()?;
    let ds = ds.with_column("mRNA", y).plot()?;
    let ds = ds.with_column("|residual|", v).plot()?;
    let ch = Chart::build(ds).plot()?;
    let ch = ch.mark_rect().plot()?.encode((
        alt::x("Time Points"),
        alt::y("mRNA"),
        alt::color("|residual|"),
    ));
    let chart = LayeredChart::from(ch.plot()?)
        .with_x_label("Time Points")
        .with_y_label("mRNA")
        .configure_theme(|t| t.with_x_tick_label_angle(-45.0));
    finish_chart(
        PATH,
        chart,
        TITLE,
        (SQUARE.0 + 80, rows_height(r.rows.len())),
        fmts,
    )
}

/// `np.std(x, ddof=1)`.
fn std_ddof1(x: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mean = np_sum(x) / n;
    let d: Vec<f64> = x.iter().map(|v| (v - mean) * (v - mean)).collect();
    (np_sum(&d) / (n - 1.0)).sqrt()
}

fn np_sum(x: &[f64]) -> f64 {
    crate::inputs::kinopt::text::np_sum(x)
}

/// The (observed, estimated) pairs where both are finite, row-major, with their target's label.
fn finite_pairs(obs: &Series, est: &Series) -> Vec<(f64, f64, String)> {
    let mut out = Vec::new();
    for (i, row) in obs.values.iter().enumerate() {
        for (j, &o) in row.iter().enumerate() {
            let e = est.values[i][j];
            if o.is_finite() && e.is_finite() {
                out.push((o, e, super::clean_label(&obs.rows[i])));
            }
        }
    }
    out
}

/// 1.96 × the sample standard deviation of estimated − observed over the finite pairs.
fn band95(pairs: &[(f64, f64, String)]) -> f64 {
    let d: Vec<f64> = pairs.iter().map(|(o, e, _)| e - o).collect();
    1.96 * std_ddof1(&d)
}

/// The points of Goodness_of_Fit outside the 95 % band, each with its own target. TFOpt tests only the first n
/// values of the flattened arrays and labels them with the n target names in order, and a single missing value
/// makes its band and range NaN; both corrected (owner's decision: ptmweight corrects inherited mistakes).
pub fn goodness_of_fit_outliers(obs: &Series, est: &Series) -> Vec<(f64, f64, String)> {
    let pairs = finite_pairs(obs, est);
    let ci95 = band95(&pairs);
    pairs
        .into_iter()
        .filter(|(o, e, _)| (e - o).abs() > ci95)
        .collect()
}

/// `plot_goodness_of_fit`: estimated against observed, a colour per target; y = x and the ±95 % / ±99 % bands
/// (1.96 and 2.576 × the sample standard deviation of estimated − observed, over the finite pairs); every point
/// outside the 95 % band labelled with its target (`goodness_of_fit_outliers`).
pub fn goodness_of_fit(obs: &Series, est: &Series, fmts: &[PlotFormat]) -> Result<PlotSet> {
    const PATH: &str = "Goodness_of_Fit";
    const TITLE: &str = "Goodness of Fit";
    let pairs = finite_pairs(obs, est);
    if pairs.is_empty() {
        return finish_no_data(PATH, TITLE, fmts);
    }
    let px: Vec<f64> = pairs.iter().map(|p| p.0).collect();
    let py: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    let pc: Vec<String> = pairs.iter().map(|p| p.2.clone()).collect();
    let ds = Dataset::new().with_column("Observed Values", px).plot()?;
    let ds = ds.with_column("Estimated Values", py).plot()?;
    let ds = ds.with_column("mRNA", pc).plot()?;
    let ch = Chart::build(ds).plot()?;
    let ch = ch
        .mark_point()
        .plot()?
        .configure_point(|p| p.with_size(5.0).with_opacity(0.5).with_stroke("#000000"))
        .encode((
            alt::x("Observed Values"),
            alt::y("Estimated Values"),
            alt::color("mRNA"),
        ));
    let mut layers: Vec<LayeredChart> = vec![ch.plot()?.into()];
    let ci95 = band95(&pairs);
    let ci99 = ci95 / 1.96 * 2.576;
    let (lo, hi) = pairs
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (o, e, _)| {
            (a.min(o.min(*e)), b.max(o.max(*e)))
        });
    let xy = ("Observed Values", "Estimated Values");
    let mut ends: Vec<(f64, f64, String)> = Vec::new();
    let xs = [lo, hi];
    layers.push(line_layer(&xs, &xs, xy, GREY, &[], 1.0, 1.5)?);
    ends.push((hi, hi, "y = x".into()));
    if ci95.is_finite() {
        for (off, c, label) in [(ci95, VERMILION, "±95%"), (ci99, GREY, "±99%")] {
            for s in [1.0, -1.0] {
                let ys = [lo + s * off, hi + s * off];
                layers.push(line_layer(&xs, &ys, xy, c, &[4.0, 3.0], 1.0, 1.0)?);
            }
            ends.push((hi, hi + off, label.into()));
        }
    }
    let (mut lx, mut ly, mut lt) = (vec![], vec![], vec![]);
    for (x, y, t) in goodness_of_fit_outliers(obs, est).into_iter().chain(ends) {
        lx.push(x);
        ly.push(y);
        lt.push(t);
    }
    layers.push(text_layer(&lx, &ly, &lt, xy, 10.0)?);
    let chart = stack(layers)
        .with_x_label("Observed Values")
        .with_y_label("Estimated Values")
        .with_grid(true);
    finish_chart(PATH, chart, TITLE, (SQUARE.0 + 160, SQUARE.1), fmts)
}

/// `scipy.special.rel_entr`.
fn rel_entr(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x > 0.0 && y > 0.0 {
        x * (x / y).ln()
    } else if x == 0.0 && y >= 0.0 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// `scipy.stats.entropy(pk, qk)`: both normalised to sum 1, then the summed relative entropy.
fn entropy(pk: &[f64], qk: &[f64]) -> f64 {
    let (sp, sq) = (np_sum(pk), np_sum(qk));
    let v: Vec<f64> = pk
        .iter()
        .zip(qk)
        .map(|(p, q)| rel_entr(p / sp, q / sq))
        .collect();
    np_sum(&v)
}

/// The KL divergence per target as `plot_kld` computes it: each row divided by its sum, then `entropy`.
pub fn kld_values(obs: &Series, est: &Series) -> Vec<f64> {
    obs.values
        .iter()
        .zip(&est.values)
        .map(|(o, e)| {
            let (so, se) = (pandas_row_sum(o), pandas_row_sum(e));
            let p: Vec<f64> = o.iter().map(|v| v / so).collect();
            let q: Vec<f64> = e.iter().map(|v| v / se).collect();
            entropy(&p, &q)
        })
        .collect()
}

/// `DataFrame.sum(axis=1)`: NaN skipped.
fn pandas_row_sum(v: &[f64]) -> f64 {
    let f: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
    np_sum(&f)
}

/// `plot_kld`: horizontal bars, sorted by KL descending, vermilion above 0.03, blue at or below. As in matplotlib
/// the first category (the largest KL) is at the bottom; a target with KL NaN is in neither `barh` call and left
/// out, one with KL inf keeps its row without a bar.
pub fn kld(obs: &Series, est: &Series, fmts: &[PlotFormat]) -> Result<PlotSet> {
    const PATH: &str = "KLD";
    const KL: &str = "Kullback-Leibler Divergence";
    let kl = kld_values(obs, est);
    // pandas sort_values(ascending=False) without the NaN; ties in sheet order
    let mut order: Vec<usize> = (0..kl.len()).filter(|&i| !kl[i].is_nan()).collect();
    order.sort_by(|&a, &b| kl[b].partial_cmp(&kl[a]).unwrap());
    // `barh(index[KL > 0.03])`, then `barh(index[KL <= 0.03])`: the categories in that order
    let (above, below): (Vec<usize>, Vec<usize>) = order.iter().partition(|&&i| kl[i] > 0.03);
    let rows: Vec<usize> = above.iter().chain(&below).copied().collect();
    if !rows.iter().any(|&i| kl[i].is_finite()) {
        return finish_no_data(PATH, KL, fmts);
    }
    let label = |i: usize| super::clean_label(&obs.rows[i]);
    let bars = |sel: &[usize], value: &dyn Fn(usize) -> f64| -> Result<Dataset> {
        let names: Vec<String> = sel.iter().map(|&i| label(i)).collect();
        let ds = Dataset::new().with_column("mRNA", names).plot()?;
        ds.with_column(KL, sel.iter().map(|&i| value(i)).collect::<Vec<_>>())
            .plot()
    };
    // every row first, invisible, so that the rows keep matplotlib's order (charton orders categories as met)
    let ch = Chart::build(bars(&rows, &|_| 0.0)?)
        .plot()?
        .mark_bar()
        .plot()?
        .configure_bar(|b| b.with_opacity(0.0).with_stroke_width(0.0))
        .encode((alt::x("mRNA"), alt::y(KL)));
    let mut layers: Vec<LayeredChart> = vec![ch.plot()?.into()];
    for (sel, color) in [(&above, VERMILION), (&below, BLUE)] {
        let sel: Vec<usize> = sel.iter().copied().filter(|&i| kl[i].is_finite()).collect();
        if sel.is_empty() {
            continue;
        }
        let ch = Chart::build(bars(&sel, &|i| kl[i])?)
            .plot()?
            .mark_bar()
            .plot()?
            .configure_bar(|b| b.with_color(color).with_opacity(0.6))
            .encode((alt::x("mRNA"), alt::y(KL)));
        layers.push(ch.plot()?.into());
    }
    let chart = stack(layers)
        .coord_flip()
        .with_x_label("mRNA")
        .with_y_label(KL);
    finish_chart(
        PATH,
        chart,
        "",
        (SQUARE.0, rows_height(obs.rows.len())),
        fmts,
    )
}

/// `sns.boxplot` of one column (NaN left out): quartiles by linear interpolation, whiskers to the furthest value
/// within 1.5 IQR, the rest as outliers (charton's box statistic is the same).
pub fn boxplot(
    path: &str,
    title: &str,
    ylabel: &str,
    xlabel: &str,
    values: &[f64],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return finish_no_data(path, title, fmts);
    }
    let ds = Dataset::new()
        .with_column("g", vec![String::new(); v.len()])
        .plot()?;
    let ds = ds.with_column(ylabel, v).plot()?;
    let ch = Chart::build(ds).plot()?;
    let ch = ch
        .mark_boxplot()
        .plot()?
        .configure_boxplot(|b| b.with_color(style::OKABE_ITO[3]).with_stroke(style::INK))
        .encode((alt::x("g"), alt::y(ylabel)));
    let chart = LayeredChart::from(ch.plot()?)
        .with_x_label(xlabel)
        .with_y_label(ylabel);
    finish_chart(path, chart, title, SQUARE, fmts)
}

/// `sns.ecdfplot(stat='proportion')`: the step function of the sorted values (NaN left out), from 0 to 1.
pub fn ecdf(path: &str, xlabel: &str, values: &[f64], fmts: &[PlotFormat]) -> Result<PlotSet> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| !x.is_nan()).collect();
    if v.iter().all(|x| !x.is_finite()) {
        return finish_no_data(path, "", fmts);
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len() as f64;
    let (mut x, mut y) = (vec![v[0]], vec![0.0]);
    for (i, val) in v.iter().enumerate() {
        x.push(*val);
        y.push((i + 1) as f64 / n);
    }
    let ds = Dataset::new().with_column(xlabel, x).plot()?;
    let ds = ds.with_column("Cumulative Probability", y).plot()?;
    let ch = Chart::build(ds).plot()?;
    let ch = ch
        .mark_line()
        .plot()?
        .configure_line(|l| {
            l.with_color(style::OKABE_ITO[5])
                .with_stroke_width(1.6)
                .with_interpolation(PathInterpolation::StepAfter)
        })
        .encode((alt::x(xlabel), alt::y("Cumulative Probability")));
    let chart = LayeredChart::from(ch.plot()?)
        .with_x_label(xlabel)
        .with_y_label("Cumulative Probability")
        .with_y_domain(-0.05, 1.05);
    finish_chart(path, chart, "", SQUARE, fmts)
}

/// `plot_time_wise_residuals`: a line per target over the time points (categorical, equally spaced); a target
/// with a residual above its mean |residual| is drawn solid in its colour (`tab10(linspace(0, 1, n))`, here the
/// Okabe–Ito colours sampled the same way), the others dotted grey.
pub fn time_wise_residuals(r: &Series, fmts: &[PlotFormat]) -> Result<PlotSet> {
    const PATH: &str = "Time_Wise_Residuals";
    if r.rows.is_empty() || r.times.is_empty() {
        return finish_no_data(PATH, "", fmts);
    }
    let n = r.rows.len();
    let xs: Vec<f64> = (0..r.times.len()).map(|j| j as f64).collect();
    let mut layers = Vec::new();
    for (i, row) in r.values.iter().enumerate() {
        let abs: Vec<f64> = row.iter().map(|v| v.abs()).collect();
        let mean = pandas_row_sum(&abs) / abs.iter().filter(|v| !v.is_nan()).count() as f64;
        let pos = if n > 1 {
            i as f64 / (n - 1) as f64
        } else {
            0.0
        };
        let c = style::OKABE_ITO[((pos * 8.0) as usize).min(7)];
        let xy = ("Time Points", "Residuals");
        if row.iter().any(|v| *v > mean) {
            layers.push(line_layer(&xs, row, xy, c, &[], 1.0, 1.6)?);
        } else {
            layers.push(line_layer(&xs, row, xy, "#d3d3d3", &[1.5, 2.5], 1.0, 1.6)?);
        }
    }
    let ticks: Vec<(f64, String)> = xs
        .iter()
        .zip(&r.times)
        .map(|(x, t)| (*x, super::clean_label(t)))
        .collect();
    let m = r.times.len() as f64;
    let chart = stack(layers)
        .with_x_label("Time Points")
        .with_y_label("Residuals")
        .with_x_ticks(ticks)
        .with_x_domain(-0.05 * m, m - 1.0 + 0.05 * m);
    finish_chart(PATH, chart, "", SQUARE, fmts)
}
