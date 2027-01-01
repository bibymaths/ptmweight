//! KinOpt 0.14.0's static figures (owner's scope, PROGRESS R29), from the tables of the results workbook as
//! KinOpt reads them back: `kinopt.local.exporter.plotout` (multistart, per protein: fit, cumulative,
//! autocorrelation, histogram and Q-Q of the residuals), `kinopt.optimality.checks` (constraint residuals,
//! observed range) and `kinopt.fitanalysis.helpers.postfit` (goodness of fit, KL divergence, PCA per protein,
//! parameter distributions, residual summaries). Not drawn: the t-SNE plots, `sankey.html`, `report.html`.
//!
//! The same data, axes, labels, titles, groupings and transforms; the style is ptmweight's. matplotlib markers
//! charton has no shape for are replaced: ▼ by a diamond. Text labels are placed beside their point (KinOpt
//! spreads them with adjustText). Files: KinOpt's names, in its folders (`report = true`: `General/` and one
//! folder per protein, as `organize_output_files`), with each format's extension.
use charton::prelude::*;
use charton::scale::ScaleDomain;

use super::{
    clean_label, finish, finish_no_data, formats, style, theme, ChartonResult, PlotFormat, PlotSet,
    Result,
};
use crate::config::KinoptConfig;
use crate::inputs::kinopt::format_time;
use crate::out::kinopt::KinoptReport;
use crate::out::table::{Col, Table};
use crate::plots::common::{multistart_fun_vs_rank_runtime, StartRow};

pub mod stats;
use stats::*;

/// No padding beyond an explicit domain (the domains below already carry matplotlib's margins).
const TIGHT: Expansion = Expansion {
    mult: (0.0, 0.0),
    add: (0.0, 0.0),
};
const SITE: &str = "Residue_Position";
/// `CONSTRAINT_TOL` of `kinopt.optimality.checks`.
const CONSTRAINT_TOL: f64 = 1e-10;
const VERMILION: &str = "#d55e00";
const BLUE: &str = "#0072b2";
const GREEN: &str = "#009e73";
const SKY: &str = "#56b4e9";
const ORANGE: &str = "#e69f00";
const GREY: &str = "#999999";
const TOP: [&str; 5] = [VERMILION, BLUE, GREEN, ORANGE, "#cc79a7"];
const BOTTOM: [&str; 5] = [SKY, "#f0e442", "#000000", "#882255", "#44aa99"];

/// The workbook sheets the figures read.
pub struct Sheets {
    /// The times, in minutes.
    pub times: Vec<f64>,
    /// Observed/Estimated: the gene of each row.
    pub gene: Vec<String>,
    /// Observed/Estimated: the phosphosite of each row.
    pub psite: Vec<String>,
    /// The Observed series, per row.
    pub observed: Vec<Vec<f64>>,
    /// The Estimated series, per row.
    pub estimated: Vec<Vec<f64>>,
    /// The Residuals series, per row.
    pub residuals: Vec<Vec<f64>>,
    /// Alpha Values: the gene of each edge.
    pub a_gene: Vec<String>,
    /// Alpha Values: the phosphosite of each edge.
    pub a_psite: Vec<String>,
    /// Alpha Values: the kinase of each edge.
    pub a_kinase: Vec<String>,
    /// Alpha Values: α of each edge.
    pub alpha: Vec<f64>,
    /// Beta Values: the kinase of each row.
    pub b_kinase: Vec<String>,
    /// `None`: the kinase's protein series.
    pub b_psite: Vec<Option<String>>,
    /// Beta Values: β of each row.
    pub beta: Vec<f64>,
    /// The multistart's starts (objective, status), for the multistart figures.
    pub starts: Vec<StartRow>,
}

fn strs(t: &Table, name: &str) -> Vec<String> {
    match t.get(name) {
        Some(Col::Str(v)) => v
            .iter()
            .map(|s| s.clone().unwrap_or_else(|| "nan".into()))
            .collect(),
        _ => vec![],
    }
}

fn nums(t: &Table, name: &str) -> Vec<f64> {
    match t.get(name) {
        Some(Col::F64(v)) => v.iter().map(|x| x.unwrap_or(f64::NAN)).collect(),
        Some(Col::I64(v)) => v.iter().map(|x| x.map_or(f64::NAN, |x| x as f64)).collect(),
        Some(Col::Bool(v)) => v
            .iter()
            .map(|x| x.map_or(f64::NAN, |x| x as u8 as f64))
            .collect(),
        _ => vec![],
    }
}

impl Sheets {
    /// The sheets of a KinOpt report, at `times`.
    pub fn from_report(report: &KinoptReport, times: &[f64]) -> Result<Sheets> {
        let sheet = |n: &str| {
            report
                .sheets
                .iter()
                .find(|(k, _)| k == n)
                .map(|(_, t)| t)
                .ok_or_else(|| format!("plots: no sheet {n}"))
        };
        let series = |t: &Table| -> Vec<Vec<f64>> {
            let cols: Vec<Vec<f64>> = times.iter().map(|tm| nums(t, &format_time(*tm))).collect();
            (0..t.rows())
                .map(|i| {
                    cols.iter()
                        .map(|c| c.get(i).copied().unwrap_or(f64::NAN))
                        .collect()
                })
                .collect()
        };
        let (obs, est, res) = (sheet("Observed")?, sheet("Estimated")?, sheet("Residuals")?);
        let (a, b) = (sheet("Alpha Values")?, sheet("Beta Values")?);
        let m = &report.multistart_summary;
        let (rank, fun, rt, ok, cv) = (
            nums(m, "rank"),
            nums(m, "fun"),
            nums(m, "runtime_s"),
            nums(m, "success"),
            nums(m, "constr_violation"),
        );
        Ok(Sheets {
            times: times.to_vec(),
            gene: strs(obs, "GeneID"),
            psite: strs(obs, "Psite"),
            observed: series(obs),
            estimated: series(est),
            residuals: series(res),
            a_gene: strs(a, "Gene"),
            a_psite: strs(a, "Psite"),
            a_kinase: strs(a, "Kinase"),
            alpha: nums(a, "Alpha"),
            b_kinase: strs(b, "Kinase"),
            b_psite: match b.get("Psite") {
                Some(Col::Str(v)) => v.clone(),
                _ => vec![],
            },
            beta: nums(b, "Beta"),
            starts: (0..rank.len())
                .map(|i| StartRow {
                    rank: rank[i] as i64,
                    fun: fun[i],
                    runtime_s: rt[i],
                    success: ok[i] == 1.0,
                    constr_violation: cv[i],
                })
                .collect(),
        })
    }
}

/// `organize_output_files`: a file `<gene>_...` of a fitted gene goes to `<gene>/` (longest gene first), any
/// other to `General/`.
fn organize(name: &str, genes: &[String]) -> String {
    match genes.iter().find(|g| name.starts_with(&format!("{g}_"))) {
        Some(g) => format!("{g}/{name}"),
        None => format!("General/{name}"),
    }
}

fn unique(v: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in v {
        if !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

/// Every KinOpt figure of a run, in the order KinOpt writes them, gated as KinOpt gates them: `plots` (multistart
/// and per protein), always (constraint residuals, observed range), `fit_analysis` (the rest).
/// The path of a figure named `name`: KinOpt's `organize_output_files` layout with `report`, else flat.
pub fn figure_path(cfg: &KinoptConfig, sheets: &Sheets) -> impl Fn(&str) -> String {
    let mut genes = unique(&sheets.gene);
    genes.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let report = cfg.report;
    move |name: &str| {
        if report {
            organize(name, &genes)
        } else {
            name.to_string()
        }
    }
}

/// KinOpt's figures (the Python tool's set) in the formats `fmts`.
pub fn kinopt_plots(cfg: &KinoptConfig, sheets: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    formats(fmts)?;
    let d = sheets;
    let mut genes = unique(&d.gene);
    let order = genes.clone();
    genes.sort_by_key(|g| std::cmp::Reverse(g.len()));
    let path = |name: &str| {
        if cfg.report {
            organize(name, &genes)
        } else {
            name.to_string()
        }
    };
    let mut set = PlotSet::default();
    if cfg.plots {
        set.extend(multistart_fun_vs_rank_runtime(
            &path("multistart_fun_vs_rank_runtime"),
            &d.starts,
            fmts,
        )?);
        for g in &order {
            let rows: Vec<usize> = (0..d.gene.len()).filter(|&i| &d.gene[i] == g).collect();
            let ps: Vec<String> = rows.iter().map(|&i| clean_label(&d.psite[i])).collect();
            let pick = |m: &[Vec<f64>]| rows.iter().map(|&i| m[i].clone()).collect::<Vec<_>>();
            let (obs, est, res) = (pick(&d.observed), pick(&d.estimated), pick(&d.residuals));
            set.extend(fit(
                &path(&format!("{g}_fit_")),
                g,
                &ps,
                &obs,
                &est,
                &d.times,
                fmts,
            )?);
            set.extend(cumulative(
                &path(&format!("{g}_cumulative_residuals_")),
                g,
                &ps,
                &res,
                &d.times,
                fmts,
            )?);
            set.extend(autocorrelation(
                &path(&format!("{g}_autocorrelation_residuals_")),
                g,
                &ps,
                &res,
                d.times.len(),
                fmts,
            )?);
            set.extend(histogram_residuals(
                &path(&format!("{g}_histogram_residuals_")),
                g,
                &ps,
                &res,
                fmts,
            )?);
            set.extend(qqplot(
                &path(&format!("{g}_qqplot_residuals_")),
                g,
                &ps,
                &res,
                fmts,
            )?);
        }
    }
    set.extend(constraint_residuals(
        &path("constraint_residuals"),
        d,
        fmts,
    )?);
    set.extend(observed_range(&path("observed_range"), d, fmts)?);
    if cfg.fit_analysis {
        set.extend(goodness_of_fit(&path("Goodness_of_Fit"), d, fmts)?);
        set.extend(kld(&path("kld"), d, fmts)?);
        for (group, rows) in pca_groups(d) {
            set.extend(pca_plot(
                &path(&format!("PCA_{group}")),
                &group,
                &rows,
                fmts,
            )?);
        }
        // every β, the protein series' included (KinOpt loses those: its label is NaN in pandas; R32)
        let beta = d.beta.clone();
        let alpha = d.alpha.clone();
        set.extend(distribution(
            &path("distribution_parameters"),
            &alpha,
            &beta,
            fmts,
        )?);
        set.extend(boxplot(&path("boxplot_parameters"), &alpha, &beta, fmts)?);
        set.extend(cdf(&path("cdf_parameters"), &alpha, &beta, fmts)?);
        set.extend(violin(&path("violin_parameters"), d, fmts)?);
        set.extend(time_residuals(&path("time_residuals"), d, fmts)?);
        set.extend(variance_residuals(&path("variance_residuals"), d, fmts)?);
        set.extend(error_trends(&path("error_trends"), d, fmts)?);
        set.extend(residual_profiles(&path("residual_profiles"), d, fmts)?);
    }
    Ok(set)
}

// ------------------------------------------------------------------------------------------- chart helpers

enum V {
    F(Vec<f64>),
    S(Vec<String>),
}

fn ds(cols: Vec<(&str, V)>) -> Result<Dataset> {
    let mut d = Dataset::new();
    for (n, v) in cols {
        d = match v {
            V::F(x) => d.with_column(n, x),
            V::S(x) => d.with_column(n, x),
        }
        .plot()?;
    }
    Ok(d)
}

/// Colour of a layer: one literal colour, or a category column with its domain (legend order).
enum Paint<'a> {
    Lit(&'static str),
    Cat(Vec<String>, &'a [String]),
}

/// One layer of `mark` with the encodings `x`, `y` (+ the extra ones) and `paint`.
macro_rules! layer {
    ($cols:expr, $paint:expr, $mark:ident, $conf:ident, $set:ident, |$m:ident| $f:expr, $($e:expr),+) => {{
        let mut cols = $cols;
        let lit = match &$paint {
            Paint::Lit(c) => Some(*c),
            Paint::Cat(c, _) => {
                cols.push(("c", V::S(c.clone())));
                None
            }
        };
        let c = Chart::build(ds(cols)?).plot()?.$mark().plot()?;
        let l: LayeredChart = match (lit, &$paint) {
            (Some(col), _) => c.$conf(|$m| { let $m = $f; $m.$set(col) })
                .encode(($($e),+)).plot()?.into(),
            (None, Paint::Cat(_, dom)) => c.$conf(|$m| $f)
                .encode(($($e),+, alt::color("c").with_domain(ScaleDomain::Discrete(dom.to_vec()))))
                .plot()?.into(),
            _ => unreachable!(),
        };
        l
    }};
}

fn points(
    x: Vec<f64>,
    y: Vec<f64>,
    paint: Paint,
    shape: PointShape,
    size: f64,
    opacity: f64,
    edge: bool,
) -> Result<LayeredChart> {
    Ok(layer!(
        vec![("x", V::F(x)), ("y", V::F(y))],
        paint,
        mark_point,
        configure_point,
        with_color,
        |p| {
            let p = p
                .with_shape(shape)
                .with_size(size)
                .with_opacity(opacity)
                .with_dodge(false);
            if edge {
                p.with_stroke(style::INK).with_stroke_width(0.5)
            } else {
                p
            }
        },
        alt::x("x"),
        alt::y("y")
    ))
}

/// Points at categorical x positions.
fn cat_points(
    x: Vec<String>,
    dom_x: &[String],
    y: Vec<f64>,
    paint: Paint,
    shape: PointShape,
) -> Result<LayeredChart> {
    Ok(layer!(
        vec![("x", V::S(x)), ("y", V::F(y))],
        paint,
        mark_point,
        configure_point,
        with_color,
        |p| p
            .with_shape(shape)
            .with_size(5.0)
            .with_opacity(0.7)
            .with_dodge(false),
        alt::x("x").with_domain(ScaleDomain::Discrete(dom_x.to_vec())),
        alt::y("y")
    ))
}

/// A polyline in row order per `group`.
fn path(
    x: Vec<f64>,
    y: Vec<f64>,
    group: Vec<String>,
    paint: Paint,
    width: f64,
    dash: Vec<f64>,
    opacity: f64,
) -> Result<LayeredChart> {
    Ok(layer!(
        vec![("x", V::F(x)), ("y", V::F(y)), ("g", V::S(group))],
        paint,
        mark_path,
        configure_path,
        with_stroke,
        |p| p
            .with_stroke_width(width)
            .with_dash(dash.clone())
            .with_opacity(opacity),
        alt::x("x"),
        alt::y("y"),
        alt::path_group("g")
    ))
}

/// Filled polygons, one per `group`.
fn polygons(
    x: Vec<f64>,
    y: Vec<f64>,
    group: Vec<String>,
    paint: Paint,
    opacity: f64,
    stroke: &'static str,
) -> Result<LayeredChart> {
    let cols = vec![("x", V::F(x)), ("y", V::F(y)), ("g", V::S(group))];
    // the polygon mark names its colour `fill`
    let mut cols = cols;
    let c = match &paint {
        Paint::Lit(c) => {
            let ch = Chart::build(ds(cols)?).plot()?.mark_polygon().plot()?;
            ch.configure_polygon(|p| {
                p.with_fill(*c)
                    .with_opacity(opacity)
                    .with_stroke(stroke)
                    .with_stroke_width(0.5)
            })
            .encode((alt::x("x"), alt::y("y"), alt::path_group("g")))
            .plot()?
            .into()
        }
        Paint::Cat(v, dom) => {
            cols.push(("c", V::S(v.clone())));
            let ch = Chart::build(ds(cols)?).plot()?.mark_polygon().plot()?;
            ch.configure_polygon(|p| {
                p.with_opacity(opacity)
                    .with_stroke(stroke)
                    .with_stroke_width(0.5)
            })
            .encode((
                alt::x("x"),
                alt::y("y"),
                alt::path_group("g"),
                alt::color("c").with_domain(ScaleDomain::Discrete(dom.to_vec())),
            ))
            .plot()?
            .into()
        }
    };
    Ok(c)
}

/// Rectangles `(x0, x1, y0, y1)` as polygons.
fn rects(
    r: &[(f64, f64, f64, f64)],
    cats: Option<(Vec<String>, &[String])>,
    lit: &'static str,
    opacity: f64,
    stroke: &'static str,
) -> Result<LayeredChart> {
    let (mut x, mut y, mut g, mut c) = (vec![], vec![], vec![], vec![]);
    for (i, &(x0, x1, y0, y1)) in r.iter().enumerate() {
        for (a, b) in [(x0, y0), (x1, y0), (x1, y1), (x0, y1)] {
            x.push(a);
            y.push(b);
            g.push(format!("r{i}"));
            if let Some((cv, _)) = &cats {
                c.push(cv[i].clone());
            }
        }
    }
    let paint = match &cats {
        Some((_, dom)) => Paint::Cat(c, dom),
        None => Paint::Lit(lit),
    };
    polygons(x, y, g, paint, opacity, stroke)
}

/// Vertical rules from `y` to `y2` at `x`.
fn rules(
    x: Vec<f64>,
    y: Vec<f64>,
    y2: Vec<f64>,
    paint: Paint,
    width: f64,
    ylog: bool,
) -> Result<LayeredChart> {
    let yenc = if ylog {
        alt::y("y").with_scale(Scale::Log)
    } else {
        alt::y("y")
    };
    Ok(layer!(
        vec![("x", V::F(x)), ("y", V::F(y)), ("y2", V::F(y2))],
        paint,
        mark_rule,
        configure_rule,
        with_color,
        |r| r.with_stroke_width(width),
        alt::x("x"),
        yenc.clone(),
        alt::y2("y2")
    ))
}

fn texts(
    x: Vec<f64>,
    y: Vec<f64>,
    t: Vec<String>,
    size: f64,
    anchor: &'static str,
) -> Result<LayeredChart> {
    let d = ds(vec![("x", V::F(x)), ("y", V::F(y)), ("t", V::S(t))])?;
    Ok(Chart::build(d)
        .plot()?
        .mark_text()
        .plot()?
        .configure_text(|m| m.with_size(size).with_color(style::INK).with_anchor(anchor))
        .encode((alt::x("x"), alt::y("y"), alt::text("t")))
        .plot()?
        .into())
}

/// The palette of a chart whose categories have fixed colours: charton gives colours to the categories in the
/// order they first appear across the layers, whatever the encoding's domain says.
fn palette_by(appearance: &[String], colour: impl Fn(&str) -> &'static str) -> Vec<&'static str> {
    unique(appearance).iter().map(|c| colour(c)).collect()
}

fn stack(layers: Vec<LayeredChart>) -> Option<LayeredChart> {
    layers.into_iter().reduce(|a, b| a.and(b))
}

fn done(
    path: &str,
    chart: LayeredChart,
    title: &str,
    size: (u32, u32),
    fmts: &[PlotFormat],
    palette: Option<Vec<&'static str>>,
) -> Result<PlotSet> {
    let svg = chart
        .with_size(size.0, size.1)
        .configure_theme(|t| match palette {
            Some(p) => theme(t).with_palette(p),
            None => theme(t),
        })
        .with_title(clean_label(title))
        .to_svg()
        .plot()?;
    finish(path, svg, fmts)
}

/// The part of the segment `a`–`b` inside the box `(x0, x1, y0, y1)` (Liang–Barsky), if any.
fn clip(a: (f64, f64), b: (f64, f64), r: (f64, f64, f64, f64)) -> Option<((f64, f64), (f64, f64))> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [
        (-dx, a.0 - r.0),
        (dx, r.1 - a.0),
        (-dy, a.1 - r.2),
        (dy, r.3 - a.1),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 < t1).then_some((
        (a.0 + t0 * dx, a.1 + t0 * dy),
        (a.0 + t1 * dx, a.1 + t1 * dy),
    ))
}

fn finite_range(v: impl IntoIterator<Item = f64>) -> Option<(f64, f64)> {
    let (lo, hi) = v
        .into_iter()
        .filter(|x| x.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| {
            (a.min(x), b.max(x))
        });
    (lo <= hi).then_some((lo, hi))
}

/// matplotlib's default margins (5% of the data range on each side).
fn pad(lo: f64, hi: f64, m: f64) -> (f64, f64) {
    let r = if hi > lo { hi - lo } else { lo.abs().max(1.0) };
    (lo - m * r, hi + m * r)
}

fn idx_ticks(labels: &[String]) -> Vec<(f64, String)> {
    labels
        .iter()
        .enumerate()
        .map(|(i, l)| (i as f64, clean_label(l)))
        .collect()
}

/// Every `k`-th tick so at most `max` labels show (seaborn's heatmap thins its labels the same way).
fn thin(t: Vec<(f64, String)>, max: usize) -> Vec<(f64, String)> {
    let k = t.len().div_ceil(max).max(1);
    t.into_iter().step_by(k).collect()
}

fn no_ticks() -> Vec<(f64, String)> {
    Vec::new()
}

// ---------------------------------------------------------------------------------------- per protein

/// `plot_fits_for_gene`: observed (dashed, squares) and estimated (solid) per site; left the first 7 time
/// points, right all of them with ticks from the 10th on; one y axis.
fn fit(
    path_: &str,
    gene: &str,
    ps: &[String],
    obs: &[Vec<f64>],
    est: &[Vec<f64>],
    times: &[f64],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let Some((lo, hi)) = finite_range(obs.iter().chain(est).flatten().copied()) else {
        return finish_no_data(path_, gene, fmts);
    };
    let (ylo, yhi) = pad(lo, hi, 0.05);
    let panel = |k: usize, ticks: Vec<(f64, String)>, legend: bool| -> Result<LayeredChart> {
        let mut ls = Vec::new();
        for (m, observed) in [(obs, true), (est, false)] {
            let (mut x, mut y, mut c, mut g) = (vec![], vec![], vec![], vec![]);
            for (i, p) in ps.iter().enumerate() {
                for j in 0..k {
                    if m[i][j].is_finite() {
                        x.push(times[j]);
                        y.push(m[i][j]);
                        c.push(p.clone());
                        g.push(p.clone());
                    }
                }
            }
            if x.is_empty() {
                continue;
            }
            if observed {
                ls.push(path(
                    x.clone(),
                    y.clone(),
                    g,
                    Paint::Cat(c.clone(), ps),
                    1.5,
                    vec![5.0, 3.0],
                    0.5,
                )?);
                ls.push(points(
                    x,
                    y,
                    Paint::Cat(c, ps),
                    PointShape::Square,
                    5.0,
                    0.5,
                    true,
                )?);
            } else {
                ls.push(path(x, y, g, Paint::Cat(c, ps), 2.0, vec![], 1.0)?);
            }
        }
        let (xlo, xhi) = pad(times[0], times[k - 1], 0.05);
        Ok(stack(ls)
            .expect("finite values")
            .with_x_label("Time (minutes)")
            .with_color_label(SITE)
            .with_x_domain(xlo, xhi)
            .with_x_expand(TIGHT)
            .with_y_domain(ylo, yhi)
            .with_y_expand(TIGHT)
            .with_x_ticks(ticks)
            .with_grid(true)
            .with_show_legend(legend)
            .with_title(clean_label(gene))
            .configure_theme(theme))
    };
    let k = times.len().min(7);
    let left = panel(
        k,
        times[..k]
            .iter()
            .map(|t| (*t, format_timepoint(*t)))
            .collect(),
        true,
    )?
    .with_y_label("");
    let right = panel(
        times.len(),
        times
            .iter()
            .skip(9)
            .map(|t| (*t, format_timepoint(*t)))
            .collect(),
        false,
    )?
    .with_y_label("Phosphorylation Level (FC)");
    let svg = Composition::hconcat(vec![left, right])
        .with_align(Align::All)
        .with_resolve(Resolve::Independent)
        .with_legend_position(LegendPosition::Right)
        .with_legend_from(0, 0)
        .with_size(1280, 640)
        .configure_theme(theme)
        .to_svg()
        .plot()?;
    finish(path_, svg, fmts)
}

/// `plot_cumulative_residuals`: the running sum of the residuals per site.
fn cumulative(
    path_: &str,
    gene: &str,
    ps: &[String],
    res: &[Vec<f64>],
    times: &[f64],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let (mut x, mut y, mut c) = (vec![], vec![], vec![]);
    for (i, p) in ps.iter().enumerate() {
        let mut s = 0.0;
        for (j, r) in res[i].iter().enumerate() {
            s += r;
            if s.is_finite() {
                x.push(times[j]);
                y.push(s);
                c.push(p.clone());
            }
        }
    }
    if x.is_empty() {
        return finish_no_data(path_, gene, fmts);
    }
    let chart = path(
        x.clone(),
        y.clone(),
        c.clone(),
        Paint::Cat(c.clone(), ps),
        1.5,
        vec![],
        0.8,
    )?
    .and(points(
        x,
        y,
        Paint::Cat(c, ps),
        PointShape::Circle,
        4.0,
        0.8,
        true,
    )?)
    .with_x_label("Time (minutes)")
    .with_y_label("Cumulative Residuals")
    .with_color_label(SITE)
    .with_grid(true);
    done(path_, chart, gene, (640, 640), fmts, None)
}

/// `plot_autocorrelation_residuals`: statsmodels' `plot_acf` per site on one axis, `len(times) - 1` lags, the
/// 97% Bartlett band (`alpha=0.03`) around 0, y from -1 to 1.
fn autocorrelation(
    path_: &str,
    gene: &str,
    ps: &[String],
    res: &[Vec<f64>],
    nt: usize,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let nl = nt.saturating_sub(1);
    let mut ls = Vec::new();
    let (mut px, mut py, mut pc) = (vec![], vec![], vec![]);
    let (mut sx, mut sy, mut sy2, mut sc) = (vec![], vec![], vec![], vec![]);
    let (mut bx, mut by, mut bg, mut bc) = (vec![], vec![], vec![], vec![]);
    for (i, p) in ps.iter().enumerate() {
        if nt == 0 || res[i].iter().any(|v| !v.is_finite()) {
            continue;
        }
        let (r, half) = acf(&res[i], nl, 0.03);
        if !r[0].is_finite() {
            continue;
        }
        for (k, v) in r.iter().enumerate() {
            px.push(k as f64);
            py.push(*v);
            pc.push(p.clone());
            sx.push(k as f64);
            sy.push(0.0);
            sy2.push(*v);
            sc.push(p.clone());
        }
        if nl >= 2 {
            let mut lags: Vec<f64> = (1..=nl).map(|k| k as f64).collect();
            lags[0] -= 0.5;
            lags[nl - 1] += 0.5;
            let up: Vec<(f64, f64)> = lags.iter().zip(&half[1..]).map(|(l, h)| (*l, *h)).collect();
            for &(l, h) in up
                .iter()
                .map(|(l, h)| (*l, h.min(1.0)))
                .collect::<Vec<_>>()
                .iter()
                .chain(
                    up.iter()
                        .rev()
                        .map(|(l, h)| (*l, -h.min(1.0)))
                        .collect::<Vec<_>>()
                        .iter(),
                )
            {
                bx.push(l);
                by.push(h);
                bg.push(p.clone());
                bc.push(p.clone());
            }
        }
    }
    if px.is_empty() {
        return finish_no_data(path_, gene, fmts);
    }
    if !bx.is_empty() {
        ls.push(polygons(bx, by, bg, Paint::Cat(bc, ps), 0.25, "none")?);
    }
    ls.push(rules(sx, sy, sy2, Paint::Cat(sc, ps), 1.0, false)?);
    let xhi = if nl >= 2 { nl as f64 + 0.5 } else { nl as f64 };
    ls.push(path(
        vec![-1e3, 1e3],
        vec![0.0, 0.0],
        vec!["0".into(); 2],
        Paint::Lit(style::INK),
        1.0,
        vec![],
        1.0,
    )?);
    ls.push(points(
        px,
        py,
        Paint::Cat(pc, ps),
        PointShape::Circle,
        4.0,
        1.0,
        false,
    )?);
    let (xlo, xhi) = pad(0.0, xhi, 0.05);
    let chart = stack(ls)
        .unwrap()
        .with_x_domain(xlo, xhi)
        .with_x_expand(TIGHT)
        .with_y_domain(-1.0, 1.0)
        .with_y_expand(TIGHT)
        .with_x_label("Lags")
        .with_y_label("Autocorrelation")
        .with_show_legend(false);
    done(path_, chart, gene, (640, 640), fmts, None)
}

/// `plot_histogram_residuals`: seaborn `histplot(bins=20, kde=True)` per site on one axis; the KDE (cut 0, 200
/// points) scaled to the counts.
fn histogram_residuals(
    path_: &str,
    gene: &str,
    ps: &[String],
    res: &[Vec<f64>],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let mut bars = Vec::new();
    let mut bc = Vec::new();
    let (mut kx, mut ky, mut kc) = (vec![], vec![], vec![]);
    for (i, p) in ps.iter().enumerate() {
        let v: Vec<f64> = res[i].iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            continue;
        }
        let (edges, counts) = histogram(&v, 20);
        for b in 0..20 {
            if counts[b] > 0.0 {
                bars.push((edges[b], edges[b + 1], 0.0, counts[b]));
                bc.push(p.clone());
            }
        }
        if let Some((grid, dens)) = kde(&v, 0.0, 200) {
            let scale = v.len() as f64 * (edges[1] - edges[0]);
            for (g, d) in grid.iter().zip(dens) {
                kx.push(*g);
                ky.push(d * scale);
                kc.push(p.clone());
            }
        }
    }
    if bars.is_empty() {
        return finish_no_data(path_, gene, fmts);
    }
    let mut ls = vec![rects(&bars, Some((bc, ps)), "", 0.8, "#ffffff")?];
    if !kx.is_empty() {
        ls.push(path(
            kx,
            ky,
            kc.clone(),
            Paint::Cat(kc, ps),
            1.5,
            vec![],
            1.0,
        )?);
    }
    let chart = stack(ls)
        .unwrap()
        .with_x_label("Residuals")
        .with_y_label("Frequency")
        .with_color_label(SITE)
        .with_grid(true);
    done(path_, chart, gene, (640, 640), fmts, None)
}

/// `plot_qqplot_residuals`: statsmodels `qqplot(line='s')` per site: sorted residuals against
/// `norm.ppf(i / (n + 1))`, and the line `x * std + mean` (population std).
fn qqplot(
    path_: &str,
    gene: &str,
    ps: &[String],
    res: &[Vec<f64>],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let (mut x, mut y, mut c) = (vec![], vec![], vec![]);
    let (mut lx, mut ly, mut lc) = (vec![], vec![], vec![]);
    for (i, p) in ps.iter().enumerate() {
        let mut v: Vec<f64> = res[i].iter().copied().filter(|x| x.is_finite()).collect();
        if v.is_empty() {
            continue;
        }
        v.sort_by(f64::total_cmp);
        let n = v.len();
        let (m, s) = (mean(&v), libm::sqrt(var(&v, 0)));
        for (k, val) in v.iter().enumerate() {
            let q = norm_ppf((k + 1) as f64 / (n + 1) as f64);
            x.push(q);
            y.push(*val);
            c.push(p.clone());
            lx.push(q);
            ly.push(q * s + m);
            lc.push(p.clone());
        }
    }
    if x.is_empty() {
        return finish_no_data(path_, gene, fmts);
    }
    let chart = points(x, y, Paint::Cat(c, ps), PointShape::Circle, 4.0, 1.0, false)?
        .and(path(
            lx,
            ly,
            lc.clone(),
            Paint::Cat(lc, ps),
            1.5,
            vec![],
            1.0,
        )?)
        .with_x_label("Theoretical Quantiles")
        .with_y_label("Sample Quantiles")
        .with_show_legend(false);
    done(path_, chart, gene, (640, 640), fmts, None)
}

// ------------------------------------------------------------------------------------------- checks

/// `plot_constraint_residuals`: |Σα − 1| per site and |Σβ − 1| per kinase (pandas' group sums, groups in
/// order of appearance), floored at 1e-3 × tolerance on a log axis; above the tolerance in vermilion.
fn constraint_residuals(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let groups = |keys: Vec<String>, v: &[f64]| -> (Vec<String>, Vec<f64>) {
        let labels = unique(&keys);
        let sums = labels
            .iter()
            .map(|l| {
                (kahan_sum(keys.iter().zip(v).filter(|(k, _)| *k == l).map(|(_, x)| *x)) - 1.0)
                    .abs()
            })
            .collect();
        (labels, sums)
    };
    let a = groups(
        d.a_gene
            .iter()
            .zip(&d.a_psite)
            .map(|(g, p)| format!("{g} {p}"))
            .collect(),
        &d.alpha,
    );
    let b = groups(d.b_kinase.clone(), &d.beta);
    let tol_label = format!("tolerance {}", crate::warning::py_gp(CONSTRAINT_TOL, 6));
    let dom: Vec<String> = vec![
        "above tolerance".into(),
        "within tolerance".into(),
        tol_label.clone(),
    ];
    let panel = |(labels, vals): &(Vec<String>, Vec<f64>), title: &str| -> Result<LayeredChart> {
        if labels.is_empty() {
            return Ok(path(
                vec![0.0, 1.0],
                vec![CONSTRAINT_TOL; 2],
                vec!["t".into(); 2],
                Paint::Cat(vec![tol_label.clone(); 2], &dom),
                1.0,
                vec![5.0, 3.0],
                1.0,
            )?
            .with_title(title)
            .configure_theme(|t| theme(t).with_palette(vec![style::INK])));
        }
        let n = labels.len();
        let v: Vec<f64> = vals.iter().map(|x| x.max(CONSTRAINT_TOL * 1e-3)).collect();
        let lo = v.iter().copied().fold(CONSTRAINT_TOL, f64::min);
        let hi = v.iter().copied().fold(CONSTRAINT_TOL, f64::max);
        let (ylo, yhi) = (
            libm::pow(10.0, libm::floor(libm::log10(lo)) - 0.5),
            libm::pow(10.0, libm::ceil(libm::log10(hi)) + 0.5),
        );
        let width = (420.0 / n as f64).clamp(1.0, 40.0);
        let cats: Vec<String> = v
            .iter()
            .map(|x| {
                if *x > CONSTRAINT_TOL {
                    dom[0].clone()
                } else {
                    dom[1].clone()
                }
            })
            .collect();
        let mut seen = cats.clone();
        seen.push(tol_label.clone());
        let pal = palette_by(&seen, |c| {
            if c == dom[0] {
                VERMILION
            } else if c == dom[1] {
                BLUE
            } else {
                style::INK
            }
        });
        let bars = rules(
            (0..n).map(|i| i as f64).collect(),
            vec![ylo; n],
            v,
            Paint::Cat(cats, &dom),
            width,
            true,
        )?;
        let tol = layer!(
            vec![
                ("x", V::F(vec![-0.5, n as f64 - 0.5])),
                ("y", V::F(vec![CONSTRAINT_TOL; 2]))
            ],
            Paint::Cat(vec![tol_label.clone(); 2], &dom),
            mark_line,
            configure_line,
            with_color,
            |p| p.with_stroke_width(1.0).with_dash(vec![5.0, 3.0]),
            alt::x("x"),
            alt::y("y").with_scale(Scale::Log)
        );
        Ok(bars
            .and(tol)
            .with_x_domain(-0.5, n as f64 - 0.5)
            .with_x_expand(TIGHT)
            .with_y_domain(ylo, yhi)
            .with_y_expand(TIGHT)
            .with_x_ticks(thin(idx_ticks(labels), 80))
            .with_x_label("")
            .with_y_label("")
            .with_color_label("")
            .with_title(title)
            .configure_theme(move |t| {
                theme(t)
                    .with_x_tick_label_angle(-90.0)
                    .with_tick_label_size(8.0)
                    .with_palette(pal)
            }))
    };
    let top = panel(&a, "|sum_k α − 1| per site")?;
    let bottom = panel(&b, "|sum_j β − 1| per kinase")?.with_show_legend(false);
    let svg = Composition::vconcat(vec![top, bottom])
        .with_align(Align::All)
        .with_resolve(Resolve::Independent)
        .with_legend_position(LegendPosition::Right)
        .with_legend_from(0, 0)
        .with_size(800, 640)
        .configure_theme(theme)
        .to_svg()
        .plot()?;
    finish(path_, svg, fmts)
}

/// `plot_observed_range`: per protein, the means over its sites of each site's min, max and mean observed
/// value; bars from min to max, the mean marked, proteins sorted by the mean.
fn observed_range(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let mut genes = unique(&d.gene);
    genes.sort();
    let mut rows: Vec<(String, f64, f64, f64)> = genes
        .iter()
        .map(|g| {
            let sites: Vec<&Vec<f64>> = (0..d.gene.len())
                .filter(|&i| &d.gene[i] == g)
                .map(|i| &d.observed[i])
                .collect();
            let per = |f: &dyn Fn(&[f64]) -> f64| {
                sites.iter().map(|s| f(s)).sum::<f64>() / sites.len() as f64
            };
            (
                g.clone(),
                per(&|s| mean(s)),
                per(&|s| s.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
                per(&|s| s.iter().copied().fold(f64::INFINITY, f64::min)),
            )
        })
        .collect();
    rows.retain(|r| r.1.is_finite() && r.2.is_finite() && r.3.is_finite());
    if rows.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    let dom: Vec<String> = vec!["min to max".into(), "mean".into()];
    let n = rows.len();
    let bars: Vec<(f64, f64, f64, f64)> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (r.3, r.2, i as f64 - 0.4, i as f64 + 0.4))
        .collect();
    let chart = rects(
        &bars,
        Some((vec![dom[0].clone(); n], &dom)),
        "",
        1.0,
        "none",
    )?
    .and(points(
        rows.iter().map(|r| r.1).collect(),
        (0..n).map(|i| i as f64).collect(),
        Paint::Cat(vec![dom[1].clone(); n], &dom),
        PointShape::Circle,
        4.0,
        1.0,
        false,
    )?)
    .with_y_ticks(idx_ticks(
        &rows.iter().map(|r| r.0.clone()).collect::<Vec<_>>(),
    ))
    .with_y_domain(-0.6, n as f64 - 0.4)
    .with_y_expand(TIGHT)
    .with_x_label("Observed value")
    .with_y_label("Proteins")
    .with_color_label("");
    done(path_, chart, "", (640, 640), fmts, Some(vec![GREEN, BLUE]))
}

// ------------------------------------------------------------------------------------------- fit analysis

/// 1.96 × the sample standard deviation of fitted − observed over the finite pairs: the 95% band of
/// Goodness_of_Fit. KinOpt takes the spread of the observed values, which says nothing about the fit; corrected
/// (R32).
pub fn goodness_of_fit_band(d: &Sheets) -> f64 {
    let r: Vec<f64> = d
        .observed
        .iter()
        .zip(&d.estimated)
        .flat_map(|(o, e)| o.iter().zip(e).map(|(o, e)| e - o))
        .filter(|v| v.is_finite())
        .collect();
    1.96 * libm::sqrt(var(&r, 1))
}

/// `goodnessoffit` (first figure): fitted against observed for every site and time point, coloured by protein;
/// y = x and the bands ±1.96 and ±2.576 sample standard deviations of the residuals (`goodness_of_fit_band`); a
/// protein is labelled at its first point outside the 95% band.
fn goodness_of_fit(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let all_obs: Vec<f64> = d.observed.iter().flatten().copied().collect();
    let all_est: Vec<f64> = d.estimated.iter().flatten().copied().collect();
    let (Some((olo, ohi)), Some((elo, ehi))) =
        (finite_range(all_obs.clone()), finite_range(all_est.clone()))
    else {
        return finish_no_data(path_, "", fmts);
    };
    let c95 = goodness_of_fit_band(d);
    let c99 = c95 / 1.96 * 2.576;
    let genes: Vec<String> = unique(&d.gene).iter().map(|g| clean_label(g)).collect();
    let (mut x, mut y, mut c) = (vec![], vec![], vec![]);
    let (mut tx, mut ty, mut tt) = (vec![], vec![], vec![]);
    let mut labelled: Vec<&str> = vec![];
    for i in 0..d.gene.len() {
        let mut idx: Vec<usize> = (0..d.observed[i].len()).collect();
        idx.sort_by(|&a, &b| d.observed[i][a].total_cmp(&d.observed[i][b]));
        for j in idx {
            let (o, e) = (d.observed[i][j], d.estimated[i][j]);
            if !(o.is_finite() && e.is_finite()) {
                continue;
            }
            x.push(o);
            y.push(e);
            c.push(clean_label(&d.gene[i]));
            if !labelled.contains(&d.gene[i].as_str()) && (e > o + c95 || e < o - c95) {
                labelled.push(&d.gene[i]);
                tx.push(o);
                ty.push(e);
                tt.push(clean_label(&d.gene[i]));
            }
        }
    }
    let (mn, mx) = (olo.min(elo), ohi.max(ehi));
    let (xl, xh) = pad(olo, ohi, 0.1);
    let (yl, yh) = pad(elo, ehi, 0.1);
    // matplotlib clips the lines at the axes; charton does not
    let line =
        |off: f64, color: &'static str, dash: Vec<f64>, g: &str| -> Result<Option<LayeredChart>> {
            let Some(((x0, y0), (x1, y1))) = clip((mn, mn + off), (mx, mx + off), (xl, xh, yl, yh))
            else {
                return Ok(None);
            };
            Ok(Some(path(
                vec![x0, x1],
                vec![y0, y1],
                vec![g.into(); 2],
                Paint::Lit(color),
                if off == 0.0 { 1.5 } else { 1.0 },
                dash,
                1.0,
            )?))
        };
    let mut ls = vec![points(
        x,
        y,
        Paint::Cat(c, &genes),
        PointShape::Circle,
        6.0,
        0.5,
        true,
    )?];
    ls.extend(line(0.0, GREY, vec![], "d")?);
    ls.extend(line(c95, VERMILION, vec![5.0, 3.0], "a")?);
    ls.extend(line(-c95, VERMILION, vec![5.0, 3.0], "b")?);
    ls.extend(line(c99, GREY, vec![5.0, 3.0], "c")?);
    ls.extend(line(-c99, GREY, vec![5.0, 3.0], "e")?);
    if !tx.is_empty() {
        ls.push(texts(tx, ty, tt, 10.0, "middle")?);
    }
    let chart = stack(ls)
        .unwrap()
        .with_x_domain(xl, xh)
        .with_x_expand(TIGHT)
        .with_y_domain(yl, yh)
        .with_y_expand(TIGHT)
        .with_x_label("Observed")
        .with_y_label("Fitted")
        .with_grid(true)
        .with_show_legend(false);
    done(path_, chart, "", (720, 720), fmts, None)
}

/// `goodnessoffit` (second figure): KL(observed || fitted) per site, each series scaled to sum 1, averaged
/// per protein and sorted.
fn kld(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let kl: Vec<f64> = (0..d.gene.len())
        .map(|i| {
            let (o, e) = (&d.observed[i], &d.estimated[i]);
            let (so, se): (f64, f64) = (o.iter().sum(), e.iter().sum());
            let p: Vec<f64> = o.iter().map(|v| v / so).collect();
            let q: Vec<f64> = e.iter().map(|v| v / se).collect();
            entropy(&p, &q)
        })
        .collect();
    let mut genes = unique(&d.gene);
    genes.sort();
    let mut per: Vec<(String, f64)> = genes
        .iter()
        .map(|g| {
            let v: Vec<f64> = (0..d.gene.len())
                .filter(|&i| &d.gene[i] == g && !kl[i].is_nan())
                .map(|i| kl[i])
                .collect();
            (
                g.clone(),
                if v.is_empty() {
                    f64::NAN
                } else {
                    v.iter().sum::<f64>() / v.len() as f64
                },
            )
        })
        .collect();
    per.sort_by(|a, b| match (a.1.is_nan(), b.1.is_nan()) {
        (false, false) => a.1.total_cmp(&b.1),
        (x, y) => x.cmp(&y),
    });
    let shown: Vec<&(String, f64)> = per.iter().filter(|r| r.1.is_finite()).collect();
    if shown.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let dom_x: Vec<String> = per.iter().map(|r| clean_label(&r.0)).collect();
    let lab = vec!["mean".to_string()];
    let chart: LayeredChart = cat_points(
        shown.iter().map(|r| clean_label(&r.0)).collect(),
        &dom_x,
        shown.iter().map(|r| r.1).collect(),
        Paint::Cat(vec![lab[0].clone(); shown.len()], &lab),
        PointShape::Square,
    )?;
    let chart = chart
        .with_x_label("")
        .with_y_label("Entropy")
        .with_color_label("")
        .configure_theme(|t| t.with_x_tick_label_angle(-45.0));
    done(path_, chart, "", (640, 640), fmts, Some(vec![BLUE]))
}

/// One row of `perform_pca`: the parameter label, its component, α or β.
pub struct PcaRow {
    /// The parameter's label.
    pub label: String,
    /// Its value on the component.
    pub value: f64,
    /// An α (else a β).
    pub alpha: bool,
}

/// `reshape_alpha_beta` + `perform_pca` + the grouping of `plot_pca`: α labelled `α_<Gene>_<Psite>_<Kinase>`,
/// β `β_<Kinase>_<Psite>` (`β_<Kinase>` for the protein series); the values standardized (population std) and projected on one principal component,
/// which for one column is the centred standardized value (sklearn's `svd_flip` makes the sign +); grouped by
/// the text after the first `_` up to the next, groups sorted, α rows before β rows.
pub fn pca_groups(d: &Sheets) -> Vec<(String, Vec<PcaRow>)> {
    let mut labels: Vec<(String, bool)> = (0..d.alpha.len())
        .map(|i| {
            (
                format!("α_{}_{}_{}", d.a_gene[i], d.a_psite[i], d.a_kinase[i]),
                true,
            )
        })
        .collect();
    labels.extend((0..d.beta.len()).map(|i| match &d.b_psite[i] {
        Some(p) => (format!("β_{}_{p}", d.b_kinase[i]), false),
        None => (format!("β_{}", d.b_kinase[i]), false),
    }));
    let vals: Vec<f64> = d.alpha.iter().chain(&d.beta).copied().collect();
    if vals.is_empty() {
        return vec![];
    }
    let m = mean(&vals);
    let sd = libm::sqrt(var(&vals, 0));
    let scale = if sd.is_finite() && sd > 0.0 { sd } else { 1.0 };
    let s: Vec<f64> = vals.iter().map(|v| (v - m) / scale).collect();
    let ms = mean(&s);
    let mut groups: Vec<(String, Vec<PcaRow>)> = Vec::new();
    for ((label, alpha), v) in labels.into_iter().zip(&s) {
        let rest = &label[label.find('_').map_or(0, |i| i + 1)..];
        let group = rest.split('_').next().unwrap_or("").to_string();
        let row = PcaRow {
            label,
            value: v - ms,
            alpha,
        };
        match groups.iter_mut().find(|(g, _)| *g == group) {
            Some((_, r)) => r.push(row),
            None => groups.push((group, vec![row])),
        }
    }
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, rows) in groups.iter_mut() {
        rows.sort_by_key(|r| !r.alpha);
    }
    groups
}

/// `plot_pca(..., 'PCA')`: one figure per group; each parameter at its own x position, α ▲ and β ◆, labelled
/// with its site and kinase.
fn pca_plot(path_: &str, group: &str, rows: &[PcaRow], fmts: &[PlotFormat]) -> Result<PlotSet> {
    let cats = unique(&rows.iter().map(|r| r.label.clone()).collect::<Vec<_>>());
    let pos = |l: &str| cats.iter().position(|c| c == l).unwrap() as f64;
    let types: Vec<String> = ["Alpha", "Beta"]
        .iter()
        .filter(|t| rows.iter().any(|r| r.alpha == (**t == "Alpha")))
        .map(|t| t.to_string())
        .collect();
    let n = cats.len() as f64;
    let mut ls = Vec::new();
    for (t, shape) in [
        ("Alpha", PointShape::Triangle),
        ("Beta", PointShape::Diamond),
    ] {
        let sel: Vec<&PcaRow> = rows
            .iter()
            .filter(|r| r.alpha == (t == "Alpha") && r.value.is_finite())
            .collect();
        if sel.is_empty() {
            continue;
        }
        let x: Vec<f64> = sel.iter().map(|r| pos(&r.label)).collect();
        let y: Vec<f64> = sel.iter().map(|r| r.value).collect();
        ls.push(points(
            x.clone(),
            y.clone(),
            Paint::Cat(vec![t.to_string(); sel.len()], &types),
            shape,
            5.0,
            0.7,
            false,
        )?);
        let labels = sel
            .iter()
            .map(|r| {
                let f: Vec<&str> = r.label.split('_').collect();
                let (a, b) = if r.alpha { (2, 5) } else { (1, 4) };
                clean_label(&f[a.min(f.len())..b.min(f.len())].join("_"))
            })
            .collect();
        ls.push(texts(
            x.iter().map(|v| v + 0.02 * n.max(1.0)).collect(),
            y,
            labels,
            9.0,
            "start",
        )?);
    }
    let Some(chart) = stack(ls) else {
        return finish_no_data(path_, group, fmts);
    };
    let chart = chart
        .with_x_domain(-0.5, n - 0.5)
        .with_x_expand(TIGHT)
        .with_x_label("")
        .with_y_label("PCA")
        .with_color_label("Type")
        .with_x_ticks(no_ticks())
        .with_grid(true);
    done(path_, chart, group, (640, 640), fmts, None)
}

/// `additional_plots`: seaborn `kdeplot(fill=True)` of α and of β (cut 3, 200 points); an empty set or zero
/// variance draws nothing (seaborn skips it).
fn distribution(path_: &str, alpha: &[f64], beta: &[f64], fmts: &[PlotFormat]) -> Result<PlotSet> {
    let dom: Vec<String> = vec!["α".into(), "β".into()];
    let mut ls = Vec::new();
    let mut seen = vec![];
    for (v, name) in [(alpha, &dom[0]), (beta, &dom[1])] {
        let v: Vec<f64> = v.iter().copied().filter(|x| !x.is_nan()).collect();
        let Some((grid, dens)) = kde(&v, 3.0, 200) else {
            continue;
        };
        seen.push(name.clone());
        let mut px: Vec<f64> = grid.clone();
        let mut py: Vec<f64> = dens.clone();
        px.extend(grid.iter().rev());
        py.extend(std::iter::repeat_n(0.0, grid.len()));
        let n = px.len();
        ls.push(polygons(
            px,
            py,
            vec![name.clone(); n],
            Paint::Cat(vec![name.clone(); n], &dom),
            0.25,
            "none",
        )?);
        let n = grid.len();
        ls.push(path(
            grid,
            dens,
            vec![name.clone(); n],
            Paint::Cat(vec![name.clone(); n], &dom),
            1.5,
            vec![],
            1.0,
        )?);
    }
    let Some(chart) = stack(ls) else {
        return finish_no_data(path_, "", fmts);
    };
    let chart = chart
        .with_x_label("Value")
        .with_y_label("Density")
        .with_color_label("");
    done(
        path_,
        chart,
        "",
        (640, 640),
        fmts,
        Some(palette_by(&seen, |c| if c == "α" { BLUE } else { GREEN })),
    )
}

/// The present parameter types in order of appearance (α rows first), with their values.
fn types<'a>(alpha: &'a [f64], beta: &'a [f64]) -> Vec<(&'static str, Vec<f64>)> {
    [("α", alpha), ("β", beta)]
        .into_iter()
        .filter(|(_, v)| !v.is_empty())
        .map(|(n, v)| {
            (
                n,
                v.iter()
                    .copied()
                    .filter(|x| !x.is_nan())
                    .collect::<Vec<_>>(),
            )
        })
        .filter(|(_, v)| !v.is_empty())
        .collect()
}

/// `additional_plots`: seaborn `boxplot` of the values by type (quartiles, whiskers at 1.5 IQR, outliers).
fn boxplot(path_: &str, alpha: &[f64], beta: &[f64], fmts: &[PlotFormat]) -> Result<PlotSet> {
    let ts = types(alpha, beta);
    if ts.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let (mut boxes, mut wx, mut wy, mut wy2) = (vec![], vec![], vec![], vec![]);
    let (mut mx, mut my, mut mg) = (vec![], vec![], vec![]);
    let (mut fx, mut fy) = (vec![], vec![]);
    for (i, (_, v)) in ts.iter().enumerate() {
        let s = box_stats(v);
        let x = i as f64;
        boxes.push((x - 0.4, x + 0.4, s.q1, s.q3));
        for (a, b) in [(s.whislo, s.q1), (s.q3, s.whishi)] {
            wx.push(x);
            wy.push(a);
            wy2.push(b);
        }
        for (k, (y, half)) in [(s.med, 0.4), (s.whislo, 0.2), (s.whishi, 0.2)]
            .into_iter()
            .enumerate()
        {
            mx.extend([x - half, x + half]);
            my.extend([y, y]);
            mg.extend([format!("{i}-{k}"), format!("{i}-{k}")]);
        }
        for f in s.fliers {
            fx.push(x);
            fy.push(f);
        }
    }
    let mut ls = vec![
        rules(wx, wy, wy2, Paint::Lit(style::INK), 1.25, false)?,
        rects(&boxes, None, BLUE, 1.0, style::INK)?,
        path(mx, my, mg, Paint::Lit(style::INK), 1.5, vec![], 1.0)?,
    ];
    if !fx.is_empty() {
        ls.push(points(
            fx,
            fy,
            Paint::Lit(style::INK),
            PointShape::Diamond,
            4.0,
            1.0,
            false,
        )?);
    }
    let labels: Vec<String> = ts.iter().map(|t| t.0.to_string()).collect();
    let chart = stack(ls)
        .unwrap()
        .with_x_domain(-0.5, ts.len() as f64 - 0.5)
        .with_x_expand(TIGHT)
        .with_x_ticks(idx_ticks(&labels))
        .with_x_label("Type")
        .with_y_label("Value");
    done(path_, chart, "", (640, 640), fmts, None)
}

/// `additional_plots`: seaborn `ecdfplot` of α and of β (proportion, steps after each value).
fn cdf(path_: &str, alpha: &[f64], beta: &[f64], fmts: &[PlotFormat]) -> Result<PlotSet> {
    let dom: Vec<String> = vec!["α".into(), "β".into()];
    let (mut x, mut y, mut c) = (vec![], vec![], vec![]);
    for (name, mut v) in types(alpha, beta) {
        v.sort_by(f64::total_cmp);
        let n = v.len() as f64;
        let mut level = 0.0;
        for (k, val) in v.iter().enumerate() {
            x.extend([*val, *val]);
            y.push(level);
            level = (k + 1) as f64 / n;
            y.push(level);
            c.extend([name.to_string(), name.to_string()]);
        }
    }
    if x.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let seen = c.clone();
    let chart = path(x, y, c.clone(), Paint::Cat(c, &dom), 1.5, vec![], 1.0)?
        .with_x_label("Value")
        .with_y_label("CDF")
        .with_color_label("");
    done(
        path_,
        chart,
        "",
        (640, 640),
        fmts,
        Some(palette_by(&seen, |c| if c == "α" { BLUE } else { GREEN })),
    )
}

/// `additional_plots`: seaborn's split violin (`violinplot(y='Group', x='Value', hue='Parameter', split=True)`)
/// of α by protein and β by kinase. Groups and hues in order of appearance in the data sorted by value (a stable
/// sort; KinOpt's quicksort may order ties differently); KDE with cut 2 and 100 points; each half's width
/// relative to the densest violin of its hue (`density_norm='area'`); a group with one value or zero variance
/// is a line at its mean; the inner box (whiskers, quartiles, median) on the flat side.
fn violin(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let mut rows: Vec<(String, f64, usize)> = d
        .a_gene
        .iter()
        .zip(&d.alpha)
        .map(|(g, v)| (clean_label(g), *v, 0))
        .chain(
            d.b_kinase
                .iter()
                .zip(&d.beta)
                .map(|(g, v)| (clean_label(g), *v, 1)),
        )
        .filter(|r| !r.1.is_nan())
        .collect();
    if rows.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    let groups = unique(&rows.iter().map(|r| r.0.clone()).collect::<Vec<_>>());
    let mut hue_order: Vec<usize> = vec![];
    for r in &rows {
        if !hue_order.contains(&r.2) {
            hue_order.push(r.2);
        }
    }
    let names = ["α", "β"];
    let dom: Vec<String> = hue_order.iter().map(|h| names[*h].to_string()).collect();
    struct Half {
        pos: usize,
        level: usize,
        obs: Vec<f64>,
        kde: Option<(Vec<f64>, Vec<f64>)>,
    }
    let mut halves: Vec<Half> = vec![];
    for (gi, g) in groups.iter().enumerate() {
        for (level, h) in hue_order.iter().enumerate() {
            let obs: Vec<f64> = rows
                .iter()
                .filter(|r| &r.0 == g && r.2 == *h)
                .map(|r| r.1)
                .collect();
            if obs.is_empty() {
                continue;
            }
            let kde = kde(&obs, 2.0, 100);
            halves.push(Half {
                pos: gi,
                level,
                obs,
                kde,
            });
        }
    }
    let max_d: Vec<f64> = (0..hue_order.len())
        .map(|l| {
            halves
                .iter()
                .filter(|h| h.level == l)
                .filter_map(|h| h.kde.as_ref())
                .flat_map(|k| k.1.iter().copied())
                .fold(f64::NAN, f64::max)
        })
        .collect();
    let hw = 0.4;
    let (mut px, mut py, mut pg, mut pc) = (vec![], vec![], vec![], vec![]);
    let (mut lx, mut ly, mut ly2, mut lc) = (vec![], vec![], vec![], vec![]);
    let (mut bx, mut by, mut bg) = (vec![], vec![], vec![]);
    let (mut wx, mut wy, mut wg) = (vec![], vec![], vec![]);
    let (mut medx, mut medy) = (vec![], vec![]);
    for (k, h) in halves.iter().enumerate() {
        let pos = -(h.pos as f64);
        let name = dom[h.level].clone();
        // level 0 grows up from its flat edge below the centre, level 1 down from its edge above it
        let (flat, dir) = if h.level % 2 == 0 {
            (pos - hw, 1.0)
        } else {
            (pos + hw, -1.0)
        };
        match &h.kde {
            None => {
                lx.push(mean(&h.obs));
                ly.push(pos - hw);
                ly2.push(pos + hw);
                lc.push(name);
            }
            Some((grid, dens)) => {
                for (s, dv) in grid.iter().zip(dens) {
                    px.push(*s);
                    py.push(flat + dir * dv / max_d[h.level] * hw * 2.0);
                    pg.push(format!("v{k}"));
                    pc.push(name.clone());
                }
                for s in grid.iter().rev() {
                    px.push(*s);
                    py.push(flat);
                    pg.push(format!("v{k}"));
                    pc.push(name.clone());
                }
                let b = box_stats(&h.obs);
                wx.extend([b.whislo, b.whishi]);
                wy.extend([flat, flat]);
                wg.extend([format!("w{k}"), format!("w{k}")]);
                bx.extend([b.q1, b.q3]);
                by.extend([flat, flat]);
                bg.extend([format!("b{k}"), format!("b{k}")]);
                medx.push(b.med);
                medy.push(flat);
            }
        }
    }
    let mut ls = vec![];
    let seen: Vec<String> = pc.iter().chain(&lc).cloned().collect();
    if !px.is_empty() {
        ls.push(polygons(
            px,
            py,
            pg,
            Paint::Cat(pc, &dom),
            0.85,
            style::INK,
        )?);
        ls.push(path(wx, wy, wg, Paint::Lit(style::INK), 1.5, vec![], 1.0)?);
        ls.push(path(bx, by, bg, Paint::Lit(style::INK), 5.0, vec![], 1.0)?);
        ls.push(points(
            medx,
            medy,
            Paint::Lit("#ffffff"),
            PointShape::Circle,
            2.0,
            1.0,
            false,
        )?);
    }
    if !lx.is_empty() {
        ls.push(rules(lx, ly, ly2, Paint::Cat(lc, &dom), 1.5, false)?);
    }
    let n = groups.len();
    let chart = stack(ls)
        .unwrap()
        .with_y_domain(-(n as f64) + 0.5, 0.5)
        .with_y_expand(TIGHT)
        .with_y_ticks(thin(
            groups
                .iter()
                .enumerate()
                .map(|(i, g)| (-(i as f64), g.clone()))
                .collect(),
            60,
        ))
        .with_x_label("Estimated Values")
        .with_y_label("Group")
        .with_color_label("");
    let pal = palette_by(&seen, |c| if c == "α" { BLUE } else { ORANGE });
    done(path_, chart, "", (640, 640), fmts, Some(pal))
}

/// The time column headers as strings (seaborn's category axes).
fn time_labels(d: &Sheets) -> Vec<String> {
    d.times.iter().map(|t| format_time(*t)).collect()
}

/// `additional_plots`: heatmap of the residuals, one row per site (labelled by protein) and one column per time.
fn time_residuals(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let (mut x, mut y, mut g, mut v) = (vec![], vec![], vec![], vec![]);
    for (i, row) in d.residuals.iter().enumerate() {
        for (j, r) in row.iter().enumerate() {
            if !r.is_finite() {
                continue;
            }
            let (x0, y0) = (j as f64, -(i as f64));
            for (a, b) in [
                (x0 - 0.5, y0 - 0.5),
                (x0 + 0.5, y0 - 0.5),
                (x0 + 0.5, y0 + 0.5),
                (x0 - 0.5, y0 + 0.5),
            ] {
                x.push(a);
                y.push(b);
                g.push(format!("{i}-{j}"));
                v.push(*r);
            }
        }
    }
    if x.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let dd = ds(vec![
        ("x", V::F(x)),
        ("y", V::F(y)),
        ("g", V::S(g)),
        ("Magnitude", V::F(v)),
    ])?;
    let chart: LayeredChart = Chart::build(dd)
        .plot()?
        .mark_polygon()
        .plot()?
        .configure_polygon(|p| p.with_stroke("none").with_stroke_width(0.0))
        .encode((
            alt::x("x"),
            alt::y("y"),
            alt::path_group("g"),
            alt::color("Magnitude"),
        ))
        .plot()?
        .into();
    let n = d.residuals.len();
    let chart = chart
        .with_x_domain(-0.5, d.times.len() as f64 - 0.5)
        .with_x_expand(TIGHT)
        .with_y_domain(-(n as f64) + 0.5, 0.5)
        .with_y_expand(TIGHT)
        .with_x_ticks(idx_ticks(&time_labels(d)))
        .with_y_ticks(thin(
            d.gene
                .iter()
                .enumerate()
                .map(|(i, g)| (-(i as f64), clean_label(g)))
                .collect(),
            40,
        ))
        .with_x_label("Time (min)")
        .with_y_label("Group")
        .with_color_label("Magnitude");
    done(path_, chart, "", (640, 640), fmts, None)
}

/// Per time point over the sites: `f` of the finite values.
fn per_time(d: &Sheets, f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    (0..d.times.len())
        .map(|j| {
            let v: Vec<f64> = d
                .residuals
                .iter()
                .map(|r| r[j])
                .filter(|x| !x.is_nan())
                .collect();
            if v.is_empty() {
                f64::NAN
            } else {
                f(&v)
            }
        })
        .collect()
}

/// `additional_plots`: the variance of the residuals over the sites per time point (ddof 1); the 5 largest
/// highlighted and labelled.
fn variance_residuals(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let var1 = per_time(d, |v| if v.len() > 1 { var(v, 1) } else { f64::NAN });
    let top = n_extreme(&var1, 5, true);
    let dom: Vec<String> = vec!["top 5".into(), "other".into()];
    let (mut bars, mut cats) = (vec![], vec![]);
    for (j, v) in var1.iter().enumerate() {
        if v.is_finite() {
            bars.push((j as f64 - 0.4, j as f64 + 0.4, 0.0, *v));
            cats.push(if top.contains(&j) {
                dom[0].clone()
            } else {
                dom[1].clone()
            });
        }
    }
    if bars.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let pal = palette_by(&cats, |c| if c == "top 5" { VERMILION } else { SKY });
    let chart = rects(&bars, Some((cats, &dom)), "", 1.0, style::INK)?
        .and(texts(
            top.iter().map(|&j| j as f64).collect(),
            top.iter().map(|&j| var1[j] + 0.01).collect(),
            top.iter().map(|&j| format!("{:.2}", var1[j])).collect(),
            9.0,
            "middle",
        )?)
        .with_x_domain(-0.6, d.times.len() as f64 - 0.4)
        .with_x_expand(TIGHT)
        .with_x_ticks(idx_ticks(&time_labels(d)))
        .with_x_label("Time (min)")
        .with_y_label("Var(residuals)")
        .with_show_legend(false)
        .configure_theme(|t| t.with_x_tick_label_angle(-45.0));
    done(path_, chart, "", (640, 640), fmts, Some(pal))
}

/// `additional_plots`: the mean absolute residual over the sites per time point; the 3 highest ▲ and the 3
/// lowest ◆ marked.
fn error_trends(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let mae = per_time(d, |v| {
        v.iter().map(|x| x.abs()).sum::<f64>() / v.len() as f64
    });
    let fin: Vec<usize> = (0..mae.len()).filter(|&j| mae[j].is_finite()).collect();
    if fin.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let xs: Vec<f64> = fin.iter().map(|&j| j as f64).collect();
    let ys: Vec<f64> = fin.iter().map(|&j| mae[j]).collect();
    let (hi, lo) = (n_extreme(&mae, 3, true), n_extreme(&mae, 3, false));
    let chart = path(
        xs.clone(),
        ys.clone(),
        vec!["m".into(); xs.len()],
        Paint::Lit(SKY),
        1.5,
        vec![],
        1.0,
    )?
    .and(points(
        xs,
        ys,
        Paint::Lit(SKY),
        PointShape::Circle,
        4.0,
        1.0,
        false,
    )?)
    .and(points(
        hi.iter().map(|&j| j as f64).collect(),
        hi.iter().map(|&j| mae[j]).collect(),
        Paint::Lit(VERMILION),
        PointShape::Triangle,
        7.0,
        1.0,
        false,
    )?)
    .and(points(
        lo.iter().map(|&j| j as f64).collect(),
        lo.iter().map(|&j| mae[j]).collect(),
        Paint::Lit(GREEN),
        PointShape::Diamond,
        7.0,
        1.0,
        false,
    )?)
    .with_x_domain(-0.5, d.times.len() as f64 - 0.5)
    .with_x_expand(TIGHT)
    .with_x_ticks(idx_ticks(&time_labels(d)))
    .with_x_label("Time (min)")
    .with_y_label("MAE")
    .with_grid(true);
    done(path_, chart, "", (640, 640), fmts, None)
}

/// `additional_plots`: the residuals summed over time per site, sorted (largest first); the proteins of the 5
/// first and 5 last bars coloured and in the legend (by protein name, as KinOpt's membership test).
fn residual_profiles(path_: &str, d: &Sheets, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let sums: Vec<f64> = d
        .residuals
        .iter()
        .map(|r| r.iter().filter(|x| !x.is_nan()).sum())
        .collect();
    let mut order: Vec<usize> = (0..sums.len()).collect();
    order.sort_by(|&a, &b| sums[b].total_cmp(&sums[a]));
    if order.is_empty() {
        return finish_no_data(path_, "", fmts);
    }
    let n = order.len();
    let top: Vec<&String> = order.iter().take(5).map(|&i| &d.gene[i]).collect();
    let bottom: Vec<&String> = order
        .iter()
        .skip(n.saturating_sub(5))
        .map(|&i| &d.gene[i])
        .collect();
    let (mut cbars, mut ccat, mut other) = (vec![], vec![], vec![]);
    let mut dom: Vec<String> = vec![];
    let mut pal: Vec<&'static str> = vec![];
    for (k, &i) in order.iter().enumerate() {
        let g = &d.gene[i];
        let r = (k as f64 - 0.4, k as f64 + 0.4, 0.0, sums[i]);
        let colour = if let Some(p) = top.iter().position(|t| *t == g) {
            Some(TOP[p])
        } else {
            bottom.iter().position(|t| *t == g).map(|p| BOTTOM[p])
        };
        match colour {
            Some(c) => {
                let name = clean_label(g);
                if !dom.contains(&name) {
                    dom.push(name.clone());
                    pal.push(c);
                }
                cbars.push(r);
                ccat.push(name);
            }
            None => other.push(r),
        }
    }
    let mut ls = vec![];
    if !other.is_empty() {
        ls.push(rects(&other, None, GREY, 1.0, style::INK)?);
    }
    ls.push(rects(&cbars, Some((ccat, &dom)), "", 1.0, style::INK)?);
    let chart = stack(ls)
        .unwrap()
        .with_x_domain(-0.6, n as f64 - 0.4)
        .with_x_expand(TIGHT)
        .with_x_ticks(no_ticks())
        .with_x_label("")
        .with_y_label("Cumulative Residuals")
        .with_color_label("Protein");
    done(path_, chart, "", (640, 640), fmts, Some(pal))
}
