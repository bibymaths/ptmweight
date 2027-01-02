//! Smooth-mode embeddings (owner R103): in smooth mode a weight is a curve α(t), so low-dimensional embeddings have
//! something to show. Four figures, each with PCA, t-SNE and UMAP (crates raso-pca, raso-tsne, raso-umap, built
//! without rayon and seeded, so a figure depends neither on the thread count nor on the run):
//!
//! - `smooth_edge_trajectories_<m>`: one point per edge, its α(t) centred over time, coloured by regulator;
//! - `<target>_alpha_path_pca`: per target with two or more edges, its α vector at each time projected on its first
//!   two principal components, drawn as a time-ordered path, with the static α marked (PCA only: with T ≈ 10
//!   points per target, t-SNE and UMAP have no neighbourhoods to preserve);
//! - `smooth_front_theta_<m>`: one point per front point, its whole Θ, coloured by log₁₀ λ̂_α, the chosen point and
//!   λ = ∞ marked; on a 1-D front the points are joined in λ order;
//! - `smooth_obs_vs_est_<m>`: per target its observed, static-estimated and smooth-estimated series, with a line
//!   from the static to the smooth estimate.
//!
//! Embeddings that cannot be computed (too few rows, no variance) give the "no data" plot.

use charton::prelude::*;
use charton::scale::ScaleDomain;
use ndarray::Array2;

use super::{
    clean_label, finish_chart, finish_no_data, style, ChartonResult, PlotFormat, PlotSet, Result,
};

/// The colour of the joining paths.
const PATH: &str = "#7f7f7f";

/// What the smooth figures draw, in the Python tool's row order.
#[derive(Debug, Clone)]
pub struct SmoothPlotData {
    /// The times, in minutes.
    pub times: Vec<f64>,
    /// Per edge: its target (index into `target_label`), its regulator, α at each time and its static α.
    pub edge_target: Vec<usize>,
    /// The regulator of each edge.
    pub edge_regulator: Vec<String>,
    /// α of each edge at each time (the chosen point).
    pub alpha_t: Vec<Vec<f64>>,
    /// The static α of each edge.
    pub alpha_static: Vec<f64>,
    /// Per target: its label (the start of its figures' names) and its observed, static and smooth estimates.
    pub target_label: Vec<String>,
    /// The observed series of each target.
    pub observed: Vec<Vec<f64>>,
    /// The static estimate of each target.
    pub static_est: Vec<Vec<f64>>,
    /// The smooth estimate of each target (the chosen point).
    pub smooth_est: Vec<Vec<f64>>,
    /// Per front point: Θ and log₁₀ λ̂_α (NaN at λ = ∞).
    pub front_theta: Vec<Vec<f64>>,
    /// log₁₀ λ̂_α of each front point (NaN at λ = ∞).
    pub front_log_lambda: Vec<f64>,
    /// The index of the chosen point in `front_theta`.
    pub front_selected: usize,
    /// The front is 2-D (vary = alpha_beta): its points have no single order.
    pub two_d: bool,
    /// The embeddings' seed (0).
    pub seed: u64,
    /// What the selected-point figures draw besides (`plots::smooth_selected`).
    pub selected: super::smooth_selected::Selected,
}

/// An embedding method.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Principal component analysis (raso-pca).
    Pca,
    /// t-SNE (raso-tsne).
    Tsne,
    /// UMAP (raso-umap).
    Umap,
}

/// The three methods, in the order their figures are drawn.
pub const METHODS: [Method; 3] = [Method::Pca, Method::Tsne, Method::Umap];

impl Method {
    /// The method's name in the figures' file names: `pca`, `tsne`, `umap`.
    pub fn name(self) -> &'static str {
        match self {
            Method::Pca => "pca",
            Method::Tsne => "tsne",
            Method::Umap => "umap",
        }
    }
    fn title(self) -> &'static str {
        match self {
            Method::Pca => "PCA",
            Method::Tsne => "t-SNE",
            Method::Umap => "UMAP",
        }
    }
    fn axes(self) -> (&'static str, &'static str) {
        match self {
            Method::Pca => ("PC1", "PC2"),
            Method::Tsne => ("t-SNE 1", "t-SNE 2"),
            Method::Umap => ("UMAP 1", "UMAP 2"),
        }
    }
    /// The fewest rows the method is run on.
    fn min_rows(self) -> usize {
        match self {
            Method::Pca => 3,
            Method::Tsne | Method::Umap => 5,
        }
    }
}

fn matrix(rows: &[Vec<f64>]) -> Array2<f64> {
    let d = rows[0].len();
    Array2::from_shape_fn((rows.len(), d), |(i, j)| rows[i][j])
}

/// Whether the rows can be embedded: enough of them, all finite, one width, and not all the same.
fn embeddable(m: Method, rows: &[Vec<f64>]) -> bool {
    rows.len() >= m.min_rows()
        && !rows[0].is_empty()
        && rows
            .iter()
            .all(|r| r.len() == rows[0].len() && r.iter().all(|v| v.is_finite()))
        && varies(rows)
}

/// Whether some column of `rows` spreads beyond rounding: max − min > 1e-9·max(1, max |v|).
fn varies(rows: &[Vec<f64>]) -> bool {
    let scale = rows.iter().flatten().fold(1.0f64, |a, v| a.max(v.abs()));
    (0..rows[0].len()).any(|j| {
        let (lo, hi) = rows
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), r| {
                (a.min(r[j]), b.max(r[j]))
            });
        hi - lo > 1e-9 * scale
    })
}

/// The plot for data that do not vary: the title and "no variation".
fn flat(path: &str, title: &str, fmts: &[PlotFormat]) -> Result<PlotSet> {
    finish_no_data(path, &format!("{title}: no variation"), fmts)
}

fn pairs(a: &Array2<f64>) -> Option<Vec<(f64, f64)>> {
    let out: Vec<(f64, f64)> = (0..a.nrows())
        .map(|i| (a[[i, 0]], if a.ncols() > 1 { a[[i, 1]] } else { 0.0 }))
        .collect();
    out.iter()
        .all(|(x, y)| x.is_finite() && y.is_finite())
        .then_some(out)
}

/// The 2-D embedding of `rows` by `m` (seeded), or None when it cannot be computed.
pub fn embed(m: Method, rows: &[Vec<f64>], seed: u64) -> Option<Vec<(f64, f64)>> {
    if !embeddable(m, rows) {
        return None;
    }
    let (n, d) = (rows.len(), rows[0].len());
    let a = matrix(rows);
    let out = match m {
        Method::Pca => raso_pca::Pca::new()
            .n_components(2.min(d).min(n))
            .fit_transform(a.view())
            .ok()?,
        Method::Tsne => raso_tsne::Tsne::new()
            .n_components(2)
            .perplexity((((n - 1) as f64) / 3.0).clamp(1.0, 30.0))
            .random_state(seed)
            .fit_transform(a.view())
            .ok()?,
        Method::Umap => raso_umap::Umap::new()
            .n_components(2)
            .n_neighbors((n - 1).clamp(2, 15))
            .random_state(seed)
            .fit_transform(a.view())
            .ok()?,
    };
    pairs(&out)
}

/// PCA fitted on `rows`, applied to `rows` and to `extra`.
/// Points in a 2-D embedding.
type Xy = Vec<(f64, f64)>;

fn pca_with(rows: &[Vec<f64>], extra: &[f64]) -> Option<(Xy, (f64, f64))> {
    if !embeddable(Method::Pca, rows) || extra.len() != rows[0].len() {
        return None;
    }
    let d = rows[0].len();
    let mut p = raso_pca::Pca::new().n_components(2.min(d).min(rows.len()));
    p.fit(matrix(rows).view()).ok()?;
    let a = pairs(&p.transform(matrix(rows).view()).ok()?)?;
    let e = pairs(&p.transform(matrix(&[extra.to_vec()]).view()).ok()?)?;
    Some((a, e[0]))
}

// ------------------------------------------------------------------------------------------- chart layers

fn ds(x: Vec<f64>, y: Vec<f64>) -> Result<Dataset> {
    Dataset::new()
        .with_column("x", x)
        .plot()?
        .with_column("y", y)
        .plot()
}

/// Points coloured by a category (legend in `dom` order).
fn points_cat(
    xy: &[(f64, f64)],
    cat: Vec<String>,
    dom: &[String],
    size: f64,
) -> Result<LayeredChart> {
    let d = ds(
        xy.iter().map(|p| p.0).collect(),
        xy.iter().map(|p| p.1).collect(),
    )?
    .with_column("c", cat)
    .plot()?;
    Ok(Chart::build(d)
        .plot()?
        .mark_point()
        .plot()?
        .configure_point(|p| p.with_size(size).with_opacity(0.85).with_dodge(false))
        .encode((
            alt::x("x"),
            alt::y("y"),
            alt::color("c").with_domain(ScaleDomain::Discrete(dom.to_vec())),
        ))
        .plot()?
        .into())
}

/// Points coloured by a value (viridis), its legend titled `label`.
fn points_num(xy: &[(f64, f64)], v: Vec<f64>, label: &str) -> Result<LayeredChart> {
    let d = ds(
        xy.iter().map(|p| p.0).collect(),
        xy.iter().map(|p| p.1).collect(),
    )?
    .with_column(label, v)
    .plot()?;
    Ok(Chart::build(d)
        .plot()?
        .mark_point()
        .plot()?
        .configure_point(|p| p.with_size(5.0).with_opacity(0.9).with_dodge(false))
        .encode((alt::x("x"), alt::y("y"), alt::color(label)))
        .plot()?
        .into())
}

/// One marker of a literal colour.
fn marker(
    at: (f64, f64),
    shape: PointShape,
    colour: &'static str,
    size: f64,
) -> Result<LayeredChart> {
    Ok(Chart::build(ds(vec![at.0], vec![at.1])?)
        .plot()?
        .mark_point()
        .plot()?
        .configure_point(|p| {
            p.with_shape(shape)
                .with_size(size)
                .with_color(colour)
                .with_stroke(style::INK)
                .with_stroke_width(0.8)
                .with_dodge(false)
        })
        .encode((alt::x("x"), alt::y("y")))
        .plot()?
        .into())
}

/// Open paths: the rows of each group joined in row order.
fn paths(
    x: Vec<f64>,
    y: Vec<f64>,
    group: Vec<String>,
    width: f64,
    opacity: f64,
) -> Result<LayeredChart> {
    let d = ds(x, y)?.with_column("g", group).plot()?;
    Ok(Chart::build(d)
        .plot()?
        .mark_path()
        .plot()?
        .configure_path(|p| {
            p.with_stroke(PATH)
                .with_stroke_width(width)
                .with_opacity(opacity)
        })
        .encode((alt::x("x"), alt::y("y"), alt::path_group("g")))
        .plot()?
        .into())
}

fn axes(c: LayeredChart, m: Method) -> LayeredChart {
    let (x, y) = m.axes();
    c.with_x_label(x).with_y_label(y).with_grid(true)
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

// ------------------------------------------------------------------------------------------- the figures

fn edge_trajectories(
    path: &str,
    d: &SmoothPlotData,
    m: Method,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let title = format!("α(t) of every edge, centred over time ({})", m.title());
    let rows: Vec<Vec<f64>> = d
        .alpha_t
        .iter()
        .map(|a| {
            let mean = a.iter().sum::<f64>() / a.len() as f64;
            a.iter().map(|v| v - mean).collect()
        })
        .collect();
    if !rows.is_empty() && !varies(&rows) {
        return flat(path, &title, fmts);
    }
    let Some(xy) = (!rows.is_empty())
        .then(|| embed(m, &rows, d.seed))
        .flatten()
    else {
        return finish_no_data(path, &title, fmts);
    };
    let cat: Vec<String> = d.edge_regulator.iter().map(|s| clean_label(s)).collect();
    let dom = unique(&cat);
    let c = axes(points_cat(&xy, cat, &dom, 5.0)?, m).with_color_label("Regulator");
    finish_chart(path, c, &title, (720, 560), fmts)
}

fn target_path(
    path: &str,
    d: &SmoothPlotData,
    k: usize,
    fmts: &[PlotFormat],
) -> Result<Option<PlotSet>> {
    let edges: Vec<usize> = (0..d.edge_target.len())
        .filter(|&i| d.edge_target[i] == k)
        .collect();
    if edges.len() < 2 {
        return Ok(None);
    }
    let title = format!("{}: α(t) path (PCA)", clean_label(&d.target_label[k]));
    let rows: Vec<Vec<f64>> = (0..d.times.len())
        .map(|m| edges.iter().map(|&i| d.alpha_t[i][m]).collect())
        .collect();
    let stat: Vec<f64> = edges.iter().map(|&i| d.alpha_static[i]).collect();
    if !varies(&rows) {
        return flat(path, &title, fmts).map(Some);
    }
    let Some((xy, s)) = pca_with(&rows, &stat) else {
        return finish_no_data(path, &title, fmts).map(Some);
    };
    let line = paths(
        xy.iter().map(|p| p.0).collect(),
        xy.iter().map(|p| p.1).collect(),
        vec!["path".to_string(); xy.len()],
        1.2,
        0.8,
    )?;
    let c = line
        .and(points_num(&xy, d.times.clone(), "Time")?)
        .and(marker(s, PointShape::Star, style::INK, 9.0)?);
    let c = axes(c, Method::Pca).with_color_label("Time (star: static α)");
    finish_chart(path, c, &title, (640, 560), fmts).map(Some)
}

fn front_theta(path: &str, d: &SmoothPlotData, m: Method, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let title = format!("The front in parameter space ({})", m.title());
    let Some(xy) = (!d.front_theta.is_empty())
        .then(|| embed(m, &d.front_theta, d.seed))
        .flatten()
    else {
        return finish_no_data(path, &title, fmts);
    };
    let finite: Vec<usize> = (0..xy.len())
        .filter(|&i| d.front_log_lambda[i].is_finite())
        .collect();
    let mut c: Option<LayeredChart> = None;
    let mut add = |l: LayeredChart| {
        c = Some(match c.take() {
            None => l,
            Some(c) => c.and(l),
        })
    };
    if !d.two_d && finite.len() > 1 {
        // the 1-D front in λ order, from λ = ∞ (the static point) down to the free end
        let mut order: Vec<usize> = (0..xy.len()).collect();
        // λ = ∞ first (NaN key), then λ̂ decreasing
        let key = |i: usize| match d.front_log_lambda[i] {
            v if v.is_finite() => -v,
            _ => f64::NEG_INFINITY,
        };
        order.sort_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
        add(paths(
            order.iter().map(|&i| xy[i].0).collect(),
            order.iter().map(|&i| xy[i].1).collect(),
            vec!["front".to_string(); order.len()],
            1.0,
            0.6,
        )?);
    }
    if !finite.is_empty() {
        let pts: Vec<(f64, f64)> = finite.iter().map(|&i| xy[i]).collect();
        add(points_num(
            &pts,
            finite.iter().map(|&i| d.front_log_lambda[i]).collect(),
            "log10 λα",
        )?);
    }
    if let Some(s) = (0..xy.len()).find(|&i| !d.front_log_lambda[i].is_finite()) {
        add(marker(xy[s], PointShape::Square, style::MISSING, 7.0)?);
    }
    add(marker(
        xy[d.front_selected],
        PointShape::Star,
        style::INK,
        10.0,
    )?);
    let c = axes(c.expect("at least the chosen point"), m)
        .with_color_label("log10 λα (star: chosen, square: static)");
    finish_chart(path, c, &title, (720, 560), fmts)
}

fn obs_vs_est(path: &str, d: &SmoothPlotData, m: Method, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let title = format!("Observed, static and smooth estimates ({})", m.title());
    let n = d.target_label.len();
    let kinds = ["observed", "static estimate", "smooth estimate"];
    let mut rows = Vec::with_capacity(3 * n);
    let mut cat = Vec::with_capacity(3 * n);
    for (kind, series) in kinds
        .iter()
        .zip([&d.observed, &d.static_est, &d.smooth_est])
    {
        for s in series.iter() {
            rows.push(s.clone());
            cat.push(kind.to_string());
        }
    }
    let Some(xy) = (n > 0).then(|| embed(m, &rows, d.seed)).flatten() else {
        return finish_no_data(path, &title, fmts);
    };
    // per target: static estimate → smooth estimate
    let (mut x, mut y, mut g) = (vec![], vec![], vec![]);
    for k in 0..n {
        for row in [n + k, 2 * n + k] {
            x.push(xy[row].0);
            y.push(xy[row].1);
            g.push(format!("t{k}"));
        }
    }
    let dom: Vec<String> = kinds.iter().map(|s| s.to_string()).collect();
    let c = paths(x, y, g, 0.8, 0.7)?.and(points_cat(&xy, cat, &dom, 4.5)?);
    let c = axes(c, m).with_color_label("Series");
    finish_chart(path, c, &title, (720, 560), fmts)
}

/// Every smooth-mode figure; `path` turns a figure name into its relative path (the tool's folder layout).
pub fn smooth_plots(
    d: &SmoothPlotData,
    path: &dyn Fn(&str) -> String,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let mut set = super::smooth_selected::selected_plots(d, path, fmts)?;
    for m in METHODS {
        set.extend(edge_trajectories(
            &path(&format!("smooth_edge_trajectories_{}", m.name())),
            d,
            m,
            fmts,
        )?);
        set.extend(front_theta(
            &path(&format!("smooth_front_theta_{}", m.name())),
            d,
            m,
            fmts,
        )?);
        set.extend(obs_vs_est(
            &path(&format!("smooth_obs_vs_est_{}", m.name())),
            d,
            m,
            fmts,
        )?);
    }
    for k in 0..d.target_label.len() {
        let name = format!("{}_alpha_path_pca", d.target_label[k]);
        if let Some(p) = target_path(&path(&name), d, k, fmts)? {
            set.extend(p);
        }
    }
    Ok(set)
}
