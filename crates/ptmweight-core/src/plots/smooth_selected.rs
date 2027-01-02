//! Smooth mode's direct figures at the selected point (spec §9, "Direct smooth figures"): α(t) per target and over
//! all targets, α(t) − static α as a heat map, β(t) with its bounds, the most varying edges, and the selected fit
//! against the static one. Each figure has a data function, separate from its drawing; the SVG is written here, on
//! [`super::tfopt_readout`]'s page and axes, and goes through [`finish`] like every other plot.
//!
//! Data that do not vary (max − min ≤ 1e-9·max(1, max |v|) in every series) give "no variation", no rows "no data".

use std::fmt::Write as _;

use super::smooth::SmoothPlotData;
use super::tfopt_readout::{
    empty, left_margin, number, rows, text_width, Axis, Page, GRID, HEAD, MAX_ROWS_HEIGHT, MUTED,
    NOTE_SIZE, PAD, TEXT_SIZE, TITLE_SIZE,
};
use super::{clean_label, finish, style, PlotFormat, PlotSet, Result};

/// What these figures draw beyond the fields of [`SmoothPlotData`].
#[derive(Debug, Clone, Default)]
pub struct Selected {
    /// `[plots] top_n`: the entries of a ranked figure.
    pub top_n: usize,
    /// The times are spaced by ln(1 + t/t₁) (`weight_time_metric = "log1p"`), else linearly.
    pub log_time: bool,
    /// The least α of each edge at each time over the accepted starts (`alpha_lo`).
    pub alpha_lo: Vec<Vec<f64>>,
    /// The largest (`alpha_hi`).
    pub alpha_hi: Vec<Vec<f64>>,
    /// β(t) of every fitted component, in regulator order (a regulator's only component has β = 1 and is left out).
    pub beta: Vec<BetaSeries>,
    /// `lower_bound` and `upper_bound` of β.
    pub beta_bounds: (f64, f64),
}

/// One component's β over time at the selected point, with its band.
#[derive(Debug, Clone)]
pub struct BetaSeries {
    /// The regulator.
    pub regulator: String,
    /// The component.
    pub component: String,
    /// β at each time.
    pub beta: Vec<f64>,
    /// `beta_lo`.
    pub lo: Vec<f64>,
    /// `beta_hi`.
    pub hi: Vec<f64>,
}

/// One line of a panel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Line {
    /// The regulator (α) or component (β).
    pub name: String,
    /// The value at each time.
    pub values: Vec<f64>,
    /// The band's lower edge (may be empty).
    pub lo: Vec<f64>,
    /// The band's upper edge (may be empty).
    pub hi: Vec<f64>,
    /// The static α (none for β).
    pub reference: Option<f64>,
}

/// One target's α or one regulator's β.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Panel {
    /// The target or regulator.
    pub title: String,
    /// Its lines.
    pub lines: Vec<Line>,
}

/// One edge of the heat map.
#[derive(Debug, Clone, PartialEq)]
pub struct HeatRow {
    /// The target.
    pub target: String,
    /// The regulator.
    pub regulator: String,
    /// α(t) − static α.
    pub delta: Vec<f64>,
}

/// The heat map: rows grouped by target, and the scale's extent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heatmap {
    /// The rows.
    pub rows: Vec<HeatRow>,
    /// max |α(t) − static α|: the scale runs from −max to max.
    pub max: f64,
}

const TOL: f64 = 1e-9;

/// Whether some series spreads beyond rounding.
fn varies<'a>(series: impl IntoIterator<Item = &'a [f64]>) -> bool {
    series.into_iter().any(|s| {
        let (lo, hi, scale) = s.iter().filter(|v| v.is_finite()).fold(
            (f64::INFINITY, f64::NEG_INFINITY, 1.0f64),
            |(l, h, m), &v| (l.min(v), h.max(v), m.max(v.abs())),
        );
        hi - lo > TOL * scale
    })
}

fn panel_varies(p: &Panel) -> bool {
    varies(p.lines.iter().map(|l| l.values.as_slice()))
}

fn edges_of(d: &SmoothPlotData, k: usize) -> impl Iterator<Item = usize> + '_ {
    (0..d.edge_target.len()).filter(move |&i| d.edge_target[i] == k)
}

/// Target `k`'s α(t), one line per edge, with its band and static α.
pub fn alpha_panel(d: &SmoothPlotData, k: usize) -> Panel {
    let band = |b: &[Vec<f64>], i: usize| b.get(i).cloned().unwrap_or_default();
    Panel {
        title: d.target_label[k].clone(),
        lines: edges_of(d, k)
            .map(|i| Line {
                name: d.edge_regulator[i].clone(),
                values: d.alpha_t[i].clone(),
                lo: band(&d.selected.alpha_lo, i),
                hi: band(&d.selected.alpha_hi, i),
                reference: Some(d.alpha_static[i]),
            })
            .collect(),
    }
}

/// The α panels of every target that has an edge.
fn alpha_panels(d: &SmoothPlotData) -> Vec<Panel> {
    (0..d.target_label.len())
        .map(|k| alpha_panel(d, k))
        .filter(|p| !p.lines.is_empty())
        .collect()
}

/// β(t) per regulator, one line per fitted component.
pub fn beta_panels(d: &SmoothPlotData) -> Vec<Panel> {
    let mut out: Vec<Panel> = Vec::new();
    for b in &d.selected.beta {
        let line = Line {
            // TFOpt's protein series has no site name
            name: if b.component.is_empty() {
                "(protein)".into()
            } else {
                b.component.clone()
            },
            values: b.beta.clone(),
            lo: b.lo.clone(),
            hi: b.hi.clone(),
            reference: None,
        };
        match out.last_mut() {
            Some(p) if p.title == b.regulator => p.lines.push(line),
            _ => out.push(Panel {
                title: b.regulator.clone(),
                lines: vec![line],
            }),
        }
    }
    out
}

/// Every edge's α(t) − static α, targets in order, a target's edges in order.
pub fn heatmap(d: &SmoothPlotData) -> Heatmap {
    let rows: Vec<HeatRow> = (0..d.target_label.len())
        .flat_map(|k| {
            edges_of(d, k).map(move |i| HeatRow {
                target: d.target_label[k].clone(),
                regulator: d.edge_regulator[i].clone(),
                delta: d.alpha_t[i].iter().map(|a| a - d.alpha_static[i]).collect(),
            })
        })
        .collect();
    let max = rows
        .iter()
        .flat_map(|r| &r.delta)
        .filter(|v| v.is_finite())
        .fold(0.0f64, |m, v| m.max(v.abs()));
    Heatmap { rows, max }
}

/// Σ |Δα| over consecutive times per edge (`total_variation` of `edge_variation`).
pub fn edge_variation(d: &SmoothPlotData) -> Vec<f64> {
    d.alpha_t
        .iter()
        .map(|a| a.windows(2).map(|w| (w[1] - w[0]).abs()).sum())
        .collect()
}

/// The top N entries, largest first, ties in order.
fn ranked(mut v: Vec<(String, f64)>, top_n: usize) -> Vec<(String, f64)> {
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v.truncate(top_n);
    v
}

/// The top N varying edges (`regulator – target`) by total variation; edges that do not vary are left out.
pub fn top_varying(d: &SmoothPlotData) -> Vec<(String, f64)> {
    let all = edge_variation(d)
        .into_iter()
        .enumerate()
        .filter(|&(i, _)| varies([d.alpha_t[i].as_slice()]))
        .map(|(i, v)| {
            let target = &d.target_label[d.edge_target[i]];
            (format!("{} – {target}", d.edge_regulator[i]), v)
        })
        .collect();
    ranked(all, d.selected.top_n)
}

/// The mean squared error over the finite times.
fn mse(observed: &[f64], estimate: &[f64]) -> f64 {
    let (s, n) = observed
        .iter()
        .zip(estimate)
        .map(|(o, e)| (o - e) * (o - e))
        .filter(|v| v.is_finite())
        .fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    s / n.max(1) as f64
}

/// The top N targets by the drop in mean squared error from the static fit to the selected point (negative: the
/// selected point fits that target worse).
pub fn fit_gain(d: &SmoothPlotData) -> Vec<(String, f64)> {
    let all = (0..d.target_label.len())
        .map(|k| {
            let o = &d.observed[k];
            let drop = mse(o, &d.static_est[k]) - mse(o, &d.smooth_est[k]);
            (d.target_label[k].clone(), drop)
        })
        .collect();
    ranked(all, d.selected.top_n)
}

/// (observed, static estimate, selected estimate) per target and time, where all three are finite.
pub fn obs_vs_est(d: &SmoothPlotData) -> Vec<(f64, f64, f64)> {
    (0..d.target_label.len())
        .flat_map(|k| {
            d.observed[k]
                .iter()
                .zip(&d.static_est[k])
                .zip(&d.smooth_est[k])
                .map(|((&o, &s), &e)| (o, s, e))
        })
        .filter(|&(o, s, e)| o.is_finite() && s.is_finite() && e.is_finite())
        .collect()
}

// ------------------------------------------------------------------------------------------------- drawing

const BLUE: &str = style::OKABE_ITO[5];
const ORANGE: &str = style::OKABE_ITO[1];
const VERMILION: &str = style::OKABE_ITO[6];
/// Line colours (Okabe–Ito without yellow, too faint on white).
const SERIES: [&str; 7] = [
    style::OKABE_ITO[5],
    style::OKABE_ITO[6],
    style::OKABE_ITO[3],
    style::OKABE_ITO[1],
    style::OKABE_ITO[7],
    style::OKABE_ITO[2],
    style::OKABE_ITO[0],
];
const NO_DATA: &str = "no data";
const FLAT: &str = "no variation";
const TIME: &str = "Time (min)";
const TIME_LOG: &str = "Time (min, log spacing)";

/// A finished document; one larger than a PDF page allows is drawn scaled down.
fn document(body: Page, width: f64, height: f64, title: &str, note: &str) -> String {
    let width = width
        .max(text_width(title, TITLE_SIZE) + 2.0 * PAD)
        .max(text_width(note, NOTE_SIZE) + 2.0 * PAD)
        .ceil();
    let height = height.ceil();
    let scale = (MAX_ROWS_HEIGHT / width.max(height)).min(1.0);
    let (w, h) = ((width * scale).floor(), (height * scale).floor());
    let mut head = Page::default();
    head.head(title, note);
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {width} {height}\">\
         <rect width=\"{width}\" height=\"{height}\" fill=\"#ffffff\"/>{}{}</svg>",
        head.0, body.0
    )
}

/// Where each time is drawn, in [0, 1].
fn positions(times: &[f64], log: bool) -> Vec<f64> {
    let first = times.first().copied().unwrap_or(0.0);
    let step = times.windows(2).map(|w| w[1] - w[0]).find(|&s| s > 0.0);
    let tau: Vec<f64> = times
        .iter()
        .map(|&t| match step {
            Some(s) if log => libm::log1p((t - first).max(0.0) / s),
            _ => t - first,
        })
        .collect();
    let max = tau.iter().fold(0.0f64, |m, &v| m.max(v));
    tau.iter()
        .map(|&v| if max > 0.0 { v / max } else { 0.5 })
        .collect()
}

/// The time axis of a plot area: x of each time, and the times whose labels fit side by side.
struct TimeAxis {
    x: Vec<f64>,
    ticks: Vec<(f64, String)>,
}

impl TimeAxis {
    fn new(d: &SmoothPlotData, left: f64, right: f64) -> TimeAxis {
        let x: Vec<f64> = positions(&d.times, d.selected.log_time)
            .iter()
            .map(|p| left + 6.0 + p * (right - left - 12.0))
            .collect();
        let mut ticks = Vec::new();
        let mut used = f64::NEG_INFINITY;
        for (&x, &t) in x.iter().zip(&d.times) {
            let label = number(t);
            let half = text_width(&label, TEXT_SIZE) / 2.0;
            if x - half >= used {
                used = x + half + 5.0;
                ticks.push((x, label));
            }
        }
        TimeAxis { x, ticks }
    }

    fn label(d: &SmoothPlotData) -> &'static str {
        if d.selected.log_time {
            TIME_LOG
        } else {
            TIME
        }
    }

    /// Grid lines over [top, bottom] and the tick labels below.
    fn below(&self, p: &mut Page, top: f64, bottom: f64) {
        for (x, t) in &self.ticks {
            p.line((*x, top), (*x, bottom), GRID, 1.0);
            p.text(*x, bottom + 15.0, t, TEXT_SIZE, "middle", MUTED);
        }
    }
}

/// A marker whose shape tells the second and third round of colours apart: circle, square, triangle.
fn mark(p: &mut Page, x: f64, y: f64, i: usize, fill: &str) {
    match (i / SERIES.len()) % 3 {
        0 => p.dot(x, y, 2.8, fill, 1.0),
        1 => p.rect(x - 2.6, y - 2.6, 5.2, 5.2, fill),
        _ => {
            let _ = write!(
                p.0,
                "<path d=\"M{:.2} {:.2}L{:.2} {:.2}L{:.2} {:.2}Z\" fill=\"{fill}\"/>",
                x,
                y - 3.6,
                x + 3.4,
                y + 2.6,
                x - 3.4,
                y + 2.6
            );
        }
    }
}

fn path_data(points: &[(f64, f64)]) -> String {
    let mut s = String::new();
    for (i, (x, y)) in points.iter().enumerate() {
        let _ = write!(s, "{}{x:.2} {y:.2}", if i == 0 { 'M' } else { 'L' });
    }
    s
}

fn polyline(p: &mut Page, points: &[(f64, f64)], stroke: &str, width: f64, dash: &str) {
    let dash = if dash.is_empty() {
        String::new()
    } else {
        format!(" stroke-dasharray=\"{dash}\"")
    };
    let _ = write!(
        p.0,
        "<path d=\"{}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{width:.2}\"{dash}/>",
        path_data(points)
    );
}

/// The points of a series that are finite.
fn points(t: &TimeAxis, ys: &Axis, v: &[f64]) -> Vec<(f64, f64)> {
    t.x.iter()
        .zip(v)
        .filter(|(_, v)| v.is_finite())
        .map(|(&x, &v)| (x, ys.at(v)))
        .collect()
}

/// A box (left, top, width, height).
type Area = (f64, f64, f64, f64);

/// One panel's lines over time: bands, bounds, static α dashed, then the lines with their markers.
fn draw_lines(
    p: &mut Page,
    (left, top, w, h): Area,
    t: &TimeAxis,
    ys: &Axis,
    lines: &[Line],
    bounds: Option<(f64, f64)>,
) {
    let (right, bottom) = (left + w, top + h);
    if let Some((lo, hi)) = bounds {
        // what lies beyond the bounds
        for (a, b) in [(top, ys.at(hi)), (ys.at(lo), bottom)] {
            if b - a > 0.0 {
                p.rect(left, a, w, b - a, "#ececec");
            }
        }
    }
    for (v, label) in &ys.ticks {
        let y = ys.at(*v);
        p.line((left, y), (right, y), GRID, 1.0);
        p.text(left - 6.0, y + 4.0, label, TEXT_SIZE, "end", MUTED);
    }
    t.below(p, top, bottom);
    if let Some((lo, hi)) = bounds {
        for v in [lo, hi] {
            polyline(p, &[(left, ys.at(v)), (right, ys.at(v))], MUTED, 1.0, "");
        }
    }
    for (i, l) in lines.iter().enumerate() {
        let mut area = points(t, ys, &l.hi);
        let mut low = points(t, ys, &l.lo);
        if area.len() > 1 && low.len() > 1 {
            low.reverse();
            area.extend(low);
            let _ = write!(
                p.0,
                "<path d=\"{}Z\" fill=\"{}\" fill-opacity=\"0.18\"/>",
                path_data(&area),
                SERIES[i % SERIES.len()]
            );
        }
    }
    for (i, l) in lines.iter().enumerate() {
        let colour = SERIES[i % SERIES.len()];
        if let Some(r) = l.reference.filter(|r| r.is_finite()) {
            let y = ys.at(r);
            polyline(p, &[(left, y), (right, y)], colour, 1.3, "6 4");
        }
    }
    for (i, l) in lines.iter().enumerate() {
        let colour = SERIES[i % SERIES.len()];
        let at = points(t, ys, &l.values);
        polyline(p, &at, colour, 1.8, "");
        for (x, y) in at {
            mark(p, x, y, i, colour);
        }
    }
    p.line((left, bottom), (right, bottom), style::INK, 1.0);
    p.line((left, top), (left, bottom), style::INK, 1.0);
}

/// A legend entry of line `i`.
fn key(p: &mut Page, x: f64, y: f64, i: usize, name: &str) {
    let colour = SERIES[i % SERIES.len()];
    p.line((x, y - 4.0), (x + 18.0, y - 4.0), colour, 1.8);
    mark(p, x + 9.0, y - 4.0, i, colour);
    p.text(x + 24.0, y, name, TEXT_SIZE, "start", style::INK);
}

/// The y axis of some panels: everything drawn in them, with room above and below.
fn value_axis<'a>(
    panels: impl Iterator<Item = &'a Panel>,
    bounds: Option<(f64, f64)>,
    top: f64,
    bottom: f64,
) -> Axis {
    let values = panels
        .flat_map(|p| &p.lines)
        .flat_map(|l| {
            l.values
                .iter()
                .chain(&l.lo)
                .chain(&l.hi)
                .copied()
                .chain(l.reference)
        })
        .chain(bounds.into_iter().flat_map(|b| [b.0, b.1]))
        .filter(|v| v.is_finite());
    Axis::padded(values, bottom, top)
}

/// What a panel figure says about its lines.
struct Kind {
    y_label: &'static str,
    bounds: Option<(f64, f64)>,
}

const ALPHA_NOTE: &str =
    "Line: α(t) at the selected point; shaded: range over accepted starts; dashed: static α";
const BETA_NOTE: &str =
    "Line: β(t) at the selected point; shaded band: range over accepted starts; grey: beyond the β bounds";

/// One panel, large, its legend to the right.
fn single_svg(d: &SmoothPlotData, title: &str, note: &str, panel: &Panel) -> String {
    if panel.lines.is_empty() {
        return empty(title, note, NO_DATA);
    }
    if !panel_varies(panel) {
        return empty(title, note, FLAT);
    }
    let (left, top, w) = (78.0, HEAD + 10.0, 560.0);
    let n = panel.lines.len();
    let (pitch, _) = rows(n, 18.0);
    let h = (pitch * n as f64).max(320.0);
    let mut p = Page::default();
    let t = TimeAxis::new(d, left, left + w);
    let ys = value_axis(std::iter::once(panel), None, top, top + h);
    draw_lines(&mut p, (left, top, w, h), &t, &ys, &panel.lines, None);
    p.text(
        left + w / 2.0,
        top + h + 36.0,
        TimeAxis::label(d),
        NOTE_SIZE,
        "middle",
        style::INK,
    );
    p.vertical(PAD + 4.0, top + h / 2.0, &ys.title("α"));
    let mut widest = 0.0f64;
    for (i, l) in panel.lines.iter().enumerate() {
        key(
            &mut p,
            left + w + 22.0,
            top + 12.0 + pitch * i as f64,
            i,
            &l.name,
        );
        widest = widest.max(text_width(&l.name, TEXT_SIZE));
    }
    document(
        p,
        left + w + 22.0 + 24.0 + widest + PAD,
        top + h + 52.0,
        title,
        note,
    )
}

/// Small multiples, one per panel, sharing the y axis, each with its legend below.
fn grid_svg(d: &SmoothPlotData, title: &str, note: &str, panels: &[Panel], kind: &Kind) -> String {
    if panels.is_empty() {
        return empty(title, note, NO_DATA);
    }
    if !panels.iter().any(panel_varies) {
        return empty(title, note, FLAT);
    }
    const W: f64 = 300.0;
    const H: f64 = 170.0;
    const GUTTER: f64 = 62.0;
    const ROW: f64 = 16.0;
    let cols = ((panels.len() as f64).sqrt().ceil() as usize).clamp(1, 8);
    // the legend of a panel, wrapped to its width: (x, row) of each entry
    let wrap = |panel: &Panel| -> Vec<(f64, usize)> {
        let (mut x, mut row) = (0.0, 0);
        panel
            .lines
            .iter()
            .map(|l| {
                let w = 24.0 + text_width(&l.name, TEXT_SIZE) + 14.0;
                if x > 0.0 && x + w > W {
                    (x, row) = (0.0, row + 1);
                }
                let at = (x, row);
                x += w;
                at
            })
            .collect()
    };
    let mut p = Page::default();
    let mut y = HEAD + 10.0;
    for row in panels.chunks(cols) {
        let legends: Vec<Vec<(f64, usize)>> = row.iter().map(wrap).collect();
        let keys = legends
            .iter()
            .map(|l| l.last().map_or(0, |a| a.1 + 1))
            .max()
            .unwrap_or(0);
        for (c, (panel, legend)) in row.iter().zip(&legends).enumerate() {
            let left = GUTTER + c as f64 * (W + GUTTER);
            let top = y + 20.0;
            let flat = if panel_varies(panel) {
                ""
            } else {
                " (no variation)"
            };
            p.text(
                left,
                y + 12.0,
                &format!("{}{flat}", panel.title),
                NOTE_SIZE,
                "start",
                style::INK,
            );
            let t = TimeAxis::new(d, left, left + W);
            // one scale over all panels
            let ys = value_axis(panels.iter(), kind.bounds, top, top + H);
            draw_lines(
                &mut p,
                (left, top, W, H),
                &t,
                &ys,
                &panel.lines,
                kind.bounds,
            );
            if c == 0 {
                p.vertical(PAD + 4.0, top + H / 2.0, &ys.title(kind.y_label));
            }
            for (i, (l, &(x, r))) in panel.lines.iter().zip(legend).enumerate() {
                key(
                    &mut p,
                    left + x,
                    top + H + 34.0 + ROW * r as f64,
                    i,
                    &l.name,
                );
            }
        }
        y += 20.0 + H + 34.0 + ROW * keys as f64 + 14.0;
    }
    let width = GUTTER + cols as f64 * (W + GUTTER) - GUTTER + PAD + 10.0;
    p.text(
        width / 2.0,
        y + 8.0,
        TimeAxis::label(d),
        NOTE_SIZE,
        "middle",
        style::INK,
    );
    document(p, width, y + 22.0, title, note)
}

/// `smooth_alpha_t_panels`.
pub fn panels_svg(d: &SmoothPlotData) -> String {
    let kind = Kind {
        y_label: "α",
        bounds: None,
    };
    grid_svg(
        d,
        "α(t) of every target",
        ALPHA_NOTE,
        &alpha_panels(d),
        &kind,
    )
}

fn beta_svg(d: &SmoothPlotData) -> String {
    let (lo, hi) = d.selected.beta_bounds;
    let kind = Kind {
        y_label: "β",
        bounds: (lo.is_finite() && hi.is_finite()).then_some((lo, hi)),
    };
    grid_svg(
        d,
        "β(t) of every component",
        BETA_NOTE,
        &beta_panels(d),
        &kind,
    )
}

/// Blue (below the static α) through white to vermilion (above), for v in [−1, 1].
fn diverging(v: f64) -> String {
    let end: [f64; 3] = if v < 0.0 {
        [0.0, 114.0, 178.0]
    } else {
        [213.0, 94.0, 0.0]
    };
    let a = v.abs().min(1.0);
    let c = end.map(|e| libm::round(255.0 + (e - 255.0) * a) as u8);
    format!("#{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

fn heatmap_svg(d: &SmoothPlotData) -> String {
    let title = "α(t) − static α of every edge";
    let note = "Edges grouped by target; white: the static weight; selected point";
    let h = heatmap(d);
    if h.rows.is_empty() || d.times.is_empty() {
        return empty(title, note, NO_DATA);
    }
    let all: Vec<f64> = h.rows.iter().flat_map(|r| r.delta.clone()).collect();
    if !varies([all.as_slice()]) {
        return empty(title, note, FLAT);
    }
    let (pitch, size) = rows(h.rows.len(), 18.0);
    let text = size >= 4.0;
    let target_w = left_margin(h.rows.iter().map(|r| r.target.as_str()), size) - PAD - 10.0;
    let regulator_w = left_margin(h.rows.iter().map(|r| r.regulator.as_str()), size) - PAD - 10.0;
    let left = PAD + target_w + 12.0 + regulator_w + 8.0;
    let widest = d
        .times
        .iter()
        .map(|&t| text_width(&number(t), TEXT_SIZE))
        .fold(0.0, f64::max);
    let cell = (widest + 8.0).clamp(34.0, 600.0);
    let top = HEAD + 56.0;
    let right = left + cell * d.times.len() as f64;
    let bottom = top + pitch * h.rows.len() as f64;
    let mut p = Page::default();
    // the scale
    let (bar, bar_w) = (left, 220.0);
    for i in 0..44 {
        let v = (i as f64 + 0.5) / 22.0 - 1.0;
        p.rect(
            bar + bar_w * i as f64 / 44.0,
            HEAD,
            bar_w / 44.0 + 0.3,
            12.0,
            &diverging(v),
        );
    }
    let _ = write!(
        p.0,
        "<rect x=\"{bar:.2}\" y=\"{HEAD:.2}\" width=\"{bar_w:.2}\" height=\"12\" fill=\"none\" stroke=\"{MUTED}\" \
         stroke-width=\"0.6\"/>"
    );
    for (f, v) in [(0.0, -h.max), (0.5, 0.0), (1.0, h.max)] {
        p.text(
            bar + bar_w * f,
            HEAD + 26.0,
            &number(v),
            TEXT_SIZE,
            "middle",
            MUTED,
        );
    }
    p.text(
        bar + bar_w + 24.0,
        HEAD + 10.0,
        "α(t) − static α",
        TEXT_SIZE,
        "start",
        style::INK,
    );
    let mut start = 0;
    for (i, r) in h.rows.iter().enumerate() {
        let y = top + pitch * i as f64;
        for (m, &v) in r.delta.iter().enumerate() {
            p.rect(
                left + cell * m as f64,
                y,
                cell + 0.3,
                pitch + 0.3,
                &diverging(v / h.max),
            );
        }
        if text {
            p.text(
                left - 8.0,
                y + pitch / 2.0 + size * 0.36,
                &r.regulator,
                size,
                "end",
                style::INK,
            );
        }
        // a target's group ends
        if h.rows.get(i + 1).is_none_or(|n| n.target != r.target) {
            let y0 = top + pitch * start as f64;
            let y1 = y + pitch;
            if text {
                p.text(
                    PAD,
                    (y0 + y1) / 2.0 + size * 0.36,
                    &r.target,
                    size,
                    "start",
                    style::INK,
                );
            }
            p.line((PAD, y1), (right, y1), style::INK, 0.8);
            start = i + 1;
        }
    }
    p.line((PAD, top), (right, top), style::INK, 0.8);
    p.text(PAD, top - 7.0, "Target", NOTE_SIZE, "start", MUTED);
    p.text(left - 8.0, top - 7.0, "Regulator", NOTE_SIZE, "end", MUTED);
    for (m, &t) in d.times.iter().enumerate() {
        p.text(
            left + cell * (m as f64 + 0.5),
            bottom + 15.0,
            &number(t),
            TEXT_SIZE,
            "middle",
            MUTED,
        );
    }
    p.text(
        (left + right) / 2.0,
        bottom + 34.0,
        TIME,
        NOTE_SIZE,
        "middle",
        style::INK,
    );
    document(
        p,
        right.max(bar + bar_w + 130.0) + PAD,
        bottom + 50.0,
        title,
        note,
    )
}

/// Horizontal bars from zero in the given order, each with its value; negative ones in vermilion.
fn bars_svg(title: &str, note: &str, data: &[(String, f64)], label: &str) -> String {
    let (pitch, size) = rows(data.len(), 22.0);
    let left = left_margin(data.iter().map(|d| d.0.as_str()), size);
    let (top, w) = (HEAD + 8.0, 500.0);
    let bottom = top + pitch * data.len() as f64;
    let (lo, hi) = data
        .iter()
        .fold((0.0f64, 0.0f64), |(l, h), d| (l.min(d.1), h.max(d.1)));
    // room for the value left of a negative bar
    let gap = if lo < 0.0 { 56.0 } else { 0.0 };
    let axis = Axis::new(
        lo,
        if hi > lo { hi } else { lo + 1.0 },
        left + gap,
        left + w,
    );
    let mut p = Page::default();
    axis.below(&mut p, top, bottom, label);
    let zero = axis.at(0.0);
    for (i, (name, v)) in data.iter().enumerate() {
        let y = top + pitch * i as f64;
        let x = axis.at(*v);
        let negative = *v < 0.0;
        p.rect(
            x.min(zero),
            y + pitch * 0.15,
            (x - zero).abs(),
            pitch * 0.7,
            if negative { VERMILION } else { BLUE },
        );
        let mid = y + pitch / 2.0 + size * 0.36;
        p.text(left - 8.0, mid, name, size, "end", style::INK);
        let (at, anchor) = if negative {
            (x - 5.0, "end")
        } else {
            (x.max(zero) + 5.0, "start")
        };
        p.text(at, mid, &number(*v), size * 0.9, anchor, MUTED);
    }
    p.line((zero, top), (zero, bottom), style::INK, 1.0);
    document(p, left + w + 70.0, bottom + 52.0, title, note)
}

fn top_varying_svg(d: &SmoothPlotData) -> String {
    let title = "Most varying edges";
    let note =
        "Total variation (sum of |Δα| over the times), selected point; top_n edges that vary";
    let data = top_varying(d);
    if d.alpha_t.is_empty() {
        empty(title, note, NO_DATA)
    } else if data.is_empty() {
        empty(title, note, FLAT)
    } else {
        bars_svg(title, note, &data, "Total variation of α(t)")
    }
}

fn fit_gain_svg(d: &SmoothPlotData) -> String {
    let title = "Fit gain per target";
    let note = "Static mean squared error − selected (positive: the selected point fits better); top_n targets";
    let data = fit_gain(d);
    let scale = d
        .observed
        .iter()
        .zip(&d.static_est)
        .fold(1.0f64, |m, (o, e)| m.max(mse(o, e)));
    if data.is_empty() {
        empty(title, note, NO_DATA)
    } else if data.iter().all(|g| g.1.abs() <= TOL * scale) {
        empty(title, note, FLAT)
    } else {
        bars_svg(title, note, &data, "Drop in mean squared error")
    }
}

fn fit_svg(d: &SmoothPlotData, k: usize) -> String {
    let title = format!("{}: fit over time", clean_label(&d.target_label[k]));
    let (o, s, e) = (&d.observed[k], &d.static_est[k], &d.smooth_est[k]);
    let note = format!(
        "Mean squared error: static {}, selected {}",
        number(mse(o, s)),
        number(mse(o, e))
    );
    let finite = || {
        o.iter()
            .chain(s)
            .chain(e)
            .copied()
            .filter(|v| v.is_finite())
    };
    if finite().next().is_none() {
        return empty(&title, &note, NO_DATA);
    }
    if !varies([o.as_slice(), s.as_slice(), e.as_slice()]) {
        return empty(&title, &note, FLAT);
    }
    let (left, top, w, h) = (78.0, HEAD + 30.0, 600.0, 320.0);
    let t = TimeAxis::new(d, left, left + w);
    let ys = Axis::padded(finite(), top + h, top);
    let mut p = Page::default();
    for (v, label) in &ys.ticks {
        let y = ys.at(*v);
        p.line((left, y), (left + w, y), GRID, 1.0);
        p.text(left - 6.0, y + 4.0, label, TEXT_SIZE, "end", MUTED);
    }
    t.below(&mut p, top, top + h);
    let mut x = left;
    for (i, (series, colour, dash, name)) in [
        (o, style::INK, "2 3", "observed"),
        (s, ORANGE, "7 4", "static estimate"),
        (e, BLUE, "", "selected estimate"),
    ]
    .into_iter()
    .enumerate()
    {
        let at = points(&t, &ys, series);
        polyline(&mut p, &at, colour, if i == 0 { 1.0 } else { 2.0 }, dash);
        if i == 0 {
            for (x, y) in at {
                p.dot(x, y, 3.5, colour, 1.0);
            }
        }
        let y = HEAD + 10.0;
        polyline(&mut p, &[(x, y), (x + 24.0, y)], colour, 2.0, dash);
        if i == 0 {
            p.dot(x + 12.0, y, 3.5, colour, 1.0);
        }
        p.text(x + 30.0, y + 4.0, name, TEXT_SIZE, "start", style::INK);
        x += 30.0 + text_width(name, TEXT_SIZE) + 22.0;
    }
    p.line((left, top + h), (left + w, top + h), style::INK, 1.0);
    p.line((left, top), (left, top + h), style::INK, 1.0);
    p.text(
        left + w / 2.0,
        top + h + 36.0,
        TimeAxis::label(d),
        NOTE_SIZE,
        "middle",
        style::INK,
    );
    p.vertical(PAD + 4.0, top + h / 2.0, &ys.title("Value (signal)"));
    document(p, left + w + 30.0, top + h + 52.0, &title, &note)
}

fn obs_vs_est_svg(d: &SmoothPlotData) -> String {
    let title = "Observed against estimated";
    let note = "One point per target and time; line: estimated = observed";
    let data = obs_vs_est(d);
    if data.is_empty() {
        return empty(title, note, NO_DATA);
    }
    let column = |f: fn(&(f64, f64, f64)) -> f64| data.iter().map(f).collect::<Vec<_>>();
    let (o, s, e) = (column(|p| p.0), column(|p| p.1), column(|p| p.2));
    if !varies([o.as_slice(), s.as_slice(), e.as_slice()]) {
        return empty(title, note, FLAT);
    }
    let (left, top, side) = (78.0, HEAD + 30.0, 480.0);
    let (right, bottom) = (left + side, top + side);
    let all = || o.iter().chain(&s).chain(&e).copied();
    let xs = Axis::padded(all(), left, right);
    let ys = Axis::padded(all(), bottom, top);
    let mut p = Page::default();
    xs.below(&mut p, top, bottom, "Observed (signal)");
    ys.beside(&mut p, left, right, "Estimated (signal)");
    p.line((left, bottom), (right, top), MUTED, 1.0);
    let opacity = if data.len() > 500 { 0.4 } else { 0.75 };
    // static: open circles; selected: filled
    for (o, s) in o.iter().zip(&s) {
        let _ = write!(
            p.0,
            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"4.20\" fill=\"none\" stroke=\"{ORANGE}\" stroke-width=\"1.6\"/>",
            xs.at(*o),
            ys.at(*s)
        );
    }
    for (o, e) in o.iter().zip(&e) {
        p.dot(xs.at(*o), ys.at(*e), 2.8, BLUE, opacity);
    }
    let y = HEAD + 10.0;
    let _ = write!(
        p.0,
        "<circle cx=\"{:.2}\" cy=\"{y:.2}\" r=\"4.20\" fill=\"none\" stroke=\"{ORANGE}\" stroke-width=\"1.6\"/>",
        left + 6.0
    );
    p.text(
        left + 16.0,
        y + 4.0,
        "static fit",
        TEXT_SIZE,
        "start",
        style::INK,
    );
    let x = left + 16.0 + text_width("static fit", TEXT_SIZE) + 24.0;
    p.dot(x, y, 3.5, BLUE, 1.0);
    p.text(
        x + 10.0,
        y + 4.0,
        "selected point",
        TEXT_SIZE,
        "start",
        style::INK,
    );
    document(p, right + 30.0, bottom + 52.0, title, note)
}

/// Every selected-point figure; `path` turns a figure name into its relative path.
pub fn selected_plots(
    d: &SmoothPlotData,
    path: &dyn Fn(&str) -> String,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    let mut set = PlotSet::default();
    let mut add = |name: &str, svg: String| -> Result<()> {
        set.extend(finish(&path(name), svg, fmts)?);
        Ok(())
    };
    for k in 0..d.target_label.len() {
        let label = &d.target_label[k];
        let panel = alpha_panel(d, k);
        if !panel.lines.is_empty() {
            let title = format!("{}: α(t)", clean_label(label));
            add(
                &format!("{label}_alpha_t"),
                single_svg(d, &title, ALPHA_NOTE, &panel),
            )?;
        }
        add(&format!("{label}_smooth_fit"), fit_svg(d, k))?;
    }
    add("smooth_alpha_t_panels", panels_svg(d))?;
    add("smooth_alpha_t_heatmap", heatmap_svg(d))?;
    add("smooth_beta_t", beta_svg(d))?;
    add("smooth_top_varying_edges", top_varying_svg(d))?;
    add("smooth_fit_gain", fit_gain_svg(d))?;
    add("smooth_obs_vs_est", obs_vs_est_svg(d))?;
    Ok(set)
}
