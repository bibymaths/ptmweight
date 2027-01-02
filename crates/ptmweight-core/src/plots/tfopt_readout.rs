//! TFOpt's readout figures (`tfopt.fitanalysis.figures.make_figures` and `networks.build_network`, TFOpt 0.4.0),
//! spec §9: the ten figures of `tfopt figures`, drawn from the run's own readout tables
//! (`out::tfopt_bundle::readout_tables`). The logic and purpose are TFOpt's; the layout and style are ptmweight's.
//! Each figure has a data function, separate from its drawing; the SVG is written here (charton has no bipartite
//! layout and no label placement) and goes through [`finish`] like every other plot.
//!
//! The original model is attributed to Philomina Lillie Normann; subsequent implementation and architectural
//! improvements are attributed to Abhinav Mishra (TFOpt).
use std::fmt::Write as _;

use super::common::value_ticks;
use super::{clean_label, esc, finish, formats, style, PlotFormat, PlotSet, Result};
use crate::out::table::{Col, Table};

/// A point of a load scatter.
#[derive(Debug, Clone, PartialEq)]
pub struct Point {
    /// The TF.
    pub name: String,
    /// x.
    pub x: f64,
    /// Total load.
    pub y: f64,
    /// Among the top N by load.
    pub label: bool,
}

/// A histogram: `counts.len() + 1` edges.
#[derive(Debug, Clone, PartialEq)]
pub struct Histogram {
    /// Bin edges.
    pub edges: Vec<f64>,
    /// Bin counts.
    pub counts: Vec<usize>,
}

/// Which signal gives a network edge its sign.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Signed contribution AUC.
    Contribution,
    /// Delta AUC of the TF's removal.
    Knockout,
}

/// A TF → target edge.
#[derive(Debug, Clone, PartialEq)]
pub struct Edge {
    /// Index into `tfs`.
    pub tf: usize,
    /// Index into `targets`.
    pub target: usize,
    /// Sign of the effect; None without a signal.
    pub sign: Option<i8>,
    /// |effect|, or |α| without a signal.
    pub weight: f64,
}

/// The two columns, in drawing order, and their edges.
#[derive(Debug, Clone, PartialEq)]
pub struct Network {
    /// TF column.
    pub tfs: Vec<String>,
    /// Target column.
    pub targets: Vec<String>,
    /// Edges.
    pub edges: Vec<Edge>,
}

/// A column as numbers (missing or absent: NaN).
fn nums(t: &Table, name: &str) -> Vec<f64> {
    match t.get(name) {
        Some(Col::F64(v)) => v.iter().map(|x| x.unwrap_or(f64::NAN)).collect(),
        Some(Col::I64(v)) => v.iter().map(|x| x.map_or(f64::NAN, |x| x as f64)).collect(),
        _ => vec![f64::NAN; t.rows()],
    }
}

/// A column as text (missing or absent: "").
fn strs(t: &Table, name: &str) -> Vec<String> {
    match t.get(name) {
        Some(Col::Str(v)) => v.iter().map(|s| s.clone().unwrap_or_default()).collect(),
        _ => vec![String::new(); t.rows()],
    }
}

/// pandas' `nlargest`: the indices of the finite values, largest first, ties in order, at most `n`.
fn largest(v: &[f64], n: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).filter(|&i| v[i].is_finite()).collect();
    idx.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
    idx.truncate(n);
    idx
}

const LOAD: &str = "total_load_auc_abs";

/// TF regulatory load: the top N TFs by total absolute contribution AUC, largest first.
pub fn ranked_load(load: &Table, top_n: usize) -> Vec<(String, f64)> {
    let (tf, v) = (strs(load, "tf"), nums(load, LOAD));
    largest(&v, top_n)
        .into_iter()
        .map(|i| (tf[i].clone(), v[i]))
        .collect()
}

/// Every TF with both `x` and a total load, in table order; the top N by load are labelled.
pub fn load_scatter(load: &Table, x: &str, top_n: usize) -> Vec<Point> {
    let (tf, xs, ys) = (strs(load, "tf"), nums(load, x), nums(load, LOAD));
    let valid: Vec<usize> = (0..tf.len())
        .filter(|&i| xs[i].is_finite() && ys[i].is_finite())
        .collect();
    let of_valid: Vec<f64> = valid.iter().map(|&i| ys[i]).collect();
    let top = largest(&of_valid, top_n);
    valid
        .iter()
        .enumerate()
        .map(|(k, &i)| Point {
            name: tf[i].clone(),
            x: xs[i],
            y: ys[i],
            label: top.contains(&k),
        })
        .collect()
}

/// `n` equal bins over [lo, hi], each closed on the left, the last also on the right (`np.histogram`).
fn histogram(v: &[f64], n: usize, lo: f64, hi: f64) -> Histogram {
    let edges: Vec<f64> = (0..=n)
        .map(|i| lo + (hi - lo) * i as f64 / n as f64)
        .collect();
    let mut counts = vec![0; n];
    for &x in v {
        let mut i = (((x - lo) * n as f64 / (hi - lo)).max(0.0) as usize).min(n - 1);
        if i > 0 && x < edges[i] {
            i -= 1;
        } else if i + 1 < n && x >= edges[i + 1] {
            i += 1;
        }
        counts[i] += 1;
    }
    Histogram { edges, counts }
}

fn finite(v: Vec<f64>) -> Vec<f64> {
    v.into_iter().filter(|x| x.is_finite()).collect()
}

/// Dominant-TF share of each target: 20 bins over [0, 1], the range of a share.
pub fn dominance_histogram(dominance: &Table) -> Histogram {
    let v = finite(nums(dominance, "dominant_overall_share"));
    histogram(&v, 20, 0.0, 1.0)
}

/// Delta AUC of every edge's removal: 25 bins over the data (`np.histogram`'s range).
pub fn knockout_histogram(knockout: &Table) -> Histogram {
    let v = finite(nums(knockout, "delta_auc"));
    let (mut lo, mut hi) = v
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    if v.is_empty() {
        (lo, hi) = (0.0, 1.0);
    } else if lo == hi {
        (lo, hi) = (lo - 0.5, hi + 0.5);
    }
    histogram(&v, 25, lo, hi)
}

/// The largest peak effect of removing one TF, per target; the top N targets, ties by name.
pub fn target_sensitivity(knockout: &Table, top_n: usize) -> Vec<(String, f64)> {
    let mut by_target = std::collections::BTreeMap::<String, f64>::new();
    for (m, v) in strs(knockout, "mrna")
        .into_iter()
        .zip(nums(knockout, "peak_effect"))
    {
        let e = by_target.entry(m).or_insert(f64::NAN);
        *e = e.max(v);
    }
    let (names, v): (Vec<String>, Vec<f64>) = by_target.into_iter().unzip();
    largest(&v, top_n)
        .into_iter()
        .map(|i| (names[i].clone(), v[i]))
        .collect()
}

/// (TF, activating AUC, suppressing AUC) of the first N complete TFs in table order, which is total load
/// descending (TFOpt's `head(top_n)`).
pub fn activating_suppressing(load: &Table, top_n: usize) -> Vec<(String, f64, f64)> {
    let (tf, a, s) = (
        strs(load, "tf"),
        nums(load, "activating_auc"),
        nums(load, "suppressing_auc"),
    );
    (0..tf.len())
        .filter(|&i| a[i].is_finite() && s[i].is_finite())
        .take(top_n)
        .map(|i| (tf[i].clone(), a[i], s[i]))
        .collect()
}

/// (target, observed AUC, estimated AUC) of every target with both.
pub fn fit_points(fit: &Table) -> Vec<(String, f64, f64)> {
    let (m, o, e) = (
        strs(fit, "mrna"),
        nums(fit, "observed_auc"),
        nums(fit, "estimated_auc"),
    );
    (0..m.len())
        .filter(|&i| o[i].is_finite() && e[i].is_finite())
        .map(|i| (m[i].clone(), o[i], e[i]))
        .collect()
}

/// `build_network` from the edge contributions (and knockout effects), its columns ordered by the barycentre of
/// each node's neighbours (four sweeps) to keep edges short.
pub fn network(edges: &Table, knockout: &Table, mode: Mode) -> Network {
    use std::collections::HashMap;
    let deltas: HashMap<(String, String), f64> = strs(knockout, "mrna")
        .into_iter()
        .zip(strs(knockout, "tf"))
        .zip(nums(knockout, "delta_auc"))
        .collect();
    let mut tfs: Vec<String> = Vec::new();
    let mut targets: Vec<String> = Vec::new();
    let mut list: Vec<Edge> = Vec::new();
    let (mut ti, mut gi, mut seen) = (HashMap::new(), HashMap::new(), HashMap::new());
    let (alpha, signed) = (nums(edges, "alpha"), nums(edges, "signed_auc"));
    for (i, (tf, gene)) in strs(edges, "tf")
        .into_iter()
        .zip(strs(edges, "mrna"))
        .enumerate()
    {
        let effect = match mode {
            Mode::Contribution => signed[i],
            Mode::Knockout => deltas
                .get(&(gene.clone(), tf.clone()))
                .copied()
                .unwrap_or(f64::NAN),
        };
        let t = *ti.entry(tf.clone()).or_insert_with(|| {
            tfs.push(tf);
            tfs.len() - 1
        });
        let g = *gi.entry(gene.clone()).or_insert_with(|| {
            targets.push(gene);
            targets.len() - 1
        });
        let known = effect.is_finite();
        let edge = Edge {
            tf: t,
            target: g,
            sign: known.then(|| (effect > 0.0) as i8 - (effect < 0.0) as i8),
            weight: if known { effect.abs() } else { alpha[i].abs() },
        };
        // a repeated pair replaces the edge, as in a DiGraph
        match seen.get(&(t, g)) {
            Some(&k) => list[k] = edge,
            None => {
                seen.insert((t, g), list.len());
                list.push(edge);
            }
        }
    }
    // place[i]: the row of node i
    let sorted = |n: usize, other: &[usize], of: &dyn Fn(&Edge) -> (usize, usize)| -> Vec<usize> {
        let (mut sum, mut count) = (vec![0.0; n], vec![0usize; n]);
        for e in &list {
            let (node, neighbour) = of(e);
            sum[node] += other[neighbour] as f64;
            count[node] += 1;
        }
        let mean: Vec<f64> = (0..n).map(|i| sum[i] / count[i].max(1) as f64).collect();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| mean[a].total_cmp(&mean[b]));
        let mut place = vec![0; n];
        for (row, &node) in order.iter().enumerate() {
            place[node] = row;
        }
        place
    };
    let mut tf_place: Vec<usize> = (0..tfs.len()).collect();
    let mut target_place: Vec<usize> = (0..targets.len()).collect();
    for _ in 0..4 {
        target_place = sorted(targets.len(), &tf_place, &|e| (e.target, e.tf));
        tf_place = sorted(tfs.len(), &target_place, &|e| (e.tf, e.target));
    }
    let placed = |names: Vec<String>, place: &[usize]| -> Vec<String> {
        let mut out = names.clone();
        for (i, n) in names.into_iter().enumerate() {
            out[place[i]] = n;
        }
        out
    };
    for e in &mut list {
        e.tf = tf_place[e.tf];
        e.target = target_place[e.target];
    }
    Network {
        tfs: placed(tfs, &tf_place),
        targets: placed(targets, &target_place),
        edges: list,
    }
}

// ------------------------------------------------------------------------------------------------- drawing

const BLUE: &str = style::OKABE_ITO[5];
const ORANGE: &str = style::OKABE_ITO[1];
const VERMILION: &str = style::OKABE_ITO[6];
const GREY: &str = "#999999";
pub(crate) const MUTED: &str = "#666666";
pub(crate) const GRID: &str = "#e6e6e6";
const NODE_TF: &str = "#333333";

const NO_SIGNAL: &str = "No complete signals";
const NO_EDGES: &str = "No TF–target edges";

pub(crate) const TITLE_SIZE: f64 = 17.0;
pub(crate) const NOTE_SIZE: f64 = 12.0;
pub(crate) const TEXT_SIZE: f64 = 11.5;
/// The page margin.
pub(crate) const PAD: f64 = 20.0;
/// Below the title and note.
pub(crate) const HEAD: f64 = 68.0;
/// The tallest list of rows: rows shrink to fit (a PDF page is at most 14400 units).
pub(crate) const MAX_ROWS_HEIGHT: f64 = 12_000.0;

/// Advance widths of the embedded font for ASCII 32..127, per 1000 units.
const ADVANCE: [u16; 95] = [
    281, 288, 466, 633, 642, 982, 644, 300, 365, 365, 501, 662, 288, 460, 288, 360, 631, 407, 610,
    618, 646, 593, 620, 566, 619, 620, 288, 302, 662, 662, 662, 511, 966, 690, 654, 730, 722, 601,
    590, 746, 743, 269, 571, 672, 565, 903, 753, 765, 639, 765, 644, 642, 646, 744, 690, 985, 682,
    679, 629, 365, 360, 365, 471, 456, 323, 562, 612, 571, 612, 583, 370, 613, 591, 242, 242, 549,
    242, 876, 591, 600, 612, 612, 376, 528, 327, 591, 562, 818, 546, 562, 552, 426, 333, 426, 662,
];

pub(crate) fn text_width(s: &str, size: f64) -> f64 {
    let units: u32 = s
        .chars()
        .map(|c| {
            (c as u32)
                .checked_sub(32)
                .and_then(|i| ADVANCE.get(i as usize))
                .map_or(700, |&w| w as u32)
        })
        .sum();
    units as f64 * size / 1000.0
}

/// A number with 3 significant digits, or whole from 1000 up.
pub(crate) fn number(v: f64) -> String {
    if v.abs() >= 1000.0 && v.abs() < 1e7 {
        format!("{v:.0}")
    } else {
        crate::warning::py_gp(v, 3)
    }
}

/// An SVG page under construction.
#[derive(Default)]
pub(crate) struct Page(pub(crate) String);

impl Page {
    pub(crate) fn text(&mut self, x: f64, y: f64, s: &str, size: f64, anchor: &str, fill: &str) {
        let _ = write!(
            self.0,
            "<text x=\"{x:.2}\" y=\"{y:.2}\" font-family=\"{}\" font-size=\"{size:.2}\" text-anchor=\"{anchor}\" \
             fill=\"{fill}\">{}</text>",
            style::FONT_STACK,
            esc(&clean_label(s)),
        );
    }

    /// Text reading bottom to top, centred at (x, y).
    pub(crate) fn vertical(&mut self, x: f64, y: f64, s: &str) {
        let _ = write!(self.0, "<g transform=\"rotate(-90 {x:.2} {y:.2})\">");
        self.text(x, y, s, NOTE_SIZE, "middle", style::INK);
        self.0.push_str("</g>");
    }

    pub(crate) fn rect(&mut self, x: f64, y: f64, w: f64, h: f64, fill: &str) {
        let _ = write!(
            self.0,
            "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"{w:.2}\" height=\"{h:.2}\" fill=\"{fill}\"/>"
        );
    }

    pub(crate) fn line(
        &mut self,
        (x1, y1): (f64, f64),
        (x2, y2): (f64, f64),
        stroke: &str,
        width: f64,
    ) {
        let _ = write!(
            self.0,
            "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{stroke}\" \
             stroke-width=\"{width:.2}\"/>"
        );
    }

    pub(crate) fn dot(&mut self, x: f64, y: f64, r: f64, fill: &str, opacity: f64) {
        let _ = write!(
            self.0,
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{r:.2}\" fill=\"{fill}\" fill-opacity=\"{opacity}\"/>"
        );
    }

    /// Title and note (what the figure shows), top left.
    pub(crate) fn head(&mut self, title: &str, note: &str) {
        self.text(PAD, 30.0, title, TITLE_SIZE, "start", style::INK);
        self.text(PAD, 50.0, note, NOTE_SIZE, "start", MUTED);
    }

    /// The finished document, at least as wide as its title and note.
    fn svg(self, width: f64, height: f64, title: &str, note: &str) -> String {
        let width = width
            .max(text_width(title, TITLE_SIZE) + 2.0 * PAD)
            .max(text_width(note, NOTE_SIZE) + 2.0 * PAD)
            .ceil();
        let height = height.ceil();
        let mut head = Page::default();
        head.head(title, note);
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} \
             {height}\"><rect width=\"{width}\" height=\"{height}\" fill=\"#ffffff\"/>{}{}</svg>",
            head.0, self.0
        )
    }
}

/// A figure with no data.
pub(crate) fn empty(title: &str, note: &str, message: &str) -> String {
    let mut p = Page::default();
    p.text(320.0, 150.0, message, 14.0, "middle", MUTED);
    p.svg(640.0, 220.0, title, note)
}

/// A linear axis: data [lo, hi] onto page [a, b], with its ticks and, for large values over a narrow range, the
/// offset the tick labels are relative to.
pub(crate) struct Axis {
    pub(crate) lo: f64,
    pub(crate) hi: f64,
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) offset: Option<String>,
    pub(crate) ticks: Vec<(f64, String)>,
}

impl Axis {
    pub(crate) fn new(lo: f64, hi: f64, a: f64, b: f64) -> Axis {
        let (lo, hi) = if hi > lo {
            (lo, hi)
        } else {
            (lo - 0.5, lo + 0.5)
        };
        let (offset, ticks) = value_ticks(lo, hi);
        Axis {
            lo,
            hi,
            a,
            b,
            offset,
            ticks,
        }
    }

    /// The values' range with 5 % on either side.
    pub(crate) fn padded(v: impl Iterator<Item = f64>, a: f64, b: f64) -> Axis {
        let (lo, hi) = v.fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
            (l.min(x), h.max(x))
        });
        let pad = if hi > lo {
            0.05 * (hi - lo)
        } else {
            0.05 * hi.abs().max(1.0)
        };
        Axis::new(lo - pad, hi + pad, a, b)
    }

    pub(crate) fn at(&self, v: f64) -> f64 {
        self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a)
    }

    pub(crate) fn title(&self, label: &str) -> String {
        match &self.offset {
            Some(o) => format!("{label} − {o}"),
            None => label.to_string(),
        }
    }

    /// Vertical grid lines over [top, bottom], tick labels and the title below.
    pub(crate) fn below(&self, p: &mut Page, top: f64, bottom: f64, label: &str) {
        for (v, t) in &self.ticks {
            let x = self.at(*v);
            p.line((x, top), (x, bottom), GRID, 1.0);
            p.text(x, bottom + 16.0, t, TEXT_SIZE, "middle", MUTED);
        }
        let mid = (self.a + self.b) / 2.0;
        p.text(
            mid,
            bottom + 36.0,
            &self.title(label),
            NOTE_SIZE,
            "middle",
            style::INK,
        );
    }

    /// Horizontal grid lines over [left, right], tick labels and the title to the left.
    pub(crate) fn beside(&self, p: &mut Page, left: f64, right: f64, label: &str) {
        for (v, t) in &self.ticks {
            let y = self.at(*v);
            p.line((left, y), (right, y), GRID, 1.0);
            p.text(left - 7.0, y + 4.0, t, TEXT_SIZE, "end", MUTED);
        }
        p.vertical(PAD + 4.0, (self.a + self.b) / 2.0, &self.title(label));
    }
}

/// A legend row of (colour, label).
fn legend(p: &mut Page, mut x: f64, y: f64, items: &[(&str, &str)]) {
    for (color, label) in items {
        p.rect(x, y - 9.0, 12.0, 10.0, color);
        p.text(x + 17.0, y, label, TEXT_SIZE, "start", style::INK);
        x += 17.0 + text_width(label, TEXT_SIZE) + 22.0;
    }
}

/// Row pitch and font size for `n` rows.
pub(crate) fn rows(n: usize, pitch: f64) -> (f64, f64) {
    let pitch = pitch.min(MAX_ROWS_HEIGHT / n.max(1) as f64);
    (pitch, TEXT_SIZE.min(pitch * 0.8))
}

pub(crate) fn left_margin<'a>(names: impl Iterator<Item = &'a str>, size: f64) -> f64 {
    names.map(|n| text_width(n, size)).fold(40.0, f64::max) + PAD + 10.0
}

/// Horizontal bars in the given order, each with its value.
fn ranked_bars(title: &str, note: &str, data: &[(String, f64)], label: &str) -> String {
    if data.is_empty() {
        return empty(title, note, NO_SIGNAL);
    }
    let (pitch, size) = rows(data.len(), 22.0);
    let left = left_margin(data.iter().map(|d| d.0.as_str()), size);
    let top = HEAD + 8.0;
    let bottom = top + pitch * data.len() as f64;
    let (lo, hi) = data
        .iter()
        .fold((0.0f64, 0.0f64), |(l, h), d| (l.min(d.1), h.max(d.1)));
    let axis = Axis::new(lo, if hi > lo { hi } else { lo + 1.0 }, left, left + 520.0);
    let mut p = Page::default();
    axis.below(&mut p, top, bottom, label);
    let zero = axis.at(0.0);
    for (i, (name, v)) in data.iter().enumerate() {
        let y = top + pitch * i as f64;
        let x = axis.at(*v);
        p.rect(
            x.min(zero),
            y + pitch * 0.15,
            (x - zero).abs(),
            pitch * 0.7,
            BLUE,
        );
        let mid = y + pitch / 2.0 + size * 0.36;
        p.text(left - 8.0, mid, name, size, "end", style::INK);
        p.text(
            x.max(zero) + 5.0,
            mid,
            &number(*v),
            size * 0.9,
            "start",
            MUTED,
        );
    }
    p.line((zero, top), (zero, bottom), style::INK, 1.0);
    p.svg(left + 520.0 + 70.0, bottom + 52.0, title, note)
}

/// Positive contributions to the right of zero, negative to the left, one row per TF.
fn diverging_bars(title: &str, note: &str, data: &[(String, f64, f64)]) -> String {
    if data.is_empty() {
        return empty(title, note, NO_SIGNAL);
    }
    let (pitch, size) = rows(data.len(), 22.0);
    let left = left_margin(data.iter().map(|d| d.0.as_str()), size);
    let top = HEAD + 30.0;
    let bottom = top + pitch * data.len() as f64;
    let (lo, hi) = data
        .iter()
        .fold((0.0f64, 0.0f64), |(l, h), d| (l.min(d.2), h.max(d.1)));
    let pad = 0.04 * (hi - lo).max(1e-300);
    let axis = if hi > lo {
        Axis::new(lo - pad, hi + pad, left, left + 560.0)
    } else {
        Axis::new(-1.0, 1.0, left, left + 560.0)
    };
    let mut p = Page::default();
    legend(
        &mut p,
        left,
        HEAD + 14.0,
        &[
            (VERMILION, "negative contributions"),
            (BLUE, "positive contributions"),
        ],
    );
    axis.below(
        &mut p,
        top,
        bottom,
        "Signed contribution AUC (signal × min)",
    );
    let zero = axis.at(0.0);
    for (i, (name, a, s)) in data.iter().enumerate() {
        let y = top + pitch * i as f64;
        p.rect(
            zero,
            y + pitch * 0.15,
            axis.at(*a) - zero,
            pitch * 0.7,
            BLUE,
        );
        p.rect(
            axis.at(*s),
            y + pitch * 0.15,
            zero - axis.at(*s),
            pitch * 0.7,
            VERMILION,
        );
        p.text(
            left - 8.0,
            y + pitch / 2.0 + size * 0.36,
            name,
            size,
            "end",
            style::INK,
        );
    }
    p.line((zero, top), (zero, bottom), style::INK, 1.0);
    p.svg(left + 560.0 + 40.0, bottom + 52.0, title, note)
}

/// x0, y0, x1, y1.
type Rect = (f64, f64, f64, f64);

fn overlaps(a: Rect, b: Rect) -> bool {
    a.0 < b.2 && b.0 < a.2 && a.1 < b.3 && b.1 < a.3
}

/// Where each label goes: the free place inside `bounds` whose near end is closest to its point (beside it, or
/// rows further up and down); `taken` holds the points. A label with no free place is None.
fn place_labels(
    labels: &[(f64, f64, &str)],
    mut taken: Vec<Rect>,
    bounds: Rect,
) -> Vec<Option<Rect>> {
    const H: f64 = 13.0;
    let steps = ((bounds.3 - bounds.1) / H) as i64;
    // (dx of the near end, dy), nearest first; the right side before the left, above before below
    let mut offsets: Vec<(f64, f64)> = (-steps..=steps)
        .flat_map(|k| {
            [7.0, 30.0, 70.0, 130.0]
                .into_iter()
                .flat_map(move |gap| [(gap, k as f64 * H), (-gap, k as f64 * H)])
        })
        .collect();
    offsets.sort_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)));
    labels
        .iter()
        .map(|&(x, y, name)| {
            let w = text_width(name, TEXT_SIZE) + 2.0;
            let r = offsets.iter().find_map(|&(dx, dy)| {
                let x0 = if dx > 0.0 { x + dx } else { x + dx - w };
                let r = (x0, y + dy - H / 2.0, x0 + w, y + dy + H / 2.0);
                let inside =
                    r.0 >= bounds.0 && r.2 <= bounds.2 && r.1 >= bounds.1 && r.3 <= bounds.3;
                (inside && !taken.iter().any(|t| overlaps(*t, r))).then_some(r)
            });
            taken.extend(r);
            r
        })
        .collect()
}

/// A scatter of total load against `x`, the top TFs named.
fn load_scatter_svg(
    title: &str,
    note: &str,
    points: &[Point],
    x_label: &str,
    share: bool,
) -> String {
    if points.is_empty() {
        return empty(title, note, NO_SIGNAL);
    }
    let named: Vec<&Point> = {
        let mut v: Vec<&Point> = points.iter().filter(|p| p.label).collect();
        v.sort_by(|a, b| b.y.total_cmp(&a.y));
        v
    };
    let (left, top) = (96.0, HEAD + 10.0);
    let (w, h) = (
        640.0,
        (15.0 * named.len() as f64).clamp(420.0, MAX_ROWS_HEIGHT),
    );
    let (right, bottom) = (left + w, top + h);
    let xs = if share {
        Axis::new(-0.04, 1.04, left, right)
    } else {
        Axis::padded(points.iter().map(|p| p.x), left, right)
    };
    let ys = Axis::padded(points.iter().map(|p| p.y), bottom, top);
    let mut p = Page::default();
    xs.below(&mut p, top, bottom, x_label);
    ys.beside(
        &mut p,
        left,
        right,
        "Absolute contribution AUC (signal × min)",
    );
    let taken = points
        .iter()
        .map(|q| {
            let (x, y) = (xs.at(q.x), ys.at(q.y));
            (x - 4.0, y - 4.0, x + 4.0, y + 4.0)
        })
        .collect();
    let wanted: Vec<(f64, f64, &str)> = named
        .iter()
        .map(|q| (xs.at(q.x), ys.at(q.y), q.name.as_str()))
        .collect();
    let places = place_labels(&wanted, taken, (left, top - 8.0, right + 60.0, bottom));
    for ((x, y, _), r) in wanted.iter().zip(&places) {
        if let Some(r) = r {
            let end = (x.clamp(r.0, r.2), (r.1 + r.3) / 2.0);
            if (end.0 - x).abs() > 12.0 || (end.1 - y).abs() > 8.0 {
                p.line((*x, *y), end, GREY, 0.7);
            }
        }
    }
    for q in points {
        p.dot(
            xs.at(q.x),
            ys.at(q.y),
            4.0,
            if q.label { BLUE } else { GREY },
            0.85,
        );
    }
    for ((_, _, name), r) in wanted.iter().zip(&places) {
        if let Some(r) = r {
            p.text(r.0 + 1.0, r.3 - 2.5, name, TEXT_SIZE, "start", style::INK);
        }
    }
    p.svg(right + 70.0, bottom + 52.0, title, note)
}

/// Observed against estimated AUC on equal axes, with the identity line.
fn fit_scatter_svg(title: &str, note: &str, points: &[(String, f64, f64)]) -> String {
    if points.is_empty() {
        return empty(title, note, NO_SIGNAL);
    }
    let (left, top, side) = (96.0, HEAD + 10.0, 480.0);
    let (right, bottom) = (left + side, top + side);
    let both = || points.iter().flat_map(|p| [p.1, p.2]);
    let xs = Axis::padded(both(), left, right);
    let ys = Axis::padded(both(), bottom, top);
    let mut p = Page::default();
    xs.below(&mut p, top, bottom, "Observed mRNA AUC (signal × min)");
    ys.beside(&mut p, left, right, "Estimated mRNA AUC (signal × min)");
    p.line((left, bottom), (right, top), MUTED, 1.0);
    p.text(
        right - 4.0,
        bottom - 8.0,
        "line: estimated = observed",
        TEXT_SIZE,
        "end",
        MUTED,
    );
    for (_, o, e) in points {
        p.dot(xs.at(*o), ys.at(*e), 4.0, BLUE, 0.7);
    }
    p.svg(right + 30.0, bottom + 52.0, title, note)
}

/// Bars over the bins; with `zero`, the zero line.
fn histogram_svg(
    title: &str,
    note: &str,
    h: &Histogram,
    x_label: &str,
    y_label: &str,
    zero: bool,
) -> String {
    if h.counts.iter().all(|&c| c == 0) {
        return empty(title, note, NO_SIGNAL);
    }
    let (left, top) = (96.0, HEAD + 10.0);
    let (right, bottom) = (left + 620.0, top + 340.0);
    let (mut lo, mut hi) = (h.edges[0], h.edges[h.edges.len() - 1]);
    if zero {
        // zero in view, clear of the frame
        (lo, hi) = (lo.min(0.0), hi.max(0.0));
        let pad = 0.03 * (hi - lo);
        (lo, hi) = (lo - pad, hi + pad);
    }
    let xs = Axis::new(lo, hi, left, right);
    let most = *h.counts.iter().max().expect("bins") as f64;
    let mut ys = Axis::new(0.0, most * 1.08, bottom, top);
    // counts are whole
    ys.ticks.retain(|t| t.0.fract() == 0.0);
    let mut p = Page::default();
    xs.below(&mut p, top, bottom, x_label);
    ys.beside(&mut p, left, right, y_label);
    for (i, &c) in h.counts.iter().enumerate() {
        let (a, b) = (xs.at(h.edges[i]), xs.at(h.edges[i + 1]));
        p.rect(
            a + 0.5,
            ys.at(c as f64),
            (b - a - 1.0).max(0.5),
            bottom - ys.at(c as f64),
            BLUE,
        );
    }
    p.line((left, bottom), (right, bottom), style::INK, 1.0);
    if zero {
        let x = xs.at(0.0);
        p.line((x, top), (x, bottom), style::INK, 1.5);
    }
    p.svg(right + 30.0, bottom + 52.0, title, note)
}

fn sign_color(sign: Option<i8>) -> &'static str {
    match sign {
        Some(1) => BLUE,
        Some(-1) => VERMILION,
        _ => GREY,
    }
}

/// TFs in the left column, targets in the right; edge colour by sign, width by |effect|.
fn network_svg(title: &str, note: &str, n: &Network, effect: &str) -> String {
    if n.edges.is_empty() {
        return empty(title, note, NO_EDGES);
    }
    let count = n.tfs.len().max(n.targets.len());
    let (pitch, size) = rows(count, 24.0);
    let height = pitch * count as f64;
    let tf_x = left_margin(n.tfs.iter().map(String::as_str), size) + 8.0;
    let target_x = tf_x + 460.0;
    let right = target_x + left_margin(n.targets.iter().map(String::as_str), size) + 8.0;
    let top = HEAD + 58.0;
    // each column spread over the same height
    let y = |i: usize, len: usize| top + height * (i as f64 + 0.5) / len as f64;
    let strongest = n
        .edges
        .iter()
        .filter(|e| e.sign.is_some())
        .fold(0.0f64, |m, e| m.max(e.weight));
    let opacity = if n.edges.len() > 200 { 0.5 } else { 0.8 };
    let mut p = Page::default();
    let mut x = PAD;
    for (sign, label) in [
        (Some(1), format!("positive {effect}")),
        (Some(-1), format!("negative {effect}")),
        (Some(0), "zero".to_string()),
    ] {
        p.line(
            (x, HEAD + 10.0),
            (x + 22.0, HEAD + 10.0),
            sign_color(sign),
            3.0,
        );
        p.text(
            x + 28.0,
            HEAD + 14.0,
            &label,
            TEXT_SIZE,
            "start",
            style::INK,
        );
        x += 28.0 + text_width(&label, TEXT_SIZE) + 22.0;
    }
    let dashed = |p: &mut Page, a: (f64, f64), b: (f64, f64)| {
        let _ = write!(
            p.0,
            "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\" stroke=\"{GREY}\" stroke-width=\"1.2\" \
             stroke-dasharray=\"5 4\"/>",
            a.0, a.1, b.0, b.1
        );
    };
    dashed(&mut p, (x, HEAD + 10.0), (x + 22.0, HEAD + 10.0));
    p.text(
        x + 28.0,
        HEAD + 14.0,
        "no signal",
        TEXT_SIZE,
        "start",
        style::INK,
    );
    let legend_right = x + 28.0 + text_width("no signal", TEXT_SIZE);
    p.text(tf_x, top - 12.0, "TF", NOTE_SIZE, "middle", MUTED);
    p.text(
        target_x,
        top - 12.0,
        "Target gene",
        NOTE_SIZE,
        "middle",
        MUTED,
    );
    // strongest on top
    let mut order: Vec<&Edge> = n.edges.iter().collect();
    order.sort_by(|a, b| {
        (a.sign.is_some(), a.weight)
            .partial_cmp(&(b.sign.is_some(), b.weight))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for e in order {
        let a = (tf_x + 7.0, y(e.tf, n.tfs.len()));
        let b = (target_x - 7.0, y(e.target, n.targets.len()));
        let len = (b.0 - a.0).hypot(b.1 - a.1);
        let (ux, uy) = ((b.0 - a.0) / len, (b.1 - a.1) / len);
        let color = sign_color(e.sign);
        let width = match e.sign {
            Some(_) if strongest > 0.0 => 1.0 + 3.0 * e.weight / strongest,
            _ => 1.2,
        };
        // the arrow head, its tip at the target
        let head = 7.0 + width;
        let base = (b.0 - head * ux, b.1 - head * uy);
        let half = 2.0 + width / 2.0;
        if e.sign.is_none() {
            dashed(&mut p, a, base);
        } else {
            let _ = write!(p.0, "<g opacity=\"{opacity}\">");
            p.line(a, base, color, width);
            p.0.push_str("</g>");
        }
        let _ = write!(
            p.0,
            "<path d=\"M{:.2} {:.2}L{:.2} {:.2}L{:.2} {:.2}Z\" fill=\"{color}\"/>",
            b.0,
            b.1,
            base.0 - half * uy,
            base.1 + half * ux,
            base.0 + half * uy,
            base.1 - half * ux,
        );
    }
    let r = 5.0f64.min(pitch * 0.35);
    for (i, name) in n.tfs.iter().enumerate() {
        let c = y(i, n.tfs.len());
        p.rect(tf_x - r, c - r, 2.0 * r, 2.0 * r, NODE_TF);
        p.text(tf_x - 10.0, c + size * 0.36, name, size, "end", style::INK);
    }
    for (i, name) in n.targets.iter().enumerate() {
        let c = y(i, n.targets.len());
        p.dot(target_x, c, r, ORANGE, 1.0);
        p.text(
            target_x + 10.0,
            c + size * 0.36,
            name,
            size,
            "start",
            style::INK,
        );
    }
    p.svg(
        right.max(legend_right + PAD),
        top + height + PAD,
        title,
        note,
    )
}

/// The ten figures of `tfopt figures`, as `tfopt_<name>` in the formats, from the readout tables (a table that
/// is not there counts as empty).
pub fn readout_plots(
    tables: &[(&'static str, Table)],
    top_n: usize,
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    formats(fmts)?;
    let none = Table::new();
    let table = |name: &str| {
        tables
            .iter()
            .find(|(n, _)| *n == name)
            .map_or(&none, |(_, t)| t)
    };
    let load = table("regulatory_load");
    let dominance = table("target_dominant_regulators");
    let knockout = table("knockout_effects");
    let edges = table("edge_contributions");
    let fit = table("fit_quality");
    let net = |mode| network(edges, knockout, mode);
    let figures = [
        (
            "regulatory_load_rankings",
            ranked_bars(
                "TF regulatory load",
                &format!("Top {top_n} TFs by absolute contribution, summed over their targets"),
                &ranked_load(load, top_n),
                "Absolute contribution AUC (signal × min)",
            ),
        ),
        (
            "breadth_vs_load",
            load_scatter_svg(
                "TF breadth versus routed load",
                &format!("One point per TF; the top {top_n} by load are named"),
                &load_scatter(load, "n_targets", top_n),
                "Targets with α > 0 (count)",
                false,
            ),
        ),
        (
            "beta_bound_pressure",
            load_scatter_svg(
                "β bound pressure versus load",
                &format!("One point per TF; the top {top_n} by load are named"),
                &load_scatter(load, "frac_beta_at_bound", top_n),
                "Fraction of the TF's β at a bound (0–1)",
                true,
            ),
        ),
        (
            "dominance_distribution",
            histogram_svg(
                "Target regulatory dominance",
                "Share of each target's absolute contribution held by its strongest TF",
                &dominance_histogram(dominance),
                "Dominant TF share (0–1)",
                "Targets (count)",
                false,
            ),
        ),
        (
            "target_sensitivity",
            ranked_bars(
                "Largest TF-removal effect per target",
                &format!("Top {top_n} targets; parameters fixed, no refit"),
                &target_sensitivity(knockout, top_n),
                "Peak change of the prediction (signal units)",
            ),
        ),
        (
            "knockout_distribution",
            histogram_svg(
                "TF-removal sensitivity",
                "One count per TF–target edge; parameters fixed, no refit",
                &knockout_histogram(knockout),
                "Baseline AUC − removal AUC (signal × min)",
                "Edges (count)",
                true,
            ),
        ),
        (
            "activating_suppressing",
            diverging_bars(
                "Activating and suppressing components",
                &format!("The {top_n} TFs with the largest load"),
                &activating_suppressing(load, top_n),
            ),
        ),
        (
            "observed_estimated_auc",
            fit_scatter_svg(
                "Fit magnitude per target",
                "One point per target: area under the observed and the estimated mRNA series",
                &fit_points(fit),
            ),
        ),
        (
            "network_contribution",
            network_svg(
                "TFs to target genes: contribution sign",
                "Edge colour: sign of the signed contribution AUC; width: its size",
                &net(Mode::Contribution),
                "contribution",
            ),
        ),
        (
            "network_knockout",
            network_svg(
                "TFs to target genes: knockout sign",
                "Edge colour: sign of baseline AUC − removal AUC; width: its size",
                &net(Mode::Knockout),
                "delta AUC",
            ),
        ),
    ];
    let mut out = PlotSet::default();
    for (name, svg) in figures {
        out.extend(finish(&format!("tfopt_{name}"), svg, fmts)?);
    }
    Ok(out)
}
