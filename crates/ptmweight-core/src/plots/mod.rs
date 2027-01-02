//! Plots (feature `plots`): the static figures of KinOpt 0.14.0 and TFOpt 0.4.0, drawn with charton as SVG, and
//! turned into PDF (svg2pdf) and, on request, PNG (resvg). Owner's scope (2026-12-28): every static matplotlib
//! chart of the two tools; not t-SNE, TFOpt's PCA/clustering, the Plotly HTML files or report.html (PROGRESS R29).
//!
//! Every plot function returns a [`PlotSet`] of `(relative path, bytes)`, in the order PDF, SVG, PNG; the paths
//! are the Python tool's file name with the extension of each format. The pipeline is alignwave's (same owner):
//!
//! - charton is used with no features and only produces SVG (its PDF/PNG backends read the system fonts);
//! - usvg parses that SVG with a font database that holds only the embedded font
//!   (`assets/fonts/Inter-Regular-subset.ttf`, SIL OFL 1.1, `assets/fonts/OFL.txt`), every generic family mapped
//!   to it, and no external `href`; svg2pdf and resvg render from it. No system font is read.
//! - The same data give byte-identical files (no dates, ids or counters), on every target, wasm32 included.
//!
//! Labels from the data (ids, sites, titles) go through [`clean_label`]: control characters become spaces, so no
//! input makes a file that is not well-formed XML. Degenerate data (no rows, only NaN) give a "no data" plot.

pub mod common;
pub mod kinopt;
pub mod smooth;
pub mod smooth_selected;
pub mod style;
pub mod tfopt;
pub mod tfopt_readout;

use std::sync::{Arc, OnceLock};

use charton::prelude::*;
use resvg::usvg;

/// An output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PlotFormat {
    /// PDF.
    Pdf,
    /// SVG.
    Svg,
    /// PNG (at `PNG_SCALE`).
    Png,
}

impl PlotFormat {
    /// The file extension: `pdf`, `svg`, `png`.
    pub fn ext(self) -> &'static str {
        match self {
            PlotFormat::Pdf => "pdf",
            PlotFormat::Svg => "svg",
            PlotFormat::Png => "png",
        }
    }
}

/// The files of one or more plots: `(relative path, bytes)`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlotSet {
    /// The files, in the order drawn.
    pub files: Vec<(String, Vec<u8>)>,
}

impl PlotSet {
    /// Append another set's files.
    pub fn extend(&mut self, other: PlotSet) {
        self.files.extend(other.files);
    }
}

/// The result of a plotting call; the error is its message.
pub type Result<T> = std::result::Result<T, String>;

/// PNG pixels per SVG unit (96 dpi): 2 gives 192 dpi.
pub const PNG_SCALE: f32 = 2.0;

/// Default chart width (SVG units).
pub const WIDTH: u32 = 720;
/// Default chart height (SVG units).
pub const HEIGHT: u32 = 440;

const FONT: &[u8] = include_bytes!("../../assets/fonts/Inter-Regular-subset.ttf");

fn fontdb() -> Arc<usvg::fontdb::Database> {
    static DB: OnceLock<Arc<usvg::fontdb::Database>> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = usvg::fontdb::Database::new();
        db.load_font_data(FONT.to_vec());
        db.set_serif_family(style::FONT_FAMILY);
        db.set_sans_serif_family(style::FONT_FAMILY);
        db.set_monospace_family(style::FONT_FAMILY);
        db.set_cursive_family(style::FONT_FAMILY);
        db.set_fantasy_family(style::FONT_FAMILY);
        Arc::new(db)
    })
    .clone()
}

/// Deduplicated formats in [`PlotFormat`] order; empty is an error.
pub fn formats(fmts: &[PlotFormat]) -> Result<Vec<PlotFormat>> {
    if fmts.is_empty() {
        return Err("plot needs at least one output format".into());
    }
    let mut f = fmts.to_vec();
    f.sort();
    f.dedup();
    Ok(f)
}

fn parse(svg: &str) -> Result<usvg::Tree> {
    let opts = usvg::Options {
        fontdb: fontdb(),
        font_family: style::FONT_FAMILY.into(),
        resources_dir: None,
        image_href_resolver: usvg::ImageHrefResolver {
            resolve_data: usvg::ImageHrefResolver::default_data_resolver(),
            resolve_string: Box::new(|_, _| None),
        },
        ..usvg::Options::default()
    };
    usvg::Tree::from_str(svg, &opts).map_err(|e| format!("SVG parse: {e}"))
}

fn to_pdf(tree: &usvg::Tree) -> Result<Vec<u8>> {
    svg2pdf::to_pdf(
        tree,
        svg2pdf::ConversionOptions::default(),
        svg2pdf::PageOptions::default(),
    )
    .map(canonical_pdf)
    .map_err(|e| format!("PDF: {e}"))
}

/// svg2pdf writes the entries of a page's resource dictionaries (`/ExtGState`, `/Pattern`, ...) in `HashMap`
/// order, which changes from run to run. Each entry is one line `<indent>/<name> <n> 0 R`; sorting the lines of
/// such a block keeps every byte offset (the xref table stays valid) and makes the file a function of the data.
fn canonical_pdf(mut pdf: Vec<u8>) -> Vec<u8> {
    let is_entry = |l: &[u8]| {
        let t = l.trim_ascii_start();
        t.len() < l.len() && t.first() == Some(&b'/') && t.ends_with(b" 0 R") && t.is_ascii()
    };
    let mut i = 0;
    while let Some(k) = pdf[i..].windows(3).position(|w| w == b"<<\n") {
        let start = i + k + 3;
        let mut lines: Vec<Vec<u8>> = Vec::new();
        let mut p = start;
        while let Some(e) = pdf[p..].iter().position(|&b| b == b'\n') {
            let line = &pdf[p..p + e];
            if !is_entry(line) {
                break;
            }
            lines.push(line.to_vec());
            p += e + 1;
        }
        if lines.len() > 1 {
            lines.sort();
            let mut q = start;
            for l in &lines {
                pdf[q..q + l.len()].copy_from_slice(l);
                pdf[q + l.len()] = b'\n';
                q += l.len() + 1;
            }
        }
        i = start.max(p);
    }
    pdf
}

fn to_png(tree: &usvg::Tree) -> Result<Vec<u8>> {
    let size = tree
        .size()
        .to_int_size()
        .scale_by(PNG_SCALE)
        .ok_or("PNG: empty canvas")?;
    let mut pm = resvg::tiny_skia::Pixmap::new(size.width(), size.height())
        .ok_or("PNG: canvas too large")?;
    pm.fill(resvg::tiny_skia::Color::WHITE);
    resvg::render(
        tree,
        resvg::tiny_skia::Transform::from_scale(PNG_SCALE, PNG_SCALE),
        &mut pm.as_mut(),
    );
    pm.encode_png().map_err(|e| format!("PNG: {e}"))
}

/// The files of the plot at `path` (relative, without extension) from its SVG text.
pub fn finish(path: &str, svg: String, fmts: &[PlotFormat]) -> Result<PlotSet> {
    let fmts = formats(fmts)?;
    let tree = if fmts.iter().any(|f| *f != PlotFormat::Svg) {
        Some(parse(&svg)?)
    } else {
        None
    };
    let mut files = Vec::with_capacity(fmts.len());
    for f in fmts {
        let bytes = match f {
            PlotFormat::Svg => svg.as_bytes().to_vec(),
            PlotFormat::Pdf => to_pdf(tree.as_ref().expect("parsed"))?,
            PlotFormat::Png => to_png(tree.as_ref().expect("parsed"))?,
        };
        files.push((format!("{path}.{}", f.ext()), bytes));
    }
    Ok(PlotSet { files })
}

/// The shared charton theme: embedded font, Okabe–Ito categories, viridis colour scales.
pub fn theme(t: charton::theme::Theme) -> charton::theme::Theme {
    t.with_title_family(style::FONT_STACK)
        .with_label_family(style::FONT_STACK)
        .with_tick_label_family(style::FONT_STACK)
        .with_legend_label_family(style::FONT_STACK)
        .with_palette(style::OKABE_ITO)
        .with_color_map(ColorMap::Viridis)
}

/// A charton chart with the shared theme, size and title, as files.
pub fn finish_chart(
    path: &str,
    chart: LayeredChart,
    title: &str,
    size: (u32, u32),
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    formats(fmts)?;
    let svg = chart
        .with_size(size.0, size.1)
        .configure_theme(theme)
        .with_title(clean_label(title))
        .to_svg()
        .map_err(|e| format!("charton: {e}"))?;
    finish(path, svg, fmts)
}

/// The "no data" plot: the title over an empty frame.
pub fn finish_no_data(path: &str, title: &str, fmts: &[PlotFormat]) -> Result<PlotSet> {
    formats(fmts)?;
    let t = esc(&clean_label(title));
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"360\" viewBox=\"0 0 640 360\">\
         <rect width=\"640\" height=\"360\" fill=\"#ffffff\"/>\
         <text x=\"320\" y=\"30\" font-family=\"{f}\" font-size=\"16\" text-anchor=\"middle\" fill=\"{i}\">{t}</text>\
         <rect x=\"40\" y=\"50\" width=\"560\" height=\"270\" fill=\"#ffffff\" stroke=\"{m}\"/>\
         <text x=\"320\" y=\"190\" font-family=\"{f}\" font-size=\"14\" text-anchor=\"middle\" fill=\"{i}\">no data</text>\
         </svg>",
        f = style::FONT_STACK,
        i = style::INK,
        m = style::MISSING,
    );
    finish(path, svg, fmts)
}

/// A label from the data made safe for every output: control characters and XML non-characters become spaces.
pub fn clean_label(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_control() || c == '\u{FFFE}' || c == '\u{FFFF}' {
                ' '
            } else {
                c
            }
        })
        .collect()
}

pub(crate) fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// `Result` adapter for charton calls.
pub trait ChartonResult<T> {
    /// The result, or the charton error as a message.
    fn plot(self) -> Result<T>;
}

impl<T> ChartonResult<T> for std::result::Result<T, charton::error::ChartonError> {
    fn plot(self) -> Result<T> {
        self.map_err(|e| format!("charton: {e}"))
    }
}
