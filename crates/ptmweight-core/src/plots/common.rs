//! Plots both tools draw the same way.

use charton::prelude::*;

use super::{finish_chart, finish_no_data, ChartonResult, PlotFormat, PlotSet, Result};

/// One row of multistart_summary.csv.
pub struct StartRow {
    /// The start's `rank` in the summary.
    pub rank: i64,
    /// The final objective.
    pub fun: f64,
    /// Wall time of the start, in seconds.
    pub runtime_s: f64,
    /// The preset's success.
    pub success: bool,
    /// The constraint violation.
    pub constr_violation: f64,
}

/// `plot_multistart_summary_runtime_overlay` (KinOpt and TFOpt `local/exporter/plotout.py`): final objective
/// against run rank, coloured by runtime; starts that failed or violate the constraints by more than 1e-8 are
/// faded; the best run (rank 1) is labelled `best: <fun:.6g>`. Rows with a non-finite objective are left out
/// (matplotlib draws no point for them).
pub fn multistart_fun_vs_rank_runtime(
    path: &str,
    rows: &[StartRow],
    fmts: &[PlotFormat],
) -> Result<PlotSet> {
    const TITLE: &str = "Multistart: final objective by rank";
    let mut rows: Vec<&StartRow> = rows.iter().filter(|r| r.fun.is_finite()).collect();
    if rows.is_empty() {
        return finish_no_data(path, TITLE, fmts);
    }
    rows.sort_by_key(|r| r.rank);
    let n = rows.len();
    let layer = |ok: bool| -> Result<Option<LayeredChart>> {
        let sel: Vec<&&StartRow> = rows
            .iter()
            .filter(|r| (r.success && r.constr_violation <= 1e-8) == ok)
            .collect();
        if sel.is_empty() {
            return Ok(None);
        }
        let ds = Dataset::new()
            .with_column(
                "Run rank",
                sel.iter().map(|r| r.rank as f64).collect::<Vec<_>>(),
            )
            .plot()?
            .with_column(
                "Final objective",
                sel.iter().map(|r| r.fun).collect::<Vec<_>>(),
            )
            .plot()?
            .with_column(
                "Runtime (s)",
                sel.iter().map(|r| r.runtime_s).collect::<Vec<_>>(),
            )
            .plot()?;
        let c = Chart::build(ds)
            .plot()?
            .mark_point()
            .plot()?
            .configure_point(|p| p.with_size(4.0).with_opacity(if ok { 1.0 } else { 0.25 }))
            .encode((
                alt::x("Run rank"),
                alt::y("Final objective"),
                alt::color("Runtime (s)"),
            ))
            .plot()?;
        Ok(Some(c.into()))
    };
    let mut chart: Option<LayeredChart> = None;
    for ok in [true, false] {
        if let Some(l) = layer(ok)? {
            chart = Some(match chart {
                None => l,
                Some(c) => c.and(l),
            });
        }
    }
    let best = rows
        .iter()
        .find(|r| r.rank == 1)
        .copied()
        .unwrap_or_else(|| {
            rows.iter()
                .copied()
                .fold(rows[0], |m, r| if r.fun < m.fun { r } else { m })
        });
    let (lo, hi) = rows
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), r| {
            (a.min(r.fun), b.max(r.fun))
        });
    let pad = if hi > lo { 0.03 * (hi - lo) } else { 0.01 };
    // matplotlib's `xytext=(6, 6)` offset points: up and to the right of the point
    let label = Dataset::new()
        .with_column("Run rank", vec![best.rank as f64 + 0.02 * n as f64 + 0.6])
        .plot()?
        .with_column("Final objective", vec![best.fun + pad])
        .plot()?
        .with_column(
            "label",
            vec![format!("best: {}", crate::warning::py_gp(best.fun, 6))],
        )
        .plot()?;
    let text = Chart::build(label)
        .plot()?
        .mark_text()
        .plot()?
        .configure_text(|t| t.with_size(11.0).with_anchor("start"))
        .encode((
            alt::x("Run rank"),
            alt::y("Final objective"),
            alt::text("label"),
        ))
        .plot()?;
    let (offset, yticks) = value_ticks(lo - pad, hi + pad);
    let mut chart = chart
        .expect("at least one row")
        .and(text)
        .with_x_label("Run rank")
        .with_y_label(match &offset {
            Some(o) => format!("Final objective − {o}"),
            None => "Final objective".to_string(),
        })
        .with_x_domain(0.5, n as f64 + 0.5)
        .with_y_domain(lo - pad, hi + pad)
        .with_y_ticks(yticks)
        .with_grid(true);
    if n >= 16 {
        let step = (n / 8).max(1);
        let ticks: Vec<(f64, String)> = (1..=n)
            .step_by(step)
            .map(|k| (k as f64, k.to_string()))
            .collect();
        chart = chart.with_x_ticks(ticks);
    }
    finish_chart(path, chart, TITLE, (640, 640), fmts)
}

/// Ticks for a value axis on [lo, hi]: multiples of 1, 2 or 5 × 10ᵉ (the finest with at most 6 ticks), each
/// labelled with the decimals its step needs, trailing zeros dropped. When that takes more than 6 significant
/// digits (64 starts at one optimum differ by 1e-10 on Pinto2023, where charton's own ticks vanish), the first
/// tick becomes an offset, returned for the axis title, and the ticks are labelled `<m>e<e>` above it, as
/// matplotlib's offset notation does.
pub fn value_ticks(lo: f64, hi: f64) -> (Option<String>, Vec<(f64, String)>) {
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return (None, vec![]);
    }
    let e = libm::floor(libm::log10((hi - lo) / 4.0));
    let base = libm::pow(10.0, e);
    let count = |step: f64| libm::floor(hi / step) - libm::ceil(lo / step) + 1.0;
    let mult = [1i64, 2, 5, 10]
        .into_iter()
        .find(|&m| count(m as f64 * base) <= 6.0)
        .unwrap_or(10);
    let step = mult as f64 * base;
    let decimals = (-libm::floor(libm::log10(step))).max(0.0) as usize;
    let plain = |v: f64| {
        let mut t = format!("{v:.decimals$}");
        if t.contains('.') {
            t = t.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        t
    };
    let k0 = libm::ceil(lo / step) as i64;
    let k1 = libm::floor(hi / step) as i64;
    let magnitude = libm::floor(libm::log10(lo.abs().max(hi.abs())));
    if magnitude - libm::floor(libm::log10(step)) < 6.0 {
        return (
            None,
            (k0..=k1)
                .map(|k| (k as f64 * step, plain(k as f64 * step)))
                .collect(),
        );
    }
    let ticks = (k0..=k1)
        .map(|k| {
            let m = (k - k0) * mult;
            let label = if m == 0 {
                "0".to_string()
            } else {
                format!("{m}e{}", e as i64)
            };
            (k as f64 * step, label)
        })
        .collect();
    (Some(plain(k0 as f64 * step)), ticks)
}
