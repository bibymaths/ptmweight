//! Plots both tools draw the same way.

use charton::prelude::*;

use super::{finish_chart, finish_no_data, ChartonResult, PlotFormat, PlotSet, Result};

/// One row of multistart_summary.csv.
pub struct StartRow {
    pub rank: i64,
    pub fun: f64,
    pub runtime_s: f64,
    pub success: bool,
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
        .configure_text(|t| t.with_size(11.0))
        .encode((
            alt::x("Run rank"),
            alt::y("Final objective"),
            alt::text("label"),
        ))
        .plot()?;
    let mut chart = chart
        .expect("at least one row")
        .and(text)
        .with_x_label("Run rank")
        .with_y_label("Final objective")
        .with_x_domain(0.5, n as f64 + 0.5)
        .with_y_domain(lo - pad, hi + pad)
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
