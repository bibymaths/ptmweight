//! The smooth-mode outputs (spec §6, contract 1.3): `edge_weights_t`, `regulator_weights_t`, `pareto_front` and
//! `edge_variation`, the matching workbook sheets Alpha(t), Beta(t), Pareto Front, Edge Variation (after the Python
//! tool's sheets), and the manifest's `smooth` block. Rows follow the 1.2 tables: `edge_weights` rows × time (time
//! inner), `regulator_weights` rows × time. Values are reported as the 1.2 tables report them (`reported`: with
//! `baseline_share`, α as shares of the rest), at θ(tₘ) of the chosen point; the bands are the min and max of the
//! same reported values over the accepted starts (ruling R98), and the edge variation is of the reported α(t).
use serde_json::{json, Value};

use crate::out::kinopt::reported;
use crate::out::table::{Col, Table};
use crate::presets::StaticFit;
use crate::smooth::fit::SmoothFit;
use crate::smooth::objective::Vary;

/// The bundle's tables and the workbook's sheets, by name.
pub struct SmoothTables {
    /// The bundle's 1.3 tables, by name.
    pub tables: Vec<(&'static str, Table)>,
    /// The workbook's smooth sheets, by name.
    pub sheets: Vec<(String, Table)>,
}

/// The reported (α rows, b per target, β rows) of one time.
type Reported = (Vec<f64>, Option<Vec<f64>>, Vec<f64>);

/// Reported (α rows, b per target, β rows) at every time of Θ.
fn reported_t(sf: &SmoothFit, fit: &StaticFit, x: &[f64]) -> Vec<Reported> {
    let n = fit.objective.layer().n_params();
    let mut th = vec![0.0; n];
    (0..sf.so.n_times())
        .map(|m| {
            sf.so.theta_at(x, m, &mut th);
            reported(fit, &th)
        })
        .collect()
}

fn ids(t: &Table, names: &[&str], rows: &[usize]) -> Table {
    let mut out = Table::new();
    for n in names {
        out = out.col(
            n,
            t.get(n)
                .unwrap_or_else(|| panic!("no column {n}"))
                .take(rows),
        );
    }
    out
}

/// Where the identifier, `conditional` and `beta_status` columns come from: the 1.2 `edge_weights` and
/// `regulator_weights` tables (bundle) or the Alpha Values and Beta Values sheets (workbook).
pub struct Source<'a> {
    /// The α rows' table (`edge_weights` or Alpha Values).
    pub ew: &'a Table,
    /// Its identifier columns, copied to the α rows of the 1.3 tables.
    pub ew_ids: &'a [&'a str],
    /// Its column of the conditional flag.
    pub conditional: &'a str,
    /// The β rows' table (`regulator_weights` or Beta Values).
    pub rw: &'a Table,
    /// Its identifier columns, copied to the β rows of the 1.3 tables.
    pub rw_ids: &'a [&'a str],
    /// Its column of the β status.
    pub beta_status: &'a str,
}

/// The 1.3 tables of the run, with the identifier columns of `src`.
pub fn smooth_tables(sf: &SmoothFit, fit: &StaticFit, src: &Source) -> SmoothTables {
    let (ew, ew_ids, rw, rw_ids) = (src.ew, src.ew_ids, src.rw, src.rw_ids);
    let l = fit.objective.layer();
    let t = sf.so.n_times();
    let times = &l.times;
    let point = reported_t(sf, fit, sf.theta());
    let band: Vec<_> = sf
        .selection
        .band
        .iter()
        .map(|x| reported_t(sf, fit, x))
        .collect();
    let (n_e, n_b) = (point[0].0.len(), point[0].2.len());
    let target_of: Vec<usize> = (0..l.n_targets())
        .flat_map(|k| std::iter::repeat_n(k, l.edge_ptr[k + 1] - l.edge_ptr[k]))
        .collect();
    let lohi = |pick: &dyn Fn(&Reported) -> f64, m: usize| {
        band.iter()
            .map(|b| pick(&b[m]))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, c), v| {
                (a.min(v), c.max(v))
            })
    };

    // edge_weights_t
    let rows_e: Vec<usize> = (0..n_e).flat_map(|i| std::iter::repeat_n(i, t)).collect();
    let mut et = ids(ew, ew_ids, &rows_e);
    let (mut a, mut lo, mut hi, mut bs, mut tm) = (vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n_e {
        for m in 0..t {
            tm.push(times[m]);
            a.push(point[m].0[i]);
            let (x, y) = lohi(&|r| r.0[i], m);
            lo.push(x);
            hi.push(y);
            bs.push(point[m].1.as_ref().map(|b| b[target_of[i]]));
        }
    }
    et = et
        .col("time", Col::f64(tm))
        .col("alpha", Col::f64(a))
        .col("alpha_lo", Col::f64(lo))
        .col("alpha_hi", Col::f64(hi))
        .col("baseline_share", Col::F64(bs))
        .col(
            "conditional",
            ew.get(src.conditional).unwrap().take(&rows_e),
        );

    // regulator_weights_t
    let rows_b: Vec<usize> = (0..n_b).flat_map(|i| std::iter::repeat_n(i, t)).collect();
    let mut rt = ids(rw, rw_ids, &rows_b);
    let (mut b, mut lo, mut hi, mut tm) = (vec![], vec![], vec![], vec![]);
    for i in 0..n_b {
        for m in 0..t {
            tm.push(times[m]);
            b.push(point[m].2[i]);
            let (x, y) = lohi(&|r| r.2[i], m);
            lo.push(x);
            hi.push(y);
        }
    }
    rt = rt
        .col("time", Col::f64(tm))
        .col("beta", Col::f64(b))
        .col("beta_lo", Col::f64(lo))
        .col("beta_hi", Col::f64(hi))
        .col(
            "beta_status",
            rw.get(src.beta_status).unwrap().take(&rows_b),
        );

    // pareto_front
    let f = &sf.front;
    let sel = sf.selection.index;
    let ps = &f.points;
    let g = |h: &dyn Fn(&crate::smooth::front::FrontPoint) -> f64| Col::f64(ps.iter().map(h));
    let pf = Table::new()
        .col("point", Col::i64(0..ps.len() as i64))
        .col("lambda_hat_alpha", g(&|p| p.lambda_hat_alpha))
        .col("lambda_hat_beta", g(&|p| p.lambda_hat_beta))
        .col("lambda_alpha", g(&|p| p.lambda_alpha))
        .col("lambda_beta", g(&|p| p.lambda_beta))
        .col("eps_alpha", g(&|p| p.eps_alpha))
        .col("eps_beta", g(&|p| p.eps_beta))
        .col("F_fit", g(&|p| p.fit))
        .col("F_alpha", g(&|p| p.f_alpha))
        .col("F_beta", g(&|p| p.f_beta))
        .col("u", g(&|p| p.u))
        .col("v_alpha", g(&|p| p.v_alpha))
        .col("v_beta", g(&|p| p.v_beta))
        .col("kkt_passed", Col::bool(ps.iter().map(|p| p.kkt_passed)))
        .col(
            "cv_score",
            Col::F64(
                (0..ps.len())
                    .map(|i| sf.selection.cv.get(i).map(|c| c.score))
                    .collect(),
            ),
        )
        .col("selected", Col::bool((0..ps.len()).map(|i| i == sel)))
        .col("source", Col::str(ps.iter().map(|p| p.source.as_str())));

    // edge_variation (of the reported α(t))
    let (mut tv, mut mx) = (vec![], vec![]);
    for i in 0..n_e {
        let d: Vec<f64> = (1..t)
            .map(|m| (point[m].0[i] - point[m - 1].0[i]).abs())
            .collect();
        tv.push(d.iter().sum::<f64>());
        mx.push(d.iter().fold(0.0f64, |a, &b| a.max(b)));
    }
    let all: Vec<usize> = (0..n_e).collect();
    let ev = ids(ew, ew_ids, &all)
        .col("total_variation", Col::f64(tv))
        .col("max_abs_delta", Col::f64(mx));

    let sheets = vec![
        ("Alpha(t)".to_string(), et.clone()),
        ("Beta(t)".into(), rt.clone()),
        ("Pareto Front".into(), pf.clone()),
        ("Edge Variation".into(), ev.clone()),
    ];
    SmoothTables {
        tables: vec![
            ("edge_weights_t", et),
            ("regulator_weights_t", rt),
            ("pareto_front", pf),
            ("edge_variation", ev),
        ],
        sheets,
    }
}

/// A finite number, or null (λ = ∞ of the static point).
fn num(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else {
        Value::Null
    }
}

/// The manifest's `smooth` block: the settings, the front's summary and the chosen point (spec §6: "the manifest
/// records the rule and the chosen point").
pub fn smooth_manifest(sf: &SmoothFit) -> Value {
    let f = &sf.front;
    let s = &sf.selection;
    let p = &f.points[s.index];
    let sc = &f.scales;
    json!({
        "metric": sf.wt.metric,
        "vary": match sf.so.vary() { Vary::Alpha => "alpha", Vary::AlphaBeta => "alpha_beta" },
        "variation": sf.wt.variation,
        "select": s.rule.as_str(),
        "select_asked": sf.wt.select,
        "lambda_range": sf.wt.lambda_range,
        "front_tol": sf.wt.front_tol,
        "max_points": sf.wt.max_points(),
        "starts": sf.wt.starts,
        "n_points": f.points.len(),
        "reached_max_points": f.reached_max_points,
        "unresolved_pairs": f.unresolved,
        "kkt_failed_points": f.points.iter().filter(|q| !q.kkt_passed).count(),
        "dominated_points": f.dominated,
        "scales": {"c_fit": sc.c_fit, "c_alpha": sc.c_alpha, "c_beta": sc.c_beta, "s": sc.s,
                   "directions": sc.directions},
        "selected": {
            "point": s.index,
            "lambda_hat_alpha": num(p.lambda_hat_alpha),
            "lambda_hat_beta": num(p.lambda_hat_beta),
            "lambda_alpha": num(p.lambda_alpha),
            "lambda_beta": num(p.lambda_beta),
            "source": p.source.as_str(),
            "kkt_passed": p.kkt_passed,
            "cv_score": s.cv.get(s.index).map(|c| c.score),
            "band_starts": s.band.len() - 1,
            "band_rel": crate::smooth::select::BAND_REL,
            "polish": sf.polish.as_ref().map(|q| json!({
                "passed": q.passed, "confirmed": q.confirmed, "residual": q.residual,
                "residual_tol": q.residual_tol,
                "multipliers": q.multipliers.iter().map(|m| json!({
                    "component": m.component, "lambda": m.lambda, "mu": m.mu, "rel_err": m.rel_err,
                    "passed": m.passed})).collect::<Vec<_>>(),
            })),
        },
        "cv_refits_not_kkt": s.cv.iter().map(|c| c.refits_not_kkt).sum::<usize>(),
    })
}

/// The data of the smooth figures (`plots::smooth`), in the reported layout: `target_label` per target (layer
/// order, the Observed rows), `edge_regulator` per Alpha Values row. Embeddings are seeded with 0.
#[cfg(feature = "plots")]
pub fn plot_data(
    sf: &SmoothFit,
    fit: &StaticFit,
    target_label: Vec<String>,
    edge_regulator: Vec<String>,
    top_n: usize,
) -> crate::plots::smooth::SmoothPlotData {
    let l = fit.objective.layer();
    let (t, tp, nt) = (sf.so.n_times(), l.tp, l.n_targets());
    let pts = &sf.front.points;
    let stat = pts
        .iter()
        .position(|p| !p.lambda_alpha.is_finite())
        .unwrap_or(0);
    let point = reported_t(sf, fit, sf.theta());
    let st = reported_t(sf, fit, &pts[stat].theta);
    let ne = point[0].0.len();
    let edge_target: Vec<usize> = (0..nt)
        .flat_map(|k| std::iter::repeat_n(k, l.edge_ptr[k + 1] - l.edge_ptr[k]))
        .collect();
    // the predictions at each time of a Θ
    let obj = &fit.objective;
    let mut ws = obj.workspace();
    let mut th = vec![0.0; l.n_params()];
    let mut series = |x: &[f64]| -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; t]; nt];
        for m in 0..t {
            sf.so.theta_at(x, m, &mut th);
            let y = obj.prediction(&th, &mut ws);
            for (k, row) in out.iter_mut().enumerate() {
                row[m] = y[k * tp + m];
            }
        }
        out
    };
    let static_est = series(&pts[stat].theta);
    let smooth_est = series(sf.theta());
    let band: Vec<_> = sf
        .selection
        .band
        .iter()
        .map(|x| reported_t(sf, fit, x))
        .collect();
    // min (or max) over the accepted starts of one reported value at each time
    let edge = |pick: &dyn Fn(&Reported) -> f64, high: bool| -> Vec<f64> {
        (0..t)
            .map(|m| {
                let v = band.iter().map(|b| pick(&b[m]));
                if high {
                    v.fold(f64::NEG_INFINITY, f64::max)
                } else {
                    v.fold(f64::INFINITY, f64::min)
                }
            })
            .collect()
    };
    // β of the regulators with several components (a single component has β = 1, not fitted)
    let mut beta = Vec::new();
    let mut beta_bounds = (f64::NEG_INFINITY, f64::INFINITY);
    for (j, regulator) in l.regulators.iter().enumerate() {
        let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
        if c1 - c0 < 2 {
            continue;
        }
        let first = l.beta_ptr[j];
        beta_bounds = (fit.geometry.lower[first], fit.geometry.upper[first]);
        for c in c0..c1 {
            beta.push(crate::plots::smooth_selected::BetaSeries {
                regulator: regulator.clone(),
                component: l.component_names[c].clone(),
                beta: (0..t).map(|m| point[m].2[c]).collect(),
                lo: edge(&|r| r.2[c], false),
                hi: edge(&|r| r.2[c], true),
            });
        }
    }
    let selected = crate::plots::smooth_selected::Selected {
        top_n,
        log_time: sf.wt.metric == "log1p",
        alpha_lo: (0..ne).map(|i| edge(&|r| r.0[i], false)).collect(),
        alpha_hi: (0..ne).map(|i| edge(&|r| r.0[i], true)).collect(),
        beta,
        beta_bounds,
    };
    crate::plots::smooth::SmoothPlotData {
        times: l.times.clone(),
        edge_target,
        edge_regulator,
        alpha_t: (0..ne)
            .map(|i| (0..t).map(|m| point[m].0[i]).collect())
            .collect(),
        alpha_static: st[0].0.clone(),
        target_label,
        observed: (0..nt).map(|k| l.y[k * tp..k * tp + t].to_vec()).collect(),
        static_est,
        smooth_est,
        front_theta: pts.iter().map(|p| p.theta.clone()).collect(),
        front_log_lambda: pts
            .iter()
            .map(|p| {
                if p.lambda_alpha.is_finite() {
                    p.lambda_hat_alpha.log10()
                } else {
                    f64::NAN
                }
            })
            .collect(),
        front_selected: sf.selection.index,
        two_d: sf.so.vary() == crate::smooth::objective::Vary::AlphaBeta,
        seed: 0,
        selected,
    }
}
