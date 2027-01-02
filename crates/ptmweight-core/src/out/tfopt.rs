//! TFOpt's results (spec §5): the workbook (`save_results_to_excel`), `run_config.json`, `diagnostics.json`,
//! `multistart_summary.csv`, `multistart_params.npz` and `unresolved_entities.csv`, in TFOpt's row and parameter
//! order.
//!
//! TFOpt's vector pads α to the widest target (`regulators[i, j] < 0`, fixed at 0), carries every β (a TF with one
//! series has β = 1 under its own sum constraint) and, with `baseline_share`, the constant series as the last TF of
//! every target. Ours keeps the edges only and fixes those β (spec §1). `Padded` maps one onto the other; the KKT
//! sheets are computed in TFOpt's layout with TFOpt's estimated multipliers.
use serde_json::{json, Map, Value};

use crate::config::{TfoptConfig, TfoptLoss};
use crate::inputs::kinopt::format_time;
use crate::inputs::tfopt::{TfoptInputs, WEIGHT_SIGNS_BETA};
use crate::out::kinopt::{nan_null, reported, RunMeta, BASELINE, HIGH_BASELINE};
use crate::out::table::{npy, npy_bool, npy_i64, npz, Col, Table};
use crate::presets::StaticFit;
use crate::solve::kkt::{
    kkt_detail, KktDetail, Multipliers, COMPLEMENTARY_TOL, DUAL_TOL, PRIMAL_TOL, STATIONARITY_TOL,
};
use crate::solve::{tfopt_cmp, Solution, StartOutcome};

/// `baseline.MEANING`.
pub const BASELINE_MEANING: &str = "b_i: the share of target i's mRNA that does not change (a constant series of \
ones); prediction = transform(b_i + (1 - b_i) * sum_TF alpha_i,TF * A_TF(t)), with the reported alpha summing to 1 \
over the TFs";
const SCALE_RULE: &str =
    "penalty_scale: the mean over the targets of the variance over time of the observed mRNA";

/// Everything a TFOpt run reports, before it is written.
pub struct TfoptReport {
    /// The workbook's sheets, in TFOpt's order.
    pub sheets: Vec<(String, Table)>,
    /// `run_config.json`.
    pub run_config: Value,
    /// `diagnostics.json`.
    pub diagnostics: Value,
    /// Every start (the polish run not among them), ranked by TFOpt's sort key.
    pub multistart_summary: Table,
    /// `multistart.npz`: every start's parameters.
    pub multistart_npz: Vec<u8>,
    /// `unresolved_entities.csv`.
    pub unresolved: Table,
    /// `X` of the npz per start, in the summary's order: the fit's vector, or with `baseline_share` the reported one.
    pub params: Vec<Vec<f64>>,
    /// The start id of each row of `params`.
    pub start_ids: Vec<i64>,
    /// The bundle's labels of `X` (`_parameter_labels`) and its rows of `multistart_parameters`.
    pub param_labels: Vec<String>,
    /// The rows of `multistart_parameters`.
    pub param_rows: Vec<ParamRow>,
    /// TFOpt's labels of its fitted vector (KKT Multipliers).
    pub kkt_labels: Vec<String>,
}

/// A row of `multistart_parameters` (per start): the index into `X`, `alpha` or `beta`, the mRNA, TF, component.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamRow {
    /// The index into `X`.
    pub index: usize,
    /// `alpha` or `beta`.
    pub kind: &'static str,
    /// The mRNA (target) of an α; None for a β.
    pub mrna: Option<String>,
    /// The TF.
    pub tf: String,
    /// The TF's component of a β; None for an α.
    pub component: Option<String>,
}

/// Where each entry of TFOpt's vector comes from.
#[derive(Clone, Copy)]
enum Slot {
    Theta(usize),
    /// An α slot beyond a target's TFs, fixed at 0.
    Pad,
    /// A β = 1 we fix: of regulator j, or of the constant series.
    One(Option<usize>),
}

struct Padded {
    slots: Vec<Slot>,
    labels: Vec<String>,
    eq_labels: Vec<String>,
    groups: Vec<(Vec<usize>, f64)>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

/// The label of a component: its site, or `TF` for the TF-level series.
fn component_label(p: &str) -> &str {
    if p.trim().is_empty() {
        "TF"
    } else {
        p
    }
}

/// TFOpt's fitted vector (`get_optimization_parameters`, with the constant series of `add_baseline`).
fn fit_layout(cfg: &TfoptConfig, inputs: &TfoptInputs, fit: &StaticFit) -> Padded {
    let l = fit.objective.layer();
    let ne = l.edge_reg.len();
    let base = l.baseline_share;
    let count = |k: usize| l.edge_ptr[k + 1] - l.edge_ptr[k] + base as usize;
    let n_reg = (0..l.n_targets()).map(count).max().unwrap_or(0);
    let mut p = Padded {
        slots: vec![],
        labels: vec![],
        eq_labels: vec![],
        groups: vec![],
        lower: vec![],
        upper: vec![],
    };
    for (k, t) in inputs.targets.iter().enumerate() {
        let n_e = l.edge_ptr[k + 1] - l.edge_ptr[k];
        let mut valid = vec![];
        for j in 0..n_reg {
            let (slot, tf) = if j < n_e {
                let e = l.edge_ptr[k] + j;
                (Slot::Theta(e), l.regulators[l.edge_reg[e]].as_str())
            } else if base && j == n_e {
                (Slot::Theta(ne + k), BASELINE)
            } else {
                (Slot::Pad, "padding")
            };
            let fixed = matches!(slot, Slot::Pad);
            if !fixed {
                valid.push(p.slots.len());
            }
            p.slots.push(slot);
            p.labels.push(format!("alpha {} {tf}", t.mrna));
            p.lower.push(0.0);
            p.upper.push(if fixed { 0.0 } else { 1.0 });
        }
        p.groups.push((valid, 1.0));
        p.eq_labels.push(format!("sum alpha {}", t.mrna));
    }
    for (j, tf) in inputs.tfs.iter().enumerate() {
        let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
        let start = p.slots.len();
        for (q, psite) in tf.psites.iter().enumerate().take(c1 - c0) {
            p.slots.push(if c1 - c0 == 1 {
                Slot::One(Some(j))
            } else {
                Slot::Theta(l.beta_ptr[j] + q)
            });
            p.labels
                .push(format!("beta {} {}", tf.tf, component_label(psite)));
        }
        p.groups.push(((start..p.slots.len()).collect(), 1.0));
        p.eq_labels.push(format!("sum beta {}", tf.tf));
    }
    if base {
        p.groups.push((vec![p.slots.len()], 1.0));
        p.slots.push(Slot::One(None));
        p.labels.push(format!("beta {BASELINE} TF"));
        p.eq_labels.push(format!("sum beta {BASELINE}"));
    }
    let n_alpha = inputs.targets.len() * n_reg;
    p.lower.resize(p.slots.len(), cfg.lower_bound);
    p.upper.resize(p.slots.len(), cfg.upper_bound);
    debug_assert!(p.lower[..n_alpha].iter().all(|v| *v == 0.0));
    p
}

impl Padded {
    fn x(&self, theta: &[f64]) -> Vec<f64> {
        self.slots
            .iter()
            .map(|s| match s {
                Slot::Theta(i) => theta[*i],
                Slot::Pad => 0.0,
                Slot::One(_) => 1.0,
            })
            .collect()
    }
}

/// `kkt_report` at the fit: TFOpt's gradient (0 at the padding, `fixed_grad` at the fixed β) and estimated λ.
fn kkt_tfopt(fit: &StaticFit, py: &Padded, theta: &[f64]) -> (KktDetail, f64) {
    let obj = &fit.objective;
    let mut ws = obj.workspace();
    let mut g = vec![0.0; theta.len()];
    obj.value_grad(theta, &mut g, &mut ws);
    let (each, base) = obj.fixed_grad(theta, &mut ws);
    let grad: Vec<f64> = py
        .slots
        .iter()
        .map(|s| match s {
            Slot::Theta(i) => g[*i],
            Slot::Pad => 0.0,
            Slot::One(Some(j)) => each.iter().find(|(r, _)| r == j).unwrap().1,
            Slot::One(None) => base.unwrap(),
        })
        .collect();
    let gnorm = grad.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let d = kkt_detail(
        &grad,
        &py.x(theta),
        &py.groups,
        &py.lower,
        &py.upper,
        Multipliers::Estimated,
        gnorm,
    );
    (d, gnorm)
}

/// TFOpt's dual feasibility is `max(-min(mu_l), -min(mu_u), 0.0)`: -0.0 when no multiplier is negative.
fn py_dual(v: f64) -> f64 {
    if v == 0.0 {
        -0.0
    } else {
        v
    }
}

fn condition_rows(r: &crate::solve::kkt::KktReport) -> [(&'static str, f64, f64); 4] {
    [
        ("stationarity", r.stationarity, STATIONARITY_TOL),
        ("primal feasibility", r.primal, PRIMAL_TOL),
        ("dual feasibility", py_dual(r.dual), DUAL_TOL),
        (
            "complementary slackness",
            r.complementary,
            COMPLEMENTARY_TOL,
        ),
    ]
}

fn conditions(d: &KktDetail) -> Table {
    let rows = condition_rows(&d.report);
    Table::new()
        .col("condition", Col::str(rows.iter().map(|r| r.0)))
        .col("residual", Col::f64(rows.iter().map(|r| r.1)))
        .col("tolerance", Col::f64(rows.iter().map(|r| r.2)))
        .col("passed", Col::bool(rows.iter().map(|r| r.1 <= r.2)))
}

fn conditions_json(d: &KktDetail) -> Value {
    json!(condition_rows(&d.report)
        .iter()
        .map(|(c, v, t)| json!({"condition": c, "residual": v, "tolerance": t, "passed": v <= t}))
        .collect::<Vec<_>>())
}

fn multipliers(d: &KktDetail, py: &Padded) -> Table {
    let (mut kind, mut index, mut label, mut value) = (vec![], vec![], vec![], vec![]);
    for (i, lam) in d.lambda.iter().enumerate() {
        kind.push("equality");
        index.push(i as i64);
        label.push(py.eq_labels[i].clone());
        value.push(*lam);
    }
    for (k, (act, mu)) in [
        ("lower", (&d.active_lower, &d.mu_lower)),
        ("upper", (&d.active_upper, &d.mu_upper)),
    ] {
        for &i in act {
            kind.push(k);
            index.push(i as i64);
            label.push(py.labels[i].clone());
            value.push(mu[i]);
        }
    }
    Table::new()
        .col("kind", Col::str(kind))
        .col("index", Col::i64(index))
        .col("label", Col::str(label))
        .col("value", Col::f64(value))
}

/// ‖x − P(x − ∇f)‖∞ (`original_stationarity`; TFOpt's `final_error` of scipy-slsqp) and whether ∇f is finite.
fn projected_error(fit: &StaticFit, x: &[f64]) -> (f64, bool) {
    let obj = &fit.objective;
    let mut ws = obj.workspace();
    let mut g = vec![0.0; x.len()];
    obj.value_grad(x, &mut g, &mut ws);
    let finite = g.iter().all(|v| v.is_finite())
        && obj
            .fixed_grad(x, &mut ws)
            .0
            .iter()
            .all(|(_, v)| v.is_finite());
    let step: Vec<f64> = x.iter().zip(&g).map(|(a, b)| a - b).collect();
    let p = fit.geometry.project(&step);
    let err = x
        .iter()
        .zip(&p)
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    (err, finite)
}

/// `_Engine.run`'s message.
fn message(o: &StartOutcome, err: f64) -> String {
    if o.success {
        format!("Converged and feasible (SLSQP: {})", o.message)
    } else {
        let b = |v: bool| if v { "True" } else { "False" };
        format!(
            "converged={}, feasible={}, projected_gradient_inf={}, failed_linesearch=False; SLSQP: {}",
            b(o.converged),
            b(o.feasible),
            crate::config::py_float(err),
            o.message
        )
    }
}

/// `fit_metrics`: SSE, MSE, RMSE, MAE, MAPE (|observed| > 1e-8), R² as sklearn's `r2_score`.
fn fit_metrics(obs: &[f64], pred: &[f64]) -> [(&'static str, f64); 6] {
    let n = obs.len() as f64;
    let r: Vec<f64> = obs.iter().zip(pred).map(|(o, p)| o - p).collect();
    let sse: f64 = r.iter().map(|v| v * v).sum();
    let mse = sse / n;
    let mae = r.iter().map(|v| v.abs()).sum::<f64>() / n;
    let ape: Vec<f64> = r
        .iter()
        .zip(obs)
        .filter(|(_, o)| o.abs() > 1e-8)
        .map(|(v, o)| (v / o).abs())
        .collect();
    let mape = if ape.is_empty() {
        f64::NAN
    } else {
        ape.iter().sum::<f64>() / ape.len() as f64 * 100.0
    };
    let mean = obs.iter().sum::<f64>() / n;
    let ss_tot: f64 = obs.iter().map(|o| (o - mean) * (o - mean)).sum();
    let r2 = if ss_tot == 0.0 {
        if sse == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        1.0 - sse / ss_tot
    };
    [
        ("SSE", sse),
        ("MSE", mse),
        ("RMSE", mse.sqrt()),
        ("MAE", mae),
        ("MAPE", mape),
        ("R^2", r2),
    ]
}

/// The data term of `objective_` alone (`loss_type` < 5 as fitted, 5 and 6 as MSE), without penalties.
fn data_loss(loss: TfoptLoss, resid: &[f64]) -> f64 {
    let rho = |r: f64| match loss {
        TfoptLoss::Mae => r.abs(),
        TfoptLoss::SoftL1 => 2.0 * ((1.0 + r * r).sqrt() - 1.0),
        TfoptLoss::Cauchy => (r * r).ln_1p(),
        TfoptLoss::Arctan => (r * r).atan(),
        _ => r * r,
    };
    resid.iter().map(|r| rho(*r)).sum::<f64>() / resid.len() as f64
}

fn series_sheet(inputs: &TfoptInputs, times: &[f64], rows: &[Vec<f64>]) -> Table {
    let mut t = Table::new().col(
        "mRNA",
        Col::str(inputs.targets.iter().map(|g| g.mrna.clone())),
    );
    for (i, tm) in times.iter().enumerate() {
        t.set(&format_time(*tm), Col::f64(rows.iter().map(|r| r[i])));
    }
    t
}

fn nonempty(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

fn f64_or_null(x: f64) -> Option<f64> {
    (!x.is_nan()).then_some(x)
}

/// TFOpt's report of a solved fit: the workbook sheets, run_config.json, diagnostics.json and the multistart record, in TFOpt's order.
pub fn tfopt_report(
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    fit: &StaticFit,
    sol: &Solution,
    meta: &RunMeta,
) -> TfoptReport {
    let obj = &fit.objective;
    let l = obj.layer();
    let (nt, t, tp) = (l.n_targets(), l.t, l.tp);
    let ne = l.edge_reg.len();
    let py = fit_layout(cfg, inputs, fit);
    let best = sol.selected();
    let theta = &best.x;
    let genes = &inputs.record["genes"];
    let gene = |id: &str| genes.get(id).and_then(|g| g.as_str()).map(str::to_string);
    let base = l.baseline_share;

    // Alpha Values, Beta Values
    let (alpha, b, beta) = reported(fit, theta);
    let target_of: Vec<usize> = (0..nt)
        .flat_map(|k| std::iter::repeat_n(k, l.edge_ptr[k + 1] - l.edge_ptr[k]))
        .collect();
    let e = &inputs.edges;
    let mut alpha_sheet = Table::new()
        .col("mRNA", Col::str(e.iter().map(|x| x.mrna.clone())))
        .col("TF", Col::str(e.iter().map(|x| x.tf.clone())))
        .col("Value", Col::f64(alpha.clone()))
        .col("target_id", Col::str(e.iter().map(|x| x.mrna.clone())))
        .col("source_id", Col::str(e.iter().map(|x| x.tf.clone())))
        .col(
            "target_gene",
            Col::Str(
                target_of
                    .iter()
                    .map(|&k| inputs.targets[k].target_gene.clone())
                    .collect(),
            ),
        )
        .col("tf_gene", Col::Str(e.iter().map(|x| gene(&x.tf)).collect()))
        .col(
            "Conditional",
            Col::bool(target_of.iter().map(|&k| inputs.targets[k].conditional)),
        );
    if let Some(b) = &b {
        alpha_sheet.set("Baseline Share", Col::f64(target_of.iter().map(|&k| b[k])));
        alpha_sheet.set(
            "Baseline High",
            Col::bool(target_of.iter().map(|&k| b[k] > HIGH_BASELINE)),
        );
    }
    let mut bv = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for tf in &inputs.tfs {
        for (q, psite) in tf.psites.iter().enumerate() {
            bv.0.push(tf.tf.clone());
            bv.1.push(nonempty(psite));
            bv.2.push(tf.sources[q].clone());
            bv.3.push(gene(&tf.tf));
            bv.4.push(nonempty(&tf.site_ids[q]));
            bv.5.push(tf.status.clone());
        }
    }
    bv.6 = beta.clone();
    let beta_sheet = Table::new()
        .col("TF", Col::str(bv.0.clone()))
        .col("PSite", Col::Str(bv.1.clone()))
        .col("Value", Col::f64(bv.6))
        .col("Source", Col::str(bv.2))
        .col("source_id", Col::str(bv.0.clone()))
        .col("tf_gene", Col::Str(bv.3))
        .col("site_id", Col::Str(bv.4))
        .col("Status", Col::str(bv.5));

    // series and metrics
    let mut ws = obj.workspace();
    let yhat = obj.prediction(theta, &mut ws).to_vec();
    let row = |m: &[f64], k: usize| m[k * tp..k * tp + t].to_vec();
    let observed: Vec<Vec<f64>> = (0..nt).map(|k| row(&l.y, k)).collect();
    let estimated: Vec<Vec<f64>> = (0..nt).map(|k| row(&yhat, k)).collect();
    let resid: Vec<Vec<f64>> = observed
        .iter()
        .zip(&estimated)
        .map(|(o, e)| o.iter().zip(e).map(|(a, b)| a - b).collect())
        .collect();
    let flat = |m: &[Vec<f64>]| m.iter().flatten().copied().collect::<Vec<f64>>();
    let metrics = fit_metrics(&flat(&observed), &flat(&estimated));

    // prediction check: the summed prediction before the transform
    let raw: Vec<Vec<f64>> = {
        let mut ws = obj.workspace();
        let z = obj.prediction_untransformed(theta, &mut ws);
        (0..nt).map(|k| row(z, k)).collect()
    };
    let negative: Vec<i64> = raw
        .iter()
        .map(|r| r.iter().filter(|v| **v < 0.0).count() as i64)
        .collect();
    let n_negative = negative.iter().filter(|c| **c > 0).count() as i64;
    let pred_check = Table::new()
        .col(
            "mRNA",
            Col::str(inputs.targets.iter().map(|g| g.mrna.clone())),
        )
        .col(
            "min_prediction",
            Col::f64(
                raw.iter()
                    .map(|r| r.iter().copied().fold(f64::INFINITY, f64::min)),
            ),
        )
        .col("negative_points", Col::i64(negative.clone()))
        .col("negative", Col::bool(negative.iter().map(|c| *c > 0)));

    let terms = obj.terms(theta, &mut ws);
    let penalty_terms: Vec<(&str, &str, f64)> = [
        (
            "alpha_uniform",
            "Uniform alpha penalty (in the objective)",
            terms.alpha_uniform,
        ),
        (
            "beta_uniform",
            "Uniform beta penalty (in the objective)",
            terms.beta_uniform,
        ),
        (
            "derivative",
            "Derivative penalty (in the objective)",
            terms.derivative,
        ),
    ]
    .into_iter()
    .filter_map(|(k, label, v)| v.map(|v| (k, label, v)))
    .collect();
    let mut summary: Vec<(String, Value)> = vec![("Objective Value".into(), nan_null(best.fun))];
    for (m, v) in metrics {
        summary.push((m.into(), nan_null(v)));
    }
    summary.push((
        "Prediction transform".into(),
        json!(cfg.prediction_transform.as_str()),
    ));
    summary.push(("Method".into(), json!("scipy-slsqp")));
    if base {
        summary.push((
            "Baseline share".into(),
            json!("fitted (Alpha Values, Baseline Share)"),
        ));
    }
    for (_, label, v) in &penalty_terms {
        summary.push((label.to_string(), json!(v)));
    }
    summary.push((
        "Targets with a negative prediction".into(),
        json!(n_negative),
    ));
    let summary_sheet = Table::new()
        .col("Metric", Col::str(summary.iter().map(|(m, _)| m.clone())))
        .col(
            "Value",
            Col::Mixed(summary.iter().map(|(_, v)| v.clone()).collect()),
        );

    let (kkt, _) = kkt_tfopt(fit, &py, theta);
    let ent = &inputs.entities;
    let entities = Table::new()
        .col("table", Col::str(ent.iter().map(|x| x.table.clone())))
        .col("input", Col::str(ent.iter().map(|x| x.input.clone())))
        .col("id", Col::str(ent.iter().map(|x| x.id.clone())))
        .col(
            "gene",
            Col::Str(ent.iter().map(|x| x.gene.clone()).collect()),
        );
    let version = format!("ptmweight {}", env!("CARGO_PKG_VERSION"));
    let metadata = metadata_sheet(inputs, &version);

    let sheets = vec![
        ("Alpha Values".to_string(), alpha_sheet),
        ("Beta Values".into(), beta_sheet),
        ("Residuals".into(), series_sheet(inputs, &l.times, &resid)),
        ("Observed".into(), series_sheet(inputs, &l.times, &observed)),
        (
            "Estimated".into(),
            series_sheet(inputs, &l.times, &estimated),
        ),
        ("Optimization Results".into(), summary_sheet),
        ("KKT Diagnostics".into(), conditions(&kkt)),
        ("KKT Multipliers".into(), multipliers(&kkt, &py)),
        ("Prediction Check".into(), pred_check),
        ("Entities".into(), entities),
        ("Metadata".into(), metadata),
    ];

    // every start, ranked by TFOpt's sort key; TFOpt's seed numbering (seed + start)
    let mut order: Vec<usize> = (0..sol.outcomes.len()).collect();
    order.sort_by(|&a, &b| tfopt_cmp(&sol.outcomes[a], &sol.outcomes[b]));
    let os: Vec<&StartOutcome> = order.iter().map(|&i| &sol.outcomes[i]).collect();
    let errs: Vec<f64> = os.iter().map(|o| projected_error(fit, &o.x).0).collect();
    let seed = |o: &StartOutcome| (cfg.seed + o.start_id as u64) as i64;
    let opt = |x: f64| f64_or_null(x);
    let multistart_summary = Table::new()
        .col("start_id", Col::i64(os.iter().map(|o| o.start_id as i64)))
        .col("fun", Col::F64(os.iter().map(|o| opt(o.fun)).collect()))
        .col("success", Col::bool(os.iter().map(|o| o.success)))
        .col(
            "constraint_violation",
            Col::F64(os.iter().map(|o| opt(o.constr_violation)).collect()),
        )
        .col("nit", Col::i64(os.iter().map(|o| o.nit as i64)))
        .col(
            "runtime_s",
            Col::F64(os.iter().map(|o| opt(o.runtime_s)).collect()),
        )
        .col(
            "final_error",
            Col::F64(errs.iter().map(|e| opt(*e)).collect()),
        )
        .col("feasible", Col::bool(os.iter().map(|o| o.feasible)))
        .col("accepted", Col::bool(os.iter().map(|o| o.accepted)))
        .col("kkt_passed", Col::bool(os.iter().map(|o| o.kkt.passed)))
        .col(
            "kkt_stationarity",
            Col::F64(os.iter().map(|o| opt(o.kkt.stationarity)).collect()),
        )
        .col(
            "kkt_primal_feasibility",
            Col::F64(os.iter().map(|o| opt(o.kkt.primal)).collect()),
        )
        .col(
            "kkt_dual_feasibility",
            Col::F64(os.iter().map(|o| opt(py_dual(o.kkt.dual))).collect()),
        )
        .col(
            "kkt_complementary_slackness",
            Col::F64(os.iter().map(|o| opt(o.kkt.complementary)).collect()),
        )
        .col("seed", Col::i64(os.iter().map(|o| seed(o))))
        .col("rank", Col::i64(1..=os.len() as i64));

    // X: the fit's vector; with baseline_share the reported one (Split), padded to the widest target's TFs
    let n_reg_rep = (0..nt)
        .map(|k| l.edge_ptr[k + 1] - l.edge_ptr[k])
        .max()
        .unwrap_or(0)
        .max(1);
    let reported_x = |x: &[f64]| -> Vec<f64> {
        let (a, _, bt) = reported(fit, x);
        let mut v = Vec::new();
        for k in 0..nt {
            let r = l.edge_ptr[k]..l.edge_ptr[k + 1];
            v.extend(r.clone().map(|e| a[e]));
            v.resize(v.len() + n_reg_rep - r.len(), 0.0);
        }
        v.extend(bt);
        v
    };
    let params: Vec<Vec<f64>> = os
        .iter()
        .map(|o| if base { reported_x(&o.x) } else { py.x(&o.x) })
        .collect();
    let workbook: Vec<Vec<f64>> = os
        .iter()
        .map(|o| {
            let (a, _, bt) = reported(fit, &o.x);
            a.into_iter().chain(bt).collect()
        })
        .collect();
    let width = params.first().map_or(0, |p| p.len());
    let nwb = workbook.first().map_or(0, |p| p.len());
    let n = os.len();
    let mut arrays = vec![
        ("X", npy(&params.concat(), &[n, width])),
        (
            "fun",
            npy(&os.iter().map(|o| o.fun).collect::<Vec<_>>(), &[n]),
        ),
        (
            "success",
            npy_bool(&os.iter().map(|o| o.success).collect::<Vec<_>>(), &[n]),
        ),
        (
            "start_id",
            npy_i64(
                &os.iter().map(|o| o.start_id as i64).collect::<Vec<_>>(),
                &[n],
            ),
        ),
        ("params", npy(&workbook.concat(), &[n, nwb])),
    ];
    if base {
        let shares: Vec<f64> = os.iter().flat_map(|o| o.x[ne..ne + nt].to_vec()).collect();
        arrays.push(("baseline_share", npy(&shares, &[n, nt])));
    }
    let multistart_npz = npz(&arrays);

    // _parameter_labels of X
    let n_reg_x = if base {
        n_reg_rep
    } else {
        (py.labels.len() - beta.len() - base as usize) / nt.max(1)
    };
    let (mut param_labels, mut param_rows) = (Vec::new(), Vec::new());
    for (k, tg) in inputs.targets.iter().enumerate() {
        let tfs: Vec<&str> = (l.edge_ptr[k]..l.edge_ptr[k + 1])
            .map(|e| l.regulators[l.edge_reg[e]].as_str())
            .collect();
        for j in 0..n_reg_x {
            match tfs.get(j) {
                Some(tf) => {
                    param_rows.push(ParamRow {
                        index: param_labels.len(),
                        kind: "alpha",
                        mrna: Some(tg.mrna.clone()),
                        tf: tf.to_string(),
                        component: None,
                    });
                    param_labels.push(format!("alpha {} {tf}", tg.mrna));
                }
                None => param_labels.push(format!("alpha {} padding", tg.mrna)),
            }
        }
    }
    for (tf, p) in bv.0.iter().zip(&bv.1) {
        param_rows.push(ParamRow {
            index: param_labels.len(),
            kind: "beta",
            mrna: None,
            tf: tf.clone(),
            component: p.clone(),
        });
        // `_parameter_labels`: pandas' `map(_site)` turns the None of a TF-level row into NaN, written "nan"
        param_labels.push(format!("beta {tf} {}", p.as_deref().unwrap_or("nan")));
    }

    let un = &inputs.unresolved;
    let unresolved = Table::new()
        .col("table", Col::str(un.iter().map(|x| x.table.clone())))
        .col("input", Col::str(un.iter().map(|x| x.input.clone())))
        .col("status", Col::str(un.iter().map(|x| x.status.clone())))
        .col("reason", Col::str(un.iter().map(|x| x.reason.clone())));

    let neg = json!({"targets": n_negative, "time_points": negative.iter().sum::<i64>()});
    let run_config = run_config(
        cfg,
        inputs,
        fit,
        sol,
        meta,
        &version,
        &kkt,
        b.as_deref(),
        &neg,
    );

    // diagnostics.json
    let (err, finite) = projected_error(fit, theta);
    let violation = fit.geometry.violation_max(theta);
    let dl = data_loss(cfg.loss_type, &flat(&resid));
    let pen_sum: f64 = penalty_terms.iter().map(|p| p.2).sum();
    let mut d = Map::new();
    d.insert("loss_version".into(), json!(2));
    d.insert(
        "penalty_scale".into(),
        if matches!(cfg.loss_type, TfoptLoss::ElasticNet | TfoptLoss::Tikhonov) {
            json!(inputs.penalty_scale)
        } else {
            Value::Null
        },
    );
    d.insert("data_fitting_loss".into(), json!(dl));
    d.insert("regularization_loss".into(), json!(best.fun - dl - pen_sum));
    for (k, _, v) in &penalty_terms {
        d.insert(format!("penalty_term_{k}"), json!(v));
    }
    d.insert("constraint_penalty".into(), json!(0.0));
    d.insert("total_penalized_objective".into(), json!(best.fun));
    d.insert("start_seed".into(), json!(cfg.start_seed));
    d.insert(
        "prediction_transform".into(),
        json!(cfg.prediction_transform.as_str()),
    );
    d.insert("n_starts".into(), json!(cfg.n_starts));
    d.insert("jitter_frac".into(), json!(cfg.jitter_scale));
    d.insert("seed".into(), json!(cfg.seed));
    d.insert("n_jobs".into(), json!(cfg.n_jobs));
    d.insert("threads_per_worker".into(), json!(cfg.threads_per_worker));
    d.insert("success".into(), json!(best.success));
    d.insert("accepted".into(), json!(best.accepted));
    d.insert("message".into(), json!(message(best, err)));
    d.insert("constraint_violation".into(), json!(violation));
    d.insert("method".into(), json!("scipy-slsqp"));
    for (m, v) in metrics {
        d.insert(m.into(), nan_null(v));
    }
    d.insert("projected_gradient_inf".into(), json!(err));
    d.insert("feasible".into(), json!(violation <= 1e-7));
    d.insert("stationary".into(), json!(err <= 1e-7));
    d.insert("finite_gradient".into(), json!(finite));
    d.insert("final_error".into(), json!(err));
    d.insert("runtime_s".into(), nan_null(best.runtime_s));
    d.insert("nit".into(), json!(best.nit));
    d.insert("negative_prediction_targets".into(), json!(n_negative));
    d.insert("kkt_passed".into(), json!(kkt.report.passed));
    for (name, (_, v, _)) in [
        "kkt_stationarity",
        "kkt_primal_feasibility",
        "kkt_dual_feasibility",
        "kkt_complementary_slackness",
    ]
    .into_iter()
    .zip(condition_rows(&kkt.report))
    {
        d.insert(name.into(), json!(v));
    }

    TfoptReport {
        sheets,
        run_config,
        diagnostics: Value::Object(d),
        multistart_summary,
        multistart_npz,
        unresolved,
        params,
        start_ids: os.iter().map(|o| o.start_id as i64).collect(),
        param_labels,
        param_rows,
        kkt_labels: py.labels,
    }
}

/// Smooth mode: append the Alpha(t), Beta(t), Pareto Front and Edge Variation sheets after the Python tool's
/// (spec §6), their identifier columns from the Alpha Values and Beta Values sheets.
pub fn add_smooth_sheets(
    report: &mut TfoptReport,
    fit: &StaticFit,
    sf: &crate::smooth::fit::SmoothFit,
) {
    // the smooth-mode sheets after the Python tool's (spec §6)
    let sheets = report.sheets.clone();
    let sheet = |n: &str| &sheets.iter().find(|(s, _)| s == n).unwrap().1;
    let st = crate::out::smooth::smooth_tables(
        sf,
        fit,
        &crate::out::smooth::Source {
            ew: sheet("Alpha Values"),
            ew_ids: &["mRNA", "TF"],
            conditional: "Conditional",
            rw: sheet("Beta Values"),
            rw_ids: &["TF", "PSite"],
            beta_status: "Status",
        },
    );
    report.sheets.extend(st.sheets);
}

/// A whole run's results into `dir`, as `tfopt.api.run` leaves them: the files of `TfoptReport::write`, with
/// `plots` (feature `plots`) TFOpt's static plots (`plots::tfopt`) and readout figures (`plots::tfopt_readout`;
/// TFOpt's bundle neither holds nor lists them), the
/// network exports (spec §5) and, with `bundle` (default), `<dir name>.tfopt.zip`. Returns the export warnings.
pub fn write_results(
    dir: &std::path::Path,
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    fit: &StaticFit,
    sol: &Solution,
    smooth: Option<&crate::smooth::fit::SmoothFit>,
    opts: &crate::out::WriteOptions,
) -> Result<Vec<crate::warning::Warning>, String> {
    use crate::progress::{emit, ProgressEvent, Stage};
    let created_utc = opts.created_utc;
    emit(opts.progress, ProgressEvent::Stage(Stage::Results));
    let meta = RunMeta {
        created_utc: created_utc.into(),
        results_dir: Some(dir.display().to_string()),
    };
    let mut report = tfopt_report(cfg, inputs, fit, sol, &meta);
    if let Some(sf) = smooth {
        add_smooth_sheets(&mut report, fit, sf);
    }
    report.write(dir, &cfg.out_file)?;
    #[cfg(feature = "plots")]
    if cfg.plots {
        emit(opts.progress, ProgressEvent::Stage(Stage::Plots));
        let e = |x: std::io::Error| x.to_string();
        let fmts = crate::out::plot_formats(opts.png);
        for (path, bytes) in crate::plots::tfopt::tfopt_plots(cfg, inputs, &report, &fmts)?.files {
            let path = dir.join(path);
            if let Some(parent) = path.parent() {
                crate::vfs::create_dir_all(parent).map_err(e)?;
            }
            crate::vfs::write(path, bytes).map_err(e)?;
        }
        // `tfopt figures`' readout figures (spec §9). A smooth run has its readout tables at the static solution
        // only, not at the selected point, so they are not drawn for it.
        if smooth.is_none() {
            let (tables, _) = crate::out::tfopt_bundle::readout_tables(cfg, inputs, fit, &report);
            let files =
                crate::plots::tfopt_readout::readout_plots(&tables, cfg.plot.top_n, &fmts)?.files;
            crate::out::write_files(dir, files)?;
        }
        if let Some(sf) = smooth {
            // TFOpt's figures are flat; targets are labelled by their mRNA, edges by their TF
            let l = fit.objective.layer();
            let col = |sheet: &str, name: &str| -> Vec<String> {
                let t = &report.sheets.iter().find(|(n, _)| n == sheet).unwrap().1;
                match t.get(name) {
                    Some(crate::out::table::Col::Str(v)) => {
                        v.iter().map(|s| s.clone().unwrap_or_default()).collect()
                    }
                    _ => vec![String::new(); t.rows()],
                }
            };
            let labels = l.targets.clone();
            let regulators = col("Alpha Values", "TF");
            let data = crate::out::smooth::plot_data(sf, fit, labels, regulators, cfg.plot.top_n);
            let files =
                crate::plots::smooth::smooth_plots(&data, &|n: &str| n.to_string(), &fmts)?.files;
            crate::out::write_files(dir, files)?;
        }
    }
    emit(opts.progress, ProgressEvent::Stage(Stage::Exports));
    let run = dir
        .file_name()
        .map_or("tfopt".into(), |n| n.to_string_lossy().to_string());
    let l = fit.objective.layer();
    let signs: Vec<i64> = inputs.edges.iter().map(|e| e.network_sign).collect();
    let mut net = crate::out::network::Network::from_layer(
        &run,
        l,
        &sol.selected().x,
        cfg.prediction_transform,
        Some(&signs),
    );
    if let Some(sf) = smooth {
        net = net.with_smooth(l, sf);
    }
    let warnings = crate::out::network::write_exports(dir, &run, &net)?;
    if cfg.bundle {
        emit(opts.progress, ProgressEvent::Stage(Stage::Bundle));
        let zip = crate::out::tfopt_bundle::tfopt_bundle(
            cfg,
            inputs,
            fit,
            &report,
            &run,
            created_utc,
            &[],
            &warnings,
            smooth,
        )?;
        crate::vfs::write(dir.join(format!("{run}.tfopt.zip")), zip).map_err(|e| e.to_string())?;
    }
    Ok(warnings)
}

impl TfoptReport {
    /// The results folder as TFOpt leaves it: the workbook, `run_config.json`, `diagnostics.json`,
    /// `multistart_summary.csv`, `multistart_params.npz` and `unresolved_entities.csv`.
    pub fn write(&self, dir: &std::path::Path, out_file: &str) -> Result<(), String> {
        use crate::inputs::kinopt::py_json_dumps;
        let e = |x: std::io::Error| x.to_string();
        crate::vfs::create_dir_all(dir).map_err(e)?;
        let sheets: Vec<(&str, &Table)> =
            self.sheets.iter().map(|(n, t)| (n.as_str(), t)).collect();
        crate::vfs::write(dir.join(out_file), crate::out::table::workbook(&sheets)?).map_err(e)?;
        for (name, text) in [
            ("unresolved_entities.csv", self.unresolved.csv()),
            ("multistart_summary.csv", self.multistart_summary.csv()),
            ("diagnostics.json", py_json_dumps(&self.diagnostics)),
            ("run_config.json", py_json_dumps(&self.run_config)),
        ] {
            crate::vfs::write(dir.join(name), text).map_err(e)?;
        }
        crate::vfs::write(dir.join("multistart_params.npz"), &self.multistart_npz).map_err(e)
    }
}

fn metadata_sheet(inputs: &TfoptInputs, version: &str) -> Table {
    let prov = &inputs.record["network_provenance"];
    let lic = &prov["licences"];
    let licences: Vec<&str> = lic["licences"]
        .as_array()
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let rows: Vec<(&str, Value)> = vec![
        ("tool", json!("TFOpt")),
        ("version", json!(version)),
        ("git_commit", Value::Null),
        ("network_format", prov["format"].clone()),
        ("network_input_sha256", prov["input_sha256"].clone()),
        ("network_edges_sha256", prov["edges_sha256"].clone()),
        ("network_edges_file", prov["edges_file"].clone()),
        ("network_licences", json!(licences.join("; "))),
        ("network_non_commercial", lic["non_commercial"].clone()),
        (
            "network_no_redistribution",
            lic["no_redistribution"].clone(),
        ),
        ("time_unit", json!("min")),
        ("value_type", json!("linear_fc")),
        ("weight_signs", json!(WEIGHT_SIGNS_BETA)),
    ];
    Table::new()
        .col("key", Col::str(rows.iter().map(|(k, _)| k.to_string())))
        .col(
            "value",
            Col::Mixed(rows.into_iter().map(|(_, v)| v).collect()),
        )
}

fn toml_json(v: Option<&toml::Value>) -> Value {
    match v {
        None => Value::Null,
        Some(toml::Value::String(s)) => json!(s),
        Some(toml::Value::Integer(i)) => json!(i),
        Some(toml::Value::Float(f)) => json!(f),
        Some(toml::Value::Boolean(b)) => json!(b),
        Some(x) => json!(x.to_string()),
    }
}

/// `RunConfig.to_dict()` after `replace(time_points=..., ms_time_points=...)`: the settings as given.
pub fn config_record(cfg: &TfoptConfig, inputs: &TfoptInputs, results_dir: Option<&str>) -> Value {
    let given = |k: &str| toml_json(cfg.inputs.get(k));
    let ms = &inputs.record["time"]["input1"]["times_min"];
    let ms = if ms.is_array() {
        ms.clone()
    } else {
        json!(inputs.layer.times)
    };
    let rows: Vec<(&str, Value)> = vec![
        ("input1", given("input1")),
        ("input3", given("input3")),
        ("input4", given("input4")),
        ("results_dir", json!(results_dir)),
        ("time_points", json!(inputs.layer.times)),
        ("ms_time_points", ms),
        ("method", json!("scipy-slsqp")),
        ("n_starts", json!(cfg.n_starts)),
        ("jitter_scale", json!(cfg.jitter_scale)),
        ("start_seed", json!(cfg.start_seed)),
        ("seed", json!(cfg.seed)),
        ("p_random", json!(cfg.p_random)),
        ("loss_type", json!(cfg.loss_type.code())),
        ("lower_bound", json!(cfg.lower_bound)),
        ("upper_bound", json!(cfg.upper_bound)),
        (
            "prediction_transform",
            json!(cfg.prediction_transform.as_str()),
        ),
        ("tf_protein_source", json!(cfg.tf_protein_source)),
        ("ms_alignment", json!("by_time")),
        ("out_file", json!(cfg.out_file)),
        ("maxiter", json!(cfg.maxiter)),
        ("tol", json!(cfg.tol)),
        ("n_jobs", json!(cfg.n_jobs)),
        ("threads_per_worker", json!(cfg.threads_per_worker)),
        ("allow_nonsmooth", json!(cfg.allow_nonsmooth)),
        ("feasibility_tol", json!(cfg.feasibility_tol)),
        ("acceptance_tol", json!(cfg.acceptance_tol)),
        ("plots", json!(cfg.plots)),
        ("fit_analysis", json!(cfg.fit_analysis)),
        ("report", json!(cfg.report)),
        (
            "copy_to_ode_data_dir",
            json!(cfg
                .copy_to_ode_data_dir
                .as_ref()
                .map(|p| p.display().to_string())),
        ),
        ("bundle", json!(cfg.bundle)),
        ("network", given("network")),
        ("ids", given("ids")),
        ("time_unit", given("time_unit")),
        ("value_type", given("value_type")),
        ("baseline", given("baseline")),
        ("study", given("study")),
        ("condition", given("condition")),
        ("fill_gaps", json!(cfg.fill_gaps)),
        ("tf_data_fallback", json!(cfg.tf_data_fallback)),
        ("baseline_share", json!(cfg.baseline_share)),
        ("alpha_uniform_strength", json!(cfg.alpha_uniform_strength)),
        ("beta_uniform_strength", json!(cfg.beta_uniform_strength)),
        ("derivative_strength", json!(cfg.derivative_strength)),
    ];
    Value::Object(rows.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

#[allow(clippy::too_many_arguments)]
fn run_config(
    cfg: &TfoptConfig,
    inputs: &TfoptInputs,
    fit: &StaticFit,
    sol: &Solution,
    meta: &RunMeta,
    version: &str,
    kkt: &KktDetail,
    b: Option<&[f64]>,
    negative: &Value,
) -> Value {
    let obj = &fit.objective;
    let best = sol.selected();
    let mut m = Map::new();
    m.insert("tfopt_version".into(), json!(version));
    m.insert(
        "git".into(),
        json!({"commit": null, "branch": null, "dirty": null}),
    );
    m.insert("created_utc".into(), json!(meta.created_utc));
    m.insert("python".into(), Value::Null);
    m.insert(
        "config".into(),
        config_record(cfg, inputs, meta.results_dir.as_deref()),
    );
    m.insert(
        "seeds".into(),
        json!({"start_seed": cfg.start_seed,
            "multistart": (0..cfg.n_starts as u64).map(|i| cfg.seed + i).collect::<Vec<_>>()}),
    );
    m.insert("selected_start".into(), json!(best.start_id));
    m.insert(
        "selected".into(),
        json!({"objective": nan_null(best.fun), "success": best.success, "accepted": best.accepted,
            "method": "scipy-slsqp"}),
    );
    if let Value::Object(r) = &inputs.record {
        for (k, v) in r {
            m.insert(k.clone(), v.clone());
        }
    }
    if let Some(b) = b {
        let high: Vec<&str> = inputs
            .targets
            .iter()
            .zip(b)
            .filter(|(_, v)| **v > HIGH_BASELINE)
            .map(|(t, _)| t.mrna.as_str())
            .collect();
        let shares: Map<String, Value> = inputs
            .targets
            .iter()
            .zip(b)
            .map(|(t, v)| (t.mrna.clone(), json!(v)))
            .collect();
        m.insert(
            "baseline_share".into(),
            json!({"enabled": true, "meaning": BASELINE_MEANING, "high_above": HIGH_BASELINE,
                "targets_high": high, "shares": shares}),
        );
    }
    m.insert("negative_predictions".into(), negative.clone());
    let penalties = if cfg.alpha_uniform_strength.is_some()
        || cfg.beta_uniform_strength.is_some()
        || cfg.derivative_strength.is_some()
    {
        let (n_alpha, n_tfs, slope_variance) = obj.penalty_counts();
        let mut p = json!({"scale": inputs.penalty_scale, "scale_rule": SCALE_RULE,
            "alpha_uniform": null, "beta_uniform": null, "derivative": null});
        if let Some(s) = cfg.alpha_uniform_strength {
            p["alpha_uniform"] = json!({"strength": s, "values": n_alpha,
                "formula": "strength * scale * sum((alpha - 1/|TF(i)|)^2) / n_targets",
                "n_targets": obj.layer().n_targets()});
        }
        if let Some(s) = cfg.beta_uniform_strength {
            p["beta_uniform"] = json!({"strength": s, "tfs": n_tfs,
                "formula": "strength * scale * sum((beta - 1/|S(TF)|)^2) / tfs, over the TFs with several series"});
        }
        if let Some(s) = cfg.derivative_strength {
            p["derivative"] = json!({"strength": s, "slope_variance": slope_variance,
                "formula": "strength * scale * mean((observed slope - predicted slope)^2) / slope_variance; slopes \
between successive RNA times, time as a fraction of the time span"});
        }
        p
    } else {
        Value::Null
    };
    let scaled = matches!(cfg.loss_type, TfoptLoss::ElasticNet | TfoptLoss::Tikhonov);
    m.insert(
        "loss".into(),
        json!({"type": cfg.loss_type.code(), "name": cfg.loss_type.name(), "loss_version": 2,
            "penalty_scale": if scaled { json!(inputs.penalty_scale) } else { Value::Null },
            "alpha_uniform_strength": cfg.alpha_uniform_strength,
            "beta_uniform_strength": cfg.beta_uniform_strength,
            "derivative_strength": cfg.derivative_strength, "penalties": penalties}),
    );
    m.insert(
        "kkt".into(),
        json!({"source": "estimated", "passed": kkt.report.passed, "conditions": conditions_json(kkt)}),
    );
    Value::Object(m)
}
