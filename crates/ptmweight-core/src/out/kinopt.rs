//! KinOpt's results (spec §5): the workbook (`output_results` and the sheets `run` appends), `run_config.json`,
//! `multistart_summary.csv` and `multistart_params.npz`, in KinOpt's row and parameter order.
//!
//! KinOpt's parameter vector carries every β (a kinase with one series has β = 1 under its own sum constraint) and,
//! with `baseline_share`, the baseline as one more α per site and a kinase "(baseline)" with the constant series;
//! ours fixes those β (spec §1). `PyLayout` maps one onto the other; the KKT sheets are computed in KinOpt's layout,
//! with λ = −∂F/∂β for the constraints we do not carry (exact stationarity there; ruling R18).
use serde_json::{json, Map, Value};

use crate::config::KinoptConfig;
use crate::inputs::kinopt::{format_time, py_json_dumps, site_id, BetaStatus, KinoptInputs};
use crate::out::table::{npy, npy_i64, npz, Col, Table};
use crate::presets::StaticFit;
use crate::solve::kkt::{
    kkt_detail, KktDetail, Multipliers, COMPLEMENTARY_TOL, DUAL_TOL, PRIMAL_TOL, STATIONARITY_TOL,
};
use crate::solve::{Solution, StartOutcome};

/// The label of the constant series (the baseline) among the regulators.
pub const BASELINE: &str = "(baseline)";
/// A baseline share above this is flagged as high.
pub const HIGH_BASELINE: f64 = 0.95;
const NOTHING_LEFT: f64 = 1e-13;
/// What the baseline share means (the record's note).
pub const BASELINE_MEANING: &str =
    "prediction = b + (1 - b) * sum(alpha * activity), 0 <= b <= 1: b is the part of \
the site that stays at its reference level; alpha are the kinases' shares of the rest and sum to 1";
/// What α means and its sign (the manifest's `weight_signs`).
pub const WEIGHT_SIGN_ALPHA: &str =
    "share of a site's signal assigned to a kinase: 0 <= alpha <= 1, sum 1 per site; never negative";
/// What β means and its sign (the manifest's `weight_signs`).
pub const WEIGHT_SIGN_BETA: &str = "weight of a kinase's own series (protein or site) in its activity: between the \
configured bounds, sum 1 per kinase. A negative beta is kept: it means the component counts against the kinase's \
activity (it falls when the activity rises). It is a fitted coefficient, not evidence of inhibition, and is never clipped";

/// What a run adds to the record of its inputs.
pub struct RunMeta {
    /// The run's time, `YYYY-MM-DDTHH:MM:SSZ`.
    pub created_utc: String,
    /// The results folder, as recorded.
    pub results_dir: Option<String>,
}

/// Everything a KinOpt run reports, before it is written.
pub struct KinoptReport {
    /// The workbook's sheets, in KinOpt's order.
    pub sheets: Vec<(String, Table)>,
    /// `run_config.json`.
    pub run_config: Value,
    /// The multistart summary (one row per start).
    pub multistart_summary: Table,
    /// `multistart.npz`: every start's parameters.
    pub multistart_npz: Vec<u8>,
    /// Every start's parameters in the reported layout (Alpha Values rows, then Beta Values rows), and its id.
    pub params: Vec<Vec<f64>>,
    /// The start id of each row of `params`.
    pub start_ids: Vec<i64>,
    /// The bundle's labels of the reported parameters ("alpha G P K", "beta K P").
    pub param_labels: Vec<String>,
    /// KinOpt's labels of its fitted vector (KKT Multipliers).
    pub kkt_labels: Vec<String>,
}

/// Where each entry of KinOpt's vector comes from.
#[derive(Clone, Copy)]
enum Slot {
    Theta(usize),
    /// A β = 1 we fix: of regulator j, or of the constant series.
    Fixed(Option<usize>),
}

struct PyLayout {
    slots: Vec<Slot>,
    labels: Vec<String>,
    eq_labels: Vec<String>,
    /// KinOpt's sum constraints: indices into its vector; `ours` the matching group of the geometry, if any.
    groups: Vec<(Vec<usize>, f64)>,
    ours: Vec<Option<usize>>,
    lower: Vec<f64>,
    upper: Vec<f64>,
}

fn py_layout(inputs: &KinoptInputs, fit: &StaticFit) -> PyLayout {
    let l = fit.objective.layer();
    let ne = l.edge_reg.len();
    let (mut slots, mut labels, mut eq_labels, mut groups, mut ours) =
        (vec![], vec![], vec![], vec![], vec![]);
    let (mut lower, mut upper) = (vec![], vec![]);
    for (k, s) in inputs.sites.iter().enumerate() {
        let start = slots.len();
        for e in l.edge_ptr[k]..l.edge_ptr[k + 1] {
            slots.push(Slot::Theta(e));
            labels.push(format!(
                "alpha {} {} {}",
                s.gene_id, s.psite, l.regulators[l.edge_reg[e]]
            ));
        }
        if l.baseline_share {
            slots.push(Slot::Theta(ne + k));
            labels.push(format!("baseline {} {}", s.gene_id, s.psite));
        }
        lower.resize(slots.len(), 0.0);
        upper.resize(slots.len(), 1.0);
        groups.push(((start..slots.len()).collect(), 1.0));
        ours.push(Some(k));
        eq_labels.push(format!("sum alpha {} {}", s.gene_id, s.psite));
    }
    let (lb, ub) = (
        fit.geometry.lower.last().copied(),
        fit.geometry.upper.last().copied(),
    );
    let (lb, ub) = (lb.unwrap_or(-4.0), ub.unwrap_or(4.0));
    // the kinase order: sorted, the constant series among them
    let mut order: Vec<Option<usize>> = (0..l.regulators.len()).map(Some).collect();
    if l.baseline_share {
        let pos = l.regulators.partition_point(|r| r.as_str() < BASELINE);
        order.insert(pos, None);
    }
    let mut multi = l.n_targets();
    for j in order {
        let start = slots.len();
        match j {
            None => {
                slots.push(Slot::Fixed(None));
                labels.push("constant series".into());
                eq_labels.push(format!("sum beta {BASELINE}"));
                ours.push(None);
            }
            Some(j) => {
                let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
                for (c, comp) in (c0..c1).zip(&inputs.kinases[j].components) {
                    slots.push(if c1 - c0 == 1 {
                        Slot::Fixed(Some(j))
                    } else {
                        Slot::Theta(l.beta_ptr[j] + c - c0)
                    });
                    labels.push(format!(
                        "beta {} {}",
                        l.regulators[j],
                        comp.as_deref().unwrap_or("(protein)")
                    ));
                }
                eq_labels.push(format!("sum beta {}", l.regulators[j]));
                if c1 - c0 > 1 {
                    ours.push(Some(multi));
                    multi += 1;
                } else {
                    ours.push(None);
                }
            }
        }
        lower.resize(slots.len(), lb);
        upper.resize(slots.len(), ub);
        groups.push(((start..slots.len()).collect(), 1.0));
    }
    PyLayout {
        slots,
        labels,
        eq_labels,
        groups,
        ours,
        lower,
        upper,
    }
}

impl PyLayout {
    fn x(&self, theta: &[f64]) -> Vec<f64> {
        self.slots
            .iter()
            .map(|s| {
                if let Slot::Theta(i) = s {
                    theta[*i]
                } else {
                    1.0
                }
            })
            .collect()
    }
}

/// The reported α (shares of the rest with a baseline; equal shares when nothing is left) and b, per Alpha Values
/// row, and β per Beta Values row (KinOpt's `split_baseline`).
pub(crate) fn reported(fit: &StaticFit, theta: &[f64]) -> (Vec<f64>, Option<Vec<f64>>, Vec<f64>) {
    let l = fit.objective.layer();
    let ne = l.edge_reg.len();
    let mut alpha = theta[..ne].to_vec();
    let b = l
        .baseline_share
        .then(|| theta[ne..ne + l.n_targets()].to_vec());
    if l.baseline_share {
        for k in 0..l.n_targets() {
            let r = l.edge_ptr[k]..l.edge_ptr[k + 1];
            let total: f64 = theta[r.clone()].iter().sum();
            let n = r.len() as f64;
            for e in r {
                alpha[e] = if total > NOTHING_LEFT {
                    theta[e] / total
                } else {
                    1.0 / n
                };
            }
        }
    }
    let mut beta = Vec::new();
    for j in 0..l.regulators.len() {
        let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
        for c in c0..c1 {
            beta.push(if c1 - c0 == 1 {
                1.0
            } else {
                theta[l.beta_ptr[j] + c - c0]
            });
        }
    }
    (alpha, b, beta)
}

/// KKT in KinOpt's layout: the gradient of the fixed β from `fixed_grad`, λ of their constraints −∂F/∂β.
fn kkt_py(
    fit: &StaticFit,
    py: &PyLayout,
    o: &StartOutcome,
    which: Multipliers<'static>,
) -> (KktDetail, f64) {
    let obj = &fit.objective;
    let mut ws = obj.workspace();
    let mut g = vec![0.0; o.x.len()];
    obj.value_grad(&o.x, &mut g, &mut ws);
    let (each, base) = obj.fixed_grad(&o.x, &mut ws);
    let fixed = |j: Option<usize>| match j {
        Some(j) => each.iter().find(|(r, _)| *r == j).map(|(_, v)| *v).unwrap(),
        None => base.unwrap(),
    };
    let grad: Vec<f64> = py
        .slots
        .iter()
        .map(|s| match s {
            Slot::Theta(i) => g[*i],
            Slot::Fixed(j) => fixed(*j),
        })
        .collect();
    let x = py.x(&o.x);
    let solver: Option<Vec<f64>> = o.multipliers.as_ref().map(|m| {
        py.groups
            .iter()
            .zip(&py.ours)
            .map(|((idx, _), ours)| match ours {
                Some(r) => m[*r],
                None => -grad[idx[0]],
            })
            .collect()
    });
    let gnorm = grad.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let lam = match (which, &solver) {
        (Multipliers::Estimated, _) | (_, None) => Multipliers::Estimated,
        (_, Some(m)) => Multipliers::SolverThenEstimated(m),
    };
    (
        kkt_detail(&grad, &x, &py.groups, &py.lower, &py.upper, lam, gnorm),
        gnorm,
    )
}

fn conditions(d: &KktDetail) -> Table {
    let r = &d.report;
    let source = if r.solver { "solver" } else { "estimated" };
    let vals = [r.stationarity, r.primal, r.dual, r.complementary];
    let tols = [STATIONARITY_TOL, PRIMAL_TOL, DUAL_TOL, COMPLEMENTARY_TOL];
    Table::new()
        .col(
            "condition",
            Col::str([
                "stationarity",
                "primal feasibility",
                "dual feasibility",
                "complementary slackness",
            ]),
        )
        .col("residual", Col::f64(vals))
        .col("tolerance", Col::f64(tols))
        .col(
            "passed",
            Col::bool(vals.iter().zip(tols).map(|(v, t)| *v <= t)),
        )
        .col("source", Col::str([source; 4]))
}

fn conditions_json(d: &KktDetail) -> Value {
    let t = conditions(d);
    let (Some(Col::Str(c)), Some(Col::F64(r)), Some(Col::F64(tol)), Some(Col::Bool(p))) = (
        t.get("condition"),
        t.get("residual"),
        t.get("tolerance"),
        t.get("passed"),
    ) else {
        unreachable!()
    };
    json!((0..4)
        .map(|i| json!({"condition": c[i], "residual": r[i], "tolerance": tol[i], "passed": p[i]}))
        .collect::<Vec<_>>())
}

fn multipliers(d: &KktDetail, py: &PyLayout) -> Table {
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

fn opt(s: &Option<String>) -> Option<String> {
    s.clone()
}

/// Rows of the series sheets: (keys, values per time, Site ID, Gene Symbol).
fn series_sheet(inputs: &KinoptInputs, key0: &str, times: &[f64], rows: &[Vec<f64>]) -> Table {
    let mut t = Table::new()
        .col(
            key0,
            Col::str(inputs.sites.iter().map(|s| s.gene_id.clone())),
        )
        .col(
            "Psite",
            Col::str(inputs.sites.iter().map(|s| s.psite.clone())),
        );
    for (i, tm) in times.iter().enumerate() {
        t.set(&format_time(*tm), Col::f64(rows.iter().map(|r| r[i])));
    }
    t.col(
        "Site ID",
        Col::str(inputs.sites.iter().map(|s| s.site_id.clone())),
    )
    .col(
        "Gene Symbol",
        Col::Str(inputs.sites.iter().map(|s| opt(&s.gene_symbol)).collect()),
    )
}

fn mixed(v: impl Into<Value>) -> Value {
    v.into()
}

pub(crate) fn nan_null(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

/// KinOpt's report of a solved fit: the workbook sheets, run_config.json and the multistart record, in KinOpt's order.
pub fn kinopt_report(
    cfg: &KinoptConfig,
    inputs: &KinoptInputs,
    fit: &StaticFit,
    sol: &Solution,
    meta: &RunMeta,
) -> KinoptReport {
    let obj = &fit.objective;
    let l = obj.layer();
    let (nt, t, tp) = (l.n_targets(), l.t, l.tp);
    let py = py_layout(inputs, fit);
    let best = sol.selected();
    let theta = &best.x;
    let rec = &inputs.record;
    let genes = &rec["genes"];
    let symbol = |id: &str| genes.get(id).and_then(|g| g.as_str()).map(str::to_string);

    // Alpha Values, Beta Values
    let (alpha, b, beta) = reported(fit, theta);
    let mut av = (
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
        vec![],
    );
    let (mut bshare, mut bhigh) = (vec![], vec![]);
    for (k, s) in inputs.sites.iter().enumerate() {
        for e in l.edge_ptr[k]..l.edge_ptr[k + 1] {
            let kin = &l.regulators[l.edge_reg[e]];
            av.0.push(s.gene_id.clone());
            av.1.push(s.psite.clone());
            av.2.push(kin.clone());
            av.3.push(alpha[e]);
            av.4.push(s.site_id.clone());
            av.5.push(s.gene_symbol.clone());
            av.6.push(symbol(kin));
            av.7.push(s.conditional);
            if let Some(b) = &b {
                bshare.push(b[k]);
                bhigh.push(b[k] > HIGH_BASELINE);
            }
        }
    }
    let mut alpha_sheet = Table::new()
        .col("Gene", Col::str(av.0))
        .col("Psite", Col::str(av.1))
        .col("Kinase", Col::str(av.2))
        .col("Alpha", Col::f64(av.3))
        .col("Site ID", Col::str(av.4))
        .col("Gene Symbol", Col::Str(av.5))
        .col("Kinase Symbol", Col::Str(av.6))
        .col("Conditional", Col::bool(av.7));
    if b.is_some() {
        alpha_sheet.set("Baseline Share", Col::f64(bshare));
        alpha_sheet.set("Baseline High", Col::bool(bhigh));
    }
    let mut bv = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let mut q = 0;
    for k in &inputs.kinases {
        for comp in &k.components {
            bv.0.push(k.id.clone());
            bv.1.push(comp.clone());
            bv.2.push(beta[q]);
            bv.3.push(site_id(&k.id, comp.as_deref()));
            bv.4.push(k.symbol.clone());
            bv.5.push(k.status.as_str().to_string());
            q += 1;
        }
    }
    let beta_sheet = Table::new()
        .col("Kinase", Col::str(bv.0))
        .col("Psite", Col::Str(bv.1))
        .col("Beta", Col::f64(bv.2))
        .col("Site ID", Col::Str(bv.3))
        .col("Kinase Symbol", Col::Str(bv.4))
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
    let (ob, rs) = (flat(&observed), flat(&resid));
    let n = ob.len() as f64;
    let sse: f64 = rs.iter().map(|r| r * r).sum();
    let mse = sse / n;
    let mae = rs.iter().map(|r| r.abs()).sum::<f64>() / n;
    let ape: Vec<f64> = rs
        .iter()
        .zip(&ob)
        .filter(|(_, o)| o.abs() >= 1e-12)
        .map(|(r, o)| (r / o).abs())
        .collect();
    let mape = if ape.is_empty() {
        f64::NAN
    } else {
        ape.iter().sum::<f64>() / ape.len() as f64 * 100.0
    };
    let mean = ob.iter().sum::<f64>() / n;
    let ss_tot: f64 = ob.iter().map(|o| (o - mean) * (o - mean)).sum();
    let r2 = if ss_tot <= 1e-12 {
        f64::NAN
    } else {
        1.0 - sse / ss_tot
    };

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
            "Gene",
            Col::str(inputs.sites.iter().map(|s| s.gene_id.clone())),
        )
        .col(
            "Psite",
            Col::str(inputs.sites.iter().map(|s| s.psite.clone())),
        )
        .col(
            "min_prediction",
            Col::f64(
                raw.iter()
                    .map(|r| r.iter().copied().fold(f64::INFINITY, f64::min)),
            ),
        )
        .col("negative_points", Col::i64(negative.clone()))
        .col("negative", Col::bool(negative.iter().map(|c| *c > 0)))
        .col(
            "Site ID",
            Col::str(inputs.sites.iter().map(|s| s.site_id.clone())),
        )
        .col(
            "Gene Symbol",
            Col::Str(inputs.sites.iter().map(|s| opt(&s.gene_symbol)).collect()),
        );

    let terms = obj.terms(theta, &mut ws);
    let mut summary: Vec<(String, Value)> = vec![
        (
            "Success".into(),
            mixed(if best.success { "Success" } else { "Failure" }),
        ),
        ("Message".into(), mixed(best.message.clone())),
        ("Iterations".into(), json!(best.nit)),
        ("Function Evaluations".into(), json!(best.nfev)),
        (
            format!("Objective ({})", cfg.loss_type.as_str()),
            nan_null(best.fun),
        ),
        ("SSE".into(), nan_null(sse)),
        ("MSE".into(), nan_null(mse)),
        ("RMSE".into(), nan_null(mse.sqrt())),
        ("MAE".into(), nan_null(mae)),
        ("MAPE".into(), nan_null(mape)),
        ("R-squared".into(), nan_null(r2)),
        (
            "Prediction transform".into(),
            mixed(cfg.prediction_transform.as_str()),
        ),
        ("Method".into(), mixed("scipy-slsqp")),
        ("Loss version".into(), json!(2)),
        ("Sites with a negative prediction".into(), json!(n_negative)),
    ];
    if let Some(p) = terms.alpha_prior {
        summary.push(("Alpha prior penalty (in the objective)".into(), json!(p)));
    }
    for (label, v) in [
        (
            "Uniform alpha penalty (in the objective)",
            terms.alpha_uniform,
        ),
        (
            "Uniform beta penalty (in the objective)",
            terms.beta_uniform,
        ),
        ("Derivative penalty (in the objective)", terms.derivative),
    ] {
        if let Some(v) = v {
            summary.push((label.into(), json!(v)));
        }
    }
    let summary_sheet = Table::new()
        .col("Metric", Col::str(summary.iter().map(|(m, _)| m.clone())))
        .col(
            "Value",
            Col::Mixed(summary.iter().map(|(_, v)| v.clone()).collect()),
        );

    // KKT of the selected start (solver multipliers, then estimated), and the estimated ones for the record
    let (kkt, gnorm) = kkt_py(fit, &py, best, Multipliers::SolverThenEstimated(&[]));
    let (kkt_est, _) = kkt_py(fit, &py, best, Multipliers::Estimated);

    let dropped = Table::new()
        .col(
            "Kinase",
            Col::str(inputs.dropped_edges.iter().map(|d| d.edge.kinase.clone())),
        )
        .col(
            "Gene",
            Col::str(inputs.dropped_edges.iter().map(|d| d.edge.protein.clone())),
        )
        .col(
            "Psite",
            Col::str(inputs.dropped_edges.iter().map(|d| d.edge.psite.clone())),
        )
        .col(
            "Kinase Has Data",
            Col::bool(inputs.dropped_edges.iter().map(|d| d.edge.kinase_has_data)),
        )
        .col(
            "Site Fitted",
            Col::bool(inputs.dropped_edges.iter().map(|d| d.edge.site_fitted)),
        )
        .col(
            "Remaining Kinases",
            Col::Str(
                inputs
                    .dropped_edges
                    .iter()
                    .map(|d| d.edge.remaining_kinases.clone())
                    .collect(),
            ),
        )
        .col(
            "Site ID",
            Col::Str(
                inputs
                    .dropped_edges
                    .iter()
                    .map(|d| d.site_id.clone())
                    .collect(),
            ),
        )
        .col(
            "Gene Symbol",
            Col::Str(
                inputs
                    .dropped_edges
                    .iter()
                    .map(|d| d.gene_symbol.clone())
                    .collect(),
            ),
        )
        .col(
            "Kinase Symbol",
            Col::Str(
                inputs
                    .dropped_edges
                    .iter()
                    .map(|d| d.kinase_symbol.clone())
                    .collect(),
            ),
        );

    let version = format!("ptmweight {}", env!("CARGO_PKG_VERSION"));
    let metadata = metadata_sheet(cfg, inputs, &version);

    let sheets = vec![
        ("Alpha Values".to_string(), alpha_sheet),
        ("Beta Values".into(), beta_sheet),
        ("Summary".into(), summary_sheet),
        (
            "Observed".into(),
            series_sheet(inputs, "GeneID", &l.times, &observed),
        ),
        (
            "Estimated".into(),
            series_sheet(inputs, "Gene", &l.times, &estimated),
        ),
        (
            "Residuals".into(),
            series_sheet(inputs, "Gene", &l.times, &resid),
        ),
        ("KKT".into(), conditions(&kkt)),
        ("KKT Multipliers".into(), multipliers(&kkt, &py)),
        ("Prediction Check".into(), pred_check),
        ("Dropped Kinase Edges".into(), dropped),
        ("Metadata".into(), metadata),
    ];

    // every start, in start order: KinOpt's seed numbering (base_seed + start), the reported parameters
    let seeds: Vec<i64> = sol
        .outcomes
        .iter()
        .map(|o| (cfg.base_seed + o.start_id as u64) as i64)
        .collect();
    let params: Vec<Vec<f64>> = sol
        .outcomes
        .iter()
        .map(|o| {
            let (a, _, b) = reported(fit, &o.x);
            a.into_iter().chain(b).collect()
        })
        .collect();
    let width = params.first().map_or(0, |p| p.len());
    let mut arrays = vec![("params", npy(&params.concat(), &[params.len(), width]))];
    let shares: Vec<f64>;
    if l.baseline_share {
        let ne = l.edge_reg.len();
        shares = sol
            .outcomes
            .iter()
            .flat_map(|o| o.x[ne..ne + nt].to_vec())
            .collect();
        arrays.push(("baseline_share", npy(&shares, &[sol.outcomes.len(), nt])));
    }
    arrays.push((
        "fun",
        npy(
            &sol.outcomes.iter().map(|o| o.fun).collect::<Vec<_>>(),
            &[sol.outcomes.len()],
        ),
    ));
    arrays.push(("seed", npy_i64(&seeds, &[seeds.len()])));
    arrays.push((
        "start_id",
        npy_i64(
            &sol.outcomes
                .iter()
                .map(|o| o.start_id as i64)
                .collect::<Vec<_>>(),
            &[seeds.len()],
        ),
    ));
    let multistart_npz = npz(&arrays);

    let mut order: Vec<usize> = (0..sol.outcomes.len()).collect();
    order.sort_by(|&a, &b| sol.outcomes[a].fun.total_cmp(&sol.outcomes[b].fun));
    let best_fun = sol
        .outcomes
        .iter()
        .map(|o| o.fun)
        .fold(f64::INFINITY, f64::min);
    let os: Vec<&StartOutcome> = order.iter().map(|&i| &sol.outcomes[i]).collect();
    let multistart_summary = Table::new()
        .col("rank", Col::i64(1..=os.len() as i64))
        .col("start_id", Col::i64(os.iter().map(|o| o.start_id as i64)))
        .col("seed", Col::i64(order.iter().map(|&i| seeds[i])))
        .col("fun", Col::f64(os.iter().map(|o| o.fun)))
        .col(
            "delta_from_best",
            Col::f64(os.iter().map(|o| o.fun - best_fun)),
        )
        .col("success", Col::i64(os.iter().map(|o| o.success as i64)))
        .col(
            "constr_violation",
            Col::f64(os.iter().map(|o| o.constr_violation)),
        )
        .col("runtime_s", Col::f64(os.iter().map(|o| o.runtime_s)))
        .col(
            "param_l2_norm",
            Col::f64(
                os.iter()
                    .map(|o| py.x(&o.x).iter().map(|v| v * v).sum::<f64>().sqrt()),
            ),
        )
        .col("max_residual", Col::f64(os.iter().map(|o| o.max_residual)))
        .col(
            "kkt_stationarity",
            Col::f64(os.iter().map(|o| o.kkt.stationarity)),
        )
        .col(
            "kkt_passed",
            Col::i64(os.iter().map(|o| o.kkt.passed as i64)),
        )
        .col("accepted", Col::i64(os.iter().map(|o| o.accepted as i64)));

    let mut param_labels = Vec::new();
    for (k, s) in inputs.sites.iter().enumerate() {
        for e in l.edge_ptr[k]..l.edge_ptr[k + 1] {
            param_labels.push(format!(
                "alpha {} {} {}",
                s.gene_id, s.psite, l.regulators[l.edge_reg[e]]
            ));
        }
    }
    for k in &inputs.kinases {
        for c in &k.components {
            param_labels.push(match c {
                Some(p) => format!("beta {} {p}", k.id),
                None => format!("beta {}", k.id),
            });
        }
    }

    let run_config = run_config(
        cfg,
        inputs,
        fit,
        sol,
        meta,
        &version,
        &seeds,
        &kkt,
        &kkt_est,
        gnorm,
        &negative,
        b.as_deref(),
    );
    KinoptReport {
        sheets,
        run_config,
        multistart_summary,
        multistart_npz,
        params,
        start_ids: sol.outcomes.iter().map(|o| o.start_id as i64).collect(),
        param_labels,
        kkt_labels: py.labels,
    }
}

/// Smooth mode: append the Alpha(t), Beta(t), Pareto Front and Edge Variation sheets after the Python tool's
/// (spec §6), their identifier columns from the Alpha Values and Beta Values sheets.
pub fn add_smooth_sheets(
    report: &mut KinoptReport,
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
            ew_ids: &["Gene", "Psite", "Kinase"],
            conditional: "Conditional",
            rw: sheet("Beta Values"),
            rw_ids: &["Kinase", "Psite"],
            beta_status: "Status",
        },
    );
    report.sheets.extend(st.sheets);
}

/// A whole run's results into `dir`, as `kinopt.api.run` leaves them: the files of `KinoptReport::write`, with
/// `plots` (feature `plots`) KinOpt's figures, the network exports (spec §5) and, with `bundle` (default),
/// `<dir name>.kinopt.zip`. Returns the export warnings.
pub fn write_results(
    dir: &std::path::Path,
    cfg: &KinoptConfig,
    inputs: &KinoptInputs,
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
    let mut report = kinopt_report(cfg, inputs, fit, sol, &meta);
    if let Some(sf) = smooth {
        add_smooth_sheets(&mut report, fit, sf);
    }
    report.write(dir, &cfg.out_file)?;
    #[cfg(feature = "plots")]
    if cfg.plots {
        emit(opts.progress, ProgressEvent::Stage(Stage::Plots));
        write_plots(
            dir,
            cfg,
            &inputs.layer.times,
            &report,
            &crate::out::plot_formats(opts.png),
        )?;
        if let Some(sf) = smooth {
            write_smooth_plots(
                dir,
                cfg,
                fit,
                sf,
                &inputs.layer.times,
                &report,
                &crate::out::plot_formats(opts.png),
            )?;
        }
    }
    emit(opts.progress, ProgressEvent::Stage(Stage::Exports));
    let run = dir
        .file_name()
        .map_or("kinopt".into(), |n| n.to_string_lossy().to_string());
    let l = fit.objective.layer();
    let signs = vec![1i64; l.edge_reg.len()];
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
        let zip = crate::out::kinopt_bundle::kinopt_bundle(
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
        crate::vfs::write(dir.join(format!("{run}.kinopt.zip")), zip).map_err(|e| e.to_string())?;
    }
    Ok(warnings)
}

/// KinOpt's figures (`plots::kinopt`) into `dir` at their paths. KinOpt's bundle holds no figure.
#[cfg(feature = "plots")]
pub fn write_plots(
    dir: &std::path::Path,
    cfg: &KinoptConfig,
    times: &[f64],
    report: &KinoptReport,
    fmts: &[crate::plots::PlotFormat],
) -> Result<(), String> {
    let sheets = crate::plots::kinopt::Sheets::from_report(report, times)?;
    for (rel, bytes) in crate::plots::kinopt::kinopt_plots(cfg, &sheets, fmts)?.files {
        let p = dir.join(&rel);
        if let Some(parent) = p.parent() {
            crate::vfs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        crate::vfs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

/// The smooth-mode figures (`plots::smooth`) into `dir`, in KinOpt's folder layout; targets are labelled
/// `<gene>_<psite>`, so each target's figure goes to its gene's folder.
#[cfg(feature = "plots")]
pub fn write_smooth_plots(
    dir: &std::path::Path,
    cfg: &KinoptConfig,
    fit: &StaticFit,
    sf: &crate::smooth::fit::SmoothFit,
    times: &[f64],
    report: &KinoptReport,
    fmts: &[crate::plots::PlotFormat],
) -> Result<(), String> {
    let sheets = crate::plots::kinopt::Sheets::from_report(report, times)?;
    let labels: Vec<String> = sheets
        .gene
        .iter()
        .zip(&sheets.psite)
        .map(|(g, p)| format!("{g}_{p}"))
        .collect();
    let data =
        crate::out::smooth::plot_data(sf, fit, labels, sheets.a_kinase.clone(), cfg.plot.top_n);
    let path = crate::plots::kinopt::figure_path(cfg, &sheets);
    crate::out::write_files(
        dir,
        crate::plots::smooth::smooth_plots(&data, &path, fmts)?.files,
    )
}

impl KinoptReport {
    /// The results folder as KinOpt leaves it: the workbook, `run_config.json`, and `General/` with
    /// `multistart_summary.csv` and `multistart_params.npz`.
    pub fn write(&self, dir: &std::path::Path, out_file: &str) -> Result<(), String> {
        let e = |x: std::io::Error| x.to_string();
        crate::vfs::create_dir_all(dir.join("General")).map_err(e)?;
        let sheets: Vec<(&str, &Table)> =
            self.sheets.iter().map(|(n, t)| (n.as_str(), t)).collect();
        crate::vfs::write(dir.join(out_file), crate::out::table::workbook(&sheets)?).map_err(e)?;
        crate::vfs::write(dir.join("run_config.json"), py_json_dumps(&self.run_config))
            .map_err(e)?;
        crate::vfs::write(
            dir.join("General/multistart_summary.csv"),
            self.multistart_summary.csv(),
        )
        .map_err(e)?;
        crate::vfs::write(
            dir.join("General/multistart_params.npz"),
            &self.multistart_npz,
        )
        .map_err(e)
    }
}

fn metadata_sheet(cfg: &KinoptConfig, inputs: &KinoptInputs, version: &str) -> Table {
    let rec = &inputs.record;
    let prov = &rec["network_provenance"];
    let lic = &prov["licences"];
    let kd = &rec["kinase_data"];
    let join = |v: &Value, key: Option<&str>| -> String {
        let items: Vec<String> = v
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|x| key.map_or(x.as_str(), |k| x[k].as_str()))
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default();
        items.join("; ")
    };
    let none = |s: String| if s.is_empty() { "none".to_string() } else { s };
    let mut drives: Vec<&str> = inputs
        .kinases
        .iter()
        .filter(|k| k.status == BetaStatus::DeclaredDrive)
        .map(|k| k.id.as_str())
        .collect();
    drives.sort();
    let mut rows: Vec<(&str, Value)> = vec![
        ("kinopt_version", json!(version)),
        (
            "identifiers",
            json!("ptmweave canonical ids (UniProt accession, ACC-RES-POS-PTM)"),
        ),
        ("time_unit", json!("min")),
        ("input_time_unit", rec["time"]["time_unit"].clone()),
        ("value_type", json!("linear_fc")),
        ("input_value_type", rec["values"]["value_type"].clone()),
        ("baseline", rec["values"]["baseline"].clone()),
        ("network_format", prov["format"].clone()),
        ("network_input_sha256", prov["input_sha256"].clone()),
        ("network_edges_sha256", prov["edges_sha256"].clone()),
        ("network_edges_file", prov["edges_file"].clone()),
        ("network_licences", json!(join(&lic["licences"], None))),
        ("network_non_commercial", lic["non_commercial"].clone()),
        (
            "network_no_redistribution",
            lic["no_redistribution"].clone(),
        ),
        ("kinase_data_fallback", kd["fallback"].clone()),
        (
            "kinases_without_data",
            json!(none(join(&kd["kinases_without_data"], Some("kinase")))),
        ),
        ("declared_drives", json!(none(drives.join("; ")))),
        (
            "sites_that_lost_a_kinase",
            json!(kd["conditional_sites"].as_array().map_or(0, |a| a.len())),
        ),
        ("conditional_weights", kd["conditional_weights"].clone()),
        ("score_used_as_weight", json!(false)),
        ("alpha_sign", json!(WEIGHT_SIGN_ALPHA)),
        ("beta_sign", json!(WEIGHT_SIGN_BETA)),
        (
            "baseline_share",
            json!(if cfg.baseline_share {
                BASELINE_MEANING
            } else {
                "not fitted"
            }),
        ),
        (
            "alpha_prior",
            json!(match (&inputs.alpha_prior, cfg.alpha_prior_strength) {
                (Some(_), Some(s)) => format!(
                    "ptmlink probability, strength {}",
                    crate::inputs::kinopt::fmt_g(s)
                ),
                _ => "none".into(),
            }),
        ),
    ];
    if inputs.alpha_prior.is_some() {
        rows.push((
            "alpha_prior_licences",
            json!(join(&rec["alpha_prior"]["licences"]["licences"], None)),
        ));
    }
    Table::new()
        .col("key", Col::str(rows.iter().map(|(k, _)| k.to_string())))
        .col(
            "value",
            Col::Mixed(rows.into_iter().map(|(_, v)| v).collect()),
        )
}

/// `RunConfig.to_dict()` as the study run records it.
pub fn config_record(
    cfg: &KinoptConfig,
    inputs: &KinoptInputs,
    results_dir: Option<&str>,
) -> Value {
    let p = |x: &Option<std::path::PathBuf>| x.as_ref().map(|p| p.display().to_string());
    json!({
        "input1": p(&inputs.paths.0), "network": inputs.paths.1.display().to_string(), "ids": p(&inputs.paths.2),
        "results_dir": results_dir, "time_unit": "min", "value_type": "linear_fc", "baseline": Value::Null,
        "time_points": inputs.layer.times, "method": "scipy-slsqp", "n_starts": cfg.n_starts,
        "jitter_scale": cfg.jitter_scale, "start_seed": cfg.start_seed, "base_seed": cfg.base_seed,
        "loss_type": cfg.loss_type.as_str(), "loss_version": 2, "lower_bound": cfg.lower_bound,
        "upper_bound": cfg.upper_bound, "scaling_method": cfg.scaling_method, "split_point": cfg.split_point,
        "segment_points": cfg.segment_points, "prediction_transform": cfg.prediction_transform.as_str(),
        "out_file": cfg.out_file, "n_jobs": cfg.n_jobs, "init_strategy": cfg.init_strategy.as_str(),
        "plots": cfg.plots, "fit_analysis": cfg.fit_analysis, "report": cfg.report,
        "copy_to_ode_data_dir": p(&cfg.copy_to_ode_data_dir), "bundle": cfg.bundle, "alpha_prior": p(&cfg.alpha_prior),
        "alpha_prior_strength": cfg.alpha_prior_strength, "kinase_data_fallback": cfg.kinase_data_fallback,
        "control_protein": cfg.control_protein, "baseline_share": cfg.baseline_share,
        "alpha_uniform_strength": cfg.alpha_uniform_strength, "beta_uniform_strength": cfg.beta_uniform_strength,
        "derivative_strength": cfg.derivative_strength,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_config(
    cfg: &KinoptConfig,
    inputs: &KinoptInputs,
    fit: &StaticFit,
    sol: &Solution,
    meta: &RunMeta,
    version: &str,
    seeds: &[i64],
    kkt: &KktDetail,
    kkt_est: &KktDetail,
    gnorm: f64,
    negative: &[i64],
    b: Option<&[f64]>,
) -> Value {
    let obj = &fit.objective;
    let mut m = Map::new();
    m.insert("kinopt_version".into(), json!(version));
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
    m.insert("seeds".into(), json!(seeds));
    m.insert("selected_start".into(), json!(sol.selected().start_id));
    // KinOpt's order: inputs, the record of the inputs, study, genes, then the fit's own records
    let rec = &inputs.record;
    m.insert("inputs".into(), rec["inputs"].clone());
    const LATER: [&str; 5] = ["inputs", "study", "genes", "alpha_prior", "control_protein"];
    if let Value::Object(r) = rec {
        for (k, v) in r.iter().filter(|(k, _)| !LATER.contains(&k.as_str())) {
            m.insert(k.clone(), v.clone());
        }
    }
    if let Some(st) = rec.get("study") {
        m.insert("study".into(), st.clone());
    }
    m.insert("genes".into(), rec["genes"].clone());
    let loss = cfg.loss_type.as_str();
    let formula = match loss {
        "base" => "sum(d^2) / n",
        "softl1" => "sum(2 (sqrt(1 + d^2 / 2) - 1)) / n",
        "cauchy" => "sum(log(1 + d^2 / 2)) / n",
        "arctan" => "sum(arctan(d^2)) / n",
        _ => "sum(w_t d^2) / (n sum_t w_t var_t)",
    };
    let mut lr = json!({"type": loss, "version": 2, "formula": formula,
        "comparable": "objective values only with the same type and version"});
    if loss == "weighted" {
        lr["time_weights"] =
            json!("w_t = 1 / (var_t + 1e-8), var_t the variance over the sites at time t");
    }
    let (n_alpha_uniform, n_kinases, slope_variance) = obj.penalty_counts();
    if cfg.alpha_uniform_strength.is_some()
        || cfg.beta_uniform_strength.is_some()
        || cfg.derivative_strength.is_some()
    {
        let n_sites = obj.layer().n_targets();
        let mut p = json!({"scale": obj.penalty_scale(),
            "scale_rule": "1 for the weighted loss; otherwise the mean over the sites of the variance over time of the observed series",
            "alpha_uniform": null, "beta_uniform": null, "derivative": null});
        if let Some(s) = cfg.alpha_uniform_strength {
            p["alpha_uniform"] = json!({"strength": s, "values": n_alpha_uniform,
                "formula": "strength * scale * sum((alpha - 1/|N(i)|)^2) / n_sites", "n_sites": n_sites});
        }
        if let Some(s) = cfg.beta_uniform_strength {
            p["beta_uniform"] = json!({"strength": s, "kinases": n_kinases,
                "formula": "strength * scale * sum((beta - 1/|S(k)|)^2) / kinases, over the kinases with several series"});
        }
        if let Some(s) = cfg.derivative_strength {
            p["derivative"] = json!({"strength": s, "slope_variance": slope_variance,
                "formula": "strength * scale * mean((observed slope - predicted slope)^2) / slope_variance; slopes between successive times, time as a fraction of the time span"});
        }
        lr["penalties"] = p;
        lr["comparable"] = json!("objective values only with the same type, version and penalties");
    }
    m.insert("loss".into(), lr);
    let high: Vec<String> = b
        .map(|b| {
            inputs
                .sites
                .iter()
                .zip(b)
                .filter(|(_, v)| **v > HIGH_BASELINE)
                .map(|(s, _)| s.site_id.clone())
                .collect()
        })
        .unwrap_or_default();
    m.insert(
        "baseline_share".into(),
        if b.is_some() {
            json!({"fitted": true, "meaning": BASELINE_MEANING, "high_above": HIGH_BASELINE, "high_sites": high})
        } else {
            json!({"fitted": false})
        },
    );
    m.insert("control_protein".into(), json!(inputs.control_protein));
    m.insert(
        "weight_signs".into(),
        json!({"alpha": WEIGHT_SIGN_ALPHA, "beta": WEIGHT_SIGN_BETA}),
    );
    let prior = match (&inputs.alpha_prior, &inputs.record["alpha_prior"]) {
        (Some(mean), Value::Object(r)) => {
            let mut r = r.clone();
            r.insert(
                "means".into(),
                json!(mean.iter().map(|v| nan_null(*v)).collect::<Vec<_>>()),
            );
            Value::Object(r)
        }
        _ => Value::Null,
    };
    m.insert("alpha_prior".into(), prior);
    m.insert(
        "negative_predictions".into(),
        json!({"sites": negative.iter().filter(|c| **c > 0).count(), "time_points": negative.iter().sum::<i64>()}),
    );
    let src = |d: &KktDetail| {
        if d.report.solver {
            "solver"
        } else {
            "estimated"
        }
    };
    m.insert(
        "kkt".into(),
        json!({"source": src(kkt), "passed": kkt.report.passed, "conditions": conditions_json(kkt),
            "gradient_inf_norm": gnorm,
            "estimated_multipliers": {"source": src(kkt_est), "passed": kkt_est.report.passed,
                "conditions": conditions_json(kkt_est)}}),
    );
    Value::Object(m)
}
