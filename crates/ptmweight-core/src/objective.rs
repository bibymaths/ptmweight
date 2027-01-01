//! The static objective and its analytic gradient (spec §3, §3.1), from the kernels of spec §7.
//!
//! kinopt: `kinopt/local/objfn/{minfn,penalties}.py`; tfopt: `tfopt/local/objfn/{minfn,penalties}.py`. The terms,
//! their normalisers and their scales are the sources'. A regulator with one component has β = 1 (not in θ); TFOpt's
//! L1/L2 term on β still counts it (and the baseline's β with `baseline_share`), as a constant.
use crate::config::{KinoptLoss, TfoptLoss, Transform};
use crate::kernels::{ops, Kernel, Rho};
use crate::problem::Layer;

/// The loss of a preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LossKind {
    /// KinOpt's loss (`loss_type`).
    Kinopt(KinoptLoss),
    /// TFOpt's loss (`loss_type`, 0..6).
    Tfopt(TfoptLoss),
}

/// What the objective needs besides the layer.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectiveSettings {
    /// The preset's loss.
    pub loss: LossKind,
    /// The output transform g.
    pub transform: Transform,
    /// Strength of the penalty towards uniform α; None: off.
    pub alpha_uniform: Option<f64>,
    /// Strength of the penalty towards uniform β; None: off.
    pub beta_uniform: Option<f64>,
    /// Strength of the derivative penalty; None: off.
    pub derivative: Option<f64>,
    /// kinopt only: (strength, prior mean per edge, NaN where none).
    pub alpha_prior: Option<(f64, Vec<f64>)>,
}

/// `MIN_WEIGHTED_VARIANCE` (kinopt) and `MIN_SLOPE_VARIANCE` (both).
const MIN_WEIGHTED_VARIANCE: f64 = 1e-12;
const MIN_SLOPE_VARIANCE: f64 = 1e-12;
/// TFOpt's λ₁ = λ₂ of losses 5 and 6.
const TF_LAMBDA: f64 = 1e-6;

#[derive(Debug, Clone)]
struct Derivative {
    strength: f64,
    dtau: Vec<f64>,
    /// observed slopes, n_targets × (T − 1)
    slopes: Vec<f64>,
    variance: f64,
}

/// An objective, fixed for one fit.
#[derive(Debug, Clone)]
pub struct Objective {
    layer: Layer,
    settings: ObjectiveSettings,
    rho: Rho,
    /// time weights wₜ, 0 on padding
    w: Vec<f64>,
    inv_c: f64,
    /// penalty scale s
    scale: f64,
    /// per edge: (target share of the uniform α term, whether it is in the term)
    alpha_target: Vec<Option<f64>>,
    n_multi: usize,
    derivative: Option<Derivative>,
    /// TFOpt: (λ₁, λ₂) of the β regularisation, and its constant from the fixed β = 1
    tf_reg: Option<(f64, f64, f64)>,
    kernel: Kernel,
}

/// The value of each penalty term in the objective (None: not set).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Terms {
    /// The uniform-α penalty.
    pub alpha_uniform: Option<f64>,
    /// The uniform-β penalty.
    pub beta_uniform: Option<f64>,
    /// The derivative penalty.
    pub derivative: Option<f64>,
    /// KinOpt's α prior penalty.
    pub alpha_prior: Option<f64>,
    /// TFOpt's regularisation of β (with its constant).
    pub tf_reg: Option<f64>,
}

/// Scratch space for one evaluation; one per thread.
#[derive(Debug, Clone)]
pub struct Workspace {
    pub(crate) terms: Terms,
    pub(crate) beta: Vec<f64>,
    pub(crate) a: Vec<f64>,
    pub(crate) z: Vec<f64>,
    pub(crate) yhat: Vec<f64>,
    pub(crate) gp: Vec<f64>,
    pub(crate) q: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) u: Vec<f64>,
    pub(crate) rows: Vec<f64>,
    pub(crate) g_comp: Vec<f64>,
}

fn pvar(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / n
}

impl Objective {
    /// The objective of a layer: the loss's normaliser, time weights and penalty scale computed from the data; refused where the Python tool refuses (e.g. the `weighted` loss with Σₜ wₜ varₜ ≤ 1e-12).
    pub fn new(layer: Layer, settings: ObjectiveSettings) -> Result<Self, String> {
        let (nt, t, tp) = (layer.n_targets(), layer.t, layer.tp);
        let obs = |k: usize| &layer.y[k * tp..k * tp + t];
        let time_scale = (0..nt).map(|k| pvar(obs(k))).sum::<f64>() / nt as f64;
        let mut w = vec![0.0; tp];
        w[..t].iter_mut().for_each(|v| *v = 1.0);
        let (rho, inv_c, scale) = match settings.loss {
            LossKind::Kinopt(l) => {
                let rho = match l {
                    KinoptLoss::Base | KinoptLoss::Weighted => Rho::Square,
                    KinoptLoss::Softl1 => Rho::SoftL1Half,
                    KinoptLoss::Cauchy => Rho::CauchyHalf,
                    KinoptLoss::Arctan => Rho::Arctan,
                };
                if l == KinoptLoss::Weighted {
                    let var_t: Vec<f64> = (0..t)
                        .map(|i| pvar(&(0..nt).map(|k| obs(k)[i]).collect::<Vec<_>>()))
                        .collect();
                    let mut explained = 0.0;
                    for i in 0..t {
                        w[i] = 1.0 / (var_t[i] + 1e-8);
                        explained += w[i] * var_t[i];
                    }
                    if explained.is_nan() || explained <= MIN_WEIGHTED_VARIANCE {
                        return Err("the weighted loss needs sites that differ: all fitted sites have the same value at \
                                    every time point (or there is only one site). Use loss_type = \"base\""
                            .into());
                    }
                    (rho, 1.0 / (explained * nt as f64), 1.0)
                } else {
                    (rho, 1.0 / nt as f64, time_scale)
                }
            }
            LossKind::Tfopt(l) => {
                let rho = match l {
                    TfoptLoss::Mae => Rho::Abs,
                    TfoptLoss::SoftL1 => Rho::SoftL1,
                    TfoptLoss::Cauchy => Rho::Cauchy,
                    TfoptLoss::Arctan => Rho::Arctan,
                    _ => Rho::Square,
                };
                (rho, 1.0 / (nt * t) as f64, time_scale)
            }
        };
        let tf_reg = match settings.loss {
            LossKind::Tfopt(l @ (TfoptLoss::ElasticNet | TfoptLoss::Tikhonov)) => {
                let n_fixed = (0..layer.regulators.len())
                    .filter(|&j| layer.comp_ptr[j + 1] - layer.comp_ptr[j] == 1)
                    .count()
                    + layer.baseline_share as usize;
                let (l1, l2) = if l == TfoptLoss::ElasticNet {
                    (TF_LAMBDA, TF_LAMBDA)
                } else {
                    (0.0, TF_LAMBDA)
                };
                Some((l1, l2, n_fixed as f64 * (l1 + l2)))
            }
            _ => None,
        };
        let n_edges = layer.edge_reg.len();
        let prior = settings.alpha_prior.as_ref().map(|(_, m)| m);
        if prior.is_some_and(|m| m.len() != n_edges) {
            return Err(format!(
                "alpha prior has {} values for {n_edges} edges",
                prior.unwrap().len()
            ));
        }
        let mut alpha_target = vec![None; n_edges];
        if settings.alpha_uniform.is_some() {
            for k in 0..nt {
                let (e0, e1) = (layer.edge_ptr[k], layer.edge_ptr[k + 1]);
                for e in e0..e1 {
                    if prior.is_none_or(|m| !m[e].is_finite()) {
                        alpha_target[e] = Some(1.0 / (e1 - e0) as f64);
                    }
                }
            }
        }
        let n_multi = (0..layer.regulators.len())
            .filter(|&j| layer.comp_ptr[j + 1] - layer.comp_ptr[j] > 1)
            .count();
        let derivative = match settings.derivative {
            None => None,
            Some(strength) => {
                let kin = matches!(settings.loss, LossKind::Kinopt(_));
                if !kin && t < 3 {
                    return Err("derivative_strength needs at least three RNA time points".into());
                }
                let times = &layer.times;
                let tau: Vec<f64> = times
                    .iter()
                    .map(|x| (x - times[0]) / (times[t - 1] - times[0]))
                    .collect();
                let dtau: Vec<f64> = tau.windows(2).map(|p| p[1] - p[0]).collect();
                let mut slopes = Vec::with_capacity(nt * (t - 1));
                let mut variance = 0.0;
                for k in 0..nt {
                    let row: Vec<f64> = (0..t - 1)
                        .map(|i| (obs(k)[i + 1] - obs(k)[i]) / dtau[i])
                        .collect();
                    variance += if row.is_empty() { 0.0 } else { pvar(&row) };
                    slopes.extend(row);
                }
                variance /= nt as f64;
                if variance.is_nan() || variance <= MIN_SLOPE_VARIANCE {
                    return Err(if kin {
                        "derivative_strength needs observed slopes that change over time (at least three time points, \
                         and sites that do not change at a constant rate)"
                    } else {
                        "derivative_strength needs observed slopes that change over time (targets that do not change \
                         at a constant rate)"
                    }
                    .into());
                }
                Some(Derivative {
                    strength,
                    dtau,
                    slopes,
                    variance,
                })
            }
        };
        Ok(Self {
            layer,
            settings,
            rho,
            w,
            inv_c,
            scale,
            alpha_target,
            n_multi,
            derivative,
            tf_reg,
            kernel: Kernel::auto(),
        })
    }

    /// The same objective on another kernel (bit-identical results, spec §7).
    pub fn with_kernel(mut self, kernel: Kernel) -> Self {
        self.kernel = kernel;
        self
    }

    /// The kernel the objective runs on.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// The layer.
    pub fn layer(&self) -> &Layer {
        &self.layer
    }

    /// The settings.
    pub fn settings(&self) -> &ObjectiveSettings {
        &self.settings
    }

    /// The weight s·λ₁ of TFOpt's L1 term on β (loss 5), 0 otherwise.
    pub(crate) fn l1_weight(&self) -> f64 {
        self.tf_reg.map_or(0.0, |(l1, _, _)| self.scale * l1)
    }

    /// The time weights w and 1/C of the data term inv_c·Σ wₜ ρ(y − ŷ) (the Gauss–Newton diagonal of the projected
    /// Newton preconditioner, spec §6).
    pub(crate) fn data_weights(&self) -> (&[f64], f64) {
        (&self.w, self.inv_c)
    }

    /// The per-point loss ρ of the data term.
    pub(crate) fn rho(&self) -> Rho {
        self.rho
    }

    pub(crate) fn has_tf_reg(&self) -> bool {
        self.tf_reg.is_some()
    }

    /// The penalty scale s (1 for kinopt's weighted loss; otherwise the mean variance over time of the observed).
    pub fn penalty_scale(&self) -> f64 {
        self.scale
    }

    /// A workspace sized for this objective (one per thread).
    pub fn workspace(&self) -> Workspace {
        let l = &self.layer;
        let (nt, nr, nc, tp) = (
            l.n_targets(),
            l.regulators.len(),
            l.component_names.len(),
            l.tp,
        );
        Workspace {
            terms: Terms::default(),
            beta: vec![0.0; nc],
            a: vec![0.0; nr * tp],
            z: vec![0.0; nt * tp],
            yhat: vec![0.0; nt * tp],
            gp: vec![0.0; nt * tp],
            q: vec![0.0; nt * tp],
            r: vec![0.0; nt * tp],
            u: vec![0.0; nr * tp],
            rows: vec![0.0; nt],
            g_comp: vec![0.0; nc],
        }
    }

    fn forward(&self, theta: &[f64], ws: &mut Workspace, with_gp: bool) {
        let l = &self.layer;
        for j in 0..l.regulators.len() {
            let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
            if c1 - c0 == 1 {
                ws.beta[c0] = 1.0;
            } else {
                ws.beta[c0..c1].copy_from_slice(&theta[l.beta_ptr[j]..l.beta_ptr[j + 1]]);
            }
        }
        let n_edges = l.edge_reg.len();
        let b = l
            .baseline_share
            .then(|| &theta[n_edges..n_edges + l.n_targets()]);
        ops::act(self.kernel, &l.x, &l.comp_ptr, &ws.beta, l.tp, &mut ws.a);
        ops::pred(
            self.kernel,
            &ws.a,
            &l.edge_ptr,
            &l.edge_reg,
            &theta[..n_edges],
            b,
            l.tp,
            &mut ws.z,
        );
        ops::transform(
            self.kernel,
            &ws.z,
            self.settings.transform,
            &mut ws.yhat,
            with_gp.then_some(&mut ws.gp[..]),
        );
    }

    /// ∂F/∂β at the β = 1 that the Python tools carry as parameters and we fix: per single-component regulator
    /// (its index), and the baseline's (a regulator with the constant series 1 whose β scales every b).
    pub fn fixed_grad(
        &self,
        theta: &[f64],
        ws: &mut Workspace,
    ) -> (Vec<(usize, f64)>, Option<f64>) {
        let l = &self.layer;
        let mut g = vec![0.0; theta.len()];
        self.value_grad(theta, &mut g, ws);
        let pen = self
            .tf_reg
            .map_or(0.0, |(l1, l2, _)| self.scale * (l1 + 2.0 * l2));
        let each = (0..l.regulators.len())
            .filter(|&j| l.comp_ptr[j + 1] - l.comp_ptr[j] == 1)
            .map(|j| (j, ws.g_comp[l.comp_ptr[j]] + pen))
            .collect();
        let base = l.baseline_share.then(|| {
            let n_edges = l.edge_reg.len();
            let mut gb = 0.0;
            for k in 0..l.n_targets() {
                gb += theta[n_edges + k] * ws.r[k * l.tp..(k + 1) * l.tp].iter().sum::<f64>();
            }
            gb + pen
        });
        (each, base)
    }

    /// max |∂F/∂β| over the fixed β of `fixed_grad`: part of ‖∇f‖∞ in the Python tools' KKT scale.
    pub fn fixed_grad_inf(&self, theta: &[f64], ws: &mut Workspace) -> f64 {
        let (each, base) = self.fixed_grad(theta, ws);
        each.iter()
            .map(|(_, g)| g.abs())
            .chain(base.map(f64::abs))
            .fold(0.0, f64::max)
    }

    /// What the penalty records hold: the α the uniform-α penalty covers, the regulators with several components,
    /// and the variance of the observed slopes (with the derivative penalty).
    pub fn penalty_counts(&self) -> (usize, usize, Option<f64>) {
        (
            self.alpha_target.iter().filter(|t| t.is_some()).count(),
            self.n_multi,
            self.derivative.as_ref().map(|d| d.variance),
        )
    }

    /// The value of each penalty term at θ.
    pub fn terms(&self, theta: &[f64], ws: &mut Workspace) -> Terms {
        self.value(theta, ws);
        ws.terms
    }

    /// The prediction ŷ (n_targets × tp, padding included) at θ.
    pub fn prediction<'w>(&self, theta: &[f64], ws: &'w mut Workspace) -> &'w [f64] {
        self.forward(theta, ws, false);
        &ws.yhat
    }

    /// z = b + Σ α A before the prediction transform (KinOpt's Prediction Check).
    pub fn prediction_untransformed<'w>(&self, theta: &[f64], ws: &'w mut Workspace) -> &'w [f64] {
        self.forward(theta, ws, false);
        &ws.z
    }

    /// The objective at θ.
    pub fn value(&self, theta: &[f64], ws: &mut Workspace) -> f64 {
        self.eval(theta, None, ws)
    }

    /// F(θ) and ∇F(θ) into `grad`.
    pub fn value_grad(&self, theta: &[f64], grad: &mut [f64], ws: &mut Workspace) -> f64 {
        self.eval(theta, Some(grad), ws)
    }

    fn eval(&self, theta: &[f64], mut grad: Option<&mut [f64]>, ws: &mut Workspace) -> f64 {
        let l = &self.layer;
        let tp = l.tp;
        let n_edges = l.edge_reg.len();
        let want_grad = grad.is_some();
        self.forward(theta, ws, want_grad);
        ws.terms = Terms::default();
        let mut f = self.fit_on_yhat(ws, want_grad);
        if let Some(g) = grad.as_deref_mut() {
            g.iter_mut().for_each(|v| *v = 0.0);
            let (ga, gb) = g[..l.n_alpha()].split_at_mut(n_edges);
            ops::back_alpha(
                self.kernel,
                &ws.r,
                &ws.a,
                &l.edge_ptr,
                &l.edge_reg,
                tp,
                ga,
                l.baseline_share.then_some(gb),
            );
            ops::back_u(
                self.kernel,
                &ws.r,
                &theta[..n_edges],
                &l.edge_ptr,
                &l.edge_reg,
                tp,
                &mut ws.u,
            );
            ops::back_beta(self.kernel, &ws.u, &l.x, &l.comp_ptr, tp, &mut ws.g_comp);
            for j in 0..l.regulators.len() {
                let (c0, c1) = (l.comp_ptr[j], l.comp_ptr[j + 1]);
                if c1 - c0 > 1 {
                    g[l.beta_ptr[j]..l.beta_ptr[j + 1]].copy_from_slice(&ws.g_comp[c0..c1]);
                }
            }
        }
        let p = self.penalties(theta, grad, 1.0, false);
        for v in [p.tf_reg, p.alpha_prior, p.alpha_uniform, p.beta_uniform]
            .into_iter()
            .flatten()
        {
            f += v;
        }
        ws.terms = Terms {
            derivative: ws.terms.derivative,
            ..p
        };
        f
    }

    /// The data term and the derivative penalty from ŷ (after `forward`); with `want_grad`, also r = ∂F/∂z into
    /// `ws.r` (needs g′ in `ws.gp`). Sets `ws.terms.derivative`.
    pub(crate) fn fit_on_yhat(&self, ws: &mut Workspace, want_grad: bool) -> f64 {
        let l = &self.layer;
        let (nt, t, tp) = (l.n_targets(), l.t, l.tp);
        let q = want_grad.then_some(&mut ws.q[..]);
        ops::resid(
            self.kernel,
            &l.y,
            &ws.yhat,
            &self.w,
            self.rho,
            self.inv_c,
            tp,
            &mut ws.rows,
            q,
        );
        let mut f = ws.rows.iter().sum::<f64>() * self.inv_c;
        // derivative penalty: on ŷ, so it joins q before the chain rule through g
        if let Some(d) = &self.derivative {
            let c = d.strength * self.scale / ((nt * (t - 1)) as f64 * d.variance);
            let mut acc = 0.0;
            for k in 0..nt {
                let y = &ws.yhat[k * tp..k * tp + t];
                for i in 0..t - 1 {
                    let e = d.slopes[k * (t - 1) + i] - (y[i + 1] - y[i]) / d.dtau[i];
                    acc += e * e;
                    if want_grad {
                        let gq = 2.0 * c * e / d.dtau[i];
                        ws.q[k * tp + i + 1] -= gq;
                        ws.q[k * tp + i] += gq;
                    }
                }
            }
            f += acc * c;
            ws.terms.derivative = Some(acc * c);
        }
        if want_grad {
            for i in 0..ws.r.len() {
                ws.r[i] = ws.q[i] * ws.gp[i];
            }
        }
        f
    }

    /// R116: dq = (∂²F/∂ŷ²)·dŷ for the data term and the derivative penalty at ŷ (the derivative of `fit_on_yhat`'s
    /// q along dŷ; q = −w ρ′(y − ŷ)/C, so dq = w ρ″(y − ŷ) dŷ/C; the derivative penalty is quadratic in ŷ).
    pub(crate) fn fit_hess_on_yhat(&self, yhat: &[f64], dyhat: &[f64], dq: &mut [f64]) {
        let l = &self.layer;
        let (nt, t, tp) = (l.n_targets(), l.t, l.tp);
        for k in 0..nt {
            for i in 0..tp {
                let j = k * tp + i;
                dq[j] = self.w[i] * self.rho.second(l.y[j] - yhat[j]) * dyhat[j] * self.inv_c;
            }
        }
        if let Some(d) = &self.derivative {
            let c = d.strength * self.scale / ((nt * (t - 1)) as f64 * d.variance);
            for k in 0..nt {
                let y = &dyhat[k * tp..k * tp + t];
                for i in 0..t - 1 {
                    let e = -((y[i + 1] - y[i]) / d.dtau[i]);
                    let gq = 2.0 * c * e / d.dtau[i];
                    dq[k * tp + i + 1] -= gq;
                    dq[k * tp + i] += gq;
                }
            }
        }
    }

    /// Spec §6 S3: the difference of the data term and the derivative penalty for ŷ → ŷ + Δŷ, from per-term
    /// differences (`ops::resid_delta`; the derivative penalty's e² by Δe(2e + Δe)), never forming F.
    pub(crate) fn fit_delta(&self, yhat: &[f64], dyhat: &[f64], rows: &mut [f64]) -> f64 {
        let l = &self.layer;
        let (nt, t, tp) = (l.n_targets(), l.t, l.tp);
        ops::resid_delta(self.kernel, &l.y, yhat, dyhat, &self.w, self.rho, tp, rows);
        let mut f = rows.iter().sum::<f64>() * self.inv_c;
        if let Some(d) = &self.derivative {
            let c = d.strength * self.scale / ((nt * (t - 1)) as f64 * d.variance);
            let mut acc = 0.0;
            for k in 0..nt {
                let (y, e) = (&yhat[k * tp..k * tp + t], &dyhat[k * tp..k * tp + t]);
                for i in 0..t - 1 {
                    let r = d.slopes[k * (t - 1) + i] - (y[i + 1] - y[i]) / d.dtau[i];
                    let dr = -((e[i + 1] - e[i]) / d.dtau[i]);
                    acc += dr * (2.0 * r + dr);
                }
            }
            f += acc * c;
        }
        f
    }

    /// Spec §6 S3: the difference of the penalties for θ → θ + d: the quadratic terms by Δ(2x + Δ) (x the offset
    /// from the term's centre), TFOpt's |β| by sign(β)·Δβ where β and β + Δβ share a sign (else |β′| − |β|).
    pub(crate) fn penalties_delta(&self, theta: &[f64], d: &[f64]) -> f64 {
        let l = &self.layer;
        let nt = l.n_targets();
        let sq = |x: f64, dx: f64| dx * (2.0 * x + dx);
        let mut out = 0.0;
        if let Some((l1, l2, _)) = self.tf_reg {
            let (mut s1, mut s2) = (0.0, 0.0);
            for (&b, &db) in theta[l.n_alpha()..].iter().zip(&d[l.n_alpha()..]) {
                let b1 = b + db;
                s1 += if (b >= 0.0) == (b1 >= 0.0) {
                    if b >= 0.0 {
                        db
                    } else {
                        -db
                    }
                } else {
                    b1.abs() - b.abs()
                };
                s2 += sq(b, db);
            }
            out += self.scale * (l1 * s1 + l2 * s2);
        }
        if let Some((strength, mean)) = &self.settings.alpha_prior {
            let c = strength / nt as f64;
            let acc: f64 = mean
                .iter()
                .enumerate()
                .filter(|(_, m)| m.is_finite())
                .map(|(e, m)| sq(theta[e] - m, d[e]))
                .sum();
            out += c * acc;
        }
        if let Some(lam) = self.settings.alpha_uniform {
            let c = lam * self.scale / nt as f64;
            let acc: f64 = self
                .alpha_target
                .iter()
                .enumerate()
                .filter_map(|(e, tgt)| tgt.map(|tgt| sq(theta[e] - tgt, d[e])))
                .sum();
            out += c * acc;
        }
        if let Some(lam) = self.settings.beta_uniform {
            let c = lam * self.scale / self.n_multi.max(1) as f64;
            let mut acc = 0.0;
            for j in 0..l.regulators.len() {
                let (p0, p1) = (l.beta_ptr[j], l.beta_ptr[j + 1]);
                for p in p0..p1 {
                    acc += sq(theta[p] - 1.0 / (p1 - p0) as f64, d[p]);
                }
            }
            out += c * acc;
        }
        out
    }

    /// The penalties on θ (our static layout), in closed form; each gradient entry is scaled by `gscale` and added
    /// to `grad`. With `no_l1_grad`, TFOpt's L1 term on β is left out of the gradient (the proximal step of the
    /// smooth mode takes it); its value is always counted.
    pub(crate) fn penalties(
        &self,
        theta: &[f64],
        mut grad: Option<&mut [f64]>,
        gscale: f64,
        no_l1_grad: bool,
    ) -> Terms {
        let l = &self.layer;
        let nt = l.n_targets();
        let mut out = Terms::default();
        if let Some((l1, l2, constant)) = self.tf_reg {
            let (mut s1, mut s2) = (0.0, 0.0);
            for (i, &b) in theta[l.n_alpha()..].iter().enumerate() {
                s1 += b.abs();
                s2 += b * b;
                if let Some(g) = grad.as_deref_mut() {
                    let g1 = if no_l1_grad {
                        0.0
                    } else {
                        l1 * if b >= 0.0 { 1.0 } else { -1.0 }
                    };
                    g[l.n_alpha() + i] += gscale * (self.scale * (g1 + 2.0 * l2 * b));
                }
            }
            out.tf_reg = Some(self.scale * (l1 * s1 + l2 * s2 + constant));
        }
        if let Some((strength, mean)) = &self.settings.alpha_prior {
            let c = strength / nt as f64;
            let mut acc = 0.0;
            for (e, m) in mean.iter().enumerate().filter(|(_, m)| m.is_finite()) {
                let d = theta[e] - m;
                acc += d * d;
                if let Some(g) = grad.as_deref_mut() {
                    g[e] += gscale * (2.0 * c * d);
                }
            }
            out.alpha_prior = Some(c * acc);
        }
        if let Some(lam) = self.settings.alpha_uniform {
            let c = lam * self.scale / nt as f64;
            let mut acc = 0.0;
            for (e, tgt) in self.alpha_target.iter().enumerate() {
                if let Some(tgt) = tgt {
                    let d = theta[e] - tgt;
                    acc += d * d;
                    if let Some(g) = grad.as_deref_mut() {
                        g[e] += gscale * (2.0 * c * d);
                    }
                }
            }
            out.alpha_uniform = Some(c * acc);
        }
        if let Some(lam) = self.settings.beta_uniform {
            let c = lam * self.scale / self.n_multi.max(1) as f64;
            let mut acc = 0.0;
            for j in 0..l.regulators.len() {
                let (p0, p1) = (l.beta_ptr[j], l.beta_ptr[j + 1]);
                for p in p0..p1 {
                    let d = theta[p] - 1.0 / (p1 - p0) as f64;
                    acc += d * d;
                    if let Some(g) = grad.as_deref_mut() {
                        g[p] += gscale * (2.0 * c * d);
                    }
                }
            }
            out.beta_uniform = Some(c * acc);
        }
        out
    }
}
