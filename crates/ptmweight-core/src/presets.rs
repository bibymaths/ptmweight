//! The two presets (spec §1.1): from a config and its inputs to the objective, the geometry, the solver rule and
//! the starts of a static fit.
use crate::config::{KinoptConfig, TfoptConfig};
use crate::objective::{LossKind, Objective, ObjectiveSettings};
use crate::problem::{Layer, LayerSpec};
use crate::solve::{kinopt_starts, tfopt_starts, Geometry, Rule};
use crate::{KINOPT_SLSQP_ACCURACY, SLSQP_MAXITER};

/// Everything a static fit needs.
pub struct StaticFit {
    /// The objective over the layer, with the preset's loss, transform and penalties.
    pub objective: Objective,
    /// The bounds and the sum-to-one blocks.
    pub geometry: Geometry,
    /// The solver settings and the selection rule of the preset.
    pub rule: Rule,
    /// The starting points of the multistart, in start order.
    pub starts: Vec<Vec<f64>>,
}

/// KinOpt's objective settings; `alpha_prior` (the prior's α, in parameter order) needs `alpha_prior_strength`.
pub fn kinopt_settings(
    cfg: &KinoptConfig,
    alpha_prior: Option<&[f64]>,
) -> Result<ObjectiveSettings, String> {
    let alpha_prior =
        match alpha_prior {
            None => None,
            Some(m) => match cfg.alpha_prior_strength {
                Some(s) if s > 0.0 => Some((s, m.to_vec())),
                _ => return Err(
                    "alpha_prior needs alpha_prior_strength, a number above 0 (it has no default)"
                        .into(),
                ),
            },
        };
    Ok(ObjectiveSettings {
        loss: LossKind::Kinopt(cfg.loss_type),
        transform: cfg.prediction_transform,
        alpha_uniform: cfg.alpha_uniform_strength,
        beta_uniform: cfg.beta_uniform_strength,
        derivative: cfg.derivative_strength,
        alpha_prior,
    })
}

/// TFOpt's objective settings.
pub fn tfopt_settings(cfg: &TfoptConfig) -> ObjectiveSettings {
    ObjectiveSettings {
        loss: LossKind::Tfopt(cfg.loss_type),
        transform: cfg.prediction_transform,
        alpha_uniform: cfg.alpha_uniform_strength,
        beta_uniform: cfg.beta_uniform_strength,
        derivative: cfg.derivative_strength,
        alpha_prior: None,
    }
}

/// KinOpt's static fit of a layer: objective, geometry, starts (`init_strategy`) and SLSQP at `SLSQP_FTOL`.
pub fn kinopt_fit(
    cfg: &KinoptConfig,
    layer: LayerSpec,
    alpha_prior: Option<&[f64]>,
) -> Result<StaticFit, String> {
    let objective = Objective::new(Layer::new(layer)?, kinopt_settings(cfg, alpha_prior)?)?;
    let geometry = Geometry::new(objective.layer(), cfg.lower_bound, cfg.upper_bound);
    let starts = kinopt_starts(
        &geometry,
        cfg.n_starts,
        cfg.start_seed,
        cfg.base_seed,
        cfg.init_strategy,
        cfg.jitter_scale,
    );
    let rule = Rule::Kinopt {
        accuracy: KINOPT_SLSQP_ACCURACY,
        maxiter: SLSQP_MAXITER,
    };
    Ok(StaticFit {
        objective,
        geometry,
        rule,
        starts,
    })
}

/// TFOpt's static fit of a layer: objective, geometry (checked feasible), starts and SLSQP at `tol`.
pub fn tfopt_fit(cfg: &TfoptConfig, layer: LayerSpec) -> Result<StaticFit, String> {
    let objective = Objective::new(Layer::new(layer)?, tfopt_settings(cfg))?;
    let geometry = Geometry::new(objective.layer(), cfg.lower_bound, cfg.upper_bound);
    geometry.check_sums()?;
    let starts = tfopt_starts(
        &geometry,
        cfg.n_starts,
        cfg.start_seed,
        cfg.seed,
        cfg.p_random,
        cfg.jitter_scale,
    );
    let rule = Rule::Tfopt {
        tol: cfg.tol,
        maxiter: cfg.maxiter,
        feasibility_tol: cfg.feasibility_tol,
        acceptance_tol: cfg.acceptance_tol,
    };
    Ok(StaticFit {
        objective,
        geometry,
        rule,
        starts,
    })
}
