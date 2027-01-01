//! A run's smooth mode (spec §6): after the static solve, the front from the static solution, the chosen point
//! (`weight_time_select`) with its band, and the polish of the chosen point.
use crate::config::WeightTimeConfig;
use crate::presets::StaticFit;
use crate::smooth::front::{front, polish, Front, FrontSettings, Polish};
use crate::smooth::objective::SmoothObjective;
use crate::smooth::select::{select, SelectRule, Selection};
use crate::solve::Solution;
use crate::warning::Warning;

/// The smooth result of a run.
#[derive(Debug, Clone)]
pub struct SmoothFit {
    /// The smooth objective.
    pub so: SmoothObjective,
    /// The time-resolved settings.
    pub wt: WeightTimeConfig,
    /// The front.
    pub front: Front,
    /// The chosen point.
    pub selection: Selection,
    /// The chosen point's polish (None at λ = ∞ or above `weight_time_polish_max_vars`).
    pub polish: Option<Polish>,
}

impl SmoothFit {
    /// The chosen point's Θ.
    pub fn theta(&self) -> &[f64] {
        &self.front.points[self.selection.index].theta
    }

    /// Every Warning of the smooth mode (S6, R66, the selection): they land in the manifest.
    pub fn warnings(&self) -> Vec<Warning> {
        self.front
            .warnings
            .iter()
            .chain(&self.selection.warnings)
            .cloned()
            .collect()
    }
}

/// The smooth mode of a fitted static run.
pub fn fit_smooth(
    fit: &StaticFit,
    wt: &WeightTimeConfig,
    settings: &FrontSettings,
    sol: &Solution,
    progress: Option<crate::progress::Progress>,
) -> Result<SmoothFit, String> {
    let mut so = SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt)?;
    let best = sol.selected();
    let f = front(&mut so, &best.x, best.kkt.passed, settings, progress);
    let selection = select(
        &so,
        &f,
        SelectRule::parse(&wt.select),
        &fit.geometry,
        &fit.rule,
        sol,
    );
    let polish = polish(&so, &f.points[selection.index], settings);
    Ok(SmoothFit {
        so,
        wt: wt.clone(),
        front: f,
        selection,
        polish,
    })
}
