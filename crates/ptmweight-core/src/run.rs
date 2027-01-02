//! A whole static run from a config.toml or a study folder, as the Python tools' `run` commands do it: where the
//! settings, the inputs and the results come from (KinOpt 0.14.0 `api.load_config` / `run_study`, TFOpt 0.4.0
//! `api.load_config` / `load_study`), then inputs → fit → solve → results.
use std::path::{Path, PathBuf};

use toml::{Table, Value};

use crate::config::{KinoptConfig, TfoptConfig};
use crate::inputs::kinopt::KinoptInputs;
use crate::inputs::tfopt::TfoptInputs;
use crate::inputs::{kinopt, tfopt};
use crate::kernels::Kernel;
use crate::out::WriteOptions;
use crate::presets::{kinopt_fit, tfopt_fit, StaticFit};
use crate::progress::{emit, ProgressEvent, Stage};
use crate::solve::solve_static_progress;
use crate::warning::Warning;

/// KinOpt `RESULTS_FOLDER`, TFOpt's `results_tfopt`: a study run's results folder inside the study.
pub const KINOPT_STUDY_RESULTS: &str = "results_kinopt";
/// TFOpt's results folder inside a study.
pub const TFOPT_STUDY_RESULTS: &str = "results_tfopt";

/// TFOpt `LEGACY_DEFAULTS`: what a config.toml of separate files gets for the keys it does not set.
const TFOPT_LEGACY_DEFAULTS: [(&str, LegacyValue); 7] = [
    ("method", LegacyValue::Str("lbfgsb")),
    ("n_starts", LegacyValue::Int(4)),
    ("jitter_scale", LegacyValue::Float(0.05)),
    ("seed", LegacyValue::Int(0)),
    ("maxiter", LegacyValue::Int(1000)),
    ("tol", LegacyValue::Float(1e-7)),
    ("n_jobs", LegacyValue::Int(1)),
];
const TFOPT_FILE_SETTINGS: [&str; 7] = [
    "input1",
    "input3",
    "network",
    "ids",
    "time_unit",
    "value_type",
    "baseline",
];
const TFOPT_INPUT4_MESSAGE: &str = "input4 (Source, Target) is the legacy edge table and is not read by a run. Give \
a ptmweave network folder (network = \"...\"), or convert the table once with: tfopt convert-input4 input4.csv --ids \
ids.csv --out network";

enum LegacyValue {
    Str(&'static str),
    Int(i64),
    Float(f64),
}

/// Where the inputs of a run are.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// Separate files, relative to `[paths] data_dir`.
    Files {
        /// The folder the config's `[paths] data_dir` names.
        data_dir: PathBuf,
    },
    /// A study folder (KinOpt; TFOpt's study is the settings' `study` key).
    Study {
        /// The study folder.
        folder: PathBuf,
    },
}

/// What a run reads and where it writes: the settings table (the tool's `[kinopt]` / `[tfopt]` with
/// `modes.local` merged), the inputs, the results folder, and the warnings of the loading.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The settings table: the tool's `[kinopt]` / `[tfopt]`, with `modes.local` merged.
    pub settings: Table,
    /// The `[plots]` table next to it (TFOpt's readout figures, spec §9); empty if none.
    pub plots: Table,
    /// Where the inputs come from.
    pub source: Source,
    /// Where the results are written.
    pub results_dir: PathBuf,
    /// KinOpt's study condition (TFOpt keeps it in `settings`).
    pub condition: Option<String>,
    /// The warnings of the loading (unknown keys, overrides); they go to the manifest.
    pub warnings: Vec<Warning>,
}

/// A run that cannot start (settings, inputs: the tools' `ValueError` / `InputError`) or that failed later.
#[derive(Debug, Clone, PartialEq)]
pub enum RunError {
    /// The run cannot start: the settings or the inputs are refused (the tools' `ValueError` / `InputError`).
    Input(String),
    /// The run failed after it started.
    Failed(String),
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RunError::Input(m) | RunError::Failed(m) => f.write_str(m),
        }
    }
}

/// What the `run` commands print.
#[derive(Debug, Clone, PartialEq)]
pub struct RunOutcome {
    /// Where the results were written.
    pub results_dir: PathBuf,
    /// The objective of the selected start.
    pub best_objective: f64,
    /// The start id of the selected start.
    pub selected_start: usize,
    /// The selected fit converged and is feasible (TFOpt's `result.success`).
    pub success: bool,
    /// The selected fit is accepted (success, constraint residual and the KKT verdict).
    pub accepted: bool,
    /// The run bundle written, if any.
    pub bundle: Option<PathBuf>,
}

fn input<T>(m: impl Into<String>) -> Result<T, RunError> {
    Err(RunError::Input(m.into()))
}

fn read_toml(path: &Path) -> Result<Table, RunError> {
    let text =
        crate::vfs::read_to_string(path).or_else(|e| input(format!("{}: {e}", path.display())))?;
    text.parse::<Table>()
        .or_else(|e| input(format!("{}: {e}", path.display())))
}

fn table_of(raw: &Table, key: &str) -> Table {
    match raw.get(key) {
        Some(Value::Table(t)) => t.clone(),
        _ => Table::new(),
    }
}

/// `[tool]` with `[tool.modes.local]` merged over it (`tf.update(tf.pop('modes')['local'])`).
fn tool_table(raw: &Table, tool: &str) -> Table {
    let mut t = table_of(raw, tool);
    if let Some(Value::Table(modes)) = t.remove("modes") {
        if let Some(Value::Table(local)) = modes.get("local") {
            t.extend(local.clone());
        }
    }
    t
}

/// ptmweight's `[plots]` table of a settings file.
fn plots_table(raw: &Table, path: &Path) -> Result<Table, RunError> {
    match raw.get("plots") {
        None => Ok(Table::new()),
        Some(Value::Table(t)) => Ok(t.clone()),
        Some(_) => input(format!("{}: [plots] must be a table", path.display())),
    }
}

fn path_str(paths: &Table, key: &str) -> Option<String> {
    match paths.get(key) {
        Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

/// Python's truth value of a TOML value (`if tf.get(key):`).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None => false,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Boolean(b)) => *b,
        Some(Value::Integer(i)) => *i != 0,
        Some(Value::Float(x)) => *x != 0.0,
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Table(t)) => !t.is_empty(),
        Some(Value::Datetime(_)) => true,
    }
}

fn resolve_file(path: &Path) -> Result<PathBuf, RunError> {
    let p = kinopt::resolve(path);
    if !crate::vfs::is_file(&p) {
        return input(format!("{}: no such file", p.display()));
    }
    Ok(p)
}

/// The plan of `kinopt run`: a study folder (a directory: its `kinopt.toml`, results in `<study>/results_kinopt`)
/// or a KinOpt config.toml (`[paths]`, `[kinopt]`, `[kinopt.modes.local]`; KinOpt `load_config`).
pub fn kinopt_plan(path: &Path, condition: Option<&str>) -> Result<Plan, RunError> {
    if crate::vfs::is_dir(path) {
        let folder = kinopt::resolve(path);
        let settings = kinopt::study_settings(&folder)
            .map_err(|e| RunError::Input(e.0))?
            .unwrap_or_default();
        let file = folder.join("kinopt.toml");
        let plots = if crate::vfs::is_file(&file) {
            plots_table(&read_toml(&file)?, &file)?
        } else {
            Table::new()
        };
        return Ok(Plan {
            settings,
            plots,
            results_dir: folder.join(KINOPT_STUDY_RESULTS),
            source: Source::Study { folder },
            condition: condition.map(str::to_string),
            warnings: Vec::new(),
        });
    }
    if condition.is_some() {
        return input(
            "--condition goes with a study folder: ptmweight kinopt run STUDY --condition NAME",
        );
    }
    let path = resolve_file(path)?;
    let raw = read_toml(&path)?;
    let root = path.parent().unwrap_or(Path::new("/")).to_path_buf();
    let paths = table_of(&raw, "paths");
    let mut kin = tool_table(&raw, "kinopt");
    let data_dir = root.join(path_str(&paths, "data_dir").unwrap_or_else(|| "data".into()));
    let results_dir =
        root.join(path_str(&paths, "results_dir").unwrap_or_else(|| "results".into()));
    if kin.contains_key("input2") && !kin.contains_key("network") {
        return input(format!(
            "{}: input2 is no longer read. Set [kinopt] network to a ptmweave network folder and ids to the output \
             of `ptmweave map --key`; `kinopt convert-input2` makes a network from input2.csv",
            path.display()
        ));
    }
    let mut warnings = Vec::new();
    // load_config reads no path field but the inputs from [kinopt]: these keys are ignored there
    for key in ["copy_to_ode_data_dir", "results_dir"] {
        if kin.remove(key).is_some() {
            warnings.push(Warning::new(
                "unused_setting",
                format!(
                    "[kinopt] {key} of {} is not read (KinOpt's load_config does not read it)",
                    path.display()
                ),
            ));
        }
    }
    // A config.toml without these optional keys keeps the values used before they existed.
    kin.entry("n_starts").or_insert(Value::Integer(10));
    kin.entry("jitter_scale").or_insert(Value::Float(0.20));
    let absent: Vec<&str> = ["time_unit", "value_type"]
        .into_iter()
        .filter(|k| !truthy(kin.get(*k)))
        .collect();
    if !absent.is_empty() {
        return input(format!(
            "{} does not declare [kinopt] {}: time_unit is min, h or s; value_type is linear_fc, log2_fc, intensity \
             or log2_intensity",
            path.display(),
            absent.join(" and ")
        ));
    }
    Ok(Plan {
        settings: kin,
        plots: plots_table(&raw, &path)?,
        source: Source::Files { data_dir },
        results_dir,
        condition: None,
        warnings,
    })
}

/// The plan of `tfopt run`: a study folder (a directory; TFOpt `load_study`) or a TFOpt config.toml (TFOpt
/// `load_config`: `[tfopt] study`, PhosKinTime's config.toml of a study, or separate files with `LEGACY_DEFAULTS`).
pub fn tfopt_plan(path: &Path, condition: Option<&str>) -> Result<Plan, RunError> {
    if crate::vfs::is_dir(path) {
        return tfopt_study(path, condition);
    }
    let path = resolve_file(path)?;
    tfopt_config(&path, condition, None)
}

fn tfopt_study(folder: &Path, condition: Option<&str>) -> Result<Plan, RunError> {
    let root = tfopt::study::study_root(folder).map_err(RunError::Input)?;
    let (config, settings) = (root.join("config.toml"), root.join("tfopt.toml"));
    if crate::vfs::is_file(&config) && read_toml(&config)?.contains_key("tfopt") {
        return input(format!(
            "{} has a [tfopt] table; it is PhosKinTime's file. Put TFOpt's settings into {}",
            config.display(),
            settings.display()
        ));
    }
    if crate::vfs::is_file(&settings) {
        let raw = read_toml(&settings)?;
        let tf = tool_table(&raw, "tfopt");
        let mut bad: Vec<String> = raw
            .keys()
            .filter(|k| !["tfopt", "plots"].contains(&k.as_str()))
            .cloned()
            .collect();
        bad.sort();
        let mut fixed: Vec<String> = tf
            .keys()
            .filter(|k| {
                TFOPT_FILE_SETTINGS.contains(&k.as_str())
                    || ["input4", "study", "results_dir"].contains(&k.as_str())
            })
            .cloned()
            .collect();
        fixed.sort();
        bad.extend(fixed);
        if !bad.is_empty() {
            return input(format!(
                "{}: {} cannot be set here; it holds the settings in a [tfopt] table, and the study folder decides \
                 the inputs and paths",
                settings.display(),
                bad.join(", ")
            ));
        }
        return tfopt_config(&settings, condition, Some(&root));
    }
    let mut t = Table::new();
    t.insert("study".into(), Value::String(root.display().to_string()));
    if let Some(c) = condition {
        t.insert("condition".into(), Value::String(c.into()));
    }
    Ok(Plan {
        settings: t,
        plots: Table::new(),
        source: Source::Files {
            data_dir: root.clone(),
        },
        results_dir: root.join(TFOPT_STUDY_RESULTS),
        condition: None,
        warnings: Vec::new(),
    })
}

fn tfopt_config(
    path: &Path,
    condition: Option<&str>,
    study: Option<&Path>,
) -> Result<Plan, RunError> {
    let raw = read_toml(path)?;
    let root = path.parent().unwrap_or(Path::new("/")).to_path_buf();
    let paths = table_of(&raw, "paths");
    let mut tf = tool_table(&raw, "tfopt");
    let plots = plots_table(&raw, path)?;
    if let Some(frac) = tf.remove("jitter_frac") {
        if tf.get("jitter_scale").is_some_and(|s| s != &frac) {
            return input("Set either jitter_scale or jitter_frac, not both");
        }
        tf.insert("jitter_scale".into(), frac);
    }
    let files_given: Vec<&str> = TFOPT_FILE_SETTINGS
        .into_iter()
        .filter(|k| tf.contains_key(*k))
        .collect();
    let mut study = study.map(Path::to_path_buf);
    if study.is_none() {
        if truthy(tf.get("study")) {
            let s = tfopt::py::Val::from_toml(&tf["study"]).py_str();
            study = Some(root.join(s));
        } else if matches!(raw.get("study"), Some(Value::Table(_))) && files_given.is_empty() {
            // PhosKinTime's config.toml of a study folder
            return tfopt_study(&root, condition);
        }
        if study.is_some() && !files_given.is_empty() {
            return input(format!(
                "{}: [tfopt] sets study and {}; a study folder holds every input",
                path.display(),
                files_given.join(", ")
            ));
        }
    }
    let ode = |paths: &Table| {
        Value::String(
            root.join(path_str(paths, "ode_data_dir").unwrap_or_else(|| "data/ode".into()))
                .display()
                .to_string(),
        )
    };
    if let Some(study) = study {
        let mut values: Table = tf
            .iter()
            .filter(|(k, _)| {
                !(TFOPT_FILE_SETTINGS.contains(&k.as_str())
                    || ["study", "results_dir", "copy_to_ode_data_dir", "input4"]
                        .contains(&k.as_str()))
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if truthy(tf.get("copy_to_ode_data_dir")) {
            values.insert("copy_to_ode_data_dir".into(), ode(&paths));
        }
        let results_dir = match path_str(&paths, "results_dir") {
            Some(r) => root.join(r),
            None => {
                let s = if crate::vfs::is_file(&study) {
                    study.parent().unwrap_or(&study).to_path_buf()
                } else {
                    study.clone()
                };
                s.join(TFOPT_STUDY_RESULTS)
            }
        };
        values.insert("study".into(), Value::String(study.display().to_string()));
        if let Some(c) = condition {
            values.insert("condition".into(), Value::String(c.into()));
        }
        return Ok(Plan {
            settings: values,
            plots,
            source: Source::Files { data_dir: root },
            results_dir,
            condition: None,
            warnings: Vec::new(),
        });
    }
    if condition.is_some() || tf.contains_key("condition") {
        return input("condition selects the condition of a study folder; set study");
    }
    let data_dir = root.join(path_str(&paths, "data_dir").unwrap_or_else(|| "data".into()));
    let results_dir =
        root.join(path_str(&paths, "results_dir").unwrap_or_else(|| "results".into()));
    if truthy(tf.get("input4")) {
        return input(format!("{}: {TFOPT_INPUT4_MESSAGE}", path.display()));
    }
    tf.remove("input4");
    for key in ["network", "ids"] {
        if !truthy(tf.get(key)) {
            tf.remove(key);
        }
    }
    let copy = tf.remove("copy_to_ode_data_dir");
    if truthy(copy.as_ref()) {
        tf.insert("copy_to_ode_data_dir".into(), ode(&paths));
    }
    let mut warnings = Vec::new();
    if tf.remove("results_dir").is_some() {
        warnings.push(Warning::new(
            "unused_setting",
            format!("[tfopt] results_dir of {} is not read (TFOpt's load_config reads [paths] results_dir)", path.display()),
        ));
    }
    let missing: Vec<&str> = ["network", "time_unit", "value_type"]
        .into_iter()
        .filter(|k| !tf.contains_key(*k))
        .collect();
    if !missing.is_empty() {
        return input(format!(
            "{}: [tfopt] must set {}; TFOpt assumes no network, time unit or kind of value",
            path.display(),
            missing.join(", ")
        ));
    }
    for (key, v) in TFOPT_LEGACY_DEFAULTS {
        tf.entry(key).or_insert(match v {
            LegacyValue::Str(s) => Value::String(s.into()),
            LegacyValue::Int(i) => Value::Integer(i),
            LegacyValue::Float(x) => Value::Float(x),
        });
    }
    Ok(Plan {
        settings: tf,
        plots,
        source: Source::Files { data_dir },
        results_dir,
        condition: None,
        warnings,
    })
}

/// A fitted KinOpt plan, not yet written: what `write` turns into the results folder.
pub struct KinoptRun {
    /// The settings.
    pub cfg: KinoptConfig,
    /// The inputs read.
    pub inputs: KinoptInputs,
    /// The static fit: objective, geometry, starts and selection rule.
    pub fit: StaticFit,
    /// The multistart solution.
    pub sol: crate::solve::Solution,
    /// `weight_time_mode = "smooth"`: the front and its chosen point (spec §6).
    pub smooth: Option<crate::smooth::fit::SmoothFit>,
}

/// A fitted TFOpt plan, not yet written.
pub struct TfoptRun {
    /// The settings.
    pub cfg: TfoptConfig,
    /// The inputs read.
    pub inputs: TfoptInputs,
    /// The static fit: objective, geometry, starts and selection rule.
    pub fit: StaticFit,
    /// The multistart solution.
    pub sol: crate::solve::Solution,
    /// `weight_time_mode = "smooth"`: the front and its chosen point (spec §6).
    pub smooth: Option<crate::smooth::fit::SmoothFit>,
}

/// A KinOpt plan whose inputs are read and whose fit (objective, geometry, starts, rule) is set up, not yet solved.
pub struct KinoptSetup {
    /// The settings.
    pub cfg: KinoptConfig,
    /// The inputs read.
    pub inputs: KinoptInputs,
    /// The static fit: objective, geometry, starts and selection rule.
    pub fit: StaticFit,
}

/// A TFOpt plan set up, not yet solved.
pub struct TfoptSetup {
    /// The settings.
    pub cfg: TfoptConfig,
    /// The inputs read.
    pub inputs: TfoptInputs,
    /// The static fit: objective, geometry, starts and selection rule.
    pub fit: StaticFit,
}

/// Read a KinOpt plan's inputs and set up the fit. `warnings` are the front end's (overrides); they land in the
/// manifest with the loading's and the inputs'.
pub fn setup_kinopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    progress: Option<crate::progress::Progress>,
) -> Result<KinoptSetup, RunError> {
    emit(progress, ProgressEvent::Stage(Stage::Inputs));
    let (mut cfg, mut config_warnings) =
        KinoptConfig::from_toml_table(&plan.settings).map_err(|e| RunError::Input(e.0))?;
    let (plot, plot_warnings) = crate::config::PlotSettings::from_toml_table(&plan.plots)
        .map_err(|e| RunError::Input(e.0))?;
    cfg.plot = plot;
    config_warnings.extend(plot_warnings);
    let mut inputs = match &plan.source {
        Source::Files { data_dir } => kinopt::read_files(&cfg, data_dir),
        Source::Study { folder } => kinopt::read_study(folder, plan.condition.as_deref(), &cfg),
    }
    .map_err(|e| RunError::Input(e.0))?;
    let mut first: Vec<Warning> = plan.warnings.iter().chain(warnings).cloned().collect();
    first.extend(config_warnings);
    inputs.warnings.splice(0..0, first);
    let mut fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref())
        .map_err(RunError::Input)?;
    fit.objective = fit.objective.with_kernel(kernel);
    check_smooth(&fit, &cfg.weight_time)?;
    Ok(KinoptSetup { cfg, inputs, fit })
}

/// Read a TFOpt plan's inputs and set up the fit; as `setup_kinopt`.
pub fn setup_tfopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    progress: Option<crate::progress::Progress>,
) -> Result<TfoptSetup, RunError> {
    emit(progress, ProgressEvent::Stage(Stage::Inputs));
    let (mut cfg, mut config_warnings) =
        TfoptConfig::from_toml_table(&plan.settings).map_err(|e| RunError::Input(e.0))?;
    let (plot, plot_warnings) = crate::config::PlotSettings::from_toml_table(&plan.plots)
        .map_err(|e| RunError::Input(e.0))?;
    cfg.plot = plot;
    config_warnings.extend(plot_warnings);
    let data_dir = match &plan.source {
        Source::Files { data_dir } | Source::Study { folder: data_dir } => data_dir,
    };
    let mut inputs = tfopt::read_files(&cfg, data_dir).map_err(|e| RunError::Input(e.0))?;
    let mut first: Vec<Warning> = plan.warnings.iter().chain(warnings).cloned().collect();
    first.extend(config_warnings);
    inputs.warnings.splice(0..0, first);
    let mut fit = tfopt_fit(&cfg, inputs.layer.clone()).map_err(RunError::Input)?;
    fit.objective = fit.objective.with_kernel(kernel);
    check_smooth(&fit, &cfg.weight_time)?;
    Ok(TfoptSetup { cfg, inputs, fit })
}

/// Every start (rayon with `native`), then the preset's selection.
fn solve(fit: &StaticFit, progress: Option<crate::progress::Progress>) -> crate::solve::Solution {
    emit(progress, ProgressEvent::Stage(Stage::Fit));
    solve_static_progress(
        &fit.objective,
        &fit.geometry,
        fit.starts.clone(),
        &fit.rule,
        progress,
    )
}

/// The preset's selection over starts run elsewhere (`solve::select_static`; `outcomes[i]` is start i's).
fn select(
    fit: &StaticFit,
    outcomes: Vec<crate::solve::StartOutcome>,
    progress: Option<crate::progress::Progress>,
) -> crate::solve::Solution {
    crate::solve::select_static(&fit.objective, &fit.geometry, outcomes, &fit.rule, progress)
}

/// The smooth mode of a fitted run (`weight_time_mode = "smooth"`), else None. Its refusals (fewer than 4 times, …)
/// were raised by `setup_*`.
fn smooth_fit(
    fit: &StaticFit,
    wt: &crate::config::WeightTimeConfig,
    settings: &crate::smooth::front::FrontSettings,
    sol: &crate::solve::Solution,
    progress: Option<crate::progress::Progress>,
) -> Option<crate::smooth::fit::SmoothFit> {
    (wt.mode == crate::config::FitMode::Smooth).then(|| {
        emit(progress, ProgressEvent::Stage(Stage::Front));
        crate::smooth::fit::fit_smooth(fit, wt, settings, sol, progress).expect("checked by setup")
    })
}

/// Refuse a smooth run whose objective cannot be built (spec §6), before any solve.
fn check_smooth(fit: &StaticFit, wt: &crate::config::WeightTimeConfig) -> Result<(), RunError> {
    if wt.mode == crate::config::FitMode::Smooth {
        // every front end sets a run up through here
        crate::smooth::objective::SmoothObjective::new(fit.objective.clone(), &fit.geometry, wt)
            .map_err(RunError::Input)?;
    }
    Ok(())
}

impl KinoptSetup {
    /// Fit every start and select: the fitted run.
    pub fn solve(self, progress: Option<crate::progress::Progress>) -> KinoptRun {
        let sol = solve(&self.fit, progress);
        self.with(sol, progress)
    }

    /// Select over every start's outcome, run elsewhere (the wasm worker pool): the fitted run, as `solve`'s.
    pub fn select(
        self,
        outcomes: Vec<crate::solve::StartOutcome>,
        progress: Option<crate::progress::Progress>,
    ) -> KinoptRun {
        let sol = select(&self.fit, outcomes, progress);
        self.with(sol, progress)
    }

    fn with(
        self,
        sol: crate::solve::Solution,
        progress: Option<crate::progress::Progress>,
    ) -> KinoptRun {
        let KinoptSetup { cfg, inputs, fit } = self;
        let smooth = smooth_fit(
            &fit,
            &cfg.weight_time,
            &crate::smooth::front::FrontSettings::kinopt(&cfg),
            &sol,
            progress,
        );
        KinoptRun {
            cfg,
            inputs,
            fit,
            sol,
            smooth,
        }
    }
}

impl TfoptSetup {
    /// Fit every start and select: the fitted run.
    pub fn solve(self, progress: Option<crate::progress::Progress>) -> TfoptRun {
        let sol = solve(&self.fit, progress);
        self.with(sol, progress)
    }

    /// Select over every start's outcome, run elsewhere; as `KinoptSetup::select`.
    pub fn select(
        self,
        outcomes: Vec<crate::solve::StartOutcome>,
        progress: Option<crate::progress::Progress>,
    ) -> TfoptRun {
        let sol = select(&self.fit, outcomes, progress);
        self.with(sol, progress)
    }

    fn with(
        self,
        sol: crate::solve::Solution,
        progress: Option<crate::progress::Progress>,
    ) -> TfoptRun {
        let TfoptSetup { cfg, inputs, fit } = self;
        let smooth = smooth_fit(
            &fit,
            &cfg.weight_time,
            &crate::smooth::front::FrontSettings::tfopt(&cfg),
            &sol,
            progress,
        );
        TfoptRun {
            cfg,
            inputs,
            fit,
            sol,
            smooth,
        }
    }
}

/// Read a KinOpt plan's inputs and fit them (the fit of `kinopt.api.run`): `setup_kinopt`, then `solve`.
pub fn fit_kinopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    progress: Option<crate::progress::Progress>,
) -> Result<KinoptRun, RunError> {
    Ok(setup_kinopt(plan, kernel, warnings, progress)?.solve(progress))
}

/// Read a TFOpt plan's inputs and fit them (the fit of `tfopt.api.run`); as `fit_kinopt`.
pub fn fit_tfopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    progress: Option<crate::progress::Progress>,
) -> Result<TfoptRun, RunError> {
    Ok(setup_tfopt(plan, kernel, warnings, progress)?.solve(progress))
}

/// The run's name of a results folder: the folder's name (the bundle's `<run>`), or the tool's.
pub fn run_name(dir: &Path, tool: &str) -> String {
    dir.file_name()
        .map_or(tool.to_string(), |n| n.to_string_lossy().to_string())
}

/// The manifest of a bundle's bytes (`<run>.<tool>/manifest.json`).
fn bundle_manifest(zip: Vec<u8>, run: &str, tool: &str) -> Result<serde_json::Value, RunError> {
    use std::io::Read;
    let failed = |e: String| RunError::Failed(e);
    let mut z =
        zip::ZipArchive::new(std::io::Cursor::new(zip)).map_err(|e| failed(e.to_string()))?;
    let mut text = String::new();
    z.by_name(&format!("{run}.{tool}/manifest.json"))
        .map_err(|e| failed(e.to_string()))?
        .read_to_string(&mut text)
        .map_err(|e| failed(e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| failed(e.to_string()))
}

impl KinoptRun {
    /// The report (workbook sheets, run_config.json, ...) that `write` writes into `dir` at `created_utc`.
    pub fn report(&self, dir: &Path, created_utc: &str) -> crate::out::kinopt::KinoptReport {
        let meta = crate::out::kinopt::RunMeta {
            created_utc: created_utc.into(),
            results_dir: Some(dir.display().to_string()),
        };
        let mut r =
            crate::out::kinopt::kinopt_report(&self.cfg, &self.inputs, &self.fit, &self.sol, &meta);
        if let Some(sf) = &self.smooth {
            crate::out::kinopt::add_smooth_sheets(&mut r, &self.fit, sf);
        }
        r
    }

    /// The network of the exports of run `run` (as `out::kinopt::write_results` builds it).
    pub fn network(&self, run: &str) -> crate::out::network::Network {
        let l = self.fit.objective.layer();
        let signs = vec![1i64; l.edge_reg.len()];
        let net = crate::out::network::Network::from_layer(
            run,
            l,
            &self.sol.selected().x,
            self.cfg.prediction_transform,
            Some(&signs),
        );
        match &self.smooth {
            Some(sf) => net.with_smooth(l, sf),
            None => net,
        }
    }

    /// The manifest of the bundle `write` writes into `dir` at `created_utc` (also with `bundle = false`).
    pub fn manifest(&self, dir: &Path, created_utc: &str) -> Result<serde_json::Value, RunError> {
        let run = run_name(dir, "kinopt");
        let (_, export) = crate::out::network::sbml(&self.network(&run));
        let report = self.report(dir, created_utc);
        let zip = crate::out::kinopt_bundle::kinopt_bundle(
            &self.cfg,
            &self.inputs,
            &self.fit,
            &report,
            &run,
            created_utc,
            &[],
            &export,
            self.smooth.as_ref(),
        )
        .map_err(RunError::Failed)?;
        bundle_manifest(zip, &run, "kinopt")
    }

    /// Write the results into `dir` (`out::kinopt::write_results`); returns the export warnings.
    pub fn write(&self, dir: &Path, opts: &WriteOptions) -> Result<Vec<Warning>, RunError> {
        crate::out::kinopt::write_results(
            dir,
            &self.cfg,
            &self.inputs,
            &self.fit,
            &self.sol,
            self.smooth.as_ref(),
            opts,
        )
        .map_err(RunError::Failed)
    }
}

impl TfoptRun {
    /// The report (workbook sheets, run_config.json, ...) that `write` writes into `dir` at `created_utc`.
    pub fn report(&self, dir: &Path, created_utc: &str) -> crate::out::tfopt::TfoptReport {
        let meta = crate::out::kinopt::RunMeta {
            created_utc: created_utc.into(),
            results_dir: Some(dir.display().to_string()),
        };
        let mut r =
            crate::out::tfopt::tfopt_report(&self.cfg, &self.inputs, &self.fit, &self.sol, &meta);
        if let Some(sf) = &self.smooth {
            crate::out::tfopt::add_smooth_sheets(&mut r, &self.fit, sf);
        }
        r
    }

    /// The network of the exports of run `run` (as `out::tfopt::write_results` builds it).
    pub fn network(&self, run: &str) -> crate::out::network::Network {
        let l = self.fit.objective.layer();
        let signs: Vec<i64> = self.inputs.edges.iter().map(|e| e.network_sign).collect();
        let net = crate::out::network::Network::from_layer(
            run,
            l,
            &self.sol.selected().x,
            self.cfg.prediction_transform,
            Some(&signs),
        );
        match &self.smooth {
            Some(sf) => net.with_smooth(l, sf),
            None => net,
        }
    }

    /// The manifest of the bundle `write` writes into `dir` at `created_utc` (also with `bundle = false`).
    pub fn manifest(&self, dir: &Path, created_utc: &str) -> Result<serde_json::Value, RunError> {
        let run = run_name(dir, "tfopt");
        let (_, export) = crate::out::network::sbml(&self.network(&run));
        let report = self.report(dir, created_utc);
        let zip = crate::out::tfopt_bundle::tfopt_bundle(
            &self.cfg,
            &self.inputs,
            &self.fit,
            &report,
            &run,
            created_utc,
            &[],
            &export,
            self.smooth.as_ref(),
        )
        .map_err(RunError::Failed)?;
        bundle_manifest(zip, &run, "tfopt")
    }

    /// Write the results into `dir` (`out::tfopt::write_results`); returns the export warnings.
    pub fn write(&self, dir: &Path, opts: &WriteOptions) -> Result<Vec<Warning>, RunError> {
        crate::out::tfopt::write_results(
            dir,
            &self.cfg,
            &self.inputs,
            &self.fit,
            &self.sol,
            self.smooth.as_ref(),
            opts,
        )
        .map_err(RunError::Failed)
    }
}

/// Fit a KinOpt plan and write its results (`kinopt.api.run`): `fit_kinopt`, then `KinoptRun::write` into the
/// plan's results folder.
pub fn run_kinopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    opts: &WriteOptions,
) -> Result<RunOutcome, RunError> {
    let r = fit_kinopt(plan, kernel, warnings, opts.progress)?;
    r.write(&plan.results_dir, opts)?;
    Ok(outcome(plan, &r.sol, r.cfg.bundle, "kinopt"))
}

/// Fit a TFOpt plan and write its results (`tfopt.api.run`); as `run_kinopt`.
pub fn run_tfopt(
    plan: &Plan,
    kernel: Kernel,
    warnings: &[Warning],
    opts: &WriteOptions,
) -> Result<RunOutcome, RunError> {
    let r = fit_tfopt(plan, kernel, warnings, opts.progress)?;
    r.write(&plan.results_dir, opts)?;
    Ok(outcome(plan, &r.sol, r.cfg.bundle, "tfopt"))
}

/// What the `run` commands print, for `sol` written into the plan's results folder.
pub fn outcome(plan: &Plan, sol: &crate::solve::Solution, bundle: bool, tool: &str) -> RunOutcome {
    let s = sol.selected();
    let run = plan
        .results_dir
        .file_name()
        .map_or(tool.to_string(), |n| n.to_string_lossy().to_string());
    RunOutcome {
        results_dir: plan.results_dir.clone(),
        best_objective: s.fun,
        selected_start: s.start_id,
        success: s.success,
        accepted: s.accepted,
        bundle: bundle.then(|| plan.results_dir.join(format!("{run}.{tool}.zip"))),
    }
}

// ---------------------------------------------------------------------------------------- front-end settings
// What the CLI and the Python front end do the same way before a run: the run's time, the overrides of the
// settings, the thread count.

/// The environment variable that fixes the run's time.
pub const CREATED_ENV: &str = "PTMWEIGHT_CREATED_UTC";

/// The run's time, `YYYY-MM-DDTHH:MM:SSZ`: `fixed` (the value of `PTMWEIGHT_CREATED_UTC`, validated) or the UTC
/// time of `unix_secs` seconds after 1970-01-01.
pub fn created_utc(fixed: Option<&str>, unix_secs: u64) -> Result<String, String> {
    if let Some(v) = fixed {
        if !valid_created_utc(v) {
            return Err(format!(
                "{CREATED_ENV} must be YYYY-MM-DDTHH:MM:SSZ, got {v:?}"
            ));
        }
        return Ok(v.to_string());
    }
    // days to the civil date (proleptic Gregorian; H. Hinnant's `civil_from_days`)
    let (days, secs) = ((unix_secs / 86_400) as i64, unix_secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    Ok(format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    ))
}

/// `YYYY-MM-DDTHH:MM:SSZ` (the form of a run's time the front ends accept).
pub fn valid_created_utc(v: &str) -> bool {
    v.len() == 20
        && v.bytes().enumerate().all(|(i, b)| match i {
            4 | 7 => b == b'-',
            10 => b == b'T',
            13 | 16 => b == b':',
            19 => b == b'Z',
            _ => b.is_ascii_digit(),
        })
}

/// The value of a setting as given, for the override records.
fn shown(v: Option<&Value>) -> String {
    v.map_or("(not set)".into(), |v| v.to_string())
}

/// Set `key` of the plan's settings to `v`, given by the front end as `by`; the change is a Warning with `code`
/// (it lands in the manifest).
pub fn set_override(plan: &mut Plan, code: &'static str, key: &str, v: Value, by: &str) -> Warning {
    let before = shown(plan.settings.get(key));
    let w = Warning::new(
        code,
        format!("{key} = {v} from {by} (the settings gave {before})"),
    );
    plan.settings.insert(key.into(), v);
    w
}

/// Whether the plan draws the figures (`plots`, default true).
pub fn plots_on(plan: &Plan) -> bool {
    !matches!(plan.settings.get("plots"), Some(Value::Boolean(false)))
}

/// The thread count of the plan's `n_jobs` (default -1; joblib's meaning: -1 every core, -2 all but one, ...).
pub fn threads(plan: &Plan) -> Result<usize, String> {
    let n_jobs = match plan.settings.get("n_jobs") {
        None => -1,
        Some(Value::Integer(i)) => *i,
        Some(v) => return Err(format!("n_jobs must be an integer, got {v}")),
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as i64;
    match n_jobs {
        0 => Err("n_jobs = 0 is not a number of workers; use a count, or -1 for every core".into()),
        n if n > 0 => Ok(n as usize),
        n => Ok((cores + 1 + n).max(1) as usize),
    }
}
