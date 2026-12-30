//! Settings of the two presets: the fields of `RunConfig` in `kinopt/api.py` (0.14.0) and `tfopt/api.py` (0.4.0),
//! with their defaults and validation messages, plus the smooth-mode settings of spec §6.
//!
//! A table here is the tool's settings table (`[kinopt]` / `[tfopt]`, or the study's `kinopt.toml` / `tfopt.toml`).
//! The input files and their declarations (`input1`, `network`, `time_unit`, …) are kept as given and read by the
//! input layer. Settings of spec §0 are refused with a message naming the Python version that still has them.
use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;

use toml::{Table, Value};

use crate::warning::Warning;

/// A setting with a value the preset does not accept. The text is the Python tool's `ValueError` where it has one.
#[derive(Debug, Clone, PartialEq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

fn err<T>(msg: impl Into<String>) -> Result<T, ConfigError> {
    Err(ConfigError(msg.into()))
}

/// Python's `repr` of a TOML value, as the messages print it (`'x'`, `True`, `0.0`).
fn py_repr(v: &Value) -> String {
    match v {
        Value::String(s) => format!("'{s}'"),
        Value::Boolean(b) => (if *b { "True" } else { "False" }).into(),
        Value::Integer(i) => i.to_string(),
        Value::Float(x) => py_float(*x),
        Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

/// Python's `repr` of a float (shortest round trip; `1.0`, `1e-06`, `inf`).
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let a = x.abs();
    if a != 0.0 && !(1e-4..1e16).contains(&a) {
        let s = format!("{x:e}"); // e.g. 1e-6, 1.5e20
        let (m, e) = s.split_once('e').unwrap();
        let e: i32 = e.parse().unwrap();
        return format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let s = format!("{x}");
    if s.contains('.') {
        s
    } else {
        format!("{s}.0")
    }
}

/// Reads one settings table, remembering which keys were used.
struct Keys<'a> {
    t: &'a Table,
    used: BTreeSet<&'static str>,
}

impl<'a> Keys<'a> {
    fn new(t: &'a Table) -> Self {
        Self {
            t,
            used: BTreeSet::new(),
        }
    }
    fn get(&mut self, name: &'static str) -> Option<&'a Value> {
        self.used.insert(name);
        self.t.get(name)
    }
    fn int(&mut self, name: &'static str, default: i64) -> Result<i64, ConfigError> {
        match self.get(name) {
            None => Ok(default),
            Some(Value::Integer(i)) => Ok(*i),
            Some(Value::Float(x)) if x.fract() == 0.0 && x.is_finite() => Ok(*x as i64),
            Some(v) => err(format!("{name} must be an integer, got {}", py_repr(v))),
        }
    }
    fn uint(&mut self, name: &'static str, default: u64) -> Result<u64, ConfigError> {
        let i = self.int(name, default as i64)?;
        u64::try_from(i)
            .or_else(|_| err(format!("{name} must be an integer of at least 0, got {i}")))
    }
    fn float(&mut self, name: &'static str, default: f64) -> Result<f64, ConfigError> {
        match self.get(name) {
            None => Ok(default),
            Some(Value::Integer(i)) => Ok(*i as f64),
            Some(Value::Float(x)) => Ok(*x),
            Some(v) => err(format!("{name} must be a number, got {}", py_repr(v))),
        }
    }
    /// A value that must be `true` or `false`, with the tools' message.
    fn bool_strict(&mut self, name: &'static str, default: bool) -> Result<bool, ConfigError> {
        match self.get(name) {
            None => Ok(default),
            Some(Value::Boolean(b)) => Ok(*b),
            Some(v) => err(format!("{name} must be true or false, got {}", py_repr(v))),
        }
    }
    fn string(&mut self, name: &'static str, default: &str) -> Result<String, ConfigError> {
        match self.get(name) {
            None => Ok(default.into()),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(v) => err(format!("{name} must be a string, got {}", py_repr(v))),
        }
    }
    fn opt_string(&mut self, name: &'static str) -> Result<Option<String>, ConfigError> {
        match self.get(name) {
            None => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(v) => err(format!("{name} must be a string, got {}", py_repr(v))),
        }
    }
    /// A penalty strength: None, or a finite number above 0 (`check_strength` of both tools).
    fn strength(&mut self, name: &'static str) -> Result<Option<f64>, ConfigError> {
        let bad = |v: &Value| {
            err(format!(
                "{name} must be a number above 0 (leave it out for no penalty), got {}",
                py_repr(v)
            ))
        };
        match self.get(name) {
            None => Ok(None),
            Some(v @ Value::Integer(i)) => {
                if *i > 0 {
                    Ok(Some(*i as f64))
                } else {
                    bad(v)
                }
            }
            Some(v @ Value::Float(x)) => {
                if x.is_finite() && *x > 0.0 {
                    Ok(Some(*x))
                } else {
                    bad(v)
                }
            }
            Some(v) => bad(v),
        }
    }
    fn times(&mut self, name: &'static str) -> Result<Option<Vec<f64>>, ConfigError> {
        match self.get(name) {
            None => Ok(None),
            Some(Value::Array(a)) if a.is_empty() => Ok(None),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::Integer(i) => Ok(*i as f64),
                    Value::Float(x) => Ok(*x),
                    v => err(format!(
                        "{name} must be a list of numbers, got {}",
                        py_repr(v)
                    )),
                })
                .collect::<Result<Vec<_>, _>>()
                .map(Some),
            Some(v) => err(format!(
                "{name} must be a list of numbers, got {}",
                py_repr(v)
            )),
        }
    }
    fn ints(&mut self, name: &'static str, default: &[i64]) -> Result<Vec<i64>, ConfigError> {
        match self.get(name) {
            None => Ok(default.to_vec()),
            Some(Value::Array(a)) => a
                .iter()
                .map(|v| match v {
                    Value::Integer(i) => Ok(*i),
                    v => err(format!(
                        "{name} must be a list of integers, got {}",
                        py_repr(v)
                    )),
                })
                .collect(),
            Some(v) => err(format!(
                "{name} must be a list of integers, got {}",
                py_repr(v)
            )),
        }
    }
    /// One warning per key that is not a setting of this preset.
    fn unknown(&self, preset: &str) -> Vec<Warning> {
        self.t
            .keys()
            .filter(|k| !self.used.contains(k.as_str()))
            .map(|k| {
                Warning::new(
                    "unknown_setting",
                    format!("[{preset}] {k} is not a setting of {preset}; it is not used"),
                )
            })
            .collect()
    }
}

/// `choose from` check with the tools' message.
fn choose(name: &str, value: &str, from: &[&str]) -> Result<(), ConfigError> {
    if from.contains(&value) {
        Ok(())
    } else {
        err(format!(
            "{name} '{value}' is not supported; choose from {}",
            from.join(", ")
        ))
    }
}

/// The output transform g of the prediction (`PREDICTION_TRANSFORMS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    None,
    Clip,
    Softplus,
}

impl Transform {
    pub fn as_str(self) -> &'static str {
        match self {
            Transform::None => "none",
            Transform::Clip => "clip",
            Transform::Softplus => "softplus",
        }
    }
    fn parse(s: &str) -> Result<Self, ConfigError> {
        choose("prediction_transform", s, &["clip", "none", "softplus"])?;
        Ok(match s {
            "none" => Transform::None,
            "clip" => Transform::Clip,
            _ => Transform::Softplus,
        })
    }
}

/// kinopt `loss_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KinoptLoss {
    Base,
    Weighted,
    Softl1,
    Cauchy,
    Arctan,
}

impl KinoptLoss {
    pub const NAMES: [&'static str; 5] = ["base", "weighted", "softl1", "cauchy", "arctan"];
    pub fn as_str(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// tfopt `loss_type` 0..6 (`LOSS_TYPES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TfoptLoss {
    Mse = 0,
    Mae = 1,
    SoftL1 = 2,
    Cauchy = 3,
    Arctan = 4,
    ElasticNet = 5,
    Tikhonov = 6,
}

impl TfoptLoss {
    pub const NAMES: [&'static str; 7] = [
        "MSE",
        "MAE",
        "soft L1",
        "Cauchy",
        "arctan",
        "elastic net",
        "Tikhonov",
    ];
    const ALL: [TfoptLoss; 7] = [
        TfoptLoss::Mse,
        TfoptLoss::Mae,
        TfoptLoss::SoftL1,
        TfoptLoss::Cauchy,
        TfoptLoss::Arctan,
        TfoptLoss::ElasticNet,
        TfoptLoss::Tikhonov,
    ];
    /// The loss of a `loss_type` code, 0..6.
    pub fn from_code(code: i64) -> Option<Self> {
        usize::try_from(code)
            .ok()
            .and_then(|i| Self::ALL.get(i))
            .copied()
    }
    pub fn code(self) -> i64 {
        self as i64
    }
    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize]
    }
}

/// kinopt `init_strategy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitStrategy {
    Hybrid,
    Jitter,
    Uniform,
}

impl InitStrategy {
    pub fn as_str(self) -> &'static str {
        ["hybrid", "jitter", "uniform"][self as usize]
    }
}

/// `weight_time_mode` (spec §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitMode {
    Static,
    Smooth,
}

/// The smooth-mode settings of spec §6, shared by both presets.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightTimeConfig {
    pub mode: FitMode,
    /// `log1p` (τ = ln(1 + t/t₁), t₁ the first positive time step, S5) or `linear`.
    pub metric: String,
    /// `alpha` (β shared over t) or `alpha_beta`.
    pub vary: String,
    /// `cv` or `knee`.
    pub select: String,
    /// [λ̂_min, λ̂_max] of the adaptive front (dimensionless λ, S1, S2).
    pub lambda_range: [f64; 2],
    /// Largest normalised distance between front neighbours (S2).
    pub front_tol: f64,
    /// Point cap of the front; None: 128 (1-D) or 2500 (2-D front, vary = alpha_beta).
    pub max_points: Option<usize>,
    /// Perturbed starts per front point.
    pub starts: usize,
    /// Polish with SLSQP up to this many variables.
    pub polish_max_vars: usize,
    /// `standard` or `refined` (R107: the static solution polished to its projected-gradient limit before the
    /// front, and the front's own refinements; opt-in until the owner decides).
    pub numerics: String,
    /// `l2` or `l1` (R108: F_α, F_β as Σ(Δ/Δτ)² or Σ|Δ|/Δτ).
    pub variation: String,
}

impl Default for WeightTimeConfig {
    fn default() -> Self {
        Self {
            mode: FitMode::Static,
            metric: "log1p".into(),
            vary: "alpha".into(),
            select: "cv".into(),
            lambda_range: [1e-6, 1e6],
            front_tol: 0.02,
            max_points: None,
            starts: 4,
            polish_max_vars: 2000,
            numerics: "standard".into(),
            variation: "l2".into(),
        }
    }
}

impl WeightTimeConfig {
    /// The point cap: `weight_time_max_points`, else 128 (1-D front) or 2500 (2-D, vary = alpha_beta; R64).
    pub fn max_points(&self) -> usize {
        self.max_points
            .unwrap_or(if self.vary == "alpha_beta" { 2500 } else { 128 })
    }

    fn read(k: &mut Keys) -> Result<Self, ConfigError> {
        let d = Self::default();
        let mode = k.string("weight_time_mode", "static")?;
        choose("weight_time_mode", &mode, &["static", "smooth"])?;
        let metric = k.string("weight_time_metric", &d.metric)?;
        choose("weight_time_metric", &metric, &["log1p", "linear"])?;
        let vary = k.string("weight_time_vary", &d.vary)?;
        choose("weight_time_vary", &vary, &["alpha", "alpha_beta"])?;
        let select = k.string("weight_time_select", &d.select)?;
        choose("weight_time_select", &select, &["cv", "knee"])?;
        let numerics = k.string("weight_time_numerics", &d.numerics)?;
        choose("weight_time_numerics", &numerics, &["standard", "refined"])?;
        let variation = k.string("weight_time_variation", &d.variation)?;
        choose("weight_time_variation", &variation, &["l2", "l1"])?;
        if k.get("weight_time_lambda_grid").is_some() {
            return err("weight_time_lambda_grid is withdrawn (spec §6 S2, the adaptive front): set \
                        weight_time_lambda_range = [lo, hi] (dimensionless λ, default [1e-6, 1e6]) and \
                        weight_time_front_tol instead");
        }
        if k.get("weight_time_gap").is_some() {
            return err(
                "weight_time_gap is withdrawn (spec §6 S2, the adaptive front): set \
                        weight_time_front_tol (default 0.02) instead",
            );
        }
        // ruling R76: the front starts at λ̂ = 1, so the range must contain it
        let lambda_range = match k.times("weight_time_lambda_range")? {
            None => d.lambda_range,
            Some(r) if r.len() == 2 && r.iter().all(|l| l.is_finite()) && 0.0 < r[0] && r[0] < 1.0 && 1.0 < r[1] => {
                [r[0], r[1]]
            }
            Some(_) => {
                return err("weight_time_lambda_range must be two finite numbers lo, hi with 0 < lo < 1 < hi (the front starts at λ̂ = 1), \
                            e.g. [1e-6, 1e6]")
            }
        };
        let front_tol = k.float("weight_time_front_tol", d.front_tol)?;
        if !(front_tol.is_finite() && front_tol > 0.0 && front_tol < 1.0) {
            return err(format!(
                "weight_time_front_tol must be a number above 0 and below 1, got {}",
                py_float(front_tol)
            ));
        }
        let max_points = match k.get("weight_time_max_points") {
            None => None,
            Some(_) => {
                let m = k.uint("weight_time_max_points", 0)? as usize;
                if m < 3 {
                    return err(format!(
                        "weight_time_max_points must be an integer of at least 3, got {m}"
                    ));
                }
                Some(m)
            }
        };
        let starts = k.uint("weight_time_starts", d.starts as u64)? as usize;
        let polish_max_vars =
            k.uint("weight_time_polish_max_vars", d.polish_max_vars as u64)? as usize;
        let mode = if mode == "smooth" {
            FitMode::Smooth
        } else {
            FitMode::Static
        };
        Ok(Self {
            mode,
            metric,
            vary,
            select,
            lambda_range,
            front_tol,
            max_points,
            starts,
            polish_max_vars,
            numerics,
            variation,
        })
    }
}

/// Input keys that the input layer reads (task 2); kept as given.
pub const KINOPT_INPUT_KEYS: [&str; 6] = [
    "input1",
    "network",
    "ids",
    "time_unit",
    "value_type",
    "baseline",
];
pub const TFOPT_INPUT_KEYS: [&str; 9] = [
    "input1",
    "input3",
    "network",
    "ids",
    "time_unit",
    "value_type",
    "baseline",
    "study",
    "condition",
];

/// Every setting of a KinOpt 0.14.0 run (`kinopt.api.RunConfig`) that ptmweight has.
#[derive(Debug, Clone, PartialEq)]
pub struct KinoptConfig {
    pub time_points: Option<Vec<f64>>,
    pub n_starts: usize,
    pub jitter_scale: f64,
    pub start_seed: u64,
    pub base_seed: u64,
    pub loss_type: KinoptLoss,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub scaling_method: String,
    pub split_point: i64,
    pub segment_points: Vec<i64>,
    pub prediction_transform: Transform,
    pub out_file: String,
    pub n_jobs: i64,
    pub init_strategy: InitStrategy,
    pub plots: bool,
    pub fit_analysis: bool,
    pub report: bool,
    pub copy_to_ode_data_dir: Option<PathBuf>,
    pub bundle: bool,
    pub alpha_prior: Option<PathBuf>,
    pub alpha_prior_strength: Option<f64>,
    /// `drop`, `error` or `drop_sites`.
    pub kinase_data_fallback: String,
    pub control_protein: Option<String>,
    pub baseline_share: bool,
    pub alpha_uniform_strength: Option<f64>,
    pub beta_uniform_strength: Option<f64>,
    pub derivative_strength: Option<f64>,
    pub weight_time: WeightTimeConfig,
    /// The input keys of the table, unread.
    pub inputs: Table,
}

/// KinOpt `BASE_SEED`.
pub const KINOPT_BASE_SEED: u64 = 20260115;
const KINOPT_VERSION: &str = "KinOpt 0.14.0";
const TFOPT_VERSION: &str = "TFOpt 0.4.0";
const JAXOPT_METHODS: [&str; 10] = [
    "projected-gradient",
    "lbfgsb",
    "slsqp",
    "non-negative",
    "unconstrained",
    "l-bfgs-b",
    "lbfgs-b",
    "projected_gradient",
    "nonnegative",
    "lbfgs-unconstrained",
];
const SCALING_METHODS: [&str; 7] = [
    "none",
    "min_max",
    "log",
    "temporal",
    "segmented",
    "slope",
    "cumulative",
];

fn method(k: &mut Keys, version: &str, extra_jaxopt: &[&str]) -> Result<(), ConfigError> {
    let m = k.string("method", "scipy-slsqp")?;
    if m == "scipy-slsqp" {
        return Ok(());
    }
    if JAXOPT_METHODS.contains(&m.as_str()) || extra_jaxopt.contains(&m.to_lowercase().as_str()) {
        return err(format!(
            "method '{m}' (JAXopt) is not in ptmweight; {version} has it"
        ));
    }
    err(format!(
        "method '{m}' is not supported; choose from scipy-slsqp"
    ))
}

fn input_keys(t: &Table, keys: &[&str]) -> Table {
    t.iter()
        .filter(|(k, _)| keys.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn fallback(k: &mut Keys) -> Result<String, ConfigError> {
    const FALLBACKS: [&str; 3] = ["drop", "error", "drop_sites"];
    let given = k.opt_string("kinase_data_fallback")?;
    if let Some(g) = &given {
        choose("kinase_data_fallback", g, &FALLBACKS)?;
    }
    let old = match k.get("estimate_missing_kinases") {
        None => None,
        Some(Value::Boolean(b)) => Some(*b),
        Some(v) => {
            return err(format!(
                "estimate_missing_kinases must be true or false, got {}",
                py_repr(v)
            ))
        }
    };
    let Some(old) = old else {
        return Ok(given.unwrap_or_else(|| "drop".into()));
    };
    let meant = if old { "error" } else { "drop_sites" };
    match given {
        Some(g) if g != meant => err(format!(
            "kinase_data_fallback = '{g}' and estimate_missing_kinases = {old} ('{meant}') disagree; keep \
             kinase_data_fallback"
        )),
        _ => Ok(meant.into()),
    }
}

impl KinoptConfig {
    /// Read a `[kinopt]` table; unknown keys come back as warnings. Defaults are `RunConfig`'s.
    pub fn from_toml_table(t: &Table) -> Result<(Self, Vec<Warning>), ConfigError> {
        let mut k = Keys::new(t);
        for name in KINOPT_INPUT_KEYS.iter().chain(&["results_dir", "modes"]) {
            k.used.insert(name);
        }
        // __post_init__ order: method, prediction_transform, loss_version, n_starts, fallback, …
        method(&mut k, KINOPT_VERSION, &[])?;
        let prediction_transform = Transform::parse(&k.string("prediction_transform", "none")?)?;
        match k.int("loss_version", 2)? {
            2 => {}
            1 => {
                return err(format!(
                    "loss_version = 1 is not in ptmweight; {KINOPT_VERSION} has it"
                ))
            }
            v => return err(format!("loss_version {v} is not supported; choose from 2")),
        }
        let n_starts = k.int("n_starts", 64)?;
        if n_starts < 1 {
            return err("n_starts must be at least 1");
        }
        let kinase_data_fallback = fallback(&mut k)?;
        let alpha_prior = k
            .opt_string("alpha_prior")?
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let alpha_prior_strength = k.float("alpha_prior_strength", f64::NAN)?;
        let alpha_prior_strength = (!alpha_prior_strength.is_nan()).then_some(alpha_prior_strength);
        if alpha_prior.is_none() != alpha_prior_strength.is_none() {
            return err("alpha_prior and alpha_prior_strength are set together");
        }
        let baseline_share = k.bool_strict("baseline_share", false)?;
        let scaling_method = k.string("scaling_method", "none")?;
        if baseline_share && scaling_method != "none" {
            return err("baseline_share needs scaling_method = \"none\": the baseline is the level 1 of a fold change");
        }
        if baseline_share && alpha_prior.is_some() {
            return err("baseline_share and alpha_prior cannot be combined: the prior is on shares without a baseline");
        }
        let alpha_uniform_strength = k.strength("alpha_uniform_strength")?;
        let beta_uniform_strength = k.strength("beta_uniform_strength")?;
        let derivative_strength = k.strength("derivative_strength")?;
        if baseline_share && alpha_uniform_strength.is_some() {
            return err("baseline_share and alpha_uniform_strength cannot be combined: uniform α are shares without a \
                        baseline");
        }
        // Checks of ptmweight where KinOpt has none (rule 10: an unknown value is not silently replaced).
        choose("scaling_method", &scaling_method, &SCALING_METHODS)?;
        let init = k.string("init_strategy", "hybrid")?;
        choose("init_strategy", &init, &["hybrid", "jitter", "uniform"])?;
        let init_strategy = match init.as_str() {
            "hybrid" => InitStrategy::Hybrid,
            "jitter" => InitStrategy::Jitter,
            _ => InitStrategy::Uniform,
        };
        let loss = k.string("loss_type", "weighted")?;
        choose("loss_type", &loss, &KinoptLoss::NAMES)?;
        let loss_type = match loss.as_str() {
            "base" => KinoptLoss::Base,
            "weighted" => KinoptLoss::Weighted,
            "softl1" => KinoptLoss::Softl1,
            "cauchy" => KinoptLoss::Cauchy,
            _ => KinoptLoss::Arctan,
        };
        let c = KinoptConfig {
            time_points: k.times("time_points")?,
            n_starts: n_starts as usize,
            jitter_scale: k.float("jitter_scale", 0.10)?,
            start_seed: k.uint("start_seed", 20260115)?,
            base_seed: k.uint("base_seed", KINOPT_BASE_SEED)?,
            loss_type,
            lower_bound: k.float("lower_bound", -4.0)?,
            upper_bound: k.float("upper_bound", 4.0)?,
            scaling_method,
            split_point: k.int("split_point", 9)?,
            segment_points: k.ints("segment_points", &[0, 3, 6, 9, 14])?,
            prediction_transform,
            out_file: k.string("out_file", "kinopt_results.xlsx")?,
            n_jobs: k.int("n_jobs", -1)?,
            init_strategy,
            plots: k.bool_strict("plots", true)?,
            fit_analysis: k.bool_strict("fit_analysis", true)?,
            report: k.bool_strict("report", true)?,
            copy_to_ode_data_dir: k.opt_string("copy_to_ode_data_dir")?.map(PathBuf::from),
            bundle: k.bool_strict("bundle", true)?,
            alpha_prior,
            alpha_prior_strength,
            kinase_data_fallback,
            control_protein: k
                .opt_string("control_protein")?
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
            baseline_share,
            alpha_uniform_strength,
            beta_uniform_strength,
            derivative_strength,
            weight_time: WeightTimeConfig::read(&mut k)?,
            inputs: input_keys(t, &KINOPT_INPUT_KEYS),
        };
        Ok((c, k.unknown("kinopt")))
    }
}

/// Every setting of a TFOpt 0.4.0 run (`tfopt.api.RunConfig`) that ptmweight has.
#[derive(Debug, Clone, PartialEq)]
pub struct TfoptConfig {
    pub time_points: Option<Vec<f64>>,
    pub ms_time_points: Option<Vec<f64>>,
    pub n_starts: usize,
    pub jitter_scale: f64,
    pub start_seed: u64,
    pub seed: u64,
    pub p_random: f64,
    pub loss_type: TfoptLoss,
    pub lower_bound: f64,
    pub upper_bound: f64,
    pub prediction_transform: Transform,
    /// `protein_then_mrna` or `mrna`.
    pub tf_protein_source: String,
    pub out_file: String,
    pub maxiter: u64,
    pub tol: f64,
    pub n_jobs: i64,
    pub threads_per_worker: i64,
    /// Only used by the JAXopt methods of TFOpt; kept for `run_config.json`.
    pub allow_nonsmooth: bool,
    pub feasibility_tol: f64,
    pub acceptance_tol: f64,
    pub plots: bool,
    pub fit_analysis: bool,
    pub report: bool,
    pub copy_to_ode_data_dir: Option<PathBuf>,
    pub bundle: bool,
    pub fill_gaps: bool,
    /// `drop`, `error` or `drop_targets`.
    pub tf_data_fallback: String,
    pub baseline_share: bool,
    pub alpha_uniform_strength: Option<f64>,
    pub beta_uniform_strength: Option<f64>,
    pub derivative_strength: Option<f64>,
    pub weight_time: WeightTimeConfig,
    pub inputs: Table,
}

impl TfoptConfig {
    /// Read a `[tfopt]` table; unknown keys come back as warnings. Defaults are `RunConfig`'s.
    pub fn from_toml_table(t: &Table) -> Result<(Self, Vec<Warning>), ConfigError> {
        let mut k = Keys::new(t);
        for name in TFOPT_INPUT_KEYS.iter().chain(&["results_dir"]) {
            k.used.insert(name);
        }
        if k.get("input4").is_some() {
            return err(format!(
                "input4 is not in ptmweight; {TFOPT_VERSION} has it (tfopt convert-input4)"
            ));
        }
        method(&mut k, TFOPT_VERSION, &["projectedgradient", "lbfgs"])?;
        let prediction_transform = Transform::parse(&k.string("prediction_transform", "clip")?)?;
        let tf_protein_source = k.string("tf_protein_source", "protein_then_mrna")?;
        if tf_protein_source == "legacy_first_site" {
            return err(format!("tf_protein_source = 'legacy_first_site' is not in ptmweight; {TFOPT_VERSION} has it"));
        }
        choose(
            "tf_protein_source",
            &tf_protein_source,
            &["protein_then_mrna", "mrna", "legacy_first_site"],
        )?;
        let ms_alignment = k.string("ms_alignment", "by_time")?;
        if ms_alignment == "legacy_position" {
            return err(format!(
                "ms_alignment = 'legacy_position' is not in ptmweight; {TFOPT_VERSION} has it"
            ));
        }
        choose(
            "ms_alignment",
            &ms_alignment,
            &["by_time", "legacy_position"],
        )?;
        let loss = k.int("loss_type", 5)?;
        let Some(&loss_type) = usize::try_from(loss)
            .ok()
            .and_then(|i| TfoptLoss::ALL.get(i))
        else {
            return err(format!(
                "loss_type {loss} is not supported; choose from 0..6"
            ));
        };
        let fill_gaps = k.bool_strict("fill_gaps", false)?;
        let tf_data_fallback = k.string("tf_data_fallback", "drop")?;
        if !["drop", "error", "drop_targets"].contains(&tf_data_fallback.as_str()) {
            return err(format!(
                "tf_data_fallback '{tf_data_fallback}' is not supported; choose from drop, error, drop_targets"
            ));
        }
        let baseline_share = k.bool_strict("baseline_share", false)?;
        let alpha_uniform_strength = k.strength("alpha_uniform_strength")?;
        let beta_uniform_strength = k.strength("beta_uniform_strength")?;
        let derivative_strength = k.strength("derivative_strength")?;
        if baseline_share && alpha_uniform_strength.is_some() {
            return err("alpha_uniform_strength is not available with baseline_share: the uniform shares would include \
                        the baseline; set one of them");
        }
        let n_starts = k.int("n_starts", 64)?;
        if n_starts < 1 {
            return err("n_starts must be at least 1");
        }
        let lower_bound = k.float("lower_bound", -4.0)?;
        let upper_bound = k.float("upper_bound", 4.0)?;
        if lower_bound > upper_bound {
            return err("lower_bound must not exceed upper_bound");
        }
        let weight_time = WeightTimeConfig::read(&mut k)?;
        if weight_time.mode == FitMode::Smooth && loss_type == TfoptLoss::Mae {
            return err("weight_time_mode = 'smooth' is refused with loss_type 1 (MAE): it is nonsmooth in the residual");
        }
        let c = TfoptConfig {
            time_points: k.times("time_points")?,
            ms_time_points: k.times("ms_time_points")?,
            n_starts: n_starts as usize,
            jitter_scale: k.float("jitter_scale", 0.10)?,
            start_seed: k.uint("start_seed", 0)?,
            seed: k.uint("seed", 123)?,
            p_random: k.float("p_random", 0.3)?,
            loss_type,
            lower_bound,
            upper_bound,
            prediction_transform,
            tf_protein_source,
            out_file: k.string("out_file", "tfopt_results.xlsx")?,
            maxiter: k.uint("maxiter", 20000)?,
            tol: k.float("tol", 1e-10)?,
            n_jobs: k.int("n_jobs", -1)?,
            threads_per_worker: k.int("threads_per_worker", 1)?,
            allow_nonsmooth: k.bool_strict("allow_nonsmooth", false)?,
            feasibility_tol: k.float("feasibility_tol", 1e-8)?,
            acceptance_tol: k.float("acceptance_tol", 1e-10)?,
            plots: k.bool_strict("plots", true)?,
            fit_analysis: k.bool_strict("fit_analysis", true)?,
            report: k.bool_strict("report", true)?,
            copy_to_ode_data_dir: k.opt_string("copy_to_ode_data_dir")?.map(PathBuf::from),
            bundle: k.bool_strict("bundle", true)?,
            fill_gaps,
            tf_data_fallback,
            baseline_share,
            alpha_uniform_strength,
            beta_uniform_strength,
            derivative_strength,
            weight_time,
            inputs: input_keys(t, &TFOPT_INPUT_KEYS),
        };
        Ok((c, k.unknown("tfopt")))
    }
}
