//! `ptmweight kinopt validate` / `ptmweight tfopt validate` (spec §9): the inputs read and checked as `run` reads
//! them, without a fit, as the rows of KinOpt 0.14.0 `api.validate_config` / `validate_study` and TFOpt 0.4.0
//! `api.validate`: each check's name, status, count and detail, in the Python tool's order.
use std::path::Path;

use crate::config::{KinoptConfig, TfoptConfig};
use crate::inputs::{kinopt, tfopt};
use crate::run::{self, RunError, Source};

/// The status of a check (`ok`, `warning`, `error`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Nothing to report.
    Ok,
    /// A run goes on, but leaves something out or reports it.
    Warning,
    /// A run cannot use these inputs.
    Error,
}

impl Status {
    /// `ok`, `warning`, `error`.
    pub fn as_str(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Warning => "warning",
            Status::Error => "error",
        }
    }

    /// `warning` if `bad`, else `ok`.
    pub fn warn_if(bad: bool) -> Status {
        if bad {
            Status::Warning
        } else {
            Status::Ok
        }
    }
}

/// One row of the Python tool's `ValidationReport.checks`.
#[derive(Debug, Clone, PartialEq)]
pub struct Check {
    /// What is checked.
    pub check: String,
    /// Its outcome.
    pub status: Status,
    /// How many rows, edges or entities it concerns (0: none shown).
    pub count: usize,
    /// What they are ("" for none).
    pub detail: String,
}

impl Check {
    /// A row.
    pub fn new(check: &str, status: Status, count: usize, detail: impl Into<String>) -> Check {
        Check {
            check: check.into(),
            status,
            count,
            detail: detail.into(),
        }
    }

    /// The line the `validate` commands print: `[status ] check (count): detail` (the count if not 0, the detail if
    /// not empty).
    pub fn line(&self) -> String {
        let mut s = format!("[{:<7}] {}", self.status.as_str(), self.check);
        if self.count != 0 {
            s.push_str(&format!(" ({})", self.count));
        }
        if !self.detail.is_empty() {
            s.push_str(": ");
            s.push_str(&self.detail);
        }
        s
    }
}

/// True if no check is an error (`ValidationReport.ok`).
pub fn passed(checks: &[Check]) -> bool {
    checks.iter().all(|c| c.status != Status::Error)
}

/// `kinopt validate`: a study folder (KinOpt `validate_study`) or a config.toml (`validate_config`). The settings
/// are read as `run` reads them; a config.toml that `run` refuses is an `Err` (KinOpt's `load_config` raises), a
/// study whose settings or tables cannot be read is the check `study readable`.
pub fn validate_kinopt(path: &Path, condition: Option<&str>) -> Result<Vec<Check>, RunError> {
    if crate::vfs::is_dir(path) {
        let folder = kinopt::resolve(path);
        let settings = match kinopt::study_settings(&folder) {
            Ok(s) => s.unwrap_or_default(),
            Err(e) => return Ok(vec![kinopt::study_unreadable(&e)]),
        };
        let (cfg, _) =
            KinoptConfig::from_toml_table(&settings).map_err(|e| RunError::Input(e.0))?;
        return Ok(kinopt::validate_study(&folder, condition, &cfg));
    }
    let plan = run::kinopt_plan(path, condition)?;
    let (cfg, _) =
        KinoptConfig::from_toml_table(&plan.settings).map_err(|e| RunError::Input(e.0))?;
    match &plan.source {
        Source::Files { data_dir } => Ok(kinopt::validate_files(&cfg, data_dir)),
        Source::Study { folder } => Ok(kinopt::validate_study(folder, condition, &cfg)),
    }
}

/// `tfopt validate`: a study folder or a config.toml, read as `run` reads it (TFOpt `_config`; its refusals are an
/// `Err`), then TFOpt `api.validate`.
pub fn validate_tfopt(path: &Path, condition: Option<&str>) -> Result<Vec<Check>, RunError> {
    let plan = run::tfopt_plan(path, condition)?;
    let (cfg, _) =
        TfoptConfig::from_toml_table(&plan.settings).map_err(|e| RunError::Input(e.0))?;
    let data_dir = match &plan.source {
        Source::Files { data_dir } | Source::Study { folder: data_dir } => data_dir,
    };
    // TFOpt does not catch this failure (a traceback, exit 1): not a refused input
    tfopt::validate(&cfg, data_dir).map_err(|e| RunError::Failed(e.0))
}
