//! Warnings: every change to the input, and every setting that is not used, is reported (CLAUDE.md rule 10).
use serde::Serialize;

/// One event that lands in the manifest.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Warning {
    /// Short machine-readable kind, e.g. `unknown_setting`, `dropped_edge`.
    pub code: &'static str,
    /// The message, for people.
    pub message: String,
}

impl Warning {
    pub fn new(code: &'static str, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}
