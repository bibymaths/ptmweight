//! Outputs (spec §5).
pub mod check;
pub mod kinopt;
pub mod kinopt_bundle;
pub mod network;
pub mod smooth;
pub mod table;
pub mod tfopt;
pub mod tfopt_bundle;

use crate::progress::Progress;

/// How `kinopt::write_results` / `tfopt::write_results` write a run (none of it changes a result).
#[derive(Clone, Copy)]
pub struct WriteOptions<'a> {
    /// The run's time (`created_utc` of run_config.json and the manifest), `YYYY-MM-DDTHH:MM:SSZ`.
    pub created_utc: &'a str,
    /// Also draw the figures as PNG (the CLI's `--png`).
    pub png: bool,
    pub progress: Option<Progress<'a>>,
}

impl<'a> WriteOptions<'a> {
    /// At `created_utc`, without PNG and without progress events.
    pub fn at(created_utc: &'a str) -> Self {
        WriteOptions {
            created_utc,
            png: false,
            progress: None,
        }
    }
}

/// The formats the figures are drawn in; `--png` adds PNG.
#[cfg(feature = "plots")]
pub const PLOT_FORMATS: &[crate::plots::PlotFormat] =
    &[crate::plots::PlotFormat::Pdf, crate::plots::PlotFormat::Svg];

/// `PLOT_FORMATS`, plus PNG with `png`.
#[cfg(feature = "plots")]
pub fn plot_formats(png: bool) -> Vec<crate::plots::PlotFormat> {
    let mut f = PLOT_FORMATS.to_vec();
    if png {
        f.push(crate::plots::PlotFormat::Png);
    }
    f
}
