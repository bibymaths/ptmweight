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
    /// The progress receiver; None: no events.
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

/// `(relative path, bytes)` files into `dir`, their folders made as needed.
pub fn write_files(dir: &std::path::Path, files: Vec<(String, Vec<u8>)>) -> Result<(), String> {
    for (rel, bytes) in files {
        let p = dir.join(&rel);
        if let Some(parent) = p.parent() {
            crate::vfs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        crate::vfs::write(&p, bytes).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}
