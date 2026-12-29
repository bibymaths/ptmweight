//! Gate A6 driver: fit TFOpt's inputs (a study folder its `study` key names, or the separate files) and write the
//! results folder. `tfopt_run <base dir> <out_dir> <settings.toml>`; paths in the settings are relative to the base.
use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::read_files;
use ptmweight_core::out::tfopt::write_results;
use ptmweight_core::presets::tfopt_fit;
use ptmweight_core::solve::solve_static;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let fail = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(1)
    };
    let text = std::fs::read_to_string(&a[3]).unwrap_or_else(|e| fail(e.to_string()));
    let (cfg, _) = TfoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap_or_else(|e| fail(e.to_string()));
    let inputs = read_files(&cfg, Path::new(&a[1])).unwrap_or_else(|e| fail(e.to_string()));
    let fit = tfopt_fit(&cfg, inputs.layer.clone()).unwrap_or_else(|e| fail(e));
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    // smooth mode (contract 1.3, A6)
    let smooth = (cfg.weight_time.mode == ptmweight_core::config::FitMode::Smooth).then(|| {
        ptmweight_core::smooth::fit::fit_smooth(
            &fit,
            &cfg.weight_time,
            &ptmweight_core::smooth::front::FrontSettings::tfopt(&cfg),
            &sol,
            None,
        )
        .unwrap_or_else(|e| fail(e))
    });
    write_results(
        Path::new(&a[2]),
        &cfg,
        &inputs,
        &fit,
        &sol,
        smooth.as_ref(),
        &ptmweight_core::out::WriteOptions::at("1970-01-01T00:00:00Z"),
    )
    .unwrap_or_else(|e| fail(e));
}
