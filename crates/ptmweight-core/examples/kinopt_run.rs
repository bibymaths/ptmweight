//! Gate A6 driver: fit a KinOpt study (or the separate files of a config) and write its results folder.
//! `kinopt_run <study folder | files dir> <out_dir> [config.toml]`; a folder without `config.toml` is read as files.
use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt;
use ptmweight_core::out::kinopt::write_results;
use ptmweight_core::presets::kinopt_fit;
use ptmweight_core::solve::solve_static;
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let fail = |e: String| -> ! {
        eprintln!("{e}");
        std::process::exit(1)
    };
    let text = a
        .get(3)
        .map(|p| std::fs::read_to_string(p).unwrap())
        .unwrap_or_default();
    let (cfg, _) = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap_or_else(|e| fail(e.to_string()));
    let src = Path::new(&a[1]);
    let inputs = if src.join("config.toml").is_file() {
        kinopt::read_study(src, None, &cfg).unwrap_or_else(|e| fail(e.to_string()))
    } else {
        kinopt::read_files(&cfg, src).unwrap_or_else(|e| fail(e.to_string()))
    };
    let fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref())
        .unwrap_or_else(|e| fail(e));
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    // smooth mode (contract 1.3, A6)
    let smooth = (cfg.weight_time.mode == ptmweight_core::config::FitMode::Smooth).then(|| {
        ptmweight_core::smooth::fit::fit_smooth(
            &fit,
            &cfg.weight_time,
            &ptmweight_core::smooth::front::FrontSettings::kinopt(&cfg),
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
