//! Gate A6 driver: fit a KinOpt study and write its results folder. `kinopt_run <study> <out_dir> [config.toml]`.
use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt;
use ptmweight_core::out::kinopt::{kinopt_report, RunMeta};
use ptmweight_core::presets::kinopt_fit;
use ptmweight_core::solve::solve_static;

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
    let inputs = kinopt::read_study(std::path::Path::new(&a[1]), None, &cfg)
        .unwrap_or_else(|e| fail(e.to_string()));
    let fit = kinopt_fit(&cfg, inputs.layer.clone(), inputs.alpha_prior.as_deref())
        .unwrap_or_else(|e| fail(e));
    let sol = solve_static(&fit.objective, &fit.geometry, fit.starts.clone(), &fit.rule);
    let meta = RunMeta {
        created_utc: "1970-01-01T00:00:00Z".into(),
        results_dir: Some(a[2].clone()),
    };
    let report = kinopt_report(&cfg, &inputs, &fit, &sol, &meta);
    report
        .write(std::path::Path::new(&a[2]), &cfg.out_file)
        .unwrap_or_else(|e| fail(e));
}
