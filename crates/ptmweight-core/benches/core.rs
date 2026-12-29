//! Criterion benches (docs/plan.md task 11): the kernels, the static objective, the smooth Φ and a whole static
//! solve, on the invented R97 layer of `synthetic::r97` (12 targets, 72 edges, 10 times). Per available kernel where
//! the kernel matters. End-to-end runs against the Python tools are gate A11 (`gates/a11_speed.py`).
use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ptmweight_core::config::KinoptConfig;
use ptmweight_core::kernels::Kernel;
use ptmweight_core::presets::{kinopt_fit, StaticFit};
use ptmweight_core::smooth::objective::SmoothObjective;
use ptmweight_core::solve::solve_static;
use ptmweight_core::synthetic;

fn fit() -> (StaticFit, KinoptConfig) {
    let text = "time_unit = \"min\"\nvalue_type = \"linear_fc\"\nweight_time_mode = \"smooth\"\n";
    let cfg = KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0;
    let f = kinopt_fit(&cfg, synthetic::r97(1).layer, None).unwrap();
    (f, cfg)
}

fn kernels(c: &mut Criterion) {
    let n = 4096;
    let a: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let b: Vec<f64> = (0..n).map(|i| (i as f64 * 0.11).cos()).collect();
    let mut g = c.benchmark_group("kernel");
    for k in Kernel::available() {
        g.bench_function(BenchmarkId::new("dot4_4096", k.as_str()), |bn| {
            bn.iter(|| k.dot4(black_box(&a), black_box(&b)))
        });
        let mut d = vec![0.0; n];
        g.bench_function(BenchmarkId::new("vaxpy_4096", k.as_str()), |bn| {
            bn.iter(|| k.vaxpy(black_box(&mut d), black_box(&a), black_box(&b)))
        });
    }
    g.finish();
}

fn objective(c: &mut Criterion) {
    let (f, cfg) = fit();
    let theta = f.starts[0].clone();
    let mut g = c.benchmark_group("objective");
    for k in Kernel::available() {
        let obj = f.objective.clone().with_kernel(k);
        let mut ws = obj.workspace();
        let mut grad = vec![0.0; theta.len()];
        g.bench_function(BenchmarkId::new("static_value_grad", k.as_str()), |bn| {
            bn.iter(|| obj.value_grad(black_box(&theta), &mut grad, &mut ws))
        });
        let so = SmoothObjective::new(obj.clone(), &f.geometry, &cfg.weight_time).unwrap();
        let x = so.tile(&theta);
        let mut sw = so.workspace();
        let mut sg = vec![0.0; x.len()];
        g.bench_function(BenchmarkId::new("smooth_eval_grad", k.as_str()), |bn| {
            bn.iter(|| so.eval(black_box(&x), (1.0, 0.0), Some(&mut sg), &mut sw))
        });
    }
    g.finish();
}

fn static_solve(c: &mut Criterion) {
    let (f, _) = fit();
    let mut g = c.benchmark_group("solve");
    g.sample_size(10);
    g.bench_function("static_kinopt_synthetic", |bn| {
        bn.iter(|| solve_static(&f.objective, &f.geometry, f.starts.clone(), &f.rule))
    });
    g.finish();
}

criterion_group!(benches, kernels, objective, static_solve);
criterion_main!(benches);
