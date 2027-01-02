//! Task 1: settings of both presets, their defaults (`RunConfig` of kinopt 0.14.0 / tfopt 0.4.0) and validation
//! messages (the Python `ValueError` texts), and the refusals of spec §0.
use ptmweight_core::config::{
    FitMode, InitStrategy, KinoptConfig, KinoptLoss, PlotSettings, TfoptConfig, TfoptLoss,
    Transform, WeightTimeConfig,
};

fn kin(src: &str) -> Result<KinoptConfig, String> {
    KinoptConfig::from_toml_table(&src.parse::<toml::Table>().unwrap())
        .map(|(c, _)| c)
        .map_err(|e| e.to_string())
}

fn tf(src: &str) -> Result<TfoptConfig, String> {
    TfoptConfig::from_toml_table(&src.parse::<toml::Table>().unwrap())
        .map(|(c, _)| c)
        .map_err(|e| e.to_string())
}

#[test]
fn kinopt_defaults_are_runconfig_defaults() {
    let c = kin("").unwrap();
    assert_eq!(c.n_starts, 64);
    assert_eq!(c.jitter_scale, 0.10);
    assert_eq!(c.start_seed, 20260115);
    assert_eq!(c.base_seed, 20260115);
    assert_eq!(c.loss_type, KinoptLoss::Weighted);
    assert_eq!((c.lower_bound, c.upper_bound), (-4.0, 4.0));
    assert_eq!(c.scaling_method, "none");
    assert_eq!(c.split_point, 9);
    assert_eq!(c.segment_points, vec![0, 3, 6, 9, 14]);
    assert_eq!(c.prediction_transform, Transform::None);
    assert_eq!(c.out_file, "kinopt_results.xlsx");
    assert_eq!(c.n_jobs, -1);
    assert_eq!(c.init_strategy, InitStrategy::Hybrid);
    assert!(c.plots && c.fit_analysis && c.report && c.bundle);
    assert_eq!(c.kinase_data_fallback, "drop");
    assert!(!c.baseline_share);
    assert!(c.alpha_prior.is_none() && c.alpha_prior_strength.is_none());
    assert!(c.alpha_uniform_strength.is_none() && c.beta_uniform_strength.is_none());
    assert!(c.derivative_strength.is_none());
    assert!(c.control_protein.is_none() && c.time_points.is_none());
    assert_eq!(c.weight_time, WeightTimeConfig::default());
    assert_eq!(c.weight_time.mode, FitMode::Static);
}

#[test]
fn tfopt_defaults_are_runconfig_defaults() {
    let c = tf("").unwrap();
    assert_eq!(c.n_starts, 64);
    assert_eq!(c.jitter_scale, 0.10);
    assert_eq!(c.start_seed, 0);
    assert_eq!(c.seed, 123);
    assert_eq!(c.p_random, 0.3);
    assert_eq!(c.loss_type, TfoptLoss::ElasticNet);
    assert_eq!((c.lower_bound, c.upper_bound), (-4.0, 4.0));
    assert_eq!(c.prediction_transform, Transform::Clip);
    assert_eq!(c.tf_protein_source, "protein_then_mrna");
    assert_eq!(c.out_file, "tfopt_results.xlsx");
    assert_eq!(c.maxiter, 20000);
    assert_eq!(c.tol, 1e-10);
    assert_eq!(c.n_jobs, -1);
    assert_eq!(c.feasibility_tol, 1e-8);
    assert_eq!(c.acceptance_tol, 1e-10);
    assert!(!c.allow_nonsmooth && !c.fill_gaps && !c.baseline_share);
    assert_eq!(c.tf_data_fallback, "drop");
    assert!(c.plots && c.fit_analysis && c.report && c.bundle);
}

#[test]
fn kinopt_messages_are_the_python_ones() {
    let cases = [
        ("prediction_transform = 'relu'", "prediction_transform 'relu' is not supported; choose from clip, none, softplus"),
        ("n_starts = 0", "n_starts must be at least 1"),
        ("alpha_prior = 'p.zip'", "alpha_prior and alpha_prior_strength are set together"),
        ("baseline_share = 1", "baseline_share must be true or false, got 1"),
        ("baseline_share = true\nscaling_method = 'log'",
         "baseline_share needs scaling_method = \"none\": the baseline is the level 1 of a fold change"),
        ("baseline_share = true\nalpha_prior = 'p'\nalpha_prior_strength = 1.0",
         "baseline_share and alpha_prior cannot be combined: the prior is on shares without a baseline"),
        ("baseline_share = true\nalpha_uniform_strength = 1.0",
         "baseline_share and alpha_uniform_strength cannot be combined: uniform α are shares without a baseline"),
        ("derivative_strength = 0.0",
         "derivative_strength must be a number above 0 (leave it out for no penalty), got 0.0"),
        ("beta_uniform_strength = true",
         "beta_uniform_strength must be a number above 0 (leave it out for no penalty), got True"),
        ("kinase_data_fallback = 'drop_targets'",
         "kinase_data_fallback 'drop_targets' is not supported; choose from drop, error, drop_sites"),
    ];
    for (src, msg) in cases {
        assert_eq!(kin(src).unwrap_err(), msg, "{src}");
    }
}

#[test]
fn kinopt_estimate_missing_kinases_maps_to_fallback() {
    assert_eq!(
        kin("estimate_missing_kinases = true")
            .unwrap()
            .kinase_data_fallback,
        "error"
    );
    assert_eq!(
        kin("estimate_missing_kinases = false")
            .unwrap()
            .kinase_data_fallback,
        "drop_sites"
    );
    assert_eq!(
        kin("estimate_missing_kinases = true\nkinase_data_fallback = 'drop_sites'").unwrap_err(),
        "kinase_data_fallback = 'drop_sites' and estimate_missing_kinases = true ('error') disagree; keep \
         kinase_data_fallback"
    );
}

#[test]
fn tfopt_messages_are_the_python_ones() {
    let cases = [
        ("loss_type = 7", "loss_type 7 is not supported; choose from 0..6"),
        ("fill_gaps = 'yes'", "fill_gaps must be true or false, got 'yes'"),
        ("tf_data_fallback = 'drop_sites'",
         "tf_data_fallback 'drop_sites' is not supported; choose from drop, error, drop_targets"),
        ("baseline_share = true\nalpha_uniform_strength = 2.0",
         "alpha_uniform_strength is not available with baseline_share: the uniform shares would include the \
          baseline; set one of them"),
        ("n_starts = 0", "n_starts must be at least 1"),
        ("lower_bound = 1.0\nupper_bound = 0.0", "lower_bound must not exceed upper_bound"),
        ("tf_protein_source = 'rna'",
         "tf_protein_source 'rna' is not supported; choose from protein_then_mrna, mrna, legacy_first_site"),
    ];
    for (src, msg) in cases {
        assert_eq!(tf(src).unwrap_err(), msg, "{src}");
    }
}

#[test]
fn out_of_scope_settings_are_refused_naming_the_python_version() {
    let k = |s: &str| kin(s).unwrap_err();
    let t = |s: &str| tf(s).unwrap_err();
    assert_eq!(
        k("method = 'lbfgsb'"),
        "method 'lbfgsb' (JAXopt) is not in ptmweight; KinOpt 0.14.0 has it"
    );
    assert_eq!(
        k("method = 'l-bfgs-b'"),
        "method 'l-bfgs-b' (JAXopt) is not in ptmweight; KinOpt 0.14.0 has it"
    );
    assert_eq!(
        k("method = 'foo'"),
        "method 'foo' is not supported; choose from scipy-slsqp"
    );
    assert_eq!(
        k("loss_version = 1"),
        "loss_version = 1 is not in ptmweight; KinOpt 0.14.0 has it"
    );
    assert_eq!(
        k("loss_version = 3"),
        "loss_version 3 is not supported; choose from 2"
    );
    assert_eq!(
        t("method = 'non-negative'"),
        "method 'non-negative' (JAXopt) is not in ptmweight; TFOpt 0.4.0 has it"
    );
    assert_eq!(
        t("ms_alignment = 'legacy_position'"),
        "ms_alignment = 'legacy_position' is not in ptmweight; TFOpt 0.4.0 has it"
    );
    assert_eq!(
        t("tf_protein_source = 'legacy_first_site'"),
        "tf_protein_source = 'legacy_first_site' is not in ptmweight; TFOpt 0.4.0 has it"
    );
    assert_eq!(
        t("input4 = 'input4.csv'"),
        "input4 is not in ptmweight; TFOpt 0.4.0 has it (tfopt convert-input4)"
    );
    assert!(kin("method = 'scipy-slsqp'").is_ok() && tf("ms_alignment = 'by_time'").is_ok());
}

#[test]
fn unknown_keys_and_types_are_reported() {
    let (_, warnings) =
        KinoptConfig::from_toml_table(&"n_start = 3".parse::<toml::Table>().unwrap()).unwrap();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].message.contains("n_start"), "{:?}", warnings);
    assert_eq!(
        kin("n_starts = 'many'").unwrap_err(),
        "n_starts must be an integer, got 'many'"
    );
    assert_eq!(
        kin("init_strategy = 'sobol'").unwrap_err(),
        "init_strategy 'sobol' is not supported; choose from hybrid, jitter, uniform"
    );
    assert_eq!(kin("scaling_method = 'zscore'").unwrap_err(),
               "scaling_method 'zscore' is not supported; choose from none, min_max, log, temporal, segmented, slope, \
                cumulative");
}

#[test]
fn smooth_settings_and_refusals() {
    let c = kin("weight_time_mode = 'smooth'").unwrap();
    assert_eq!(c.weight_time.mode, FitMode::Smooth);
    let d = WeightTimeConfig::default();
    assert_eq!(
        (d.metric.as_str(), d.vary.as_str(), d.select.as_str()),
        ("log1p", "alpha", "cv")
    );
    assert_eq!((d.starts, d.front_tol, d.polish_max_vars), (4, 0.02, 2000));
    assert_eq!(d.lambda_range, [1e-6, 1e6]);
    assert_eq!(d.max_points(), 128);
    let ab = kin("weight_time_mode = 'smooth'\nweight_time_vary = 'alpha_beta'").unwrap();
    assert_eq!(ab.weight_time.max_points(), 2500);
    assert_eq!(
        kin("weight_time_max_points = 10")
            .unwrap()
            .weight_time
            .max_points(),
        10
    );
    assert!(kin("weight_time_lambda_grid = [1.0]")
        .unwrap_err()
        .contains("weight_time_lambda_range"));
    assert!(kin("weight_time_gap = 10")
        .unwrap_err()
        .contains("weight_time_front_tol"));
    assert!(kin("weight_time_lambda_range = [1.0, 0.5]").is_err());
    assert!(kin("weight_time_lambda_range = [0.0, 1.0]").is_err());
    assert!(kin("weight_time_front_tol = 0").is_err());
    assert!(kin("weight_time_max_points = 2").is_err());
    // R107: weight_time_numerics, default standard
    assert_eq!(c.weight_time.numerics, "standard");
    assert_eq!(
        kin("weight_time_numerics = 'refined'")
            .unwrap()
            .weight_time
            .numerics,
        "refined"
    );
    assert!(kin("weight_time_numerics = 'fast'").is_err());
    // R108: weight_time_variation, default l2
    assert_eq!(c.weight_time.variation, "l2");
    assert_eq!(
        kin("weight_time_variation = 'l1'")
            .unwrap()
            .weight_time
            .variation,
        "l1"
    );
    assert!(kin("weight_time_variation = 'tv'").is_err());
    assert_eq!(tf("weight_time_mode = 'smooth'\nloss_type = 1").unwrap_err(),
               "weight_time_mode = 'smooth' is refused with loss_type 1 (MAE): it is nonsmooth in the residual");
    assert_eq!(
        kin("weight_time_mode = 'ode'").unwrap_err(),
        "weight_time_mode 'ode' is not supported; choose from static, smooth"
    );
}

fn plot_settings(src: &str) -> Result<(PlotSettings, Vec<String>), String> {
    PlotSettings::from_toml_table(&src.parse::<toml::Table>().unwrap())
        .map(|(c, w)| (c, w.into_iter().map(|w| w.message).collect()))
        .map_err(|e| e.to_string())
}

/// `[plots] top_n` (spec §9, TFOpt readout figures): default 25, an integer of at least 1, else refused.
#[test]
fn plots_top_n_default_valid_and_refused() {
    assert_eq!(tf("").unwrap().plot, PlotSettings { top_n: 25 });
    assert_eq!(
        plot_settings("").unwrap(),
        (PlotSettings { top_n: 25 }, vec![])
    );
    assert_eq!(plot_settings("top_n = 1").unwrap().0.top_n, 1);
    assert_eq!(plot_settings("top_n = 60").unwrap().0.top_n, 60);
    for (src, got) in [
        ("top_n = 0", "0"),
        ("top_n = -3", "-3"),
        ("top_n = 2.5", "2.5"),
        ("top_n = 10.0", "10.0"),
        ("top_n = '10'", "'10'"),
        ("top_n = true", "True"),
    ] {
        assert_eq!(
            plot_settings(src).unwrap_err(),
            format!("[plots] top_n must be an integer of at least 1, got {got}"),
            "{src}"
        );
    }
    let (_, w) = plot_settings("top_n = 5\ndpi = 300").unwrap();
    assert_eq!(
        w,
        vec!["[plots] dpi is not a setting of [plots]; it is not used".to_string()]
    );
}
