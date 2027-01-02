//! Where a run's settings, inputs and results come from: KinOpt 0.14.0 `load_config` / `run_study`, TFOpt 0.4.0
//! `load_config` / `load_study` (`run::kinopt_plan`, `run::tfopt_plan`).
use ptmweight_core::run::{kinopt_plan, tfopt_plan, RunError, Source};
use std::path::{Path, PathBuf};
use toml::Value;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-plan-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d.canonicalize().unwrap()
}

fn write(p: &Path, text: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, text).unwrap();
}

fn input_error(r: Result<ptmweight_core::run::Plan, RunError>) -> String {
    match r {
        Err(RunError::Input(m)) => m,
        other => panic!("expected an input error, got {other:?}"),
    }
}

#[test]
fn kinopt_config_paths_and_old_defaults() {
    let d = tmp("k");
    let cfg = d.join("config.toml");
    write(
        &cfg,
        "[paths]\ndata_dir = \"inputs\"\n[kinopt]\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\n\
         [kinopt.modes.local]\nloss_type = \"cauchy\"\n",
    );
    let p = kinopt_plan(&cfg, None).unwrap();
    assert_eq!(
        p.source,
        Source::Files {
            data_dir: d.join("inputs")
        }
    );
    assert_eq!(p.results_dir, d.join("results"));
    // modes.local merged; without n_starts and jitter_scale: the values before these keys existed
    assert_eq!(p.settings["loss_type"], Value::String("cauchy".into()));
    assert_eq!(p.settings["n_starts"], Value::Integer(10));
    assert_eq!(p.settings["jitter_scale"], Value::Float(0.2));
    write(&cfg, "[kinopt]\nvalue_type = \"linear_fc\"\n");
    let m = input_error(kinopt_plan(&cfg, None));
    assert!(m.ends_with("does not declare [kinopt] time_unit: time_unit is min, h or s; value_type is linear_fc, \
                         log2_fc, intensity or log2_intensity"), "{m}");
    write(&cfg, "[kinopt]\ninput2 = \"input2.csv\"\n");
    assert!(input_error(kinopt_plan(&cfg, None)).contains("input2 is no longer read"));
    assert!(input_error(kinopt_plan(&cfg, Some("c1")))
        .starts_with("--condition goes with a study folder"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn kinopt_study_folder() {
    let d = tmp("ks");
    write(&d.join("kinopt.toml"), "[kinopt]\nn_starts = 3\n");
    let p = kinopt_plan(&d, Some("treated")).unwrap();
    assert_eq!(p.source, Source::Study { folder: d.clone() });
    assert_eq!(p.results_dir, d.join("results_kinopt"));
    assert_eq!(p.condition.as_deref(), Some("treated"));
    assert_eq!(p.settings["n_starts"], Value::Integer(3));
    assert!(
        !p.settings.contains_key("jitter_scale"),
        "a study keeps RunConfig's defaults"
    );
    write(&d.join("kinopt.toml"), "[kinopt]\nnetwork = \"x\"\n");
    assert!(input_error(kinopt_plan(&d, None)).contains("network cannot be set here"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn tfopt_files_get_the_legacy_defaults() {
    let d = tmp("t");
    let cfg = d.join("config.toml");
    write(
        &cfg,
        "[tfopt]\nnetwork = \"net\"\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\njitter_frac = 0.3\n",
    );
    let p = tfopt_plan(&cfg, None).unwrap();
    assert_eq!(
        p.source,
        Source::Files {
            data_dir: d.join("data")
        }
    );
    for (k, v) in [
        ("method", Value::String("lbfgsb".into())),
        ("n_starts", Value::Integer(4)),
        ("seed", Value::Integer(0)),
        ("maxiter", Value::Integer(1000)),
        ("tol", Value::Float(1e-7)),
        ("n_jobs", Value::Integer(1)),
        ("jitter_scale", Value::Float(0.3)),
    ] {
        assert_eq!(p.settings[k], v, "{k}");
    }
    write(&cfg, "[tfopt]\ntime_unit = \"min\"\n");
    assert!(input_error(tfopt_plan(&cfg, None)).ends_with(
        "[tfopt] must set network, value_type; TFOpt assumes no network, time unit or kind of value"
    ));
    write(&cfg, "[tfopt]\njitter_scale = 0.1\njitter_frac = 0.2\n");
    assert_eq!(
        input_error(tfopt_plan(&cfg, None)),
        "Set either jitter_scale or jitter_frac, not both"
    );
    write(&cfg, "[tfopt]\nstudy = \"s\"\ninput1 = \"a.csv\"\n");
    assert!(input_error(tfopt_plan(&cfg, None)).contains("[tfopt] sets study and input1"));
    write(
        &cfg,
        "[tfopt]\nnetwork = \"n\"\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\n",
    );
    assert!(input_error(tfopt_plan(&cfg, Some("c")))
        .starts_with("condition selects the condition of a study folder"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn tfopt_study_by_key_folder_or_phoskintime_config() {
    let d = tmp("ts");
    let study = d.join("study");
    std::fs::create_dir_all(&study).unwrap();
    let cfg = d.join("config.toml");
    write(&cfg, "[tfopt]\nstudy = \"study\"\nn_starts = 5\n");
    let p = tfopt_plan(&cfg, Some("c1")).unwrap();
    assert_eq!(
        p.settings["study"],
        Value::String(study.display().to_string())
    );
    assert_eq!(p.settings["condition"], Value::String("c1".into()));
    assert_eq!(p.settings["n_starts"], Value::Integer(5));
    assert!(
        !p.settings.contains_key("method"),
        "a study gets no legacy defaults"
    );
    assert_eq!(p.results_dir, study.join("results_tfopt"));
    // the folder itself, with its tfopt.toml
    write(&study.join("tfopt.toml"), "[tfopt]\nloss_type = 0\n");
    let p = tfopt_plan(&study, None).unwrap();
    assert_eq!(p.settings["loss_type"], Value::Integer(0));
    assert_eq!(p.results_dir, study.join("results_tfopt"));
    // PhosKinTime's config.toml of the study: the folder is read as a study
    write(&study.join("config.toml"), "[study]\nname = \"x\"\n");
    let p = tfopt_plan(&study.join("config.toml"), None).unwrap();
    assert_eq!(
        p.settings["study"],
        Value::String(study.display().to_string())
    );
    write(&study.join("tfopt.toml"), "[tfopt]\ninput1 = \"x.csv\"\n");
    assert!(input_error(tfopt_plan(&study, None)).contains("input1 cannot be set here"));
    write(&study.join("config.toml"), "[tfopt]\nn_starts = 2\n");
    assert!(input_error(tfopt_plan(&study, None)).contains("it is PhosKinTime's file"));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn created_utc_fixed_or_clock() {
    use ptmweight_core::run::created_utc;
    assert_eq!(created_utc(None, 0).unwrap(), "1970-01-01T00:00:00Z");
    // as `date -u -d @1798416000`, `@951868799` (a leap day), `@4102444800` (2100)
    assert_eq!(
        created_utc(None, 1_798_416_000).unwrap(),
        "2026-12-28T00:00:00Z"
    );
    assert_eq!(
        created_utc(None, 951_868_799).unwrap(),
        "2000-02-29T23:59:59Z"
    );
    assert_eq!(
        created_utc(None, 4_102_444_800).unwrap(),
        "2100-01-01T00:00:00Z"
    );
    assert_eq!(
        created_utc(Some("2026-12-28T00:00:00Z"), 0).unwrap(),
        "2026-12-28T00:00:00Z"
    );
    assert!(created_utc(Some("2026-12-28 00:00:00"), 0).is_err());
}

/// `[plots]` is read from a TFOpt config.toml and from a study's tfopt.toml, next to `[tfopt]`.
#[test]
fn tfopt_plots_table_next_to_tfopt() {
    let d = tmp("tp");
    let cfg = d.join("config.toml");
    let tf = "[tfopt]\nnetwork = \"n\"\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\n";
    write(&cfg, &format!("{tf}[plots]\ntop_n = 7\n"));
    let p = tfopt_plan(&cfg, None).unwrap();
    assert_eq!(p.plots["top_n"], Value::Integer(7));
    assert!(!p.settings.contains_key("top_n"));
    write(&cfg, tf);
    assert!(tfopt_plan(&cfg, None).unwrap().plots.is_empty());
    write(&cfg, &format!("plots = 3\n{tf}"));
    assert_eq!(
        input_error(tfopt_plan(&cfg, None)),
        format!("{}: [plots] must be a table", cfg.display())
    );
    let study = d.join("study");
    write(
        &study.join("tfopt.toml"),
        "[tfopt]\nloss_type = 0\n[plots]\ntop_n = 3\n",
    );
    let p = tfopt_plan(&study, None).unwrap();
    assert_eq!(p.plots["top_n"], Value::Integer(3));
    assert_eq!(p.settings["loss_type"], Value::Integer(0));
    std::fs::remove_dir_all(&d).unwrap();
}

/// `[plots]` is read from a KinOpt config.toml and from a study's kinopt.toml too (spec §9, direct smooth figures).
#[test]
fn kinopt_plots_table_next_to_kinopt() {
    let d = tmp("kp");
    let cfg = d.join("config.toml");
    let kin = "[kinopt]\nnetwork = \"n\"\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\n";
    write(&cfg, &format!("{kin}[plots]\ntop_n = 7\n"));
    let p = kinopt_plan(&cfg, None).unwrap();
    assert_eq!(p.plots["top_n"], Value::Integer(7));
    assert!(!p.settings.contains_key("top_n"));
    write(&cfg, kin);
    assert!(kinopt_plan(&cfg, None).unwrap().plots.is_empty());
    write(&cfg, &format!("plots = 3\n{kin}"));
    assert_eq!(
        input_error(kinopt_plan(&cfg, None)),
        format!("{}: [plots] must be a table", cfg.display())
    );
    let study = d.join("study");
    write(
        &study.join("kinopt.toml"),
        "[kinopt]\nn_starts = 2\n[plots]\ntop_n = 3\n",
    );
    let p = kinopt_plan(&study, None).unwrap();
    assert_eq!(p.plots["top_n"], Value::Integer(3));
    assert_eq!(p.settings["n_starts"], Value::Integer(2));
    std::fs::remove_dir_all(&d).unwrap();
}
