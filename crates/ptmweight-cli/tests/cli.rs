//! The `ptmweight` binary on the invented examples (written by `ptmweight <tool> example`): the results folder,
//! the flags, the bundle check, the exit codes.
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const FIXED: &str = "2026-12-28T00:00:00Z";

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-cli-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn ptmweight(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ptmweight"))
        .args(args)
        .env("PTMWEIGHT_CREATED_UTC", FIXED)
        .output()
        .unwrap()
}

fn ok(o: &Output) -> String {
    assert!(
        o.status.success(),
        "exit {:?}\nstdout {}\nstderr {}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    );
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn files(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p.strip_prefix(dir).unwrap().display().to_string());
            }
        }
    }
    out.sort();
    out
}

fn kinopt_example(name: &str) -> PathBuf {
    let d = tmp(name);
    ok(&ptmweight(&[
        "kinopt",
        "example",
        d.to_str().unwrap(),
        "--n-starts",
        "3",
    ]));
    d
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

fn zip_entries(p: &Path) -> Vec<(String, Vec<u8>)> {
    let mut z = zip::ZipArchive::new(std::fs::File::open(p).unwrap()).unwrap();
    (0..z.len())
        .map(|i| {
            let mut f = z.by_index(i).unwrap();
            let mut b = Vec::new();
            f.read_to_end(&mut b).unwrap();
            (f.name().unwrap().to_string(), b)
        })
        .collect()
}

fn manifest(zip: &Path) -> serde_json::Value {
    let (_, b) = zip_entries(zip)
        .into_iter()
        .find(|(n, _)| n.ends_with("/manifest.json"))
        .unwrap();
    serde_json::from_slice(&b).unwrap()
}

#[test]
fn kinopt_run_writes_the_results_folder() {
    let d = kinopt_example("kinopt-run");
    let out = ok(&ptmweight(&["kinopt", "run", s(&d.join("config.toml"))]));
    let results = d.join("results");
    assert!(out.starts_with("best objective "), "{out}");
    assert!(
        out.contains(&format!("results in {}", results.display())),
        "{out}"
    );
    assert!(out.contains(&format!(
        "run bundle: {}",
        results.join("results.kinopt.zip").display()
    )));
    let f = files(&results);
    for want in [
        "kinopt_results.xlsx",
        "run_config.json",
        "General/multistart_summary.csv",
        "General/multistart_params.npz",
        "results.kinopt.zip",
        "results.sbml",
        "results.sbgn",
    ] {
        assert!(f.contains(&want.to_string()), "{want} not in {f:?}");
    }
    assert!(f.iter().any(|x| x.ends_with(".svg")) && f.iter().any(|x| x.ends_with(".pdf")));
    assert!(!f.iter().any(|x| x.ends_with(".png")));
    let rc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(results.join("run_config.json")).unwrap())
            .unwrap();
    assert_eq!(rc["created_utc"], FIXED);
    assert_eq!(rc["config"]["n_starts"], 3);
    // the bundle passes the check
    let c = ok(&ptmweight(&[
        "check-bundle",
        s(&results.join("results.kinopt.zip")),
    ]));
    assert!(c.trim_end().ends_with(": ok (0 errors)"), "{c}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn no_bundle_and_no_plots() {
    let d = kinopt_example("kinopt-flags");
    ok(&ptmweight(&[
        "kinopt",
        "run",
        s(&d.join("config.toml")),
        "--no-bundle",
        "--no-plots",
    ]));
    let f = files(&d.join("results"));
    assert!(!f.iter().any(|x| x.ends_with(".zip")), "{f:?}");
    assert!(
        !f.iter()
            .any(|x| x.ends_with(".svg") || x.ends_with(".pdf") || x.ends_with(".png")),
        "{f:?}"
    );
    let rc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("results/run_config.json")).unwrap())
            .unwrap();
    assert_eq!(rc["config"]["bundle"], false);
    assert_eq!(rc["config"]["plots"], false);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn tfopt_study_run_with_png() {
    let d = tmp("tfopt-png");
    let study = d.join("study");
    let o = ok(&ptmweight(&[
        "tfopt",
        "example",
        s(&study),
        "--n-starts",
        "3",
    ]));
    assert!(o.contains("example study in"), "{o}");
    let o = ok(&ptmweight(&["tfopt", "run", s(&study), "--png"]));
    assert!(o.contains("accepted"), "{o}");
    let results = study.join("results_tfopt");
    let f = files(&results);
    assert!(f.contains(&"results_tfopt.tfopt.zip".to_string()), "{f:?}");
    for ext in [".png", ".svg", ".pdf"] {
        assert!(f.iter().any(|x| x.ends_with(ext)), "no {ext} in {f:?}");
    }
    // every PNG has its SVG
    for p in f.iter().filter(|x| x.ends_with(".png")) {
        assert!(f.contains(&p.replace(".png", ".svg")), "{p}");
    }
    let c = ok(&ptmweight(&[
        "check-bundle",
        s(&results.join("results_tfopt.tfopt.zip")),
    ]));
    assert!(c.contains(": ok (0 errors)"), "{c}");
    std::fs::remove_dir_all(&d).unwrap();
}

/// Bundle tables and arrays without the measured run times.
fn result_entries(zip: &Path) -> Vec<(String, Vec<u8>)> {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let mut out = Vec::new();
    for (n, b) in zip_entries(zip) {
        if n.ends_with(".parquet") {
            let r = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(b)).unwrap();
            let keep: Vec<usize> = r
                .schema()
                .fields()
                .iter()
                .enumerate()
                .filter(|(_, f)| f.name() != "runtime_s")
                .map(|(i, _)| i)
                .collect();
            let mut text = String::new();
            for batch in r.build().unwrap() {
                let batch = batch.unwrap().project(&keep).unwrap();
                text.push_str(&format!("{batch:?}"));
            }
            out.push((n, text.into_bytes()));
        } else if n.contains("/arrays/") || n.ends_with(".npy") || n.ends_with(".npz") {
            out.push((n, b));
        }
    }
    out
}

#[test]
fn threads_do_not_change_the_bundle_tables() {
    let d = kinopt_example("kinopt-threads");
    let cfg = d.join("config.toml");
    let (one, all) = (d.join("one.toml"), d.join("all.toml"));
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(
        &one,
        text.replace("results_dir = \"results\"", "results_dir = \"one\""),
    )
    .unwrap();
    std::fs::write(
        &all,
        text.replace("results_dir = \"results\"", "results_dir = \"all\""),
    )
    .unwrap();
    ok(&ptmweight(&[
        "kinopt",
        "run",
        s(&one),
        "--threads",
        "1",
        "--no-plots",
    ]));
    ok(&ptmweight(&["kinopt", "run", s(&all), "--no-plots"]));
    let a = result_entries(&d.join("one/one.kinopt.zip"));
    let b = result_entries(&d.join("all/all.kinopt.zip"));
    assert!(a.len() > 10);
    let strip = |v: Vec<(String, Vec<u8>)>| -> Vec<(String, Vec<u8>)> {
        v.into_iter()
            .map(|(n, b)| (n.split_once('/').unwrap().1.to_string(), b))
            .collect()
    };
    assert_eq!(strip(a), strip(b));
    // the override is recorded
    let m = manifest(&d.join("one/one.kinopt.zip"));
    assert_eq!(m["config"]["n_jobs"], 1);
    assert!(m["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|w| w["code"] == "cli_override"
            && w["message"].as_str().unwrap().contains("--threads 1")));
    assert!(m["producer"]["kernel"].is_string());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn a_kernel_the_machine_lacks_is_refused() {
    let d = kinopt_example("kinopt-kernel");
    let cfg = d.join("config.toml");
    #[cfg(target_arch = "x86_64")]
    let missing = "neon";
    #[cfg(not(target_arch = "x86_64"))]
    let missing = "avx2";
    let o = ptmweight(&["kinopt", "run", s(&cfg), "--kernel", missing]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("does not run on this machine"));
    let o = ptmweight(&["tfopt", "run", s(&cfg), "--kernel", "fast"]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("kernel 'fast' is not supported"));
    assert!(!d.join("results").exists());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn input_errors_exit_as_the_python_tools() {
    let d = tmp("errors");
    let missing = d.join("nope.toml");
    let o = ptmweight(&["kinopt", "run", s(&missing)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).starts_with("error: "));
    // TFOpt: a config.toml without a network is a ValueError: exit 2
    let cfg = d.join("config.toml");
    std::fs::write(
        &cfg,
        "[tfopt]\ntime_unit = \"min\"\nvalue_type = \"linear_fc\"\n",
    )
    .unwrap();
    let o = ptmweight(&["tfopt", "run", s(&cfg)]);
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("[tfopt] must set network"));
    // KinOpt: undeclared time unit
    std::fs::write(&cfg, "[kinopt]\nvalue_type = \"linear_fc\"\n").unwrap();
    let o = ptmweight(&["kinopt", "run", s(&cfg)]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("does not declare [kinopt] time_unit"));
    // an example is never written over
    ok(&ptmweight(&["kinopt", "example", s(&d.join("ex"))]));
    let o = ptmweight(&["kinopt", "example", s(&d.join("ex"))]);
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("already contains config.toml"));
    // a usage error is clap's 2
    assert_eq!(ptmweight(&["kinopt", "run"]).status.code(), Some(2));
    std::fs::remove_dir_all(&d).unwrap();
}

/// A changed copy of an entry: `None` leaves it out.
type Tamper<'a> = &'a dyn Fn(&str, &[u8]) -> Option<Vec<u8>>;

#[test]
fn check_bundle_fails_on_a_tampered_bundle() {
    let d = kinopt_example("check");
    ok(&ptmweight(&[
        "kinopt",
        "run",
        s(&d.join("config.toml")),
        "--no-plots",
    ]));
    let zip = d.join("results/results.kinopt.zip");
    let entries = zip_entries(&zip);
    let write = |name: &str, f: Tamper, extra: Option<(&str, &[u8])>| {
        let p = d.join(name);
        let mut z = zip::ZipWriter::new(std::fs::File::create(&p).unwrap());
        for (n, b) in &entries {
            if let Some(b) = f(n, b) {
                z.start_file(n.as_str(), zip::write::SimpleFileOptions::default())
                    .unwrap();
                z.write_all(&b).unwrap();
            }
        }
        if let Some((n, b)) = extra {
            z.start_file(n, zip::write::SimpleFileOptions::default())
                .unwrap();
            z.write_all(b).unwrap();
        }
        z.finish().unwrap();
        p
    };
    let changed = write(
        "changed.zip",
        &|n, b| {
            let mut b = b.to_vec();
            if n.ends_with("tables/edge_weights.parquet") {
                let i = b.len() - 9;
                b[i] ^= 1;
            }
            Some(b)
        },
        None,
    );
    let unlisted = write(
        "unlisted.zip",
        &|_, b| Some(b.to_vec()),
        Some(("results.kinopt/tables/extra.parquet", b"x")),
    );
    let missing = write(
        "missing.zip",
        &|n, b| (!n.ends_with("tables/edge_weights.parquet")).then(|| b.to_vec()),
        None,
    );
    for (p, want) in [
        (&changed, "sha256 does not match the manifest"),
        (&unlisted, "file is not listed in the manifest"),
        (&missing, "listed in the manifest but missing"),
    ] {
        let o = ptmweight(&["check-bundle", s(p)]);
        assert_eq!(o.status.code(), Some(1), "{}", p.display());
        let text = String::from_utf8_lossy(&o.stdout);
        assert!(text.contains(want) && text.contains("INVALID"), "{text}");
    }
    std::fs::remove_dir_all(&d).unwrap();
}
