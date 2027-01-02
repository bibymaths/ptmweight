//! `ptmweight kinopt|tfopt validate`, `kinopt entities`, `tfopt ids-input` on invented inputs. The expected lines
//! and tables are those KinOpt 0.14.0 and TFOpt 0.4.0 print and write (gate A0 validate compares them live).
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-validate-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ptmweight"))
        .args(args)
        .current_dir(dir)
        .env("PTMWEIGHT_CREATED_UTC", "2026-12-28T00:00:00Z")
        .output()
        .unwrap()
}

/// (exit code, stdout, stderr)
fn got(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let o = run(dir, args);
    (
        o.status.code().unwrap(),
        String::from_utf8(o.stdout).unwrap(),
        String::from_utf8(o.stderr).unwrap(),
    )
}

fn write(path: &Path, text: &str) {
    std::fs::write(path, text).unwrap();
}

const KINOPT_OK: &str = "\
[ok     ] inputs readable
[ok     ] times (8): 0, 1, 2.5, 5, 10, 20, 45, 90 min
[ok     ] values: linear_fc, fitted as linear fold changes
[ok     ] series without a baseline value
[ok     ] unresolved input1 rows
[ok     ] unmapped network entities
[warning] phosphatase edges (1): sign -1: reported, not fitted
[ok     ] other network edges not fitted
[ok     ] scores: example count: recorded, not used as weights
[ok     ] network licence: CC0-1.0
[ok     ] kinase without series
[ok     ] coverage (4): 4 sites, 3 kinases (3 with input1 series), 7 kinase-site edges
";

const TFOPT_OK: &str = "\
[ok     ] inputs
[ok     ] entities without an id
[ok     ] network edges not used
[ok     ] time grids
[ok     ] input1 time series values
[ok     ] input3 time series values
[ok     ] duplicated input1 row
[ok     ] duplicated input3 row
[ok     ] gaps in TF series
[warning] TF without series (1): 1 edges dropped
[warning] targets that lost a TF (1): conditional alpha: Z9ZZG4
[ok     ] TFs regulating their own gene
[ok     ] target dropped
[ok     ] targets to fit (4)
[ok     ] coverage (4): 4 targets, 3 TFs (2 protein, 1 mRNA, 0 first site, 0 sites only), 7 of 8 edges
";

#[test]
fn kinopt_validate_of_the_example_and_of_a_broken_copy() {
    let d = tmp("kinopt");
    assert_eq!(run(&d, &["kinopt", "example", "p"]).status.code(), Some(0));
    let (code, out, err) = got(&d, &["kinopt", "validate", "p/config.toml"]);
    assert_eq!((code, out.as_str(), err.as_str()), (0, KINOPT_OK, ""));
    assert!(!d.join("p/results").exists(), "validate fits nothing");

    write(&d.join("p/data/input1.csv"), "x\n1\n");
    let (code, out, _) = got(&d, &["kinopt", "validate", "p/config.toml"]);
    assert_eq!(code, 1);
    assert!(out.starts_with("[error  ] inputs readable (1): "), "{out}");
    assert_eq!(out.lines().count(), 1, "{out}");

    // a config.toml that `run` refuses is refused, with run's exit code
    let (code, out, err) = got(&d, &["kinopt", "validate", "nothing.toml"]);
    assert_eq!((code, out.as_str()), (1, ""));
    assert!(err.starts_with("error: "), "{err}");
    let (code, _, err) = got(
        &d,
        &["kinopt", "validate", "p/config.toml", "--condition", "c"],
    );
    assert_eq!(code, 1);
    assert!(
        err.contains("--condition goes with a study folder"),
        "{err}"
    );
}

#[test]
fn tfopt_validate_of_both_examples_and_of_a_broken_copy() {
    let d = tmp("tfopt");
    assert_eq!(run(&d, &["tfopt", "example", "s"]).status.code(), Some(0));
    assert_eq!(
        run(&d, &["tfopt", "example", "f", "--separate-files"])
            .status
            .code(),
        Some(0)
    );
    for path in ["s", "f/config.toml"] {
        let (code, out, err) = got(&d, &["tfopt", "validate", path]);
        assert_eq!(
            (code, out.as_str(), err.as_str()),
            (0, TFOPT_OK, ""),
            "{path}"
        );
    }
    assert!(!d.join("s/results_tfopt").exists(), "validate fits nothing");

    write(&d.join("f/data/input3.csv"), "GeneID\nZ9ZZG1\n");
    let (code, out, _) = got(&d, &["tfopt", "validate", "f/config.toml"]);
    assert_eq!(code, 1);
    assert!(out.starts_with("[error  ] inputs (1): "), "{out}");
    // TFOpt's `validate` ends with exit 1 on a config.toml that does not exist, 2 on one it refuses
    let (code, out, err) = got(&d, &["tfopt", "validate", "nothing.toml"]);
    assert_eq!((code, out.as_str()), (1, ""));
    assert!(err.starts_with("error: "), "{err}");
    // a file that cannot be read is worded as the Python tool words it
    std::fs::remove_file(d.join("f/data/input3.csv")).unwrap();
    let (code, out, _) = got(&d, &["tfopt", "validate", "f/config.toml"]);
    let file = d.canonicalize().unwrap().join("f/data/input3.csv");
    assert_eq!(
        (code, out),
        (
            1,
            format!(
                "[error  ] inputs (1): [Errno 2] No such file or directory: '{}'\n",
                file.display()
            )
        )
    );
}

#[test]
fn kinopt_entities() {
    let d = tmp("entities");
    write(
        &d.join("input1.csv"),
        "GeneID,Psite,0\nG1,S_10,1\nG1,,1\n G2 ,bad,1\n,S_1,1\nG1,S_10,2\n",
    );
    write(
        &d.join("input2.csv"),
        "GeneID,Psite,Kinase\nG3,Y_7,\"{K1, K2}\"\nG1,S_10,K1\n",
    );
    let (code, out, err) = got(
        &d,
        &[
            "kinopt",
            "entities",
            "--input1",
            "input1.csv",
            "--input2",
            "input2.csv",
        ],
    );
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(
        out,
        "left out: G2|bad (not one residue and position)\n\
         left out: |S_1 (not one residue and position)\n\
         5 entities in entities.csv; next: ptmweave map entities.csv --key entity -o ids.csv\n"
    );
    assert_eq!(
        std::fs::read_to_string(d.join("entities.csv")).unwrap(),
        "entity,gene,residue,position,ptm\nG1|S_10,G1,S,10,phospho\nG1,G1,,,\nG3|Y_7,G3,Y,7,phospho\nK1,K1,,,\n\
         K2,K2,,,\n"
    );
    let (code, out, err) = got(&d, &["kinopt", "entities", "-o", "o.csv"]);
    assert_eq!(
        (code, out.as_str(), err.as_str()),
        (1, "", "error: give input1, input2 or both\n")
    );
    let (code, _, err) = got(&d, &["kinopt", "entities", "--input2", "input1.csv"]);
    assert_eq!(
        (code, err.as_str()),
        (1, "error: input2: missing columns Kinase\n")
    );
    assert!(!d.join("o.csv").exists());
}

#[test]
fn tfopt_ids_input() {
    let d = tmp("ids-input");
    write(
        &d.join("input1.csv"),
        "GeneID,Psite,0\nT1,,1\nT1,S_10,1\nT1,bad,1\n",
    );
    write(&d.join("input3.csv"), "GeneID,0\nG1,1\nT1,1\n");
    write(&d.join("input4.csv"), "Source,Target\nT2,G1\n");
    let (code, out, err) = got(
        &d,
        &[
            "tfopt",
            "ids-input",
            "--input1",
            "input1.csv",
            "--input3",
            "input3.csv",
            "--input4",
            "input4.csv",
        ],
    );
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(
        out,
        "4 entities in ids_input.csv; next: ptmweave map ids_input.csv --key key -o ids.csv\n"
    );
    assert_eq!(
        std::fs::read_to_string(d.join("ids_input.csv")).unwrap(),
        "key,protein,residue,position,ptm\nT1,T1,,,\nT1|S_10,T1,S,10,phospho\nG1,G1,,,\nT2,T2,,,\n"
    );
    let (code, out, err) = got(&d, &["tfopt", "ids-input"]);
    assert_eq!(
        (code, out.as_str(), err.as_str()),
        (
            2,
            "",
            "error: name a study folder, or at least one of --input1, --input3 and --input4\n"
        )
    );

    // a study folder: its ids_input.csv, or --out
    assert_eq!(run(&d, &["tfopt", "example", "s"]).status.code(), Some(0));
    let (code, out, err) = got(&d, &["tfopt", "ids-input", "s", "--out", "e.csv"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(
        out,
        "11 entities in e.csv; next: ptmweave map e.csv -o ids.csv\n"
    );
    assert!(std::fs::read_to_string(d.join("e.csv"))
        .unwrap()
        .starts_with("protein,gene,residue,position,ptm\nZ9ZZG1,G1,,,\n"));
    let (code, out, _) = got(&d, &["tfopt", "ids-input", "s"]);
    assert_eq!(code, 0);
    let table = d.canonicalize().unwrap().join("s");
    assert_eq!(
        out,
        format!(
            "11 entities in {0}/ids_input.csv; next: ptmweave map {0}/ids_input.csv -o {0}/ids.csv\n",
            table.display()
        )
    );
    let (code, _, err) = got(&d, &["tfopt", "ids-input", "missing"]);
    assert_eq!(code, 2);
    assert!(err.starts_with("error: study folder "), "{err}");
}
