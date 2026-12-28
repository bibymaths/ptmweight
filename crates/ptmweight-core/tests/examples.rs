//! The invented examples of `kinopt example` / `tfopt example`: NumPy's generator reproduced (values from
//! `np.random.default_rng(7)`, NumPy 2.5.5), and the files written. Gate A13 compares the files with Python's.
use ptmweight_core::examples::{write_kinopt_example, write_tfopt_example, Pcg64, SeedSequence};

#[test]
fn seed_sequence_matches_numpy() {
    // np.random.SeedSequence(7).generate_state(4, np.uint64)
    assert_eq!(
        SeedSequence::new(7).generate_u64(4),
        vec![
            0xead0f7017c326e58,
            0x0879c4f0f97e037a,
            0x623a8c4b6745675f,
            0xb3443fad60386cac
        ]
    );
}

#[test]
fn pcg64_state_and_uniform_match_numpy() {
    let mut g = Pcg64::default_rng(7);
    // np.random.default_rng(7).bit_generator.state
    assert_eq!(g.state(), 208745520555909116978795849195383758904u128);
    assert_eq!(g.inc(), 261136684632268670825940853076396136793u128);
    // repr of rng.uniform(0.5, 2.0, 3), as KinOpt's example input1.csv has them
    let u: Vec<f64> = (0..3).map(|_| g.uniform(0.5, 2.0)).collect();
    assert_eq!(
        u,
        vec![1.4376431999070005, 1.8458207014543633, 1.6635285353677902]
    );
}

const C: &str = "2026-01-01T00:00:00+00:00";

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("ptmweight-examples-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn kinopt_example_files() {
    let d = tmp("kinopt");
    let cfg = write_kinopt_example(&d, 4).unwrap();
    assert_eq!(cfg, d.join("config.toml"));
    for f in [
        "config.toml",
        "data/input1.csv",
        "data/ids.csv",
        "data/network/nodes.parquet",
        "data/network/edges.parquet",
        "data/network/manifest.json",
    ] {
        assert!(d.join(f).is_file(), "{f}");
    }
    let input1 = std::fs::read_to_string(d.join("data/input1.csv")).unwrap();
    assert!(input1
        .starts_with("series,0,1,2.5,5,10,20,45,90\nZK,1.4376431999070005,1.8458207014543633,"));
    assert!(std::fs::read_to_string(&cfg)
        .unwrap()
        .contains("\nn_starts = 4\n"));
    // nothing is overwritten
    let e = write_kinopt_example(&d, 4).unwrap_err();
    assert!(e.contains("already contains config.toml"), "{e}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn tfopt_example_files() {
    let d = tmp("tfopt");
    let folder = write_tfopt_example(&d, 3, false, C).unwrap();
    assert_eq!(folder, d);
    for f in [
        "data.xlsx",
        "tfopt.toml",
        "network/nodes.parquet",
        "network/edges.parquet",
        "network/manifest.json",
    ] {
        assert!(d.join(f).is_file(), "{f}");
    }
    assert!(std::fs::read_to_string(d.join("tfopt.toml"))
        .unwrap()
        .contains("n_starts = 3\n"));
    assert!(write_tfopt_example(&d, 3, false, C)
        .unwrap_err()
        .contains("exists; choose an empty folder"));
    let s = tmp("tfopt-files");
    let cfg = write_tfopt_example(&s, 4, true, C).unwrap();
    assert_eq!(cfg, s.join("config.toml"));
    let input1 = std::fs::read_to_string(s.join("data/input1.csv")).unwrap();
    assert!(input1.starts_with("GeneID,gene,Psite,0,1,2,5,10,20,30,45,60,90,120,180,240,360\nZ9ZZT1,TFA,,1.4376431999070005,"));
    std::fs::remove_dir_all(&d).unwrap();
    std::fs::remove_dir_all(&s).unwrap();
}
