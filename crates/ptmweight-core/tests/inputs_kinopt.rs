//! Task 2a: KinOpt's inputs, on invented fixtures (`tests/fixtures/kinopt/files`) and studies written to a
//! temporary folder. Parity with KinOpt itself is gate A0 (`gates/a0_kinopt.py`).
use std::path::{Path, PathBuf};

use ptmweight_core::config::KinoptConfig;
use ptmweight_core::inputs::kinopt::{
    format_time, parse_time_header, read_files, read_study, time_columns, BetaStatus, KinoptInputs,
};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kinopt/files")
}

/// A copy of the fixture in a fresh temporary folder, with `edit` applied to its files.
fn copy_fixture(name: &str, edit: impl Fn(&Path)) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ptmweight-inputs-kinopt-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("network")).unwrap();
    for f in [
        "input1.csv",
        "ids.csv",
        "network/nodes.csv",
        "network/edges.csv",
        "network/manifest.json",
    ] {
        std::fs::copy(fixture().join(f), dir.join(f)).unwrap();
    }
    edit(&dir);
    dir
}

fn config(extra: &str) -> KinoptConfig {
    let text = format!("time_unit = \"min\"\nvalue_type = \"linear_fc\"\n{extra}");
    KinoptConfig::from_toml_table(&text.parse().unwrap())
        .unwrap()
        .0
}

fn read(dir: &Path, extra: &str) -> Result<KinoptInputs, String> {
    read_files(&config(extra), dir).map_err(|e| e.0)
}

#[test]
fn time_headers() {
    assert_eq!(parse_time_header("2.5"), Some(2.5));
    assert_eq!(parse_time_header(" 10 "), Some(10.0));
    assert_eq!(parse_time_header("x1"), None);
    assert_eq!(format_time(180.0), "180");
    assert_eq!(format_time(2.5), "2.5");
    let e = time_columns(&["x1".to_string(), "5".to_string()], "input1").unwrap_err();
    assert!(
        e.starts_with("input1: the columns x1 are positional"),
        "{e}"
    );
}

#[test]
fn order_of_sites_edges_and_components() {
    let i = read(&fixture(), "").unwrap();
    // sites in input1 order; K1_S5 is a site with an edge, so it is fitted too; T_11 keeps K1 (K3 is dropped)
    let ids: Vec<&str> = i.layer.targets.iter().map(String::as_str).collect();
    assert_eq!(
        ids,
        [
            "P0ZZK1-S-5-phospho",
            "Q0ZZS1-S-10-phospho",
            "Q0ZZS1-T-11-phospho",
            "Q0ZZS2-Y-20-phospho"
        ]
    );
    assert_eq!(i.layer.times, [0.0, 10.0, 30.0]);
    // kinases sorted; each site's kinases sorted (Alpha Values order); P0ZZK3 has no data and is dropped
    assert_eq!(i.layer.regulators, ["P0ZZK1", "P0ZZK2"]);
    assert_eq!(i.layer.edges, vec![vec![1], vec![0, 1], vec![0], vec![1]]);
    // a kinase's series in input1 order: the protein, then its site
    assert_eq!(i.kinases[0].components, vec![None, Some("S_5".to_string())]);
    assert_eq!(i.kinases[0].status, BetaStatus::Fitted);
    assert_eq!(i.kinases[1].status, BetaStatus::FixedSingleSeries);
    assert_eq!(i.layer.components[0][1].1, vec![1.0, 1.5, 2.0]);
    assert_eq!(i.layer.observed[1], vec![1.0, 3.0, 2.0]);
}

#[test]
fn phosphatase_unsigned_and_tf_edges_are_listed_not_fitted() {
    let i = read(&fixture(), "").unwrap();
    let mut why: Vec<(&str, &str)> = i
        .excluded_edges
        .iter()
        .map(|e| (e.source_id.as_str(), e.target_id.as_str()))
        .collect();
    why.sort();
    assert!(why.contains(&("Q0ZZP1", "Q0ZZS1-S-10-phospho")), "{why:?}");
    assert!(why.contains(&("P0ZZK1", "Q0ZZS2-Y-20-phospho")), "{why:?}");
    assert!(i.warnings.iter().any(|w| w.code == "edge_not_fitted"));
}

#[test]
fn kinase_without_data_fallbacks() {
    // drop: K3 leaves S1 T_11, which keeps K1 and is conditional
    let i = read(&fixture(), "").unwrap();
    assert_eq!(i.dropped_edges.len(), 1);
    assert_eq!(i.dropped_edges[0].edge.kinase, "P0ZZK3");
    let t11 = i.sites.iter().find(|s| s.psite == "T_11").unwrap();
    assert!(t11.conditional);
    assert!(i.warnings.iter().any(|w| w.code == "kinase_without_data"));
    // drop_sites: the site goes
    let i = read(&fixture(), "kinase_data_fallback = \"drop_sites\"").unwrap();
    assert!(i.sites.iter().all(|s| s.psite != "T_11"));
    // error: KinOpt's message
    let e = read(&fixture(), "kinase_data_fallback = \"error\"").unwrap_err();
    assert_eq!(
        e,
        "kinases without any input1 series: P0ZZK3; add their series, or set kinase_data_fallback to drop (only these \
         kinases) or drop_sites (their sites)"
    );
}

#[test]
fn log2_values_become_linear_fold_changes() {
    let dir = copy_fixture("log2", |d| {
        let t = std::fs::read_to_string(d.join("input1.csv")).unwrap();
        std::fs::write(
            d.join("input1.csv"),
            t.replace("S1_S10,1,3,2", "S1_S10,0,1.5,-1"),
        )
        .unwrap();
    });
    let cfg = KinoptConfig::from_toml_table(
        &"time_unit = \"h\"\nvalue_type = \"log2_fc\"\n"
            .parse()
            .unwrap(),
    )
    .unwrap()
    .0;
    let i = read_files(&cfg, &dir).unwrap();
    assert_eq!(i.layer.times, [0.0, 600.0, 1800.0]);
    let s10 = i
        .layer
        .targets
        .iter()
        .position(|t| t == "Q0ZZS1-S-10-phospho")
        .unwrap();
    assert_eq!(i.layer.observed[s10], vec![1.0, 1.5f64.exp2(), 0.5]);
}

#[test]
fn min_max_scaling_per_series() {
    let i = read(&fixture(), "scaling_method = \"min_max\"").unwrap();
    let s10 = i
        .layer
        .targets
        .iter()
        .position(|t| t == "Q0ZZS1-S-10-phospho")
        .unwrap();
    assert_eq!(i.layer.observed[s10], vec![0.0, 1.0, 0.5]);
    assert!(i.warnings.iter().any(|w| w.code == "scaled"));
}

#[test]
fn control_protein() {
    assert_eq!(
        read(&fixture(), "control_protein = \"S2\"")
            .unwrap()
            .control_protein
            .as_deref(),
        Some("Q0ZZS2")
    );
    assert_eq!(
        read(&fixture(), "control_protein = \"XX\"").unwrap_err(),
        "control_protein 'XX' has no fitted site"
    );
}

#[test]
fn undeclared_values_are_refused() {
    let cfg = KinoptConfig::from_toml_table(&"time_unit = \"min\"\n".parse().unwrap())
        .unwrap()
        .0;
    let e = read_files(&cfg, &fixture()).unwrap_err().0;
    assert!(e.contains("does not declare [kinopt] value_type"), "{e}");
}

#[test]
fn no_phosphorylation_edge() {
    let dir = copy_fixture("noedge", |d| {
        let t = std::fs::read_to_string(d.join("network/edges.csv")).unwrap();
        let kept: Vec<&str> = t
            .lines()
            .filter(|l| !l.contains("P0ZZK1,") && !l.contains("P0ZZK2,"))
            .collect();
        std::fs::write(d.join("network/edges.csv"), kept.join("\n") + "\n").unwrap();
        let m = std::fs::read_to_string(d.join("network/manifest.json")).unwrap();
        std::fs::write(
            d.join("network/manifest.json"),
            m.replace("\"edges\": 9", "\"edges\": 2"),
        )
        .unwrap();
    });
    let e = read(&dir, "").unwrap_err();
    assert!(
        e.starts_with("no site of input1 has a phosphorylation edge in the network"),
        "{e}"
    );
}

fn write_study(name: &str, replicate_rows: bool) -> PathBuf {
    use rust_xlsxwriter::Workbook;
    let dir = std::env::temp_dir().join(format!(
        "ptmweight-study-kinopt-{name}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.toml"), "[study]\nname = \"inv\"\n").unwrap();
    for f in ["nodes.csv", "edges.csv", "manifest.json"] {
        std::fs::create_dir_all(dir.join("network")).unwrap();
        std::fs::copy(
            fixture().join("network").join(f),
            dir.join("network").join(f),
        )
        .unwrap();
    }
    let mut wb = Workbook::new();
    let ws = wb.add_worksheet().set_name("protein").unwrap();
    for (c, h) in ["protein", "gene", "0", "10", "30"].iter().enumerate() {
        ws.write(0, c as u16, *h).unwrap();
    }
    for (r, (acc, g, v)) in [
        ("P0ZZK1", "K1", [1.0, 2.0, 4.0]),
        ("P0ZZK2", "K2", [1.0, 0.5, 0.25]),
    ]
    .iter()
    .enumerate()
    {
        ws.write(r as u32 + 1, 0, *acc).unwrap();
        ws.write(r as u32 + 1, 1, *g).unwrap();
        for (j, x) in v.iter().enumerate() {
            ws.write(r as u32 + 1, 2 + j as u16, *x).unwrap();
        }
    }
    let ws = wb.add_worksheet().set_name("phospho").unwrap();
    for (c, h) in [
        "protein",
        "gene",
        "site",
        "ptm",
        "replicate",
        "0",
        "10",
        "30",
    ]
    .iter()
    .enumerate()
    {
        ws.write(0, c as u16, *h).unwrap();
    }
    let mut rows = vec![
        ("Q0ZZS1", "S1", "S10", "a", [1.0, 3.0, 2.0]),
        ("Q0ZZS2", "S2", "Y20", "a", [1.0, 2.0, 3.0]),
    ];
    if replicate_rows {
        rows.push(("Q0ZZS1", "S1", "S10", "b", [1.0, 5.0, 4.0]));
    }
    for (r, (acc, g, s, rep, v)) in rows.iter().enumerate() {
        let r = r as u32 + 1;
        ws.write(r, 0, *acc).unwrap();
        ws.write(r, 1, *g).unwrap();
        ws.write(r, 2, *s).unwrap();
        ws.write(r, 3, "phospho").unwrap();
        ws.write(r, 4, *rep).unwrap();
        for (j, x) in v.iter().enumerate() {
            ws.write(r, 5 + j as u16, *x).unwrap();
        }
    }
    let ws = wb.add_worksheet().set_name("meta").unwrap();
    for (c, h) in ["sheet", "time_unit", "value_type"].iter().enumerate() {
        ws.write(0, c as u16, *h).unwrap();
    }
    for (r, s) in ["protein", "phospho"].iter().enumerate() {
        ws.write(r as u32 + 1, 0, *s).unwrap();
        ws.write(r as u32 + 1, 1, "min").unwrap();
        ws.write(r as u32 + 1, 2, "linear_fc").unwrap();
    }
    wb.save(dir.join("data.xlsx")).unwrap();
    dir
}

#[test]
fn study_replicates_are_averaged() {
    let dir = write_study("rep", true);
    let i = read_study(&dir, None, &config("")).unwrap();
    let s10 = i
        .layer
        .targets
        .iter()
        .position(|t| t == "Q0ZZS1-S-10-phospho")
        .unwrap();
    assert_eq!(i.layer.observed[s10], vec![1.0, 4.0, 3.0]);
    assert!(i.warnings.iter().any(|w| w.code == "replicates_averaged"));
    assert_eq!(i.record["study"]["layers"]["phospho"]["rows"], 3);
    assert_eq!(
        i.record["study"]["ids_from"],
        "ptm_id, then the accession in protein"
    );
}

#[test]
fn study_errors_are_kinopts() {
    let dir = std::env::temp_dir().join(format!("ptmweight-nostudy-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let e = read_study(&dir, None, &config("")).unwrap_err().0;
    assert_eq!(
        e,
        format!(
            "study: {} is not a study folder (no config.toml)",
            dir.display()
        )
    );
    let dir = write_study("cond", false);
    let e = read_study(&dir, Some("egf"), &config("")).unwrap_err().0;
    assert_eq!(
        e,
        "study: sheet 'protein' has no rows of the condition 'egf' (it has default)"
    );
}
