//! TFOpt 0.4.0 separate-files mode (`processing/prepare.py`) and the layer `api.run` builds from it
//! (`local/optcon/filter.py`, `processing/tfseries.py`, `processing/tfdata.py`), on invented data: the files of
//! `tfopt example` (tests/fixtures/tfopt/example_files) and small hand-written tables. Expected messages are the
//! Python texts (checked by running TFOpt on the same files).
use std::path::{Path, PathBuf};

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::{read_files, InputError, TfoptInputs};
use ptmweight_core::pchip::Pchip;

const T1: &str = "Z9ZZT1";
const T2: &str = "Z9ZZT2";
const T3: &str = "Z9ZZT3";

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tfopt")
}

fn cfg(toml: &str) -> TfoptConfig {
    TfoptConfig::from_toml_table(&toml.parse().unwrap())
        .unwrap()
        .0
}

fn example(extra: &str) -> Result<TfoptInputs, InputError> {
    let c = cfg(&format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
         value_type = \"linear_fc\"\n{extra}"
    ));
    read_files(&c, &fixtures().join("example_files/data"))
}

/// A folder with the example network and the given input1/input3 texts.
fn folder(name: &str, input1: &str, input3: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("inputs_tfopt_files")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("network")).unwrap();
    for f in ["manifest.json", "nodes.parquet", "edges.parquet"] {
        std::fs::copy(
            fixtures().join("example_files/data/network").join(f),
            dir.join("network").join(f),
        )
        .unwrap();
    }
    std::fs::write(dir.join("input1.csv"), input1).unwrap();
    std::fs::write(dir.join("input3.csv"), input3).unwrap();
    dir
}

fn read(dir: &Path, settings: &str) -> Result<TfoptInputs, InputError> {
    let c = cfg(&format!(
        "input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\n{settings}"
    ));
    read_files(&c, dir)
}

#[test]
fn the_example_layer_is_in_tfopts_order() {
    let x = example("").unwrap();
    let l = &x.layer;
    assert_eq!(
        l.times,
        vec![5.0, 15.0, 30.0, 60.0, 90.0, 120.0, 180.0, 240.0, 360.0]
    );
    assert_eq!(l.targets, vec!["Z9ZZG1", "Z9ZZG2", "Z9ZZG3", "Z9ZZG4"]);
    assert_eq!(l.regulators, vec![T1, T2, T3]);
    assert_eq!(l.edges, vec![vec![0], vec![0, 1], vec![1, 2], vec![0, 1]]);
    let names: Vec<Vec<&str>> = l
        .components
        .iter()
        .map(|c| c.iter().map(|(n, _)| n.as_str()).collect())
        .collect();
    assert_eq!(
        names,
        vec![vec!["", "S_10", "T_20"], vec![""], vec!["", "S_5", "Y_7"]]
    );
    assert_eq!(x.tfs[2].sources, vec!["mrna", "site", "site"]);
    assert_eq!(x.tfs[1].status, "fixed_single_series");
    assert_eq!(
        x.tfs[0].site_ids,
        vec![T1, "Z9ZZT1-S-10-phospho", "Z9ZZT1-T-20-phospho"]
    );
    assert_eq!(
        x.excluded_edges,
        vec![("Z9ZZT4".to_string(), "Z9ZZG4".to_string())]
    );
    assert!(x.targets[3].conditional && !x.targets[2].conditional);
    let codes: Vec<&str> = x.warnings.iter().map(|w| w.code).collect();
    assert_eq!(
        codes,
        vec![
            "tf_mrna_fallback",
            "dropped_edge",
            "target_without_edge",
            "conditional_alpha"
        ]
    );
    assert_eq!(
        x.warnings[1].message,
        "Edge Z9ZZT4 -> Z9ZZG4 excluded: TF Z9ZZT4 has no input1 or input3 series"
    );
    assert_eq!(
        x.warnings[3].message,
        "1 target(s) lost a TF without data; their alpha are conditional: Z9ZZG4"
    );
    assert_eq!(x.entities.len(), 11);
    assert_eq!(x.record["tf_sources"]["mrna"], 1);
}

#[test]
fn ms_series_are_aligned_by_time_with_pchip_where_the_time_is_not_shared() {
    let x = example("").unwrap();
    // TFA's protein row (input1, MS times 0..360) at the RNA times; 15 min is not an MS time.
    let ms = [
        0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0, 180.0, 240.0, 360.0,
    ];
    let row = [
        1.4376431999070005,
        1.8458207014543633,
        1.6635285353677902,
        0.8378107849858878,
        0.9502494273668382,
        1.8103301680943928,
        0.5078979568483621,
        1.7318426275741494,
        1.6956041431280693,
        1.201902429265581,
        0.9545486402289702,
        0.91763841815116,
        0.8823043814811868,
        1.1676144588239699,
    ];
    let got = &x.layer.components[0][0].1;
    assert_eq!(got[0], row[3]); // 5 min: the value itself
    assert_eq!(got[1], Pchip::new(&ms, &row).unwrap().eval(15.0));
    assert_eq!(got[2], row[6]);
    assert_eq!(got[8], row[13]);
}

#[test]
fn tf_protein_source_mrna_and_the_fallbacks() {
    let x = example("tf_protein_source = \"mrna\"").unwrap();
    assert_eq!(x.layer.targets, vec!["Z9ZZG3"]);
    assert_eq!(x.layer.regulators, vec![T3]);
    assert!(x.targets[0].conditional);
    let x = example("tf_data_fallback = \"drop_targets\"").unwrap();
    assert_eq!(x.layer.targets, vec!["Z9ZZG1", "Z9ZZG2", "Z9ZZG3"]);
    assert!(x.warnings.iter().any(|w| w.message
        == "Target Z9ZZG4 excluded (tf_data_fallback = drop_targets): it lost TF(s) without data"));
    assert_eq!(x.excluded_edges.len(), 3);
    assert_eq!(
        example("tf_data_fallback = \"error\"").unwrap_err().0,
        "1 TF(s) without data: Z9ZZT4 (no series; targets Z9ZZG4). Add their series, or set \
         tf_data_fallback to drop or drop_targets"
    );
}

#[test]
fn declarations_convert_units_and_values() {
    // input1 in hours as log2 fold changes; input3 in seconds as intensities against 0 s.
    let dir = folder(
        "decl",
        "GeneID,Psite,0,0.5,1\nZ9ZZT1,,0,1,-1\nZ9ZZT2,,1,0,2\n",
        "GeneID,0,1800,3600\nZ9ZZG2,2,4,1\n",
    );
    let x = read(
        &dir,
        "time_unit = \"input1=h, input3=s\"\nvalue_type = { input1 = \"log2_fc\", input3 = \"intensity\" }\n\
         baseline = { input3 = 0 }",
    )
    .unwrap();
    assert_eq!(x.layer.times, vec![0.0, 30.0, 60.0]);
    assert_eq!(x.layer.observed, vec![vec![1.0, 2.0, 0.5]]);
    assert_eq!(x.layer.components[0][0].1, vec![1.0, 2.0, 0.5]);
    assert_eq!(x.layer.components[1][0].1, vec![2.0, 1.0, 4.0]);
    assert_eq!(
        x.record["time"]["input1"]["times"],
        serde_json::json!([0.0, 0.5, 1.0])
    );
    assert_eq!(
        read(&dir, "time_unit = \"min\"").unwrap_err().0,
        "[tfopt] must set value_type; TFOpt assumes no network, time unit or kind of value"
    );
    assert_eq!(
        read(&dir, "time_unit = \"min\"\nvalue_type = \"intensity\"").unwrap_err().0,
        "input1: value_type intensity needs a baseline (the reference time, in min, each series is divided by)"
    );
    assert_eq!(
        read(
            &dir,
            "time_unit = \"h\"\nvalue_type = \"intensity\"\nbaseline = 2"
        )
        .unwrap_err()
        .0,
        "input1: the baseline 2 is not one of the measured times [0.0, 0.5, 1.0]"
    );
    assert_eq!(
        read(&dir, "time_unit = \"days\"\nvalue_type = \"fc\"")
            .unwrap_err()
            .0,
        "input1: time_unit must be declared as one of s, min, h, got 'days'; no unit is assumed"
    );
}

#[test]
fn rows_without_an_id_or_reference_are_left_out_and_listed() {
    let dir = folder(
        "left",
        "GeneID,Psite,0,5\nZ9ZZT1,,0,1\nZ9ZZT2,,1,2\nTP53,,1,1\nZ9ZZT1,K_3,1,1\n",
        "GeneID,0,5\nZ9ZZG2,0,4\nZ9ZZG3,2,4\n",
    );
    let x = read(
        &dir,
        "time_unit = \"min\"\nvalue_type = \"intensity\"\nbaseline = 0",
    )
    .unwrap();
    let u: Vec<(&str, &str, &str)> = x
        .unresolved
        .iter()
        .map(|u| (u.input.as_str(), u.status.as_str(), u.reason.as_str()))
        .collect();
    assert_eq!(
        u,
        vec![
            (
                "Z9ZZT1",
                "no_reference",
                "no finite, non-zero value at the baseline"
            ),
            (
                "TP53",
                "unknown",
                "not a UniProt accession, and no id table is given (`ptmweave map --key`)"
            ),
            (
                "Z9ZZT1 K_3",
                "unknown",
                "Psite is neither empty nor a phosphosite S_/T_/Y_<position>"
            ),
            (
                "Z9ZZG2",
                "no_reference",
                "no finite, non-zero value at the baseline"
            ),
        ]
    );
    assert_eq!(
        x.warnings[0].message,
        "input1 Z9ZZT1 left out: no_reference (no finite, non-zero value at the baseline)"
    );
    assert_eq!(x.layer.targets, vec!["Z9ZZG3"]);
    assert_eq!(
        x.record["values"]["input1"]["no_reference"],
        serde_json::json!(["Z9ZZT1"])
    );
}

#[test]
fn fill_gaps_fills_input1_between_measured_times_only() {
    let input1 = "GeneID,Psite,0,5,10,20\nZ9ZZT1,,1,,3,2\nZ9ZZT2,,1,2,3,4\n";
    let dir = folder("gaps", input1, "GeneID,0,5,10,20\nZ9ZZG2,1,2,3,4\n");
    let decl = "time_unit = \"min\"\nvalue_type = \"fc\"";
    assert_eq!(
        read(&dir, decl).unwrap_err().0,
        "Time series contains missing or non-finite values"
    );
    let x = read(&dir, &format!("{decl}\nfill_gaps = true")).unwrap();
    let want = Pchip::new(&[0.0, 10.0, 20.0], &[1.0, 3.0, 2.0])
        .unwrap()
        .eval(5.0);
    assert_eq!(x.layer.components[0][0].1, vec![1.0, want, 3.0, 2.0]);
    assert!(x.warnings.iter().any(|w| w.message
        == "Gap in a TF series: input1 Z9ZZT1: no value at 5 min; filled by interpolation"));
    assert_eq!(x.record["gaps"][0]["times_min"], serde_json::json!([5.0]));
    // A gap at the end is not between two measured times: never extrapolated.
    let dir = folder(
        "edge_gap",
        "GeneID,Psite,0,5\nZ9ZZT1,,1,\n",
        "GeneID,0,5\nZ9ZZG1,1,2\n",
    );
    assert_eq!(
        read(&dir, &format!("{decl}\nfill_gaps = true"))
            .unwrap_err()
            .0,
        "Time series contains missing or non-finite values"
    );
}

#[test]
fn rna_times_outside_the_ms_grid_are_refused() {
    let dir = folder(
        "outside",
        "GeneID,Psite,5,10\nZ9ZZT1,,1,2\n",
        "GeneID,0,5\nZ9ZZG1,1,2\n",
    );
    assert_eq!(
        read(&dir, "time_unit = \"min\"\nvalue_type = \"fc\"").unwrap_err().0,
        "RNA times [0] min are outside the MS grid (5 to 10 min; times in minutes, whatever the study's unit) and \
         cannot be interpolated; TFOpt does not extrapolate. Measure protein and phospho at those times, or leave \
         them out of the mRNA"
    );
}

#[test]
fn configured_grids_are_checked_against_the_files() {
    assert_eq!(
        example("time_points = [5, 15]").unwrap_err().0,
        "input3 has the times [5.0, 15.0, 30.0, 60.0, 90.0, 120.0, 180.0, 240.0, 360.0] (min), the configuration \
         [5.0, 15.0]"
    );
}

#[test]
fn a_study_key_and_files_do_not_mix() {
    let c = cfg("study = \"x\"\ninput1 = \"a.csv\"");
    assert_eq!(
        read_files(&c, Path::new(".")).unwrap_err().0,
        "a study folder holds every input; do not also set input1"
    );
    let c = cfg("condition = \"a\"");
    assert_eq!(
        read_files(&c, Path::new(".")).unwrap_err().0,
        "condition selects the condition of a study folder; set study"
    );
}
