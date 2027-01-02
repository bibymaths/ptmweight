//! TFOpt 0.4.0 study folders (`processing/study.py`) on invented data: the study `tfopt example` writes
//! (tests/fixtures/tfopt/example_study) and small workbooks written here. Expected messages and values are the Python
//! ones (checked by running TFOpt on the same folders).
use std::path::{Path, PathBuf};

use ptmweight_core::config::TfoptConfig;
use ptmweight_core::inputs::tfopt::{read_files, read_study, InputError, TfoptInputs};
use ptmweight_core::pchip::Pchip;
use rust_xlsxwriter::Workbook;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tfopt")
}

fn cfg(toml: &str) -> TfoptConfig {
    TfoptConfig::from_toml_table(&toml.parse().unwrap())
        .unwrap()
        .0
}

/// A cell: a number, a text, or empty.
enum C {
    N(f64),
    S(&'static str),
    E,
}
use C::*;

/// A study folder with the example network and a data.xlsx of the given sheets.
fn study(name: &str, sheets: &[(&str, Vec<Vec<C>>)], files: &[(&str, &str)]) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("inputs_tfopt_study")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("network")).unwrap();
    for f in ["manifest.json", "nodes.parquet", "edges.parquet"] {
        std::fs::copy(
            fixtures().join("example_study/network").join(f),
            dir.join("network").join(f),
        )
        .unwrap();
    }
    let mut wb = Workbook::new();
    for (sheet, rows) in sheets {
        let ws = wb.add_worksheet();
        ws.set_name(*sheet).unwrap();
        for (i, row) in rows.iter().enumerate() {
            for (j, c) in row.iter().enumerate() {
                match c {
                    N(x) => {
                        ws.write_number(i as u32, j as u16, *x).unwrap();
                    }
                    S(s) => {
                        ws.write_string(i as u32, j as u16, *s).unwrap();
                    }
                    E => {}
                }
            }
        }
    }
    wb.save(dir.join("data.xlsx")).unwrap();
    for (f, text) in files {
        std::fs::write(dir.join(f), text).unwrap();
    }
    dir
}

fn meta(value_type: &'static str) -> (&'static str, Vec<Vec<C>>) {
    let mut rows = vec![vec![S("sheet"), S("time_unit"), S("value_type")]];
    for s in ["mrna", "protein", "phospho"] {
        rows.push(vec![S(s), S("min"), S(value_type)]);
    }
    ("meta", rows)
}

fn read(dir: &Path, condition: Option<&str>, settings: &str) -> Result<TfoptInputs, InputError> {
    read_study(dir, condition, &cfg(settings))
}

#[test]
fn the_example_study_gives_the_layer_of_its_separate_files() {
    let s = read(&fixtures().join("example_study"), None, "").unwrap();
    let c = cfg("input1 = \"input1.csv\"\ninput3 = \"input3.csv\"\nnetwork = \"network\"\ntime_unit = \"min\"\n\
                 value_type = \"linear_fc\"");
    let f = read_files(&c, &fixtures().join("example_files/data")).unwrap();
    // Same structure; the values differ in the 17th digit (data.xlsx stores 16 significant digits, the CSVs 17).
    let names = |x: &TfoptInputs| -> Vec<Vec<String>> {
        x.layer
            .components
            .iter()
            .map(|c| c.iter().map(|(n, _)| n.clone()).collect())
            .collect()
    };
    assert_eq!(
        (
            &s.layer.times,
            &s.layer.targets,
            &s.layer.regulators,
            &s.layer.edges,
            names(&s)
        ),
        (
            &f.layer.times,
            &f.layer.targets,
            &f.layer.regulators,
            &f.layer.edges,
            names(&f)
        )
    );
    assert_eq!(s.record["study"]["layers"]["phospho"]["series"], 4);
    assert_eq!(s.record["study"]["name"], "example_study");
    assert_eq!(
        s.entities
            .iter()
            .map(|e| e.input.as_str())
            .collect::<Vec<_>>()[..3],
        ["Z9ZZT1", "Z9ZZT2", "Z9ZZT1 S10"]
    );
    assert_eq!(s.tfs[0].tf_gene.as_deref(), Some("TFA"));
}

/// mrna for G2 and G3, protein for T1 and T2, phospho for T1, at 0, 5, 10, 20 min.
fn sheets(protein: Vec<Vec<C>>) -> Vec<(&'static str, Vec<Vec<C>>)> {
    let head = |ids: Vec<&'static str>| -> Vec<C> {
        ids.into_iter()
            .map(S)
            .chain([N(0.0), N(5.0), N(10.0), N(20.0)])
            .collect()
    };
    let mut p = vec![head(vec!["protein"])];
    p.extend(protein);
    vec![
        (
            "mrna",
            vec![
                head(vec!["protein", "gene"]),
                vec![S("Z9ZZG2"), S("G2"), N(0.0), N(1.0), N(2.0), N(1.0)],
                vec![S("Z9ZZG3"), S("G3"), N(0.0), N(-1.0), N(0.5), N(0.0)],
            ],
        ),
        ("protein", p),
        (
            "phospho",
            vec![
                head(vec!["protein", "site", "ptm"]),
                vec![
                    S("Z9ZZT1"),
                    S("S_15"),
                    S("p"),
                    N(0.0),
                    N(0.5),
                    N(1.0),
                    N(0.5),
                ],
                vec![
                    S("Z9ZZT1"),
                    S("T7"),
                    S("acetyl"),
                    N(0.0),
                    N(0.5),
                    N(1.0),
                    N(0.5),
                ],
            ],
        ),
        meta("log2_fc"),
    ]
}

#[test]
fn a_study_is_read_as_log2_fold_changes_with_its_sites() {
    let dir = study(
        "basic",
        &sheets(vec![
            vec![S("Z9ZZT1"), N(0.0), N(1.0), N(1.0), N(0.0)],
            vec![S("Z9ZZT2"), N(0.0), N(2.0), N(0.0), N(-1.0)],
        ]),
        &[("mechanism.toml", "[[observables]]\nlayer = \"mrna\"\n[[observables]]\nlayer = \"protein\"\n\
                              [[observables]]\nlayer = \"phospho\"\nwhere = { ptm = \"phospho\" }\n")],
    );
    let x = read(&dir, None, "").unwrap();
    assert_eq!(x.layer.times, vec![0.0, 5.0, 10.0, 20.0]);
    assert_eq!(x.layer.targets, vec!["Z9ZZG2", "Z9ZZG3"]);
    assert_eq!(x.layer.observed[0], vec![1.0, 2.0, 4.0, 2.0]);
    assert_eq!(x.tfs[0].psites, vec!["", "S_15"]);
    assert_eq!(
        x.layer.components[0][1].1,
        vec![1.0, 0.5f64.exp2(), 2.0, 0.5f64.exp2()]
    );
    assert_eq!(x.entities[2].input, "Z9ZZT1 S15");
    assert_eq!(x.entities[2].id, "Z9ZZT1-S-15-phospho");
    assert_eq!(x.targets[0].target_gene.as_deref(), Some("G2"));
}

#[test]
fn incomplete_series_are_left_out_or_filled() {
    let dir = study(
        "gaps",
        &sheets(vec![
            vec![S("Z9ZZT1"), N(0.0), E, N(1.0), N(0.0)],
            vec![S("Z9ZZT2"), N(0.0), N(2.0), N(0.0), E],
        ]),
        &[],
    );
    let x = read(&dir, None, "").unwrap();
    let u: Vec<(&str, &str, &str)> = x
        .unresolved
        .iter()
        .map(|u| (u.input.as_str(), u.status.as_str(), u.reason.as_str()))
        .collect();
    assert_eq!(
        u,
        vec![
            (
                "Z9ZZT1 T7",
                "unknown",
                "Z9ZZT1-T-7-acetyl is not a phosphosite of S, T or Y; the model reads those"
            ),
            ("Z9ZZT1", "incomplete", "no value at 5 min"),
            ("Z9ZZT2", "incomplete", "no value at 20 min"),
        ]
    );
    // T1 keeps its site (its base series is it), T2 has no series: its edges go.
    assert_eq!(x.tfs[0].sources, vec!["site"]);
    assert!(x.warnings.iter().any(|w| {
        w.message
        == "Gap in a TF series: input1 Z9ZZT1: no value at 5 min; its phosphosites alone are used"
    }));
    let x = read(&dir, None, "fill_gaps = true").unwrap();
    let want = Pchip::new(&[0.0, 10.0, 20.0], &[1.0, 2.0, 1.0])
        .unwrap()
        .eval(5.0);
    assert_eq!(x.layer.components[0][0].1, vec![1.0, want, 2.0, 1.0]);
    assert_eq!(x.unresolved.len(), 2);
    assert!(x.warnings.iter().any(|w| w.message
        == "Gap in a TF series: input1 Z9ZZT1: no value at 5 min; filled by interpolation"));
}

fn mrna_with(head: [&'static str; 3], rows: Vec<Vec<C>>) -> Vec<(&'static str, Vec<Vec<C>>)> {
    let mut s = sheets(vec![vec![S("Z9ZZT1"), N(0.0), N(1.0), N(1.0), N(0.0)]]);
    let mut m = vec![head
        .map(S)
        .into_iter()
        .chain([N(0.0), N(5.0), N(10.0), N(20.0)])
        .collect::<Vec<_>>()];
    m.extend(rows);
    s[0].1 = m;
    s
}

#[test]
fn replicates_are_averaged() {
    let s = mrna_with(
        ["protein", "gene", "replicate"],
        vec![
            vec![S("Z9ZZG2"), S("G2"), S("1"), N(0.0), N(1.0), N(2.0), N(1.0)],
            vec![S("Z9ZZG2"), S("G2"), S("2"), N(1.0), E, N(2.0), N(3.0)],
        ],
    );
    let x = read(&study("reps", &s, &[]), None, "").unwrap();
    assert_eq!(x.layer.observed, vec![vec![1.5, 2.0, 4.0, 5.0]]);
    assert_eq!(
        x.record["study"]["layers"]["mrna"]["replicates"],
        serde_json::json!(["1", "2"])
    );
    assert!(x.warnings.iter().any(|w| w.code == "replicates_averaged"));
}

#[test]
fn a_study_of_several_conditions_needs_the_condition() {
    let s = mrna_with(
        ["protein", "gene", "condition"],
        vec![
            vec![S("Z9ZZG2"), S("G2"), S("a"), N(0.0), N(1.0), N(2.0), N(1.0)],
            vec![S("Z9ZZG2"), S("G2"), S("b"), N(1.0), N(1.0), N(2.0), N(3.0)],
        ],
    );
    let dir = study("conditions", &s, &[]);
    assert_eq!(
        read(&dir, None, "").unwrap_err().0,
        "the study has the conditions a, b, default; TFOpt fits one: give it with --condition (condition in \
         [tfopt] or RunConfig)"
    );
    assert_eq!(
        read(&dir, Some("a"), "").unwrap_err().0,
        "data.xlsx sheet 'protein' has no row of the condition 'a' (conditions of the study: a, b, default)"
    );
}

#[test]
fn declarations_must_be_given() {
    let mut s = sheets(vec![vec![S("Z9ZZT1"), N(0.0), N(1.0), N(1.0), N(0.0)]]);
    s[3].1[1] = vec![S("mrna"), S("min")];
    let dir = study("nodecl", &s, &[]);
    assert_eq!(
        read(&dir, None, "").unwrap_err().0,
        "data.xlsx sheet 'mrna': no value_type declared. Give it in the meta sheet (columns sheet, time_unit, \
         value_type, baseline); nothing is assumed"
    );
    let mut s = sheets(vec![vec![S("Z9ZZT1"), N(0.0), N(1.0), N(1.0), N(0.0)]]);
    s.push(("extra", vec![vec![S("x")]]));
    let dir = study("stray", &s, &[]);
    assert_eq!(
        read(&dir, None, "").unwrap_err().0,
        "data.xlsx: sheet(s) extra feed no layer. The sheets are mrna, protein and phospho (or those mechanism.toml \
         names), meta and conditions"
    );
}

/// mrna and protein sheets (log2 fold changes) and the phospho layer from a ptmcurve bundle `ptm/` with the given
/// metadata.json.
fn bundle_study(name: &str, metadata: &str, observations: &str) -> PathBuf {
    let mut s = sheets(vec![vec![S("Z9ZZT1"), N(0.0), N(1.0), N(1.0), N(0.0)]]);
    s.retain(|(n, _)| *n != "phospho");
    let m = s.iter_mut().find(|(n, _)| *n == "meta").unwrap();
    m.1.retain(|r| !matches!(r.first(), Some(S("phospho"))));
    let dir = study(
        name,
        &s,
        &[(
            "mechanism.toml",
            "[[observables]]\nlayer = \"mrna\"\n[[observables]]\nlayer = \"protein\"\n[[observables]]\n\
             layer = \"phospho\"\nbundle = \"ptm\"\n",
        )],
    );
    std::fs::create_dir_all(dir.join("ptm")).unwrap();
    std::fs::write(dir.join("ptm/metadata.json"), metadata).unwrap();
    std::fs::write(dir.join("ptm/observations.csv"), observations).unwrap();
    dir
}

const OBSERVATIONS: &str = "site_id,condition,replicate,time,value,used,ptm_id,protein\n\
    TFA_S15,,1,0,1.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,1,5,2.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,1,10,3.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,1,20,2.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,2,0,1.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,2,5,4.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,2,10,5.0,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,2,20,x,true,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S15,,2,20,9.0,false,Z9ZZT1-S-15-phospho,Z9ZZT1\n\
    TFA_S99,,1,0,1.0,true,,Z9ZZT1\n";

/// TFOpt 0.4.0 (checked on the same folder, and by gate A0 part 4): the raw observations with `used = true`,
/// replicates averaged (a value that is not a number dropped), a site_id without ptm_id left out and listed.
#[test]
fn a_layer_is_read_from_a_ptmcurve_bundle() {
    let dir = bundle_study(
        "bundle3",
        r#"{"format_version": 3, "version": "0.5.0", "dataset": {"time_unit": "min", "value_type": "linear_fc"},
            "identifiers": {"unresolved": {"no_match": 1}}}"#,
        OBSERVATIONS,
    );
    let x = read(&dir, None, "").unwrap();
    assert_eq!(x.tfs[0].psites, vec!["", "S_15"]);
    assert_eq!(x.layer.components[0][1].1, vec![1.0, 3.0, 4.0, 2.0]);
    let u = x.unresolved.iter().find(|u| u.input == "TFA_S99").unwrap();
    assert_eq!(
        (u.status.as_str(), u.reason.as_str()),
        (
            "unresolved",
            "no ptm_id in the bundle (metadata.json identifiers.unresolved: no_match 1)"
        )
    );
    let p = &x.record["study"]["layers"]["phospho"];
    assert_eq!(p["bundle"], "ptm");
    assert_eq!(
        (
            &p["ptmcurve"]["rows"],
            &p["ptmcurve"]["rows_used"],
            &p["ptmcurve"]["rows_layer"]
        ),
        (
            &serde_json::json!(10),
            &serde_json::json!(9),
            &serde_json::json!(8)
        )
    );
    assert_eq!(
        p["ptmcurve"]["site_ids_without_id"],
        serde_json::json!(["TFA_S99"])
    );
    assert!(x.record["study"]["files_sha256"]
        .get("ptm/observations.csv")
        .is_some());
}

#[test]
fn a_bundle_of_an_unknown_format_is_refused() {
    let dir = bundle_study(
        "bundle4",
        r#"{"format_version": 4, "dataset": {"time_unit": "min", "value_type": "linear_fc"}}"#,
        OBSERVATIONS,
    );
    assert_eq!(
        read(&dir, None, "").unwrap_err().0,
        "ptmcurve bundle ptm: format_version 4; TFOpt reads ptmcurve bundle formats 2, 3 (ptmcurve 0.4.0 to 0.5.x)"
    );
}
