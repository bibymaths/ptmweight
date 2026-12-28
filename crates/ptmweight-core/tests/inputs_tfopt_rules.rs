//! TFOpt 0.4.0 input rules on invented values: time headers and units (`processing/timecols.py`), canonical ids
//! (`processing/ids.py`) and the Python formatting the messages use. Expected texts are the Python ones.
use std::path::PathBuf;

use ptmweight_core::inputs::tfopt::ids::{
    is_accession, is_numbered_isoform, parse_id, read_ids, resolve, site_id,
};
use ptmweight_core::inputs::tfopt::py::{fmt_g, py_float_parse, Val};
use ptmweight_core::inputs::tfopt::timecols::{
    check_header, format_time, parse_time_header, time_columns, to_minutes, unit_name,
};

fn tmp(name: &str, text: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("inputs_tfopt_rules");
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    std::fs::write(&p, text).unwrap();
    p
}

fn cols(c: &[&str]) -> Vec<String> {
    c.iter().map(|s| s.to_string()).collect()
}

#[test]
fn time_units_are_declared_never_assumed() {
    assert_eq!(unit_name(&Val::Str(" Hours ".into())).unwrap(), "h");
    assert_eq!(unit_name(&Val::Str("sec".into())).unwrap(), "s");
    assert_eq!(unit_name(&Val::Str("minutes".into())).unwrap(), "min");
    assert_eq!(
        unit_name(&Val::None).unwrap_err(),
        "time_unit must be declared as one of s, min, h, got None; no unit is assumed"
    );
    assert_eq!(
        unit_name(&Val::Str("days".into())).unwrap_err(),
        "time_unit must be declared as one of s, min, h, got 'days'; no unit is assumed"
    );
    assert_eq!(to_minutes(240.0, "s"), 4.0);
    assert_eq!(to_minutes(0.5, "h"), 30.0);
    assert_eq!(to_minutes(7.5, "min"), 7.5);
}

#[test]
fn headers_are_times() {
    assert_eq!(parse_time_header(" 0.5 "), Some(0.5));
    assert_eq!(parse_time_header("1_0"), Some(10.0));
    assert_eq!(parse_time_header("inf"), None);
    assert_eq!(parse_time_header("x1"), None);
    assert_eq!(parse_time_header(""), None);
    assert_eq!(format_time(4.0), "4");
    assert_eq!(format_time(-0.0), "0");
    assert_eq!(format_time(0.5), "0.5");
    assert_eq!(format_time(0.1 + 0.2), "0.30000000000000004");
    assert_eq!(format_time(1e-5), "1e-05");
}

#[test]
fn time_column_errors_are_tfopts() {
    let ids = ["GeneID"];
    assert_eq!(
        time_columns(
            &cols(&["GeneID", "0", "5", "30"]),
            &ids,
            None,
            "min",
            "input3"
        )
        .unwrap(),
        cols(&["0", "5", "30"])
    );
    assert_eq!(
        time_columns(&cols(&["GeneID", "x1", "x2"]), &ids, None, "min", "input3").unwrap_err(),
        "input3: time columns are named by position (x1..x2). A time column is named by its time (0, 0.5, 4). \
         Convert the file once with: phoskintime convert-times input3.csv --times <one time per column, e.g. 0,0.5,4> \
         --out input3_times.csv"
    );
    assert_eq!(
        time_columns(&cols(&["GeneID", "0", "late"]), &ids, None, "min", "input3").unwrap_err(),
        "input3: column(s) late are neither an identifier nor a time; a time column is named by its time (0, 0.5, 4)"
    );
    assert_eq!(
        time_columns(&cols(&["GeneID", "5", "0.5"]), &ids, None, "min", "input3").unwrap_err(),
        "input3: time columns are not sorted by time (5 before 0.5)"
    );
    assert_eq!(
        time_columns(&cols(&["GeneID", "5", "5.0"]), &ids, None, "min", "input3").unwrap_err(),
        "input3: two columns of time 5; each time has one column"
    );
    assert_eq!(
        time_columns(&cols(&["GeneID"]), &ids, None, "min", "input3").unwrap_err(),
        "input3: no time columns"
    );
    assert_eq!(
        time_columns(
            &cols(&["GeneID", "0", "1"]),
            &ids,
            Some(&[0.0, 60.0]),
            "h",
            "input3"
        )
        .unwrap(),
        cols(&["0", "1"])
    );
    assert_eq!(
        time_columns(&cols(&["GeneID", "0", "1"]), &ids, Some(&[0.0, 1.0]), "h", "input3").unwrap_err(),
        "input3: the time columns [0.0, 1.0] (h) are not the configured time points [0.0, 1.0] (min)"
    );
    assert_eq!(
        time_columns(
            &cols(&["GeneID", "0"]),
            &ids,
            Some(&[0.0, 1.0]),
            "min",
            "input3"
        )
        .unwrap_err(),
        "input3 has 1 time columns; expected 2"
    );
}

#[test]
fn a_header_naming_a_column_twice_is_refused() {
    let p = tmp("twice.csv", "\u{feff}GeneID, 4,4 ,5\nA,1,2,3\n");
    assert_eq!(
        check_header(&p).unwrap_err(),
        format!(
            "{}: column(s) '4' appear more than once in the header",
            p.display()
        )
    );
    let ok = tmp("once.csv", "GeneID,4,5\n");
    check_header(&ok).unwrap();
}

#[test]
fn python_formatting() {
    assert_eq!(fmt_g(0.0), "0");
    assert_eq!(fmt_g(15.0), "15");
    assert_eq!(fmt_g(0.5), "0.5");
    assert_eq!(fmt_g(1234567.0), "1.23457e+06");
    assert_eq!(fmt_g(0.0001), "0.0001");
    assert_eq!(fmt_g(0.00001234), "1.234e-05");
    assert_eq!(fmt_g(999999.5), "1e+06");
    assert_eq!(fmt_g(-2.5), "-2.5");
    assert_eq!(py_float_parse(" 1e3 "), Some(1000.0));
    assert_eq!(py_float_parse("1__0"), None);
    assert_eq!(py_float_parse("_1"), None);
    assert!(py_float_parse("NaN").unwrap().is_nan());
}

#[test]
fn accessions_isoforms_and_ids() {
    for a in ["P04637", "Q8IYM9", "A0A023GPI8", "O00308", " P04637 "] {
        assert!(is_accession(a), "{a}");
    }
    for a in [
        "P0463",
        "p04637",
        "P04637-1",
        "TP53",
        "A0A023GPI",
        "Z9ZZT1X",
    ] {
        assert!(!is_accession(a), "{a}");
    }
    assert!(is_accession("Z9ZZT1"));
    assert!(is_numbered_isoform("P04637-2"));
    assert!(is_numbered_isoform("P04637-1 S15"));
    assert!(is_numbered_isoform("P04637-12-S-15-phospho"));
    assert!(!is_numbered_isoform("P04637-S-15-phospho"));
    assert!(!is_numbered_isoform("TP53-2"));
    assert_eq!(
        parse_id("P04637-S-15-phospho").unwrap(),
        ("P04637".into(), "S_15".into(), Some("phospho".into()))
    );
    assert_eq!(
        parse_id(" P04637 ").unwrap(),
        ("P04637".into(), "".into(), None)
    );
    assert_eq!(
        parse_id("P04637-S-015-phospho").unwrap_err(),
        "'P04637-S-015-phospho' is not a canonical id (P04637 or P04637-S-15-phospho)"
    );
    assert_eq!(site_id("P04637", "S_15").unwrap(), "P04637-S-15-phospho");
    assert_eq!(site_id("P04637", "").unwrap(), "P04637");
    assert_eq!(
        site_id("P04637", "K_15").unwrap_err(),
        "P04637 'K_15': not a phosphosite S_/T_/Y_<position>"
    );
}

#[test]
fn rows_resolve_to_canonical_ids() {
    let r = resolve("P04637", "S_15", None, None).unwrap();
    assert_eq!(
        (r.id.as_deref(), r.status.as_str()),
        (Some("P04637-S-15-phospho"), "ok")
    );
    let r = resolve("TP53", "", None, None).unwrap();
    assert_eq!(
        (r.id, r.status.as_str(), r.reason.as_str()),
        (
            None,
            "unknown",
            "not a UniProt accession, and no id table is given (`ptmweave map --key`)"
        )
    );
    let r = resolve("P04637-2", "", None, None).unwrap();
    assert_eq!(r.status, "isoform");
    let r = resolve("P04637", "K_15", None, None).unwrap();
    assert_eq!(
        r.reason,
        "Psite is neither empty nor a phosphosite S_/T_/Y_<position>"
    );
    assert_eq!(
        resolve("P04637", "", None, Some("P10276")).unwrap_err(),
        "the id P10276 disagrees with the row P04637"
    );
    let ids = tmp(
        "ids.csv",
        "key,input_row,input,id,accession,gene,residue,position,ptm,status,reason\n\
         TP53,0,TP53,P04637,P04637,TP53,,,,ok,\n\
         TP53|S_15,1,TP53,P04637-S-15-phospho,P04637,TP53,S,15,phospho,ok,\n\
         FOO,2,FOO,,,,,,,unknown,no such gene\n",
    );
    let table = read_ids(&ids).unwrap();
    let r = resolve("TP53", "S_15", Some(&table), None).unwrap();
    assert_eq!(
        (r.id.as_deref(), r.gene.as_deref()),
        (Some("P04637-S-15-phospho"), Some("TP53"))
    );
    let r = resolve("FOO", "", Some(&table), None).unwrap();
    assert_eq!(
        (r.status.as_str(), r.reason.as_str()),
        ("unknown", "no such gene")
    );
    let r = resolve("BAR", "", Some(&table), None).unwrap();
    assert_eq!(r.reason, "not in the id table");
    let bad = tmp(
        "ids_bad.csv",
        "key,input_row,input,id,accession,gene,residue,position,ptm,status,reason\nTP53,0,TP53,x,,,,,,maybe,\n",
    );
    assert_eq!(
        read_ids(&bad).unwrap_err(),
        format!(
            "{} line 2: unknown status 'maybe'; known: ok, unknown, isoform, ambiguous_gene, residue_mismatch",
            bad.display()
        )
    );
}
