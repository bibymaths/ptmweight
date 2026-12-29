//! Output tables (spec §5): contract-typed Parquet, workbook sheets, npy/npz, deterministic zip.
#![cfg(not(target_arch = "wasm32"))]
use std::io::{Cursor, Read};

use arrow_array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use ptmweight_core::out::table::{contract, npy, npz, zip_files, Col, Table};

fn edge_table() -> Table {
    Table::new()
        .col("protein", Col::str(["P1", "P2"]))
        .col("psite", Col::Str(vec![Some("S_1".into()), None]))
        .col("kinase", Col::str(["K", "K"]))
        .col("alpha", Col::F64(vec![Some(0.25), Some(1.0)]))
        .col("conditional", Col::Bool(vec![Some(false), Some(true)]))
        .col("baseline_share", Col::F64(vec![None, None]))
        .col("baseline_high", Col::Bool(vec![None, None]))
        .col("site_id", Col::str(["P1-S-1-phospho", "P2"]))
        .col("gene", Col::Str(vec![None, None]))
        .col("kinase_id", Col::str(["K", "K"]))
        .col("kinase_gene", Col::Str(vec![None, None]))
        .col("extra", Col::I64(vec![Some(3), None]))
}

#[test]
fn parquet_follows_the_contract() {
    let c = contract("kinopt", "1.2");
    let bytes = edge_table().parquet(c.table("edge_weights")).unwrap();
    let rd = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes)).unwrap();
    let schema = rd.schema().clone();
    let batch = rd.build().unwrap().next().unwrap().unwrap();
    let f = |n: &str| schema.field_with_name(n).unwrap().clone();
    assert_eq!(f("protein").data_type(), &arrow_schema::DataType::Utf8);
    assert!(!f("protein").is_nullable());
    assert!(f("psite").is_nullable());
    assert_eq!(f("alpha").data_type(), &arrow_schema::DataType::Float64);
    assert_eq!(
        f("conditional").data_type(),
        &arrow_schema::DataType::Boolean
    );
    assert_eq!(f("extra").data_type(), &arrow_schema::DataType::Int64);
    let psite = batch
        .column_by_name("psite")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    assert!(psite.is_null(1));
    let alpha = batch
        .column_by_name("alpha")
        .unwrap()
        .as_any()
        .downcast_ref::<Float64Array>()
        .unwrap();
    assert_eq!(alpha.value(0), 0.25);
    let cond = batch
        .column_by_name("conditional")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert!(cond.value(1));
    let extra = batch
        .column_by_name("extra")
        .unwrap()
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap();
    assert!(extra.is_null(1));
}

#[test]
fn parquet_refuses_a_broken_table() {
    let c = contract("kinopt", "1.2");
    let spec = c.table("edge_weights");
    let missing = Table::new().col("protein", Col::str(["P1"]));
    assert!(missing
        .parquet(spec)
        .unwrap_err()
        .contains("column psite is missing"));
    let mut t = edge_table();
    t.set("alpha", Col::str(["x", "y"]));
    assert!(t
        .parquet(spec)
        .unwrap_err()
        .contains("column alpha has dtype string, contract says float64"));
    let mut t = edge_table();
    t.set("protein", Col::Str(vec![None, Some("P2".into())]));
    assert!(t
        .parquet(spec)
        .unwrap_err()
        .contains("column protein has nulls but is not nullable"));
}

#[test]
fn npy_header_and_data() {
    let b = npy(&[1.5, -2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    assert_eq!(&b[..8], b"\x93NUMPY\x01\x00");
    let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
    assert_eq!((10 + hlen) % 64, 0);
    let header = std::str::from_utf8(&b[10..10 + hlen]).unwrap();
    assert_eq!(
        header.trim_end(),
        "{'descr': '<f8', 'fortran_order': False, 'shape': (2, 3), }"
    );
    assert!(header.ends_with('\n'));
    assert_eq!(
        f64::from_le_bytes(b[10 + hlen..18 + hlen].try_into().unwrap()),
        1.5
    );
    let one = npy(&[7.0], &[1]);
    assert!(std::str::from_utf8(&one[10..74])
        .unwrap()
        .contains("'shape': (1,)"));
}

#[test]
fn zip_is_deterministic_and_npz_holds_arrays() {
    let files = vec![
        ("a/x.txt".to_string(), b"hello".to_vec()),
        ("a/y.bin".to_string(), vec![0u8; 100]),
    ];
    let z1 = zip_files(&files);
    let z2 = zip_files(&files);
    assert_eq!(z1, z2);
    let mut ar = zip::ZipArchive::new(Cursor::new(z1)).unwrap();
    assert_eq!(ar.len(), 2);
    let mut s = String::new();
    ar.by_name("a/x.txt")
        .unwrap()
        .read_to_string(&mut s)
        .unwrap();
    assert_eq!(s, "hello");
    let z = npz(&[("fun", npy(&[1.0, 2.0], &[2]))]);
    let mut ar = zip::ZipArchive::new(Cursor::new(z)).unwrap();
    assert_eq!(ar.by_index(0).unwrap().name().unwrap(), "fun.npy");
}

#[test]
fn workbook_writes_sheets() {
    let t = Table::new()
        .col("Gene", Col::str(["P1"]))
        .col("Psite", Col::Str(vec![None]))
        .col("0", Col::F64(vec![Some(1.0)]))
        .col("ok", Col::Bool(vec![Some(true)]));
    let bytes = ptmweight_core::out::table::workbook(&[("Observed", &t)]).unwrap();
    use calamine::{Data, Reader, Xlsx};
    let mut wb: Xlsx<_> = calamine::open_workbook_from_rs(Cursor::new(bytes)).unwrap();
    assert_eq!(wb.sheet_names(), ["Observed"]);
    let r = wb.worksheet_range("Observed").unwrap();
    assert_eq!(r.get((0, 0)), Some(&Data::String("Gene".into())));
    assert_eq!(r.get((0, 2)), Some(&Data::String("0".into())));
    assert_eq!(r.get((1, 0)), Some(&Data::String("P1".into())));
    assert!(
        matches!(r.get((1, 1)), None | Some(Data::Empty)),
        "null is an empty cell"
    );
    assert_eq!(r.get((1, 2)), Some(&Data::Float(1.0)));
    assert_eq!(r.get((1, 3)), Some(&Data::Bool(true)));
}

#[test]
fn workbook_bytes_do_not_depend_on_the_clock() {
    let t = Table::new().col("x", Col::f64([1.5, 2.0]));
    let wb = || ptmweight_core::out::table::workbook(&[("S", &t)]).unwrap();
    let first = wb();
    let mut z = zip::ZipArchive::new(Cursor::new(first.clone())).unwrap();
    let mut core = String::new();
    z.by_name("docProps/core.xml")
        .unwrap()
        .read_to_string(&mut core)
        .unwrap();
    assert!(
        core.contains(">1980-01-01T00:00:00Z</dcterms:created>"),
        "{core}"
    );
    assert!(
        core.contains(">1980-01-01T00:00:00Z</dcterms:modified>"),
        "{core}"
    );
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert_eq!(wb(), first);
}
