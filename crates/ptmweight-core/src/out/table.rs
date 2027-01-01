//! Tables of the outputs, written as contract-typed Parquet, workbook sheets or CSV; npy/npz arrays; a zip whose
//! bytes do not depend on the clock (every entry at the zip epoch, 1980-01-01).
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::basic::Compression;
use parquet::file::properties::WriterProperties;
use serde_json::Value;

/// One column; `None` is missing (an empty cell, a Parquet null).
#[derive(Debug, Clone, PartialEq)]
pub enum Col {
    /// Text.
    Str(Vec<Option<String>>),
    /// Integers.
    I64(Vec<Option<i64>>),
    /// Floats.
    F64(Vec<Option<f64>>),
    /// Booleans.
    Bool(Vec<Option<bool>>),
    /// A sheet column of mixed values (Summary, Metadata): strings, numbers, booleans, null. Not a Parquet column.
    Mixed(Vec<Value>),
}

impl Col {
    /// A complete text column.
    pub fn str<S: Into<String>>(v: impl IntoIterator<Item = S>) -> Col {
        Col::Str(v.into_iter().map(|s| Some(s.into())).collect())
    }
    /// A complete float column.
    pub fn f64(v: impl IntoIterator<Item = f64>) -> Col {
        Col::F64(v.into_iter().map(Some).collect())
    }
    /// A complete integer column.
    pub fn i64(v: impl IntoIterator<Item = i64>) -> Col {
        Col::I64(v.into_iter().map(Some).collect())
    }
    /// A complete boolean column.
    pub fn bool(v: impl IntoIterator<Item = bool>) -> Col {
        Col::Bool(v.into_iter().map(Some).collect())
    }
    fn dtype(&self) -> &'static str {
        match self {
            Col::Str(_) => "string",
            Col::I64(_) => "int64",
            Col::F64(_) => "float64",
            Col::Bool(_) => "bool",
            Col::Mixed(_) => "mixed",
        }
    }
    /// The rows `idx` of the column, in that order (repeats allowed).
    pub fn take(&self, idx: &[usize]) -> Col {
        fn pick<T: Clone>(v: &[T], idx: &[usize]) -> Vec<T> {
            idx.iter().map(|&i| v[i].clone()).collect()
        }
        match self {
            Col::Str(v) => Col::Str(pick(v, idx)),
            Col::I64(v) => Col::I64(pick(v, idx)),
            Col::F64(v) => Col::F64(pick(v, idx)),
            Col::Bool(v) => Col::Bool(pick(v, idx)),
            Col::Mixed(v) => Col::Mixed(pick(v, idx)),
        }
    }

    /// The number of rows.
    pub fn len(&self) -> usize {
        match self {
            Col::Str(v) => v.len(),
            Col::I64(v) => v.len(),
            Col::F64(v) => v.len(),
            Col::Bool(v) => v.len(),
            Col::Mixed(v) => v.len(),
        }
    }
    /// No rows.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn nulls(&self) -> usize {
        match self {
            Col::Str(v) => v.iter().filter(|x| x.is_none()).count(),
            Col::I64(v) => v.iter().filter(|x| x.is_none()).count(),
            Col::F64(v) => v.iter().filter(|x| x.is_none()).count(),
            Col::Bool(v) => v.iter().filter(|x| x.is_none()).count(),
            Col::Mixed(v) => v.iter().filter(|x| x.is_null()).count(),
        }
    }
    fn arrow(&self) -> ArrayRef {
        match self {
            Col::Str(v) => Arc::new(StringArray::from(
                v.iter().map(|s| s.as_deref()).collect::<Vec<_>>(),
            )),
            Col::I64(v) => Arc::new(Int64Array::from(v.clone())),
            Col::F64(v) => Arc::new(Float64Array::from(v.clone())),
            Col::Bool(v) => Arc::new(BooleanArray::from(v.clone())),
            Col::Mixed(v) => Arc::new(StringArray::from(
                v.iter()
                    .map(|x| (!x.is_null()).then(|| x.to_string()))
                    .collect::<Vec<_>>(),
            )),
        }
    }
}

/// Named columns of equal length, in order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Table {
    /// The columns, as (name, column).
    pub columns: Vec<(String, Col)>,
}

impl Table {
    /// An empty table.
    pub fn new() -> Table {
        Table::default()
    }
    /// The table with the column `name` replaced or added at the end (builder form of `set`).
    pub fn col(mut self, name: &str, c: Col) -> Table {
        self.set(name, c);
        self
    }
    /// Replace the column `name`, or add it at the end.
    pub fn set(&mut self, name: &str, c: Col) {
        match self.columns.iter_mut().find(|(n, _)| n == name) {
            Some(slot) => slot.1 = c,
            None => self.columns.push((name.into(), c)),
        }
    }
    /// The column `name`, if present.
    pub fn get(&self, name: &str) -> Option<&Col> {
        self.columns.iter().find(|(n, _)| n == name).map(|(_, c)| c)
    }
    /// The number of rows (of the first column; 0 without columns).
    pub fn rows(&self) -> usize {
        self.columns.first().map_or(0, |(_, c)| c.len())
    }

    /// Parquet (snappy) with the contract's columns first, in its dtypes and nullability, then any extra column.
    pub fn parquet(&self, spec: &TableSpec) -> Result<Vec<u8>, String> {
        let mut fields = Vec::new();
        let mut arrays = Vec::new();
        for c in &spec.columns {
            let col = self
                .get(&c.name)
                .ok_or(format!("column {} is missing", c.name))?;
            if col.dtype() != c.dtype {
                return Err(format!(
                    "column {} has dtype {}, contract says {}",
                    c.name,
                    col.dtype(),
                    c.dtype
                ));
            }
            if !c.nullable && col.nulls() > 0 {
                return Err(format!("column {} has nulls but is not nullable", c.name));
            }
            fields.push(Field::new(&c.name, data_type(col), c.nullable));
            arrays.push(col.arrow());
        }
        for (name, col) in self
            .columns
            .iter()
            .filter(|(n, _)| !spec.columns.iter().any(|c| &c.name == n))
        {
            fields.push(Field::new(name, data_type(col), true));
            arrays.push(col.arrow());
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays).map_err(|e| e.to_string())?;
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .build();
        let mut buf = Vec::new();
        let mut w =
            ArrowWriter::try_new(&mut buf, schema, Some(props)).map_err(|e| e.to_string())?;
        w.write(&batch).map_err(|e| e.to_string())?;
        w.close().map_err(|e| e.to_string())?;
        Ok(buf)
    }

    /// CSV as pandas writes it (`index=False`): missing is empty, floats as Python's repr, booleans True/False.
    pub fn csv(&self) -> String {
        let mut w = csv::WriterBuilder::new()
            .terminator(csv::Terminator::Any(b'\n'))
            .from_writer(Vec::new());
        w.write_record(self.columns.iter().map(|(n, _)| n.as_str()))
            .unwrap();
        for r in 0..self.rows() {
            let row: Vec<String> = self
                .columns
                .iter()
                .map(|(_, c)| match c {
                    Col::Str(v) => v[r].clone().unwrap_or_default(),
                    Col::I64(v) => v[r].map(|x| x.to_string()).unwrap_or_default(),
                    Col::F64(v) => v[r].map(crate::config::py_float).unwrap_or_default(),
                    Col::Bool(v) => v[r]
                        .map(|b| if b { "True" } else { "False" }.to_string())
                        .unwrap_or_default(),
                    Col::Mixed(v) => match &v[r] {
                        Value::Null => String::new(),
                        Value::String(s) => s.clone(),
                        Value::Bool(b) => if *b { "True" } else { "False" }.into(),
                        Value::Number(n) => {
                            n.as_i64().map(|i| i.to_string()).unwrap_or_else(|| {
                                crate::config::py_float(n.as_f64().unwrap_or(f64::NAN))
                            })
                        }
                        x => x.to_string(),
                    },
                })
                .collect();
            w.write_record(&row).unwrap();
        }
        String::from_utf8(w.into_inner().unwrap()).unwrap()
    }
}

fn data_type(c: &Col) -> DataType {
    match c {
        Col::Str(_) => DataType::Utf8,
        Col::I64(_) => DataType::Int64,
        Col::F64(_) => DataType::Float64,
        Col::Bool(_) => DataType::Boolean,
        Col::Mixed(_) => DataType::Utf8,
    }
}

/// A workbook (`index=False` sheets, header bold, bordered and centred as pandas writes it). A missing or non-finite
/// value is an empty cell. Its created / modified time is the zip epoch, as the zip entries' (rust_xlsxwriter
/// writes 1980-01-01 there and the clock's time into docProps/core.xml): the bytes do not depend on the clock, and
/// the bundle that holds the workbook neither.
pub fn workbook(sheets: &[(&str, &Table)]) -> Result<Vec<u8>, String> {
    use rust_xlsxwriter::{
        DocProperties, ExcelDateTime, Format, FormatAlign, FormatBorder, Workbook,
    };
    let e = |x: rust_xlsxwriter::XlsxError| x.to_string();
    let mut wb = Workbook::new();
    let epoch = ExcelDateTime::from_ymd(1980, 1, 1).map_err(e)?;
    wb.set_properties(&DocProperties::new().set_creation_datetime(&epoch));
    let head = Format::new()
        .set_bold()
        .set_border(FormatBorder::Thin)
        .set_align(FormatAlign::Center)
        .set_align(FormatAlign::Top);
    for (name, t) in sheets {
        let ws = wb.add_worksheet();
        ws.set_name(*name).map_err(e)?;
        for (j, (n, c)) in t.columns.iter().enumerate() {
            let j = j as u16;
            ws.write_string_with_format(0, j, n, &head).map_err(e)?;
            for r in 0..c.len() {
                let row = r as u32 + 1;
                match c {
                    Col::Str(v) => {
                        if let Some(s) = &v[r] {
                            ws.write_string(row, j, s).map_err(e)?;
                        }
                    }
                    Col::I64(v) => {
                        if let Some(x) = v[r] {
                            ws.write_number(row, j, x as f64).map_err(e)?;
                        }
                    }
                    Col::F64(v) => {
                        if let Some(x) = v[r].filter(|x| x.is_finite()) {
                            ws.write_number(row, j, x).map_err(e)?;
                        }
                    }
                    Col::Bool(v) => {
                        if let Some(b) = v[r] {
                            ws.write_boolean(row, j, b).map_err(e)?;
                        }
                    }
                    Col::Mixed(v) => match &v[r] {
                        Value::String(s) => {
                            ws.write_string(row, j, s).map_err(e)?;
                        }
                        Value::Bool(b) => {
                            ws.write_boolean(row, j, *b).map_err(e)?;
                        }
                        Value::Number(n) => {
                            if let Some(x) = n.as_f64().filter(|x| x.is_finite()) {
                                ws.write_number(row, j, x).map_err(e)?;
                            }
                        }
                        Value::Null => {}
                        x => {
                            ws.write_string(row, j, x.to_string()).map_err(e)?;
                        }
                    },
                }
            }
        }
    }
    wb.save_to_buffer().map_err(e)
}

/// A column of a contract table.
#[derive(Debug, Clone)]
pub struct ColSpec {
    /// The column's name.
    pub name: String,
    /// Its dtype (`string`, `int64`, `float64`, `bool`).
    pub dtype: String,
    /// Whether it may hold nulls (missing values).
    pub nullable: bool,
}

/// A table of the contract.
#[derive(Debug, Clone)]
pub struct TableSpec {
    /// A core table is always present in a bundle.
    pub core: bool,
    /// Its columns, in the contract's order.
    pub columns: Vec<ColSpec>,
}

/// A bundle contract 1.2 or 1.3 (`tables.json`, `manifest.schema.json`), copied from the tool's sdist.
pub struct Contract {
    /// In the contract's order (it orders `missing`).
    pub tables: Vec<(String, TableSpec)>,
    /// The `resim` tables.
    pub resim: BTreeMap<String, TableSpec>,
    /// `tables.json` as read.
    pub raw: Value,
    /// `manifest.schema.json` as read.
    pub manifest_schema: Value,
}

impl Contract {
    /// The table `name` (panics if the contract has none).
    pub fn table(&self, name: &str) -> &TableSpec {
        self.tables
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t)
            .unwrap_or_else(|| panic!("no table {name} in the contract"))
    }
}

fn spec(v: &Value) -> TableSpec {
    TableSpec {
        core: v["core"].as_bool().unwrap_or(false),
        columns: v["columns"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| ColSpec {
                name: c["name"].as_str().unwrap().into(),
                dtype: c["dtype"].as_str().unwrap().into(),
                nullable: c["nullable"].as_bool().unwrap(),
            })
            .collect(),
    }
}

/// The contract of `kinopt` or `tfopt`, version 1.2 (static runs) or 1.3 (1.2 plus the smooth-mode tables, spec §6).
pub fn contract(producer: &str, version: &str) -> Contract {
    let (tables, schema) = match (producer, version) {
        ("kinopt", "1.2") => (
            include_str!("../../contract/kinopt/1.2/tables.json"),
            include_str!("../../contract/kinopt/1.2/manifest.schema.json"),
        ),
        ("tfopt", "1.2") => (
            include_str!("../../contract/tfopt/1.2/tables.json"),
            include_str!("../../contract/tfopt/1.2/manifest.schema.json"),
        ),
        ("kinopt", "1.3") => (
            include_str!("../../contract/kinopt/1.3/tables.json"),
            include_str!("../../contract/kinopt/1.3/manifest.schema.json"),
        ),
        ("tfopt", "1.3") => (
            include_str!("../../contract/tfopt/1.3/tables.json"),
            include_str!("../../contract/tfopt/1.3/manifest.schema.json"),
        ),
        (p, v) => panic!("no contract {v} for {p}"),
    };
    let raw: Value = serde_json::from_str(tables).unwrap();
    let ordered = raw["tables"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), spec(v)))
        .collect();
    let resim = raw["resim"]
        .as_object()
        .map(|m| m.iter().map(|(k, v)| (k.clone(), spec(v))).collect())
        .unwrap_or_default();
    Contract {
        tables: ordered,
        resim,
        manifest_schema: serde_json::from_str(schema).unwrap(),
        raw,
    }
}

fn npy_raw(descr: &str, data: &[u8], shape: &[usize]) -> Vec<u8> {
    let dims = match shape {
        [n] => format!("({n},)"),
        s => format!(
            "({})",
            s.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut h = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {dims}, }}");
    while (10 + h.len() + 1) % 64 != 0 {
        h.push(' ');
    }
    h.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(h.len() as u16).to_le_bytes());
    b.extend_from_slice(h.as_bytes());
    b.extend_from_slice(data);
    b
}

/// A float64 `.npy` (NumPy format 1.0, C order).
pub fn npy(v: &[f64], shape: &[usize]) -> Vec<u8> {
    npy_raw(
        "<f8",
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        shape,
    )
}

/// An int64 `.npy`.
pub fn npy_i64(v: &[i64], shape: &[usize]) -> Vec<u8> {
    npy_raw(
        "<i8",
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
        shape,
    )
}

/// A bool `.npy`.
pub fn npy_bool(v: &[bool], shape: &[usize]) -> Vec<u8> {
    npy_raw(
        "|b1",
        &v.iter().map(|b| *b as u8).collect::<Vec<_>>(),
        shape,
    )
}

/// A zip of `(path, bytes)`, deflated, every entry at the zip epoch.
pub fn zip_files(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    use zip::write::SimpleFileOptions;
    let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let opts = SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated)
        .last_modified_time(zip::DateTime::default());
    for (name, data) in files {
        z.start_file(name.as_str(), opts).unwrap();
        z.write_all(data).unwrap();
    }
    z.finish().unwrap().into_inner()
}

/// NumPy's `savez_compressed`: `<name>.npy` entries.
pub fn npz(arrays: &[(&str, Vec<u8>)]) -> Vec<u8> {
    zip_files(
        &arrays
            .iter()
            .map(|(n, b)| (format!("{n}.npy"), b.clone()))
            .collect::<Vec<_>>(),
    )
}
