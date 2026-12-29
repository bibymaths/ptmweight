//! A table read as pandas reads it for KinOpt: `pd.read_parquet`, or `pd.read_csv` with its default NA strings.
use std::path::Path;

use arrow_array::cast::AsArray;
use arrow_array::types::{
    Float32Type, Float64Type, Int16Type, Int32Type, Int64Type, Int8Type, UInt16Type, UInt32Type,
    UInt64Type, UInt8Type,
};
use arrow_array::Array;
use arrow_schema::DataType;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

use super::ids::read_csv_records;
use super::text::Cell;

/// Columns of cells, in file order.
#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub columns: Vec<String>,
    pub data: Vec<Vec<Cell>>,
}

impl Frame {
    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.data.first().map_or(0, Vec::len)
    }

    pub fn has(&self, name: &str) -> bool {
        self.columns.iter().any(|c| c == name)
    }

    /// The column `name` (the first of that name).
    pub fn col(&self, name: &str) -> &[Cell] {
        let i = self
            .columns
            .iter()
            .position(|c| c == name)
            .expect("column checked by the caller");
        &self.data[i]
    }
}

fn cells(a: &dyn Array) -> Result<Vec<Cell>, String> {
    let n = a.len();
    let mut out = Vec::with_capacity(n);
    macro_rules! prim {
        ($t:ty, $f:expr) => {{
            let p = a.as_primitive::<$t>();
            for i in 0..n {
                out.push(if p.is_null(i) {
                    Cell::Empty
                } else {
                    $f(p.value(i))
                });
            }
        }};
    }
    match a.data_type() {
        DataType::Utf8 => {
            let s = a.as_string::<i32>();
            for i in 0..n {
                out.push(if s.is_null(i) {
                    Cell::Empty
                } else {
                    Cell::Str(s.value(i).into())
                });
            }
        }
        DataType::LargeUtf8 => {
            let s = a.as_string::<i64>();
            for i in 0..n {
                out.push(if s.is_null(i) {
                    Cell::Empty
                } else {
                    Cell::Str(s.value(i).into())
                });
            }
        }
        DataType::Utf8View => {
            let s = a.as_string_view();
            for i in 0..n {
                out.push(if s.is_null(i) {
                    Cell::Empty
                } else {
                    Cell::Str(s.value(i).into())
                });
            }
        }
        DataType::Boolean => {
            let b = a.as_boolean();
            for i in 0..n {
                out.push(if b.is_null(i) {
                    Cell::Empty
                } else {
                    Cell::Bool(b.value(i))
                });
            }
        }
        DataType::Int8 => prim!(Int8Type, |v| Cell::Int(i64::from(v))),
        DataType::Int16 => prim!(Int16Type, |v| Cell::Int(i64::from(v))),
        DataType::Int32 => prim!(Int32Type, |v| Cell::Int(i64::from(v))),
        DataType::Int64 => prim!(Int64Type, Cell::Int),
        DataType::UInt8 => prim!(UInt8Type, |v| Cell::Int(i64::from(v))),
        DataType::UInt16 => prim!(UInt16Type, |v| Cell::Int(i64::from(v))),
        DataType::UInt32 => prim!(UInt32Type, |v| Cell::Int(i64::from(v))),
        DataType::UInt64 => prim!(UInt64Type, |v: u64| Cell::Float(v as f64)),
        DataType::Float32 => prim!(Float32Type, |v: f32| Cell::Float(f64::from(v))),
        DataType::Float64 => prim!(Float64Type, |v: f64| if v.is_nan() {
            Cell::Empty
        } else {
            Cell::Float(v)
        }),
        DataType::Null => out.resize(n, Cell::Empty),
        other => return Err(format!("column type {other} is not read")),
    }
    Ok(out)
}

/// `pd.read_parquet(path)`.
pub fn read_parquet(path: &Path) -> Result<Frame, String> {
    let file = bytes::Bytes::from(crate::vfs::read(path).map_err(|e| e.to_string())?);
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(|e| e.to_string())?;
    let schema = builder.schema().clone();
    let reader = builder.build().map_err(|e| e.to_string())?;
    let mut frame = Frame {
        columns: schema.fields().iter().map(|f| f.name().clone()).collect(),
        data: vec![Vec::new(); schema.fields().len()],
    };
    for batch in reader {
        let batch = batch.map_err(|e| e.to_string())?;
        for (i, col) in batch.columns().iter().enumerate() {
            let name = &frame.columns[i];
            frame.data[i].extend(cells(col.as_ref()).map_err(|e| format!("{name}: {e}"))?);
        }
    }
    Ok(frame)
}

/// `pd.read_csv(path)`: text cells, pandas' NA strings as empty.
pub fn read_csv_frame(path: &Path) -> Result<Frame, String> {
    let mut records = read_csv_records(path)?;
    if records.is_empty() {
        return Err("No columns to parse from file".into());
    }
    let columns = records.remove(0);
    let mut data = vec![Vec::with_capacity(records.len()); columns.len()];
    for r in &records {
        for (j, col) in data.iter_mut().enumerate() {
            col.push(r.get(j).map_or(Cell::Empty, |s| Cell::from_str_na(s)));
        }
    }
    Ok(Frame { columns, data })
}

/// Whether pandas reads a CSV column as text: not every value a number or a boolean.
pub fn csv_text_column(col: &[Cell]) -> bool {
    let values: Vec<&String> = col
        .iter()
        .filter_map(|c| if let Cell::Str(s) = c { Some(s) } else { None })
        .collect();
    if values.is_empty() {
        return false;
    }
    let numeric = values
        .iter()
        .all(|s| super::text::py_parse_float(s).is_some());
    let boolean = values.iter().all(|s| {
        matches!(
            s.as_str(),
            "True" | "False" | "TRUE" | "FALSE" | "true" | "false"
        )
    });
    !(numeric || boolean)
}
