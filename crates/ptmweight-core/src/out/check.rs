//! The bundle check of `kinopt.bundle.contract.check_bundle` (KinOpt 0.14.0) and
//! `tfopt.bundle.contract.check_bundle` (TFOpt 0.4.0) against the copied contract 1.2: the manifest against its
//! JSON Schema (the subset the contract uses), every listed file's sha256 and size, no unlisted files, every table
//! against `tables.json`, the contract's tables present (or, TFOpt, listed in `missing`), the copied inputs.
//! The producer is read from the manifest (`producer.kinopt_version` / `tfopt_version`).
use std::io::Read;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::inputs::kinopt::text::py_json_repr;
use crate::out::table::{contract, TableSpec};

/// The result of `check_bundle`.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleCheck {
    /// The bundle passed: no error.
    pub ok: bool,
    /// `kinopt` or `tfopt`, once the manifest names it.
    pub tool: Option<&'static str>,
    /// What fails the check.
    pub errors: Vec<String>,
    /// What the check notes without failing.
    pub warnings: Vec<String>,
}

fn fail(e: impl Into<String>) -> BundleCheck {
    BundleCheck {
        ok: false,
        tool: None,
        errors: vec![e.into()],
        warnings: Vec::new(),
    }
}

/// The files of a bundle folder or zip by their path below the bundle root.
enum Source {
    Zip {
        archive: zip::ZipArchive<std::fs::File>,
        prefix: String,
        names: Vec<String>,
    },
    Folder {
        root: std::path::PathBuf,
        names: Vec<String>,
    },
}

impl Source {
    fn open(path: &Path) -> Result<Source, String> {
        if path.is_file() {
            if let Ok(archive) = std::fs::File::open(path)
                .map_err(|e| e.to_string())
                .and_then(|f| zip::ZipArchive::new(f).map_err(|e| e.to_string()))
            {
                // zip (central directory) order; then the shortest manifest path (Python's stable
                // `sorted(key=len)`)
                let ordered: Vec<String> = archive
                    .file_names()
                    .filter_map(Result::ok)
                    .map(|n| n.to_string())
                    .filter(|n| !n.ends_with('/'))
                    .collect();
                let mut manifests: Vec<&String> = ordered
                    .iter()
                    .filter(|n| *n == "manifest.json" || n.ends_with("/manifest.json"))
                    .collect();
                manifests.sort_by_key(|n| n.len());
                let Some(m) = manifests.first() else {
                    return Err(
                        "no manifest.json in the zip: not a KinOpt or TFOpt run bundle".into(),
                    );
                };
                let prefix = m[..m.len() - "manifest.json".len()].to_string();
                let mut names: Vec<String> = ordered
                    .iter()
                    .filter(|n| n.starts_with(&prefix))
                    .map(|n| n[prefix.len()..].to_string())
                    .collect();
                names.sort();
                return Ok(Source::Zip {
                    archive,
                    prefix,
                    names,
                });
            }
        }
        if !path.join("manifest.json").exists() {
            return Err(format!(
                "no manifest.json in {}: not a KinOpt or TFOpt run bundle",
                path.display()
            ));
        }
        let mut names = Vec::new();
        let mut stack = vec![path.to_path_buf()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).map_err(|e| e.to_string())? {
                let p = e.map_err(|e| e.to_string())?.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.is_file() {
                    let rel = p.strip_prefix(path).unwrap();
                    let parts: Vec<String> = rel
                        .components()
                        .map(|c| c.as_os_str().to_string_lossy().to_string())
                        .collect();
                    names.push(parts.join("/"));
                }
            }
        }
        names.sort();
        Ok(Source::Folder {
            root: path.to_path_buf(),
            names,
        })
    }

    fn names(&self) -> &[String] {
        match self {
            Source::Zip { names, .. } | Source::Folder { names, .. } => names,
        }
    }

    fn read(&mut self, name: &str) -> Result<Vec<u8>, String> {
        match self {
            Source::Zip {
                archive, prefix, ..
            } => {
                let mut f = archive
                    .by_name(&format!("{prefix}{name}"))
                    .map_err(|e| format!("{name}: {e}"))?;
                let mut b = Vec::new();
                f.read_to_end(&mut b).map_err(|e| e.to_string())?;
                Ok(b)
            }
            Source::Folder { root, .. } => {
                std::fs::read(root.join(name)).map_err(|e| e.to_string())
            }
        }
    }
}

fn hex(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Python's `type(x).__name__` of a JSON value.
fn py_type(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn is_type(v: &Value, name: &str) -> bool {
    match name {
        "integer" => matches!(v, Value::Number(n) if !n.is_f64()),
        "number" => matches!(v, Value::Number(_)),
        "object" => v.is_object(),
        "array" => v.is_array(),
        "string" => v.is_string(),
        "boolean" => v.is_boolean(),
        "null" => v.is_null(),
        _ => false,
    }
}

/// Python's `==` on values read by `json.loads` (1 == 1.0 == True).
fn py_eq(a: &Value, b: &Value) -> bool {
    let num = |v: &Value| match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(*b as i64 as f64),
        _ => None,
    };
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, p)| y.get(k).is_some_and(|q| py_eq(p, q)))
        }
        _ => match (num(a), num(b)) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
    }
}

fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        x => py_json_repr(x),
    }
}

/// `validate_manifest`: the keywords the contract uses (`type`, `required`, `properties`,
/// `additionalProperties` false, `items`, `enum`, `const`, `pattern`, `minimum`, `minItems`, local `$ref`).
pub fn validate_manifest(v: &Value, schema: &Value, root: &Value, path: &str) -> Vec<String> {
    let mut errors = Vec::new();
    if let Some(r) = schema.get("$ref") {
        let r = py_str(r);
        let Some(rest) = r.strip_prefix("#/") else {
            return vec![format!("{path}: unsupported $ref {r}")];
        };
        let mut target = root;
        for part in rest.split('/') {
            target = &target[part];
        }
        return validate_manifest(v, target, root, path);
    }
    if let Some(t) = schema.get("type") {
        let types: Vec<String> = match t {
            Value::Array(a) => a.iter().map(py_str).collect(),
            x => vec![py_str(x)],
        };
        if !types.iter().any(|t| is_type(v, t)) {
            return vec![format!(
                "{path}: expected {}, got {}",
                types.join(" or "),
                py_type(v)
            )];
        }
    }
    if let Some(c) = schema.get("const") {
        if !py_eq(v, c) {
            errors.push(format!("{path}: must be {}", py_json_repr(c)));
        }
    }
    if let Some(Value::Array(e)) = schema.get("enum") {
        if !e.iter().any(|x| py_eq(v, x)) {
            errors.push(format!(
                "{path}: {} is not one of {}",
                py_json_repr(v),
                py_json_repr(&schema["enum"])
            ));
        }
    }
    if let (Some(p), Value::String(s)) = (schema.get("pattern"), v) {
        let p = py_str(p);
        let matched = regex::Regex::new(&p).map(|re| re.is_match(s));
        if matched != Ok(true) {
            errors.push(format!("{path}: {} does not match {p}", py_json_repr(v)));
        }
    }
    if let Some(m) = schema.get("minimum") {
        if let (true, Some(x), Some(lo)) = (is_type(v, "number"), v.as_f64(), m.as_f64()) {
            if x < lo {
                errors.push(format!("{path}: {} < {}", py_json_repr(v), py_json_repr(m)));
            }
        }
    }
    if let Value::Object(o) = v {
        for key in schema
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let key = py_str(key);
            if !o.contains_key(&key) {
                errors.push(format!(
                    "{path}: missing required field {}",
                    py_json_repr(&Value::String(key))
                ));
            }
        }
        let props = schema.get("properties").and_then(Value::as_object);
        for (key, value) in o {
            if let Some(s) = props.and_then(|p| p.get(key)) {
                errors.extend(validate_manifest(value, s, root, &format!("{path}.{key}")));
            } else if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
                errors.push(format!(
                    "{path}: unexpected field {}",
                    py_json_repr(&Value::String(key.clone()))
                ));
            }
        }
    }
    if let Value::Array(a) = v {
        if let Some(n) = schema.get("minItems").and_then(Value::as_f64) {
            if (a.len() as f64) < n {
                errors.push(format!(
                    "{path}: fewer than {} items",
                    py_json_repr(&schema["minItems"])
                ));
            }
        }
        if let Some(items) = schema.get("items") {
            for (i, x) in a.iter().enumerate() {
                errors.extend(validate_manifest(x, items, root, &format!("{path}[{i}]")));
            }
        }
    }
    errors
}

/// pyarrow's name of an Arrow type (`str(field.type)`), for the types a bundle holds.
fn arrow_name(t: &arrow_schema::DataType) -> String {
    use arrow_schema::DataType as D;
    match t {
        D::Utf8 => "string".into(),
        D::LargeUtf8 => "large_string".into(),
        D::Utf8View => "string_view".into(),
        D::Int64 => "int64".into(),
        D::Int32 => "int32".into(),
        D::Int16 => "int16".into(),
        D::Int8 => "int8".into(),
        D::UInt64 => "uint64".into(),
        D::Float64 => "double".into(),
        D::Float32 => "float".into(),
        D::Boolean => "bool".into(),
        D::Null => "null".into(),
        other => other.to_string().to_lowercase(),
    }
}

/// `_check_table`: the contract's columns present, in their dtypes, without nulls where not nullable.
fn check_table(
    label: &str,
    unreadable: &str,
    data: Vec<u8>,
    spec: &TableSpec,
    errors: &mut Vec<String>,
) {
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let read = || -> Result<(arrow_schema::SchemaRef, Vec<arrow_array::RecordBatch>), String> {
        let b = ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(data))
            .map_err(|e| e.to_string())?;
        let schema = b.schema().clone();
        let batches = b
            .build()
            .map_err(|e| e.to_string())?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        Ok((schema, batches))
    };
    let (schema, batches) = match read() {
        Ok(x) => x,
        Err(e) => {
            errors.push(format!("{unreadable}: not a readable Parquet file ({e})"));
            return;
        }
    };
    for col in &spec.columns {
        let Ok(i) = schema.index_of(&col.name) else {
            errors.push(format!("table {label}: column {} is missing", col.name));
            continue;
        };
        let got = arrow_name(schema.field(i).data_type());
        let want = match col.dtype.as_str() {
            "string" => "string",
            "int64" => "int64",
            "float64" => "double",
            "bool" => "bool",
            other => other,
        };
        if got != want {
            errors.push(format!(
                "table {label}: column {} has dtype {got}, contract says {}",
                col.name, col.dtype
            ));
        }
        let nulls: usize = batches.iter().map(|b| b.column(i).null_count()).sum();
        if !col.nullable && nulls > 0 {
            errors.push(format!(
                "table {label}: column {} has nulls but is not nullable",
                col.name
            ));
        }
    }
}

/// Check a run bundle (folder or `.zip`) of KinOpt or TFOpt against contract 1.2 and its manifest.
pub fn check_bundle(path: &Path) -> BundleCheck {
    let mut src = match Source::open(path) {
        Ok(s) => s,
        Err(e) => return fail(e),
    };
    let manifest: Value = match src
        .read("manifest.json")
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| e.to_string()))
    {
        Ok(m) => m,
        Err(e) => return fail(e),
    };
    if !manifest.is_object() {
        return fail("manifest.json is not a JSON object");
    }
    let producer = &manifest["producer"];
    let tool = if producer.get("kinopt_version").is_some() {
        "kinopt"
    } else if producer.get("tfopt_version").is_some() {
        "tfopt"
    } else {
        return fail("manifest.json: producer names neither kinopt_version nor tfopt_version: not a KinOpt or TFOpt run bundle");
    };
    let (mut errors, mut warnings) = (Vec::new(), Vec::new());
    let version = &manifest["bundle_schema"];
    if !matches!(version.as_str(), Some("1.2") | Some("1.3")) {
        let shown = manifest
            .get("bundle_schema")
            .map_or("None".into(), py_json_repr);
        let older = matches!(version.as_str(), Some("1.0") | Some("1.1"));
        errors.push(if older {
            format!(
                "bundle_schema {shown} is not supported by ptmweight (contract 1.2 only; {} checks it)",
                if tool == "kinopt" { "KinOpt 0.14.0" } else { "TFOpt 0.4.0" }
            )
        } else if tool == "kinopt" {
            format!("bundle_schema {shown} is not supported (known: 1.0, 1.1, 1.2)")
        } else {
            format!("bundle_schema {shown} is not supported (expected one of 1.0, 1.1, 1.2)")
        });
    }
    let c = contract(
        tool,
        version.as_str().filter(|v| *v == "1.3").unwrap_or("1.2"),
    );
    errors.extend(validate_manifest(
        &manifest,
        &c.manifest_schema,
        &c.manifest_schema,
        "manifest",
    ));
    let mut listed: Vec<(String, &Value)> = Vec::new();
    if let Some(files) = manifest["files"].as_array() {
        for f in files {
            if let Some(p) = f.get("path") {
                let p = py_str(p);
                match listed.iter_mut().find(|(q, _)| *q == p) {
                    Some(slot) => slot.1 = f,
                    None => listed.push((p, f)),
                }
            }
        }
    }
    listed.sort_by(|a, b| a.0.cmp(&b.0));
    let present: Vec<String> = src
        .names()
        .iter()
        .filter(|n| *n != "manifest.json")
        .cloned()
        .collect();
    for p in &present {
        if !listed.iter().any(|(q, _)| q == p) {
            errors.push(format!("{p}: file is not listed in the manifest"));
        }
    }
    for (p, f) in &listed {
        if !present.contains(p) {
            errors.push(format!("{p}: listed in the manifest but missing"));
            continue;
        }
        let data = match src.read(p) {
            Ok(d) => d,
            Err(e) => {
                errors.push(e);
                continue;
            }
        };
        if Some(hex(&data).as_str()) != f.get("sha256").and_then(Value::as_str) {
            errors.push(format!(
                "{p}: sha256 does not match the manifest (file changed)"
            ));
        }
        if !f
            .get("bytes")
            .is_some_and(|b| py_eq(b, &Value::from(data.len() as u64)))
        {
            errors.push(format!(
                "{p}: size {} bytes, manifest says {}",
                data.len(),
                f.get("bytes").map_or("None".into(), py_json_repr)
            ));
        }
        let kind = f.get("kind").and_then(Value::as_str);
        let table = f.get("table");
        let checked = match tool {
            "kinopt" => kind == Some("table"),
            _ => matches!(kind, Some("table") | Some("resim")) && p.ends_with(".parquet"),
        };
        if checked {
            let name = table.map(py_str);
            let spec = name.as_ref().and_then(|n| {
                if kind == Some("resim") {
                    c.resim.get(n)
                } else {
                    c.tables.iter().find(|(t, _)| t == n).map(|(_, s)| s)
                }
            });
            match spec {
                None => warnings.push(format!(
                    "{p}: table {} is not in the contract (allowed, not checked)",
                    table.map_or("None".into(), py_json_repr)
                )),
                Some(spec) => {
                    let name = name.unwrap();
                    let unreadable = if tool == "kinopt" {
                        format!("tables/{name}")
                    } else {
                        name.clone()
                    };
                    check_table(&name, &unreadable, data, spec, &mut errors);
                }
            }
        }
    }
    let declared: Vec<String> = manifest["missing"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|m| m.get("item").map(py_str))
        .collect();
    for (name, spec) in &c.tables {
        let is_listed = listed.iter().any(|(_, f)| {
            f.get("table").map(py_str).as_deref() == Some(name.as_str())
                && (tool == "kinopt" || f.get("kind").and_then(Value::as_str) == Some("table"))
        });
        if is_listed {
            continue;
        }
        let item = format!("table {name}");
        if spec.core {
            if tool == "tfopt" || !declared.contains(&item) {
                errors.push(format!("core table {name} is missing"));
            }
        } else if tool == "tfopt" && !declared.contains(&item) {
            errors.push(format!(
                "table {name} is absent and not listed in manifest.missing"
            ));
        }
    }
    let keys: &[&str] = if tool == "kinopt" {
        &["inputs"]
    } else {
        &["inputs", "source_inputs"]
    };
    for key in keys {
        for item in manifest[*key].as_array().into_iter().flatten() {
            if !item.is_object() {
                continue;
            }
            let name = item.get("name").map_or("None".into(), py_str);
            let copied = item.get("copied").is_some_and(|c| {
                !matches!(c, Value::Null | Value::Bool(false))
                    && !(c.is_number() && c.as_f64() == Some(0.0))
                    && !(c.is_string() && c.as_str() == Some(""))
            });
            if copied {
                let p = item
                    .get("path")
                    .map(py_str)
                    .unwrap_or_else(|| "None".into());
                if !present.contains(&p) {
                    errors.push(format!("input {name}: copy {p} is missing"));
                } else if src.read(&p).ok().map(|d| hex(&d))
                    != item
                        .get("sha256")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                {
                    errors.push(format!("input {name}: copy does not match its sha256"));
                }
            } else {
                warnings.push(format!("input {name} is referenced by sha256, not copied"));
            }
        }
    }
    BundleCheck {
        ok: errors.is_empty(),
        tool: Some(tool),
        errors,
        warnings,
    }
}
