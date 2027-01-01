//! PyO3 bindings of the static mode (docs/spec.md §9): `ptmweight.KinOpt` / `ptmweight.TFOpt` (python/ptmweight)
//! plan a run with `run::kinopt_plan` / `run::tfopt_plan`, fit it with `run::fit_kinopt` / `run::fit_tfopt` and
//! write it with `KinoptRun::write` / `TfoptRun::write`: the CLI's entry points, so there is one way to run.
//!
//! The fit runs on a worker thread with the GIL released; the calling thread waits in short slices and checks
//! for signals between them, so Ctrl-C (or an exception in the progress callback) raises at once. The worker
//! cannot be stopped inside a start: it finishes the fit in the background and its result is dropped.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use numpy::PyArray1;
use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::table::{Col, Table};
use ptmweight_core::out::WriteOptions;
use ptmweight_core::progress::{ProgressEvent, Stage};
use ptmweight_core::run::{self, KinoptRun, Plan, RunError, TfoptRun};
use ptmweight_core::warning::Warning;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use toml::Value;

/// The code of the Warnings of `run`'s overrides (the CLI's are `cli_override`).
const OVERRIDE: &str = "api_override";
/// The sheets a result shows, as (attribute, sheet name).
const SHEETS: [(&str, &str); 5] = [
    ("observed", "Observed"),
    ("estimated", "Estimated"),
    ("residuals", "Residuals"),
    ("alpha", "Alpha Values"),
    ("beta", "Beta Values"),
];
/// How long the calling thread waits for the fit before it checks for signals.
const POLL: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, PartialEq)]
enum Tool {
    Kinopt,
    Tfopt,
}

impl Tool {
    fn parse(s: &str) -> PyResult<Tool> {
        match s {
            "kinopt" => Ok(Tool::Kinopt),
            "tfopt" => Ok(Tool::Tfopt),
            _ => Err(PyValueError::new_err(format!("unknown tool {s:?}"))),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Tool::Kinopt => "kinopt",
            Tool::Tfopt => "tfopt",
        }
    }
}

fn run_error(e: RunError) -> PyErr {
    match e {
        RunError::Input(m) => PyValueError::new_err(m),
        RunError::Failed(m) => PyOSError::new_err(m),
    }
}

/// A planned run: the settings and inputs of a config.toml or a study folder, as `ptmweight <tool> run` reads them.
#[pyclass(frozen, module = "ptmweight._ptmweight")]
struct Planned {
    tool: Tool,
    plan: Plan,
}

#[pyfunction]
#[pyo3(signature = (tool, path, condition=None))]
fn plan(tool: &str, path: PathBuf, condition: Option<String>) -> PyResult<Planned> {
    let tool = Tool::parse(tool)?;
    let plan = match tool {
        Tool::Kinopt => run::kinopt_plan(&path, condition.as_deref()),
        Tool::Tfopt => run::tfopt_plan(&path, condition.as_deref()),
    }
    .map_err(run_error)?;
    Ok(Planned { tool, plan })
}

enum Fitted {
    Kin(KinoptRun),
    Tf(TfoptRun),
}

impl Fitted {
    fn sheets(&self, dir: &Path, created: &str) -> Vec<(String, Table)> {
        match self {
            Fitted::Kin(r) => r.report(dir, created).sheets,
            Fitted::Tf(r) => r.report(dir, created).sheets,
        }
    }
    fn warnings(&self, dir: &Path) -> Vec<Warning> {
        let (inputs, net) = match self {
            Fitted::Kin(r) => (&r.inputs.warnings, r.network(&run::run_name(dir, "kinopt"))),
            Fitted::Tf(r) => (&r.inputs.warnings, r.network(&run::run_name(dir, "tfopt"))),
        };
        let (_, export) = ptmweight_core::out::network::sbml(&net);
        inputs.iter().cloned().chain(export).collect()
    }
    fn sol(&self) -> &ptmweight_core::solve::Solution {
        match self {
            Fitted::Kin(r) => &r.sol,
            Fitted::Tf(r) => &r.sol,
        }
    }
}

fn event_dict<'py>(py: Python<'py>, e: ProgressEvent) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    match e {
        ProgressEvent::Stage(s) => {
            let name = match s {
                Stage::Inputs => "inputs",
                Stage::Fit => "fit",
                Stage::Polish => "polish",
                Stage::Front => "front",
                Stage::Results => "results",
                Stage::Plots => "plots",
                Stage::Exports => "exports",
                Stage::Bundle => "bundle",
            };
            d.set_item("event", "stage")?;
            d.set_item("stage", name)?;
            d.set_item("message", s.as_str())?;
        }
        ProgressEvent::Start { done, total } => {
            d.set_item("event", "start")?;
            d.set_item("done", done)?;
            d.set_item("total", total)?;
        }
        ProgressEvent::FrontPoint { done, total } => {
            d.set_item("event", "front_point")?;
            d.set_item("done", done)?;
            d.set_item("total", total)?;
        }
    }
    Ok(d)
}

#[pymethods]
impl Planned {
    #[getter]
    fn tool(&self) -> &'static str {
        self.tool.name()
    }

    /// The results folder of the plan (where `ptmweight <tool> run` writes).
    #[getter]
    fn results_dir(&self) -> PathBuf {
        self.plan.results_dir.clone()
    }

    #[pyo3(signature = (threads=None, kernel="auto", progress=None, plots=None, bundle=None, png=false))]
    #[allow(clippy::too_many_arguments)]
    fn run(
        &self,
        py: Python<'_>,
        threads: Option<i64>,
        kernel: &str,
        progress: Option<Py<PyAny>>,
        plots: Option<bool>,
        bundle: Option<bool>,
        png: bool,
    ) -> PyResult<RunResult> {
        let kernel = Kernel::parse(kernel).map_err(PyValueError::new_err)?;
        let mut plan = self.plan.clone();
        let mut extra = Vec::new();
        if let Some(n) = threads {
            if n < 1 {
                return Err(PyValueError::new_err(format!(
                    "threads must be a count of at least 1, got {n}; None takes n_jobs of the settings"
                )));
            }
            let by = format!("threads={n}");
            extra.push(run::set_override(
                &mut plan,
                OVERRIDE,
                "n_jobs",
                Value::Integer(n),
                &by,
            ));
        }
        for (key, v) in [("plots", plots), ("bundle", bundle)] {
            if let Some(b) = v {
                let by = format!("{key}={}", if b { "True" } else { "False" });
                extra.push(run::set_override(
                    &mut plan,
                    OVERRIDE,
                    key,
                    Value::Boolean(b),
                    &by,
                ));
            }
        }
        if png && !run::plots_on(&plan) {
            return Err(PyValueError::new_err(
                "png=True draws the figures as PNG too, but the plots are off (plots = false or plots=False)",
            ));
        }
        let n_threads = run::threads(&plan).map_err(PyValueError::new_err)?;
        let fixed = std::env::var(run::CREATED_ENV).ok();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let created = run::created_utc(fixed.as_deref(), now).map_err(PyValueError::new_err)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|e| {
                PyRuntimeError::new_err(format!("cannot start {n_threads} threads: {e}"))
            })?;

        // The fit, on a worker; the callback errors and Ctrl-C stop the wait, not the worker.
        let cancelled = Arc::new(AtomicBool::new(false));
        let callback_error: Arc<Mutex<Option<PyErr>>> = Arc::new(Mutex::new(None));
        let (tx, rx) = mpsc::channel();
        let tool = self.tool;
        {
            let (cancelled, callback_error) = (cancelled.clone(), callback_error.clone());
            std::thread::Builder::new()
                .name("ptmweight-fit".into())
                .spawn(move || {
                    let report = |e: ProgressEvent| {
                        let Some(cb) = progress.as_ref() else { return };
                        if cancelled.load(Ordering::SeqCst) {
                            return;
                        }
                        Python::attach(|py| {
                            if cancelled.load(Ordering::SeqCst) {
                                return;
                            }
                            if let Err(err) =
                                event_dict(py, e).and_then(|d| cb.call1(py, (d,)).map(drop))
                            {
                                cancelled.store(true, Ordering::SeqCst);
                                *callback_error.lock().unwrap() = Some(err);
                            }
                        });
                    };
                    let fitted = pool.install(|| match tool {
                        Tool::Kinopt => {
                            run::fit_kinopt(&plan, kernel, &extra, Some(&report)).map(Fitted::Kin)
                        }
                        Tool::Tfopt => {
                            run::fit_tfopt(&plan, kernel, &extra, Some(&report)).map(Fitted::Tf)
                        }
                    });
                    let _ = tx.send((fitted, plan, created));
                })
                .map_err(|e| PyRuntimeError::new_err(format!("cannot start the fit: {e}")))?;
        }
        let take_error =
            |callback_error: &Mutex<Option<PyErr>>| callback_error.lock().unwrap().take();
        let mut rx = rx;
        let (fitted, plan, created) = loop {
            // the receiver is Send, not Sync: it moves into the GIL-free slice and back
            let (got, back) = py.detach(move || (rx.recv_timeout(POLL), rx));
            rx = back;
            match got {
                Ok(done) => break done,
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(e) = take_error(&callback_error) {
                        return Err(e);
                    }
                    if let Err(e) = py.check_signals() {
                        cancelled.store(true, Ordering::SeqCst);
                        return Err(e);
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(PyRuntimeError::new_err(
                        "the fit stopped without a result (a panic)",
                    ))
                }
            }
        };
        if let Some(e) = take_error(&callback_error) {
            return Err(e);
        }
        let fitted = fitted.map_err(run_error)?;
        let dir = plan.results_dir.clone();
        let (sheets, warnings) = py.detach(|| {
            let mut all = fitted.sheets(&dir, &created);
            let shown: Vec<(String, Table)> = SHEETS
                .iter()
                .map(|(_, name)| *name)
                .chain(["Pareto Front"])
                .filter_map(|name| {
                    let i = all.iter().position(|(n, _)| n == name)?;
                    Some(all.swap_remove(i))
                })
                .collect();
            (shown, fitted.warnings(&dir))
        });
        Ok(RunResult {
            tool,
            fitted,
            plan,
            created,
            png,
            sheets,
            warnings,
            manifest: OnceLock::new(),
        })
    }
}

/// The result of a run (`KinOpt.run`, `TFOpt.run`), static or smooth.
#[pyclass(frozen, module = "ptmweight._ptmweight")]
struct RunResult {
    tool: Tool,
    fitted: Fitted,
    plan: Plan,
    created: String,
    png: bool,
    sheets: Vec<(String, Table)>,
    warnings: Vec<Warning>,
    manifest: OnceLock<String>,
}

fn json_py<'py>(py: Python<'py>, v: &serde_json::Value) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;
    Ok(match v {
        serde_json::Value::Null => py.None().into_bound(py),
        serde_json::Value::Bool(b) => b.into_bound_py_any(py)?,
        serde_json::Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => i.into_bound_py_any(py)?,
            (None, Some(x)) => x.into_bound_py_any(py)?,
            _ => n.to_string().into_bound_py_any(py)?,
        },
        serde_json::Value::String(s) => s.into_bound_py_any(py)?,
        other => other.to_string().into_bound_py_any(py)?,
    })
}

fn object_array<'py>(
    py: Python<'py>,
    items: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    // an empty object array of the right length, then the items (np.array would split sequences)
    let np = py.import("numpy")?;
    let kw = PyDict::new(py);
    kw.set_item("dtype", "object")?;
    let a = np.call_method("empty", (items.len(),), Some(&kw))?;
    for (i, x) in items.into_iter().enumerate() {
        a.set_item(i, x)?;
    }
    Ok(a)
}

/// A column as a NumPy array: float64 (missing = NaN), int64 and bool when complete, otherwise object arrays
/// (str, and None for a missing value).
fn column<'py>(py: Python<'py>, c: &Col) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;
    let opt = |v: Vec<Option<Bound<'py, PyAny>>>| {
        object_array(
            py,
            v.into_iter()
                .map(|x| x.unwrap_or_else(|| py.None().into_bound(py)))
                .collect(),
        )
    };
    Ok(match c {
        Col::F64(v) => {
            PyArray1::from_vec(py, v.iter().map(|x| x.unwrap_or(f64::NAN)).collect()).into_any()
        }
        Col::I64(v) if v.iter().all(Option::is_some) => {
            PyArray1::from_vec(py, v.iter().map(|x| x.unwrap()).collect()).into_any()
        }
        Col::Bool(v) if v.iter().all(Option::is_some) => {
            PyArray1::from_vec(py, v.iter().map(|x| x.unwrap()).collect()).into_any()
        }
        Col::I64(v) => opt(v
            .iter()
            .map(|x| x.map(|i| i.into_bound_py_any(py)).transpose())
            .collect::<PyResult<_>>()?)?,
        Col::Bool(v) => opt(v
            .iter()
            .map(|x| x.map(|b| b.into_bound_py_any(py)).transpose())
            .collect::<PyResult<_>>()?)?,
        Col::Str(v) => opt(v
            .iter()
            .map(|x| x.as_ref().map(|s| s.into_bound_py_any(py)).transpose())
            .collect::<PyResult<_>>()?)?,
        Col::Mixed(v) => object_array(
            py,
            v.iter().map(|x| json_py(py, x)).collect::<PyResult<_>>()?,
        )?,
    })
}

impl RunResult {
    fn sheet<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        if let Some((_, t)) = self.sheets.iter().find(|(n, _)| n == name) {
            for (col, c) in &t.columns {
                d.set_item(col, column(py, c)?)?;
            }
        }
        Ok(d)
    }
}

#[pymethods]
impl RunResult {
    #[getter]
    fn tool(&self) -> &'static str {
        self.tool.name()
    }

    /// The results folder of the plan; `write()` writes there by default.
    #[getter]
    fn results_dir(&self) -> PathBuf {
        self.plan.results_dir.clone()
    }

    /// The run's time (`created_utc` of run_config.json and the manifest).
    #[getter]
    fn created_utc(&self) -> &str {
        &self.created
    }

    /// The Observed sheet: column name to NumPy array, in the Python tool's row order.
    #[getter]
    fn observed<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sheet(py, SHEETS[0].1)
    }

    /// The Estimated sheet.
    #[getter]
    fn estimated<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sheet(py, SHEETS[1].1)
    }

    /// The Residuals sheet.
    #[getter]
    fn residuals<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sheet(py, SHEETS[2].1)
    }

    /// The Alpha Values sheet.
    #[getter]
    fn alpha<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sheet(py, SHEETS[3].1)
    }

    /// The Beta Values sheet.
    #[getter]
    fn beta<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.sheet(py, SHEETS[4].1)
    }

    /// The smooth mode's front (the Pareto Front sheet: column name to NumPy array, one row per point); None for a
    /// static run.
    #[getter]
    fn front(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        if self.sheets.iter().any(|(n, _)| n == "Pareto Front") {
            Ok(self.sheet(py, "Pareto Front")?.into_any().unbind())
        } else {
            Ok(py.None())
        }
    }

    /// The objective of the selected start.
    #[getter]
    fn objective(&self) -> f64 {
        self.fitted.sol().selected().fun
    }

    /// The start id of the selected start.
    #[getter]
    fn selected_start(&self) -> usize {
        self.fitted.sol().selected().start_id
    }

    /// The selected fit converged and is feasible (TFOpt's `result.success`).
    #[getter]
    fn success(&self) -> bool {
        self.fitted.sol().selected().success
    }

    /// The selected fit is accepted (success, constraint residual and the KKT verdict).
    #[getter]
    fn accepted(&self) -> bool {
        self.fitted.sol().selected().accepted
    }

    /// Every change to the input and every override, as `{"code", "message"}` (they are in the manifest too).
    #[getter]
    fn warnings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for w in &self.warnings {
            let d = PyDict::new(py);
            d.set_item("code", w.code)?;
            d.set_item("message", &w.message)?;
            l.append(d)?;
        }
        Ok(l)
    }

    /// The run bundle's manifest for the plan's results folder, as a dict (also with `bundle = false`).
    #[getter]
    fn manifest<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let text = match self.manifest.get() {
            Some(t) => t.clone(),
            None => {
                let dir = &self.plan.results_dir;
                let m = py
                    .detach(|| match &self.fitted {
                        Fitted::Kin(r) => r.manifest(dir, &self.created),
                        Fitted::Tf(r) => r.manifest(dir, &self.created),
                    })
                    .map_err(run_error)?;
                self.manifest.get_or_init(|| m.to_string()).clone()
            }
        };
        py.import("json")?.call_method1("loads", (text,))
    }

    /// Write the results into `results_dir` (default: the plan's), exactly as `ptmweight <tool> run` does.
    #[pyo3(signature = (results_dir=None))]
    fn write(&self, py: Python<'_>, results_dir: Option<PathBuf>) -> PyResult<PathBuf> {
        let dir = match results_dir {
            // `Path.resolve()`, as the plan's paths
            Some(d) => ptmweight_core::inputs::kinopt::resolve(&d),
            None => self.plan.results_dir.clone(),
        };
        let opts = WriteOptions {
            created_utc: &self.created,
            png: self.png,
            progress: None,
        };
        py.detach(|| match &self.fitted {
            Fitted::Kin(r) => r.write(&dir, &opts),
            Fitted::Tf(r) => r.write(&dir, &opts),
        })
        .map_err(run_error)?;
        Ok(dir)
    }

    fn __repr__(&self) -> String {
        format!(
            "<ptmweight {} result: objective {}, start {}, {}>",
            self.tool.name(),
            ptmweight_core::warning::py_gp(self.objective(), 10),
            self.selected_start(),
            self.plan.results_dir.display()
        )
    }
}

#[pymodule]
fn _ptmweight(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(plan, m)?)?;
    m.add_class::<Planned>()?;
    m.add_class::<RunResult>()?;
    Ok(())
}
