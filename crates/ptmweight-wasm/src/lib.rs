//! wasm-bindgen bindings (docs/spec.md §9): the static mode of KinOpt and TFOpt on input bytes, with no file
//! system and no network. The starts run in Web Workers (`js/worker-pool.js`); this module is what each worker runs.
//!
//! ```js
//! const files = new Files();
//! files.add("data/input1.csv", bytes);           // name relative to the run's folder -> bytes
//! const job = prepare("kinopt", files, configToml, { createdUtc: "2026-12-28T00:00:00Z" }, onProgress);
//! const r = job.runStart(i);                      // Uint8Array: start i's outcome, bit for bit
//! job.addResult(r);                               // every start's result, in any order
//! const out = job.finish(onProgress);             // Finished: bundle, workbook, manifest, files
//! ```
//!
//! `configToml` is the tool's config.toml (`null`: the files are a study folder). The settings, `plots` and
//! `bundle` included, come from it only; the options object holds what is not a setting: `createdUtc`
//! (`YYYY-MM-DDTHH:MM:SSZ`, required: the module has no clock), `kernel` (default `auto`) and `png` (default false).
//! Errors are thrown as JS `Error`s with the core's message. Progress events are plain objects:
//! `{type: "stage", stage, message}` and (from the pool) `{type: "start", done, total}`.
use std::cell::RefCell;

use ptmweight_core::job::{self, decode_outcome, encode_outcome, Tool};
use ptmweight_core::kernels::Kernel;
use ptmweight_core::out::WriteOptions;
use ptmweight_core::progress::{ProgressEvent, Stage};
use ptmweight_core::run::valid_created_utc;
use ptmweight_core::solve::StartOutcome;
use serde::Deserialize;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").into()
}

#[wasm_bindgen]
extern "C" {
    /// A JS function taking one progress event.
    #[wasm_bindgen(typescript_type = "(event: any) => void")]
    pub type ProgressFn;
    #[wasm_bindgen(method, js_name = call)]
    fn call1(this: &ProgressFn, ctx: &JsValue, event: JsValue);
}

thread_local! {
    /// The callback of the call in progress (the core's progress receiver is `Sync`; this thread is the only one).
    static CALLBACK: RefCell<Option<ProgressFn>> = const { RefCell::new(None) };
}

fn stage_key(s: Stage) -> &'static str {
    match s {
        Stage::Inputs => "inputs",
        Stage::Fit => "fit",
        Stage::Polish => "polish",
        Stage::Front => "front",
        Stage::Results => "results",
        Stage::Plots => "plots",
        Stage::Exports => "exports",
        Stage::Bundle => "bundle",
    }
}

#[derive(serde::Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
enum Event {
    Stage {
        stage: &'static str,
        message: &'static str,
    },
    Start {
        done: usize,
        total: usize,
    },
    FrontPoint {
        done: usize,
        total: usize,
    },
}

fn event(e: ProgressEvent) -> Event {
    match e {
        ProgressEvent::Stage(s) => Event::Stage {
            stage: stage_key(s),
            message: s.as_str(),
        },
        ProgressEvent::Start { done, total } => Event::Start { done, total },
        ProgressEvent::FrontPoint { done, total } => Event::FrontPoint { done, total },
    }
}

/// The event of a stage the pool runs (`fit`: the starts), in the module's form.
#[wasm_bindgen(js_name = stageEvent)]
pub fn stage_event(stage: &str) -> Result<JsValue, JsError> {
    let s = match stage {
        "fit" => Stage::Fit,
        other => return Err(js_err(format!("not a stage the pool runs: {other:?}"))),
    };
    serde_wasm_bindgen::to_value(&event(ProgressEvent::Stage(s))).map_err(js_err)
}

fn forward(e: ProgressEvent) {
    let ev = event(e);
    CALLBACK.with(|c| {
        if let Some(f) = c.borrow().as_ref() {
            if let Ok(v) = serde_wasm_bindgen::to_value(&ev) {
                f.call1(&JsValue::NULL, v);
            }
        }
    });
}

/// Run `f` with `cb` as the receiver of the core's progress events.
fn with_progress<R>(
    cb: Option<ProgressFn>,
    f: impl FnOnce(Option<ptmweight_core::progress::Progress>) -> R,
) -> R {
    let on = cb.is_some();
    CALLBACK.with(|c| *c.borrow_mut() = cb);
    let r = f(on.then_some(&forward as &(dyn Fn(ProgressEvent) + Sync)));
    CALLBACK.with(|c| *c.borrow_mut() = None);
    r
}

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

/// The input files of a run, by name relative to the run's folder (`data/input1.csv`, `network/edges.parquet`).
#[wasm_bindgen]
#[derive(Default)]
pub struct Files {
    files: Vec<(String, Vec<u8>)>,
}

#[wasm_bindgen]
impl Files {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Files {
        Files::default()
    }

    /// Add a file (the bytes are copied in).
    pub fn add(&mut self, name: String, bytes: Vec<u8>) {
        self.files.push((name, bytes));
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Options {
    created_utc: String,
    #[serde(default)]
    kernel: Option<String>,
    #[serde(default)]
    png: bool,
}

/// A prepared run.
#[wasm_bindgen]
pub struct Job {
    job: job::Job,
    created_utc: String,
    png: bool,
    results: Vec<Option<StartOutcome>>,
}

/// Read the inputs and set up the fit (no start is fitted). `tool` is `kinopt` or `tfopt`.
#[wasm_bindgen]
pub fn prepare(
    tool: &str,
    files: Files,
    config: Option<String>,
    options: JsValue,
    on_progress: Option<ProgressFn>,
) -> Result<Job, JsError> {
    // a panic becomes a JS Error with its message (the worker is then discarded: the pool stops on any error)
    std::panic::set_hook(Box::new(|info| {
        wasm_bindgen::throw_str(&format!("ptmweight panicked: {info}"))
    }));
    let tool = Tool::parse(tool).map_err(js_err)?;
    // through a JSON value: serde-wasm-bindgen reads only a struct's own fields, so an unknown one would pass
    let v: serde_json::Value =
        serde_wasm_bindgen::from_value(options).map_err(|e| js_err(format!("options: {e}")))?;
    let o: Options = serde_json::from_value(v).map_err(|e| js_err(format!("options: {e}")))?;
    if !valid_created_utc(&o.created_utc) {
        return Err(js_err(format!(
            "options.createdUtc must be YYYY-MM-DDTHH:MM:SSZ, got {:?}",
            o.created_utc
        )));
    }
    let kernel = Kernel::parse(o.kernel.as_deref().unwrap_or("auto")).map_err(js_err)?;
    let j = with_progress(on_progress, |p| {
        job::Job::prepare(tool, files.files, config.as_deref(), kernel, p)
    })
    .map_err(js_err)?;
    let n = j.n_starts();
    Ok(Job {
        job: j,
        created_utc: o.created_utc,
        png: o.png,
        results: vec![None; n],
    })
}

#[wasm_bindgen]
impl Job {
    #[wasm_bindgen(getter, js_name = nStarts)]
    pub fn n_starts(&self) -> usize {
        self.job.n_starts()
    }

    /// Fit start `i`; its outcome as bytes (for `addResult`, in this or another worker's job).
    #[wasm_bindgen(js_name = runStart)]
    pub fn run_start(&self, i: usize) -> Result<Vec<u8>, JsError> {
        Ok(encode_outcome(&self.job.run_start(i).map_err(js_err)?))
    }

    /// Hand over one start's result (from `runStart`); any order. Returns the start's index.
    #[wasm_bindgen(js_name = addResult)]
    pub fn add_result(&mut self, bytes: Vec<u8>) -> Result<usize, JsError> {
        let o = decode_outcome(&bytes).map_err(js_err)?;
        let i = o.start_id;
        let n = self.results.len();
        let slot = self
            .results
            .get_mut(i)
            .ok_or_else(|| js_err(format!("a result of start {i}, but the run has {n} starts")))?;
        if slot.is_some() {
            return Err(js_err(format!("start {i}'s result is given twice")));
        }
        *slot = Some(o);
        Ok(i)
    }

    /// Select over every start's result as the native multistart does, and write the results in memory.
    /// The job is used up (its JS object is freed).
    pub fn finish(self, on_progress: Option<ProgressFn>) -> Result<Finished, JsError> {
        let missing: Vec<usize> = (0..self.results.len())
            .filter(|&i| self.results[i].is_none())
            .collect();
        if !missing.is_empty() {
            return Err(js_err(format!("no result yet for starts {missing:?}")));
        }
        let Job {
            job,
            created_utc,
            png,
            results,
        } = self;
        let outcomes: Vec<StartOutcome> = results.into_iter().flatten().collect();
        let f = with_progress(on_progress, |p| {
            let opts = WriteOptions {
                created_utc: &created_utc,
                png,
                progress: p,
            };
            job.finish(outcomes, &opts)
        })
        .map_err(js_err)?;
        Ok(Finished { f })
    }
}

/// What a run wrote.
#[wasm_bindgen]
pub struct Finished {
    f: job::Finished,
}

#[wasm_bindgen]
impl Finished {
    /// `<run>.<tool>.zip` (undefined with `bundle = false`).
    #[wasm_bindgen(getter)]
    pub fn bundle(&self) -> Option<Vec<u8>> {
        self.f.bundle.clone()
    }

    /// The workbook (`out_file`).
    #[wasm_bindgen(getter)]
    pub fn workbook(&self) -> Vec<u8> {
        self.f.workbook.clone()
    }

    /// The bundle's manifest.json (undefined without a bundle).
    #[wasm_bindgen(getter)]
    pub fn manifest(&self) -> Option<String> {
        self.f.manifest.clone()
    }

    /// Every file the run wrote, by its path relative to the run's folder (`results/...`), in path order.
    #[wasm_bindgen(getter, js_name = fileNames)]
    pub fn file_names(&self) -> Vec<String> {
        self.f.files.iter().map(|(n, _)| n.clone()).collect()
    }

    pub fn file(&self, name: &str) -> Option<Vec<u8>> {
        self.f
            .files
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, b)| b.clone())
    }

    #[wasm_bindgen(getter, js_name = bestObjective)]
    pub fn best_objective(&self) -> f64 {
        self.f.outcome.best_objective
    }

    #[wasm_bindgen(getter, js_name = selectedStart)]
    pub fn selected_start(&self) -> usize {
        self.f.outcome.selected_start
    }

    /// The selected fit converged and is feasible (TFOpt's `result.success`).
    #[wasm_bindgen(getter)]
    pub fn success(&self) -> bool {
        self.f.outcome.success
    }

    #[wasm_bindgen(getter)]
    pub fn accepted(&self) -> bool {
        self.f.outcome.accepted
    }
}
