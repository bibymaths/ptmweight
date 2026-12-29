// worker-pool.js: run a ptmweight static run in N workers (docs/spec.md §9). No dependencies.
//
// The same file is the pool and the worker: browsers load it as a module Worker, Node as a worker_threads Worker.
// The thread that calls runJob only compiles the module and hands out jobs; it never fits. Every worker prepares
// the same job from the same bytes; each start runs in one worker; the results are collected in start order and
// one worker finishes the run. The order the starts complete in changes nothing.
//
//   import { runJob } from "./worker-pool.js";
//   const out = await runJob({
//     tool: "kinopt",                        // or "tfopt"
//     files: { "data/input1.csv": bytes },   // name relative to the run's folder -> Uint8Array (object, Map or pairs)
//     config: configToml,                    // the tool's config.toml text; null: the files are a study folder
//     options: { createdUtc, kernel, png },  // createdUtc defaults to now (seconds, UTC)
//     workers: 4,
//     wasm,                                  // WebAssembly.Module, or the bytes of ptmweight_wasm_bg.wasm
//     glue,                                  // URL of ptmweight_wasm.js (wasm-bindgen --target web); default: beside this file
//     onProgress: (e) => {},                 // {type: "stage", stage, message} | {type: "start", done, total}
//   });
//   // out: {bundle, workbook, manifest, files: Map(name -> Uint8Array), bestObjective, selectedStart, success,
//   //       accepted, nStarts}
//
// Build: RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p ptmweight-wasm --target wasm32-unknown-unknown
//        wasm-bindgen --target web --out-dir target/wasm-pkg target/wasm32-unknown-unknown/release/ptmweight_wasm.wasm

const WORKER_NAME = "ptmweight-pool-worker";
const IS_NODE = typeof process !== "undefined" && process.versions != null && process.versions.node != null;

// ---------------------------------------------------------------------------------------------------- worker side

function serveWorker(post, listen) {
  let wasm = null;
  let job = null;
  listen(async (msg) => {
    try {
      if (msg.cmd === "init") {
        wasm = await import(msg.glue);
        wasm.initSync({ module: msg.module });
        const files = new wasm.Files();
        for (const [name, bytes] of msg.files) files.add(name, bytes);
        const progress = msg.report ? (event) => post({ type: "progress", event }) : undefined;
        job = wasm.prepare(msg.tool, files, msg.config, msg.options, progress);
        const fit = msg.report ? wasm.stageEvent("fit") : undefined;
        post({ type: "ready", nStarts: job.nStarts, fit });
      } else if (msg.cmd === "start") {
        const bytes = job.runStart(msg.i);
        post({ type: "result", i: msg.i, bytes }, [bytes.buffer]);
      } else if (msg.cmd === "finish") {
        for (const bytes of msg.results) job.addResult(bytes);
        const f = job.finish((event) => post({ type: "progress", event }));
        const files = f.fileNames.map((n) => [n, f.file(n)]);
        const out = {
          bundle: f.bundle,
          workbook: f.workbook,
          manifest: f.manifest,
          files,
          bestObjective: f.bestObjective,
          selectedStart: f.selectedStart,
          success: f.success,
          accepted: f.accepted,
        };
        f.free();
        post({ type: "finished", out });
      }
    } catch (e) {
      post({ type: "error", message: e && e.message !== undefined ? e.message : String(e) });
    }
  });
}

if (IS_NODE) {
  const wt = await import("node:worker_threads");
  if (!wt.isMainThread && wt.workerData && wt.workerData.name === WORKER_NAME) {
    serveWorker(
      (m, transfer) => wt.parentPort.postMessage(m, transfer),
      (fn) => wt.parentPort.on("message", fn),
    );
  }
} else if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope && self.name === WORKER_NAME) {
  serveWorker(
    (m, transfer) => self.postMessage(m, transfer),
    (fn) => self.addEventListener("message", (e) => fn(e.data)),
  );
}

// ------------------------------------------------------------------------------------------------------ pool side

async function spawn() {
  if (IS_NODE) {
    const { Worker } = await import("node:worker_threads");
    const w = new Worker(new URL(import.meta.url), { workerData: { name: WORKER_NAME } });
    return {
      send: (m) => w.postMessage(m),
      on: (fn, fail) => {
        w.on("message", fn);
        w.on("error", fail);
      },
      stop: () => w.terminate(),
    };
  }
  const w = new Worker(import.meta.url, { type: "module", name: WORKER_NAME });
  return {
    send: (m) => w.postMessage(m),
    on: (fn, fail) => {
      w.addEventListener("message", (e) => fn(e.data));
      w.addEventListener("error", (e) => fail(new Error(e.message || "worker error")));
    },
    stop: () => w.terminate(),
  };
}

function pairs(files) {
  const it = files instanceof Map || Array.isArray(files) ? files : Object.entries(files);
  return Array.from(it, ([n, b]) => [n, b instanceof Uint8Array ? b : new Uint8Array(b)]);
}

function nowUtc() {
  return new Date().toISOString().slice(0, 19) + "Z";
}

export async function runJob({ tool, files, config = null, options = {}, workers = 1, wasm, glue, onProgress }) {
  if (!Number.isInteger(workers) || workers < 1) throw new Error(`workers must be a positive integer, got ${workers}`);
  const module = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
  const glueUrl = String(glue ?? new URL("./ptmweight_wasm.js", import.meta.url));
  const opts = { ...options, createdUtc: options.createdUtc ?? nowUtc() };
  const progress = onProgress ?? (() => {});
  const list = pairs(files);
  const pool = await Promise.all(Array.from({ length: workers }, spawn));

  return await new Promise((resolve, reject) => {
    let failed = false;
    const fail = (e) => {
      if (failed) return;
      failed = true;
      pool.forEach((w) => w.stop());
      reject(e instanceof Error ? e : new Error(String(e)));
    };
    let ready = 0;
    let nStarts = -1;
    let next = 0;
    let done = 0;
    let results = [];
    const dispatch = (w) => {
      if (next < nStarts) w.send({ cmd: "start", i: next++ });
    };
    pool.forEach((w, k) => {
      w.on((msg) => {
        if (failed) return;
        if (msg.type === "error") return fail(new Error(msg.message));
        if (msg.type === "progress") return progress(msg.event);
        if (msg.type === "ready") {
          if (nStarts >= 0 && msg.nStarts !== nStarts) return fail(new Error("the workers prepared different runs"));
          nStarts = msg.nStarts;
          if (msg.fit) progress(msg.fit);
          if (++ready < pool.length) return;
          results = new Array(nStarts);
          if (nStarts === 0) return pool[0].send({ cmd: "finish", results });
          pool.forEach(dispatch);
        } else if (msg.type === "result") {
          if (results[msg.i] !== undefined) return fail(new Error(`start ${msg.i} came back twice`));
          results[msg.i] = msg.bytes;
          progress({ type: "start", done: ++done, total: nStarts });
          if (done === nStarts) pool[0].send({ cmd: "finish", results });
          else dispatch(w);
        } else if (msg.type === "finished") {
          pool.forEach((p) => p.stop());
          const o = msg.out;
          resolve({ ...o, files: new Map(o.files), nStarts });
        }
      }, fail);
      // only the first worker reports the preparation and the finish
      w.send({ cmd: "init", glue: glueUrl, module, files: list, tool, config, options: opts, report: k === 0 });
    });
  });
}
