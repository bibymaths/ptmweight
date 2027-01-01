# WebAssembly

`crates/ptmweight-wasm` runs ptmweight in a browser or in Node, with no file system and no network. It takes the
input bytes (xlsx, csv, parquet, toml) and returns the bundle and workbook bytes. `js/worker-pool.js` spreads a
static run's starts over a pool of Web Workers (Node: `worker_threads`). The thread that calls `runJob` only hands
out jobs; it never fits.

## Build

```sh
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release -p ptmweight-wasm --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir target/wasm-pkg \
  target/wasm32-unknown-unknown/release/ptmweight_wasm.wasm
cp crates/ptmweight-wasm/js/worker-pool.js target/wasm-pkg/
```

## Run

```js
import { runJob } from "./worker-pool.js";

const out = await runJob({
  tool: "kinopt",                        // or "tfopt"
  files: { "data/input1.csv": bytes },   // name relative to the run's folder -> Uint8Array
  config: configToml,                    // the tool's config.toml text; null: the files are a study folder
  options: { createdUtc, kernel, png },  // createdUtc defaults to now (seconds, UTC)
  workers: 4,
  wasm,                                  // WebAssembly.Module, or the bytes of ptmweight_wasm_bg.wasm
  onProgress: (e) => {},                 // {type: "stage", stage, message} | {type: "start", done, total}
});
// out: {bundle, workbook, manifest, files: Map(name -> Uint8Array),
//       bestObjective, selectedStart, success, accepted, nStarts}
```

Every worker prepares the same job from the same bytes. Each start runs in one worker, and the results are
collected in start order, so the order in which starts finish changes nothing. The simd128 kernel gives the same
bits as the native kernels and the scalar reference (gate A4). Every table and array of a bundle written through
the worker pool is bit-identical to the native command line's, for any number of workers (gate A5).
