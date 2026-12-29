// The wasm module through worker-pool.js in Node (worker_threads): the run does not depend on the number of
// workers or on the order the starts complete in, and errors reach JS with the core's message. Native vs wasm is
// gate A5's gates/a5_wasm.py (Parquet needs pyarrow).
//
// Build (CLAUDE.md wasm build), then:
//   wasm-bindgen --target web --out-dir target/wasm-pkg target/wasm32-unknown-unknown/release/ptmweight_wasm.wasm
//   node --import ./crates/ptmweight-wasm/tests/node/fixed-clock.mjs --test crates/ptmweight-wasm/tests/node/
import assert from "node:assert/strict";
import { test } from "node:test";
import { runJob } from "../../js/worker-pool.js";
import { CASES, CREATED, GLUE, tree, wasmBytes } from "./fixtures.mjs";

const wasm = await WebAssembly.compile(wasmBytes());
const run = (c, workers, extra = {}) =>
  runJob({
    tool: c.tool,
    files: tree(c.data, "data/"),
    config: c.config,
    options: { createdUtc: CREATED },
    workers,
    wasm,
    glue: GLUE,
    ...extra,
  });

for (const c of CASES) {
  test(`${c.name}: 1, 2 and 4 workers write the same bytes`, async () => {
    assert.equal(Date.now(), Date.UTC(2026, 11, 28), "run with --import fixed-clock.mjs");
    const events = [];
    const one = await run(c, 1, { onProgress: (e) => events.push(e) });
    assert.equal(one.nStarts, 16);
    assert.ok(one.bundle instanceof Uint8Array && one.bundle.length > 1000);
    assert.ok(one.workbook instanceof Uint8Array && one.workbook.length > 1000);
    const manifest = JSON.parse(one.manifest);
    assert.equal(manifest.created_utc, CREATED);
    assert.equal(manifest.producer.kernel, "simd128");
    assert.deepEqual(one.files.get(`results/results.${c.tool}.zip`), one.bundle);
    // progress: inputs, fit, 16 starts in order of completion, then the writing stages
    const stages = events.filter((e) => e.type === "stage").map((e) => e.stage);
    assert.deepEqual(stages.slice(0, 2), ["inputs", "fit"]);
    assert.ok(stages.includes("results") && stages.includes("bundle"));
    assert.deepEqual(
      events.filter((e) => e.type === "start").map((e) => e.done),
      Array.from({ length: 16 }, (_, i) => i + 1),
    );
    for (const w of [2, 4]) {
      const r = await run(c, w);
      assert.deepEqual([...r.files.keys()], [...one.files.keys()]);
      for (const [name, bytes] of one.files) assert.deepEqual(r.files.get(name), bytes, `${w} workers: ${name}`);
      assert.equal(r.bestObjective, one.bestObjective);
      assert.equal(r.selectedStart, one.selectedStart);
    }
  });
}

test("errors are JS Errors with the core's message", async () => {
  const c = CASES[0];
  await assert.rejects(run(c, 1, { tool: "nope" }), { message: 'tool must be kinopt or tfopt, got "nope"' });
  await assert.rejects(run(c, 1, { options: { createdUtc: "yesterday" } }), /createdUtc must be YYYY-MM-DDTHH:MM:SSZ/);
  await assert.rejects(run(c, 1, { options: { createdUtc: CREATED, kernel: "avx2" } }), /avx2/);
  await assert.rejects(run(c, 1, { options: { createdUtc: CREATED, colour: "red" } }), /unknown field `colour`/);
  const files = tree(c.data, "data/").filter(([n]) => n !== "data/input1.csv");
  await assert.rejects(run(c, 2, { files }), /input1/);
  await assert.rejects(run(c, 1, { config: "[kinopt\n" }), /config\.toml/);
  await assert.rejects(run(c, 0), /workers must be a positive integer/);
});
