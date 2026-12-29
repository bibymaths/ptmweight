// Gate A5 (native vs wasm) driver: run a fixture of tests/node/fixtures.mjs through the wasm module in a worker
// pool and write every file the run wrote under <out dir> (its paths relative to the run's folder, `results/...`).
//   node crates/ptmweight-wasm/tests/node/run_job.mjs <case index> <workers> <out dir>
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { runJob } from "../../js/worker-pool.js";
import { CASES, CREATED, GLUE, tree, wasmBytes } from "./fixtures.mjs";

const [index, workers, out] = process.argv.slice(2);
const c = CASES[Number(index)];
const r = await runJob({
  tool: c.tool,
  files: tree(c.data, "data/"),
  config: c.config,
  options: { createdUtc: CREATED },
  workers: Number(workers),
  wasm: wasmBytes(),
  glue: GLUE,
});
for (const [name, bytes] of r.files) {
  const p = join(out, name);
  mkdirSync(dirname(p), { recursive: true });
  writeFileSync(p, bytes);
}
console.log(JSON.stringify({ case: c.name, workers: Number(workers), nStarts: r.nStarts, files: r.files.size }));
