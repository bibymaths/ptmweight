// The invented fixtures of gate A5 (as gates/a5_bundle.py), as runs of the wasm module and of the native CLI: the
// files under data/ and the run's config.toml.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";

export const ROOT = fileURLToPath(new URL("../../../../", import.meta.url));
export const FIXTURES = join(ROOT, "crates/ptmweight-core/tests/fixtures");
export const PKG = join(ROOT, "target/wasm-pkg");
export const CREATED = "2026-12-28T00:00:00Z";

const TFOPT = readFileSync(join(FIXTURES, "tfopt/example_files/config.toml"), "utf8").replace(
  "n_starts = 4",
  "n_starts = 16",
);
if (!TFOPT.includes("n_starts = 16")) throw new Error("the tfopt fixture config changed");

export const CASES = [
  {
    tool: "kinopt",
    name: "kinopt fixture files",
    data: join(FIXTURES, "kinopt/files"),
    config: '[kinopt]\ntime_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 16\n',
  },
  { tool: "tfopt", name: "tfopt fixture files", data: join(FIXTURES, "tfopt/example_files/data"), config: TFOPT },
];

/** Every file under `dir` as [name, bytes], the name relative to `dir` with `/`, prefixed by `prefix`. */
export function tree(dir, prefix = "") {
  const out = [];
  const walk = (d) => {
    for (const n of readdirSync(d).sort()) {
      const p = join(d, n);
      if (statSync(p).isDirectory()) walk(p);
      else out.push([prefix + relative(dir, p).split(sep).join("/"), new Uint8Array(readFileSync(p))]);
    }
  };
  walk(dir);
  return out;
}

export function wasmBytes() {
  return readFileSync(join(PKG, "ptmweight_wasm_bg.wasm"));
}

export const GLUE = new URL("file://" + join(PKG, "ptmweight_wasm.js")).href;
