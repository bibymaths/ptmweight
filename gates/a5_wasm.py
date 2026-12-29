"""Gate A5, native vs wasm part (ACCEPTANCE.md: "the same config gives bit-identical results and bundle tables ...
and native vs wasm (Node) on the fixtures").

Each fixture (crates/ptmweight-wasm/tests/node/fixtures.mjs: the fixtures of gates/a5_bundle.py, 16 starts, as a
config.toml with its files under data/) runs
  - natively: `ptmweight <tool> run config.toml` (release CLI, rayon over every core), and
  - in wasm: crates/ptmweight-wasm/js/worker-pool.js in Node with 1, 2 and 4 workers (worker_threads), the module
    built with simd128,
both at PTMWEIGHT_CREATED_UTC / createdUtc = 2026-12-28T00:00:00Z. Every table (Parquet) and array (.npy) of the
bundles must be equal value for value, bit for bit (floats compared as their 64-bit patterns, nulls in the same
places; gates/a5_bundle.py's comparison), except the measured `runtime_s` columns (wall time natively; NaN in wasm,
which has no clock). The two runs must also write the same set of files, and the wasm bundle must pass the Python
tool's own `check_bundle`.

The native kernel is AVX2 (auto) and the wasm one simd128 (auto): they give the same bits by gate A4.

    .ref-env/bin/python -I gates/a5_wasm.py
"""
import json
import os
import platform
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))
from a5_bundle import MEASURED, contents  # noqa: E402  (the same comparison as the threads part)

CREATED = "2026-12-28T00:00:00Z"
WORKERS = (1, 2, 4)
NODE_DIR = ROOT / "crates/ptmweight-wasm/tests/node"


def run(cmd, **kw):
    subprocess.run(cmd, cwd=ROOT, check=True, **kw)


def build():
    env = dict(os.environ, RUSTFLAGS="-C target-feature=+simd128")
    run(["cargo", "build", "-q", "--release", "-p", "ptmweight-wasm", "--target", "wasm32-unknown-unknown"],
        env=env)
    run(["wasm-bindgen", "--target", "web", "--out-dir", "target/wasm-pkg",
         "target/wasm32-unknown-unknown/release/ptmweight_wasm.wasm"])
    run(["cargo", "build", "-q", "--release", "-p", "ptmweight-cli"])


def cases():
    """The fixtures as the Node side defines them: tool, name, data folder, config text."""
    js = ("import { CASES } from './fixtures.mjs';"
          "console.log(JSON.stringify(CASES));")
    out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=NODE_DIR, check=True,
                         capture_output=True, text=True).stdout
    return json.loads(out)


def files(d):
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


def check(path, tool):
    if tool == "kinopt":
        from kinopt.bundle.contract import check_bundle
    else:
        from tfopt.bundle.contract import check_bundle
    r = check_bundle(path)
    return bool(r.ok), list(r.errors)


def kernel(zpath):
    z = zipfile.ZipFile(zpath)
    name = min((n for n in z.namelist() if n.endswith("/manifest.json")), key=len)
    return json.loads(z.read(name))["producer"].get("kernel")


def cpu():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main():
    build()
    node = subprocess.run(["node", "--version"], check=True, capture_output=True, text=True).stdout.strip()
    results, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, c in enumerate(cases()):
            tool = c["tool"]
            nat = tmp / f"native_{i}"
            (nat / "data").mkdir(parents=True)
            src = Path(c["data"])
            for rel in files(src):
                (nat / "data" / rel).parent.mkdir(parents=True, exist_ok=True)
                (nat / "data" / rel).write_bytes((src / rel).read_bytes())
            (nat / "config.toml").write_text(c["config"])
            run([str(ROOT / "target/release/ptmweight"), tool, "run", str(nat / "config.toml")],
                env=dict(os.environ, PTMWEIGHT_CREATED_UTC=CREATED), stdout=subprocess.DEVNULL)
            native_files = files(nat / "results")
            base = contents(nat / "results" / f"results.{tool}.zip")
            kernels = {"native": kernel(nat / "results" / f"results.{tool}.zip")}
            diffs, checked = [], []
            for w in WORKERS:
                out = tmp / f"wasm_{i}_{w}"
                run(["node", str(NODE_DIR / "run_job.mjs"), str(i), str(w), str(out)], stdout=subprocess.DEVNULL)
                wasm_files = files(out / "results")
                if wasm_files != native_files:
                    diffs.append(f"{w} workers: other files {sorted(set(wasm_files) ^ set(native_files))}")
                zpath = out / "results" / f"results.{tool}.zip"
                got = contents(zpath)
                if set(got) != set(base):
                    diffs.append(f"{w} workers: other tables {sorted(set(got) ^ set(base))}")
                for path in sorted(set(got) & set(base)):
                    if got[path] != base[path]:
                        diffs.append(f"{w} workers: {path} differs")
                kernels[f"wasm {w}"] = kernel(zpath)
                good, errors = check(zpath, tool)
                checked.append({"workers": w, "check_bundle_ok": good, "errors": errors})
                if not good:
                    diffs.append(f"{w} workers: check_bundle: {errors[:3]}")
            good = not diffs
            ok = ok and good
            results.append({"case": c["name"], "workers": list(WORKERS), "tables_compared": len(base),
                            "files_compared": len(native_files), "kernels": kernels, "check_bundle": checked, "pass": good,
                            "differences": diffs})
            print(f"{c['name']:22} {len(base)} tables/arrays, {len(native_files)} files, native vs wasm "
                  f"{'/'.join(map(str, WORKERS))} workers: {'equal' if good else diffs[:3]}", file=sys.stderr)
    out = {"gate": "A5", "part": "bundle tables, native vs wasm (Node)", "status": "pass" if ok else "fail",
           "command": ".ref-env/bin/python -I gates/a5_wasm.py", "created_utc": CREATED,
           "excluded_columns": sorted(MEASURED),
           "native": "release CLI `ptmweight <tool> run`, kernel auto (avx2), rayon over every core",
           "wasm": "wasm32-unknown-unknown, RUSTFLAGS=-C target-feature=+simd128, kernel auto (simd128), "
                   "wasm-bindgen --target web, js/worker-pool.js on Node worker_threads",
           "kernels": "avx2 (native) vs simd128 (wasm): bit-identical by gate A4 (spec §7)",
           "node": node, "hardware": f"{cpu()}, {os.cpu_count()} logical CPUs", "results": results}
    (ROOT / "gates/results/a5_wasm.json").write_text(json.dumps(out, indent=1))
    print(out["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
