"""Gate A5, bundle part (ACCEPTANCE.md: "the same config gives bit-identical results and bundle tables for
threads in {1, 2, all} ... on the fixtures").

Each case runs ptmweight's `kinopt_run` / `tfopt_run` with RAYON_NUM_THREADS = 1, 2 and all logical CPUs and
compares the bundles: every table (Parquet) and array (.npy) must be equal value for value, bit for bit (floats
compared as their 64-bit patterns, nulls in the same places), except the measured `runtime_s` columns (wall time
is a measurement, not a result). The native-vs-wasm part of A5 waits for the wasm front end (task 10).

    .ref-env/bin/python -I gates/a5_bundle.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
CASES = [
    ("kinopt", "kinopt fixture files", ROOT / "crates/ptmweight-core/tests/fixtures/kinopt/files",
     'time_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 16\n'),
    ("tfopt", "tfopt fixture files", ROOT / "crates/ptmweight-core/tests/fixtures/tfopt/example_files/data",
     'input1 = "input1.csv"\ninput3 = "input3.csv"\nnetwork = "network"\ntime_unit = "min"\n'
     'value_type = "linear_fc"\nn_starts = 16\n'),
    # smooth mode, contract 1.3: the front, its CV choice and bands go through rayon too
    ("kinopt", "kinopt smooth fixture (1.3)", ROOT / "crates/ptmweight-core/tests/fixtures/kinopt/smooth_files",
     'time_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 8\nweight_time_mode = "smooth"\n'),
    ("tfopt", "tfopt smooth fixture (1.3)", ROOT / "crates/ptmweight-core/tests/fixtures/tfopt/smooth_files",
     'input1 = "input1.csv"\ninput3 = "input3.csv"\nnetwork = "network"\ntime_unit = "min"\n'
     'value_type = "linear_fc"\nn_starts = 8\nweight_time_mode = "smooth"\n'),
]
MEASURED = {"runtime_s"}


def contents(zpath):
    """{path: list of (column, kind, values)} for the tables and arrays of a bundle."""
    z = zipfile.ZipFile(zpath)
    out = {}
    for n in z.namelist():
        rel = n.split("/", 1)[1]
        data = z.read(n)
        if rel.endswith(".parquet"):
            t = pq.read_table(io.BytesIO(data))
            cols = []
            for name in t.column_names:
                if name in MEASURED:
                    continue
                a = t.column(name).to_numpy(zero_copy_only=False)
                if a.dtype.kind == "f":
                    cols.append((name, "f", a.astype(np.float64).view(np.uint64).tolist(),
                                 t.column(name).is_null().to_pylist()))
                else:
                    cols.append((name, str(a.dtype), [repr(x) for x in a.tolist()], None))
            out[rel] = cols
        elif rel.endswith(".npy"):
            a = np.load(io.BytesIO(data))
            out[rel] = [("", str(a.dtype), a.shape, a.view(np.uint64).tolist() if a.dtype == np.float64
                         else a.tolist())]
    return out


def main():
    for ex in ("kinopt_run", "tfopt_run"):
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", ex], cwd=ROOT,
                       check=True)
    n_all = os.cpu_count()
    results, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tool, case, src, toml in CASES:
            cfg = tmp / f"{tool}.toml"
            cfg.write_text(toml)
            runs = {}
            for threads in (1, 2, n_all):
                run = tmp / f"{tool}_{threads}"
                env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
                subprocess.run([str(ROOT / f"target/release/examples/{tool}_run"), str(src), str(run), str(cfg)],
                               check=True, env=env)
                runs[threads] = contents(run / f"{run.name}.{tool}.zip")
            base = runs[1]
            diffs = []
            for threads, c in runs.items():
                if set(c) != set(base):
                    diffs.append(f"{threads} threads: other files {sorted(set(c) ^ set(base))}")
                for path in sorted(set(c) & set(base)):
                    if c[path] != base[path]:
                        diffs.append(f"{threads} threads: {path} differs")
            good = not diffs
            ok = ok and good
            results.append({"case": case, "threads": [1, 2, n_all], "files_compared": len(base),
                            "pass": good, "differences": diffs})
            print(f"{case:30} {len(base)} tables/arrays, threads 1/2/{n_all}: {'equal' if good else diffs[:3]}",
                  file=sys.stderr)
    out = {"gate": "A5", "part": "bundle tables, threads", "status": "pass" if ok else "fail",
           "command": ".ref-env/bin/python -I gates/a5_bundle.py", "excluded_columns": sorted(MEASURED),
           "hardware": "Intel Xeon E5-2687W v4, 48 logical CPUs", "results": results}
    (ROOT / "gates/results/a5_bundle.json").write_text(json.dumps(out, indent=1))
    print(out["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
