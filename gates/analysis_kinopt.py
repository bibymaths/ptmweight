"""Task 7a value check: the analysis tables of ptmweight's KinOpt bundle against KinOpt 0.14.0's own
`analysis_tables`, computed on ptmweight's run (its workbook, run_config.json and the series of its bundle).

For each case: run `kinopt_run`, read the Alpha Values, Beta Values, Observed and Estimated sheets of our workbook as
`kinopt.bundle.build.build_tables` does, the series the fit used from our bundle's `resim/kinase_series.parquet`
(ptmweight writes no `fitted_series.csv`; the parquet holds the same doubles), call
`kinopt.analysis.readout.analysis_tables(RunData(...))`, type each table with the contract (`_typed_table`) and
compare it with our bundle's table: column names and order, row count, strings / ints / bools / nulls exactly,
floats with |a - b| <= 1e-9 * max(|a|, 1e-300) (a = KinOpt's value).

KinOpt is run twice. "stable ties" (the verdict): pandas' one-key `sort_values` uses kind="stable", i.e. ties keep
their input order. NumPy's default quicksort argsort is not stable and its order of ties depends on the CPU (x86-simd-
sort on AVX2/AVX-512, introsort elsewhere), so KinOpt's order of tied rows is not a property of KinOpt (ruling).
"as released" (information): KinOpt unchanged, on this machine.

Information only: our tables against the reference bundle runs/ref/Pinto2023/kinopt (another start was selected).

Run with the reference env:
    .ref-env/bin/python -I gates/analysis_kinopt.py
"""
import io
import json
import math
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "crates/ptmweight-core/tests/fixtures/kinopt/files"
CASES = [
    ("kinopt Pinto2023 defaults", ROOT / "data/Pinto2023", ""),
    ("kinopt Pinto2023 baseline_share", ROOT / "data/Pinto2023", "baseline_share = true\n"),
    ("kinopt fixture files, clip, cauchy", FIXTURE,
     'time_unit = "min"\nvalue_type = "linear_fc"\nprediction_transform = "clip"\nloss_type = "cauchy"\nn_starts = 8\n'),
    ("kinopt fixture files, control_protein", FIXTURE,
     'time_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 8\ncontrol_protein = "Q0ZZS1"\n'),
]
TOL = 1e-9


def kinopt_tables(run_dir, zpath, stable):
    """KinOpt's analysis tables of our run, typed with the contract."""
    import pandas.core.frame as pframe
    import pandas.core.series as pseries
    from kinopt.analysis.readout import RunData, analysis_tables
    from kinopt.bundle.build import _typed_table
    from kinopt.bundle.contract import load_contract
    from kinopt.local.utils.timecols import time_columns

    rc = json.loads((run_dir / "run_config.json").read_text())
    cfg = rc["config"]
    workbook = run_dir / cfg.get("out_file", "kinopt_results.xlsx")
    sheets = pd.read_excel(workbook, sheet_name=None)
    tp = [float(t) for t in cfg["time_points"]]
    observed, estimated = sheets["Observed"], sheets["Estimated"]
    cols = time_columns(observed.columns, what="Observed")
    z = zipfile.ZipFile(zpath)
    root = z.namelist()[0].split("/")[0]
    ks = pq.read_table(io.BytesIO(z.read(f"{root}/resim/kinase_series.parquet"))).to_pandas()
    rows = {}
    for k, c, t, v in zip(ks["kinase"], ks["component"], ks["time"], ks["value"]):
        rows.setdefault((k, c), {})[t] = v
    series = pd.DataFrame([{"GeneID": k, "Psite": c if c is not None else float("nan"),
                            **{col: vals[t] for col, t in zip(cols, tp)}} for (k, c), vals in rows.items()])
    run = RunData(sheets["Alpha Values"].copy(), sheets["Beta Values"].copy(), series, observed, estimated, tp,
                  cfg["prediction_transform"], (float(cfg["lower_bound"]), float(cfg["upper_bound"])), rc, workbook)
    orig = pseries.nargsort, pframe.nargsort

    def stable_nargsort(items, kind="quicksort", *a, **k):
        return orig[0](items, "stable", *a, **k)
    if stable:
        pseries.nargsort = pframe.nargsort = stable_nargsort
    try:
        tables = analysis_tables(run)
    finally:
        pseries.nargsort, pframe.nargsort = orig
    spec = load_contract()["tables"]
    return {n: _typed_table(n, t, spec[n]) for n, t in tables.items()}


def bundle_tables(zpath, names):
    z = zipfile.ZipFile(zpath)
    root = z.namelist()[0].split("/")[0]
    have = set(z.namelist())
    return {n: pq.read_table(io.BytesIO(z.read(f"{root}/tables/{n}.parquet")))
            for n in names if f"{root}/tables/{n}.parquet" in have}


def compare(ref, ours):
    """Exact for everything but floats; floats at TOL relative to the reference value. Returns (ok, detail)."""
    if ref.column_names != ours.column_names:
        return False, {"columns": [ref.column_names, ours.column_names]}
    if ref.num_rows != ours.num_rows:
        return False, {"rows": [ref.num_rows, ours.num_rows]}
    worst, bad = 0.0, []
    for name in ref.column_names:
        a, b = ref.column(name).to_pylist(), ours.column(name).to_pylist()
        floats = str(ref.schema.field(name).type) == "double"
        if str(ref.schema.field(name).type) != str(ours.schema.field(name).type):
            bad.append(f"{name}: dtype {ref.schema.field(name).type} vs {ours.schema.field(name).type}")
            continue
        n_bad = 0
        for x, y in zip(a, b):
            if x is None or y is None or not floats:
                n_bad += x != y
                continue
            if math.isnan(x) or math.isnan(y) or math.isinf(x) or math.isinf(y):
                n_bad += not (x == y or (math.isnan(x) and math.isnan(y)))
                continue
            rel = abs(x - y) / max(abs(x), 1e-300)
            worst = max(worst, rel)
            n_bad += abs(x - y) > TOL * max(abs(x), 1e-300)
        if n_bad:
            bad.append(f"{name}: {n_bad} rows differ")
    return not bad, {"rows": ref.num_rows, "max_rel_diff": worst, "differences": bad}


def main():
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "kinopt_run"], cwd=ROOT,
                   check=True)
    results, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, (case, src, toml) in enumerate(CASES):
            run = tmp / f"kinopt{i}"
            cfg = tmp / f"kinopt{i}.toml"
            cfg.write_text(toml)
            subprocess.run([str(ROOT / "target/release/examples/kinopt_run"), str(src), str(run), str(cfg)],
                           check=True)
            zpath = run / f"{run.name}.kinopt.zip"
            entry = {"case": case}
            for mode, stable in (("stable_ties", True), ("as_released", False)):
                ref = kinopt_tables(run, zpath, stable)
                ours = bundle_tables(zpath, ref)
                per = {}
                for n in ref:
                    if n not in ours:
                        per[n] = {"status": "fail", "detail": "not in our bundle"}
                        continue
                    good, detail = compare(ref[n], ours[n])
                    per[n] = {"status": "pass" if good else "fail", **detail}
                entry[mode] = per
                if stable:
                    ok &= all(v["status"] == "pass" for v in per.values())
                fails = [n for n, v in per.items() if v["status"] != "pass"]
                print(f"{case:45} {mode:12} {len(per) - len(fails)}/{len(per)} pass {fails}", file=sys.stderr)
            if i == 0:
                entry["reference_bundle_information"] = reference(zpath)
            results.append(entry)
    status = "pass" if ok else "fail"
    out = {"check": "analysis_kinopt", "status": status, "verdict_mode": "stable_ties",
           "tolerance": "floats |a-b| <= 1e-9*max(|a|,1e-300); strings, ints, bools, nulls exact",
           "command": ".ref-env/bin/python -I gates/analysis_kinopt.py", "results": results}
    (ROOT / "gates/results/analysis_kinopt.json").write_text(json.dumps(out, indent=1))
    print(status)
    sys.exit(0 if status == "pass" else 1)


def reference(zpath):
    """Our analysis tables against the reference bundle (information: the reference selected another start)."""
    ref_zip = ROOT / "runs/ref/Pinto2023/kinopt/kinopt.kinopt.zip"
    if not ref_zip.exists():
        return "runs/ref/Pinto2023/kinopt not present"
    from kinopt.bundle.contract import load_contract
    names = [n for n in load_contract()["tables"] if n in ANALYSIS]
    ref, ours = bundle_tables(ref_zip, names), bundle_tables(zpath, names)
    out = {}
    for n in names:
        if n not in ref or n not in ours:
            out[n] = f"in reference: {n in ref}, in ours: {n in ours}"
            continue
        good, detail = compare(ref[n], ours[n])
        out[n] = {"equal_at_tolerance": good, **detail}
    return out


ANALYSIS = ("kinase_activity", "kinase_activity_summary", "kinase_site_detail", "contributions", "knockouts",
            "knockout_matrix", "target_dominance", "target_fragility", "observed_vs_reconstructed", "edge_load",
            "kinase_load", "bound_pressure", "network_edges", "network_nodes", "control_dag", "curve_similarity")

if __name__ == "__main__":
    main()
