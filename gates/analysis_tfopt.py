"""Task 7b value check (plan: "value checks at 1e-9 relative"): TFOpt's own analyses on ptmweight's runs.

For each case, ptmweight's `tfopt_run` writes a results folder and bundle. TFOpt 0.4.0's `analyze`,
`_network_tables`, `_analysis_table`, `_with_site_ids` and `curve_similarity` are then run on that run's workbook,
as `tfopt.bundle.build.build_tables` does; the series of each β row are the ones the model used, read from the
bundle's resim/tf_series.parquet (ptmweight writes no inputs/input1.csv: ruling R21), patched in for
`workbook_signals`. Every analysis table of the bundle must equal TFOpt's: strings, integers, booleans and nulls
exactly, floats with |a - b| <= 1e-9 max(|a|, |b|) (reconstruction_max_error, a residual: or |a - b| <= 1e-12,
the owner's decision); the analysis warnings must be equal too.

Information only: the same tables against the reference run runs/ref/Pinto2023/tfopt (another start selected).

    .ref-env/bin/python -I gates/analysis_tfopt.py
"""
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))
from a6_bundle import TFOPT_CASES  # noqa: E402

TABLES = ["regulatory_effect_summary", "protein_phosphosite_components", "target_dominant_regulators",
          "regulatory_load", "knockout_effects", "edge_contributions", "beta_bound_pressure", "alpha_summary",
          "fit_quality", "network_edges", "network_nodes", "curve_similarity"]
RTOL = 1e-9
# owner's decision (2026-12-28): a residual of two reconstructions is rounding noise near 0, where a relative test
# cannot pass; it also passes within this absolute floor
ATOL_RESIDUAL = 1e-12
RESIDUAL_COLUMNS = {"reconstruction_max_error"}


def bundle_tables(zpath):
    z = zipfile.ZipFile(zpath)
    root = z.namelist()[0].split("/")[0]
    out = {}
    for n in z.namelist():
        rel = n.split("/", 1)[1]
        if rel.endswith(".parquet") and rel.startswith(("tables/", "resim/")):
            out[rel.split("/")[1][:-8]] = pq.read_table(io.BytesIO(z.read(n))).to_pandas()
    manifest = json.loads(z.read(f"{root}/manifest.json"))
    return out, manifest


def python_tables(run_dir, ours, manifest):
    """TFOpt's analysis tables of a ptmweight results folder (build_tables' steps), with the model's series."""
    import tfopt.fitanalysis.regulatory as reg
    from tfopt.analysis import _with_site_ids, curve_similarity
    from tfopt.bundle.build import _analysis_table, _network_tables
    from tfopt.fitanalysis.workbook import load_workbook
    rc = json.loads((run_dir / "run_config.json").read_text())
    cfg = rc["config"]
    tp = cfg["time_points"]
    ts = ours["tf_series"]
    vectors, source = {}, {}
    for (tf, comp), g in ts.groupby(["tf", "component"], sort=False, dropna=False):
        site = "" if comp is None or comp != comp else comp
        vectors[(tf, site)] = g.sort_values("time")["value"].to_numpy(float)
        source[(tf, site)] = g["source"].iloc[0]
    reg.workbook_signals = lambda *a, **k: (vectors, source)
    wb = load_workbook(str(run_dir / cfg["out_file"]), tp)
    res = reg.analyze(wb, "model series", None, lower_bound=cfg["lower_bound"], upper_bound=cfg["upper_bound"],
                       ms_time_points=cfg["ms_time_points"])
    readout = {name: _with_site_ids(t) for name, t in res.tables.items()}
    t = {name: _analysis_table(name, df) for name, df in readout.items()}
    t.update(_network_tables(readout["edge_contributions"], readout["knockout_effects"]))
    cs = curve_similarity(wb.observed.reset_index(), wb.estimated.reset_index(), tp)
    t["curve_similarity"] = pd.DataFrame({"mrna": cs["mRNA"], "valid": cs["valid"].astype(bool),
                                          "has_missing_values": cs["has_missing_values"].astype(bool),
                                          "frechet": cs["frechet"], "frechet_rank": cs["frechet_rank"]})
    return t, list(res.warnings)


def compare(r, o):
    """(ok, detail) for one table: TFOpt's r against ours o."""
    if list(r.columns) != list(o.columns):
        return False, f"columns {list(r.columns)} vs {list(o.columns)}"
    if len(r) != len(o):
        return False, f"rows {len(r)} vs {len(o)}"
    worst, bad = 0.0, []
    for c in r.columns:
        a, b = r[c].reset_index(drop=True), o[c].reset_index(drop=True)
        na, nb = a.isna().to_numpy(), b.isna().to_numpy()
        if (na != nb).any():
            bad.append(f"{c}: nulls differ at rows {list(np.nonzero(na != nb)[0][:5])}")
            continue
        av, bv = a[~na], b[~nb]
        if pd.api.types.is_float_dtype(av) or pd.api.types.is_float_dtype(bv):
            x, y = av.to_numpy(float), bv.to_numpy(float)
            scale = np.maximum(np.abs(x), np.abs(y))
            rel = np.where(scale > 0, np.abs(x - y) / np.where(scale > 0, scale, 1), 0.0)
            if c in RESIDUAL_COLUMNS:
                rel = np.where(np.abs(x - y) <= ATOL_RESIDUAL, 0.0, rel)
            if len(rel):
                worst = max(worst, float(rel.max()))
                if (rel > RTOL).any():
                    i = int(rel.argmax())
                    bad.append(f"{c}: rel diff {rel.max():.3g} (row {i}: {x[i]!r} vs {y[i]!r})")
        else:
            diff = [i for i, (x, y) in enumerate(zip(av, bv)) if not (x == y or str(x) == str(y))]
            if diff:
                bad.append(f"{c}: {len(diff)} rows differ, first {diff[0]}: {av.iloc[diff[0]]!r} vs "
                           f"{bv.iloc[diff[0]]!r}")
    return not bad, ("; ".join(bad) if bad else f"equal (max rel diff {worst:.3g})")


def main():
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "tfopt_run"],
                   cwd=ROOT, check=True)
    cases, ok = [], True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, (case, src, toml) in enumerate(TFOPT_CASES):
            run = tmp / f"tfopt{i}"
            cfg = tmp / f"tfopt{i}.toml"
            cfg.write_text(toml)
            subprocess.run([str(ROOT / "target/release/examples/tfopt_run"), str(src), str(run), str(cfg)],
                           check=True)
            ours, manifest = bundle_tables(run / f"{run.name}.tfopt.zip")
            py, py_warnings = python_tables(run, ours, manifest)
            per = {}
            for name in TABLES:
                if name not in ours:
                    per[name] = {"ok": False, "detail": "not in the bundle"}
                    continue
                good, detail = compare(py[name], ours[name])
                per[name] = {"ok": good, "detail": detail}
            our_w = [w["message"] for w in manifest["warnings"] if w["code"] == "analysis"]
            per["warnings"] = {"ok": our_w == py_warnings, "detail": {"tfopt": py_warnings, "ptmweight": our_w}}
            case_ok = all(v["ok"] for v in per.values())
            ok = ok and case_ok
            print(f"{case:50} {'pass' if case_ok else 'fail'}", file=sys.stderr)
            for name, v in per.items():
                if not v["ok"]:
                    print(f"   {name}: {v['detail']}", file=sys.stderr)
            info = None
            if i == 0 and (ROOT / "runs/ref/Pinto2023/tfopt/tfopt.tfopt.zip").exists():
                ref, _ = bundle_tables(ROOT / "runs/ref/Pinto2023/tfopt/tfopt.tfopt.zip")
                info = {n: compare(ref[n], ours[n])[1] for n in TABLES if n in ref and n in ours}
            cases.append({"case": case, "pass": case_ok, "tables": per, "reference_information": info})
    out = {"check": "task 7b analysis values", "status": "pass" if ok else "fail", "rtol": RTOL, "atol_residual": ATOL_RESIDUAL,
           "command": ".ref-env/bin/python -I gates/analysis_tfopt.py", "cases": cases}
    (ROOT / "gates/results/analysis_tfopt.json").write_text(json.dumps(out, indent=1))
    print(out["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
