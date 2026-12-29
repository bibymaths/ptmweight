"""Gate A6 (bundle, ACCEPTANCE.md): every bundle ptmweight writes passes the Python tool's own `check_bundle`
(contract 1.2; smooth runs contract 1.3, checked by the tool's own `check_bundle` with ptmweight's 1.3 contract
copied next to the tool's packaged contracts). Cases: the Pinto2023 study with the tools' defaults and with other settings, and the invented
fixture (separate files). A tampered copy of the first bundle (a changed table, an unlisted file) must fail the
check, so a pass is not vacuous.

Information only (not the gate): our workbook and bundle tables against the reference run `runs/ref/Pinto2023`.

Run with the reference env (kinopt 0.14.0, tfopt 0.4.0):
    .ref-env/bin/python -I gates/a6_bundle.py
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
FIXTURE = ROOT / "crates/ptmweight-core/tests/fixtures/kinopt/files"
TF_FIXTURE = ROOT / "crates/ptmweight-core/tests/fixtures/tfopt/example_files/data"
STUDY = f'study = "{ROOT / "data/Pinto2023"}"\n'
KINOPT_CASES = [
    ("kinopt Pinto2023 defaults", ROOT / "data/Pinto2023", ""),
    ("kinopt Pinto2023 baseline_share", ROOT / "data/Pinto2023", "baseline_share = true\n"),
    ("kinopt Pinto2023 penalties, weighted, softplus", ROOT / "data/Pinto2023",
     'alpha_uniform_strength = 0.5\nbeta_uniform_strength = 0.5\nderivative_strength = 0.1\nloss_type = "weighted"\n'
     'prediction_transform = "softplus"\n'),
    ("kinopt fixture files, clip, cauchy", FIXTURE,
     'time_unit = "min"\nvalue_type = "linear_fc"\nprediction_transform = "clip"\nloss_type = "cauchy"\nn_starts = 8\n'),
]
SMOOTH = 'weight_time_mode = "smooth"\nweight_time_max_points = 12\n'
KINOPT_CASES.append(("kinopt smooth fixture (1.3)", ROOT / "crates/ptmweight-core/tests/fixtures/kinopt/smooth_files",
                     'time_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 8\n' + SMOOTH))
# tfopt_run reads the settings' paths relative to its first argument
TFOPT_CASES = [
    ("tfopt Pinto2023 defaults", ROOT, STUDY),
    ("tfopt Pinto2023 baseline_share", ROOT, STUDY + "baseline_share = true\n"),
    ("tfopt Pinto2023 penalties, cauchy, softplus", ROOT,
     STUDY + 'alpha_uniform_strength = 0.5\nbeta_uniform_strength = 0.5\nderivative_strength = 0.1\nloss_type = 3\n'
     'prediction_transform = "softplus"\n'),
    ("tfopt fixture files, MAE", TF_FIXTURE,
     'input1 = "input1.csv"\ninput3 = "input3.csv"\nnetwork = "network"\ntime_unit = "min"\nvalue_type = "linear_fc"\n'
     'loss_type = 1\nn_starts = 8\n'),
    ("tfopt smooth fixture (1.3)", ROOT / "crates/ptmweight-core/tests/fixtures/tfopt/smooth_files",
     'input1 = "input1.csv"\ninput3 = "input3.csv"\nnetwork = "network"\ntime_unit = "min"\nvalue_type = "linear_fc"\n'
     'n_starts = 8\n' + SMOOTH),
]


def with_contract_13(tool, tmp):
    """The tool's contract module, its packaged contracts copied to `tmp` with ptmweight's 1.3 beside them."""
    import shutil
    if tool == "kinopt":
        import kinopt.bundle.contract as c
    else:
        import tfopt.bundle.contract as c
    dst = Path(tmp) / f"contract-{tool}"
    if not dst.exists():
        shutil.copytree(c.CONTRACT_DIR.parent, dst)
        shutil.copytree(ROOT / f"crates/ptmweight-core/contract/{tool}/1.3", dst / "1.3")
    c.CONTRACT_DIR = dst / c.BUNDLE_SCHEMA
    if "1.3" not in c.SUPPORTED_SCHEMAS:
        c.SUPPORTED_SCHEMAS = c.SUPPORTED_SCHEMAS + ("1.3",)
    return c


def check(path, tool, tmp=None):
    if tmp is not None:
        check_bundle = with_contract_13(tool, tmp).check_bundle
    elif tool == "kinopt":
        from kinopt.bundle.contract import check_bundle
    else:
        from tfopt.bundle.contract import check_bundle
    r = check_bundle(path)
    return {"ok": bool(r.ok), "errors": list(r.errors), "warnings": list(r.warnings)}


def tampered(zpath, tmp, tool, table_name="edge_weights", contract_13=False):
    """Two copies of the bundle that must fail: one table byte changed, one unlisted file added."""
    src = zipfile.ZipFile(zpath)
    names = src.namelist()
    table = next(n for n in names if n.endswith(f"tables/{table_name}.parquet"))
    out = []
    for kind in ("changed table", "unlisted file"):
        p = tmp / f"{tool}_{table_name}_{kind.replace(' ', '_')}.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                data = src.read(n)
                if kind == "changed table" and n == table:
                    data = data[:-9] + bytes([data[-9] ^ 1]) + data[-8:]
                z.writestr(n, data)
            if kind == "unlisted file":
                z.writestr(names[0].split("/")[0] + "/tables/extra.parquet", b"x")
        r = check(p, tool, tmp if contract_13 else None)
        out.append({"tool": tool, "tamper": kind, "check_ok": r["ok"], "errors": r["errors"][:3]})
    return out


def compare_reference(ours_dir, zpath, tool):
    """Workbook sheets and bundle tables against runs/ref/Pinto2023/<tool> (values at 1e-6; information)."""
    ref = ROOT / f"runs/ref/Pinto2023/{tool}"
    if not ref.exists():
        return f"runs/ref/Pinto2023/{tool} not present"
    R = pd.read_excel(ref / f"{tool}_results.xlsx", sheet_name=None)
    O = pd.read_excel(ours_dir / f"{tool}_results.xlsx", sheet_name=None)
    sheets = {"order_equal": list(R) == list(O)}
    for n in R:
        sheets[n] = _frame_diff(R[n], O[n])
    rz, oz = zipfile.ZipFile(ref / f"{tool}.{tool}.zip"), zipfile.ZipFile(zpath)

    def tables(z):
        return {n.split("/", 1)[1]: pq.read_table(io.BytesIO(z.read(n))).to_pandas() for n in z.namelist()
                if n.endswith(".parquet")}
    rt, ot = tables(rz), tables(oz)
    return {"sheets": sheets, "tables_only_in_reference": sorted(set(rt) - set(ot)),
            "tables": {n: _frame_diff(rt[n], ot[n]) for n in sorted(set(rt) & set(ot))}}


def _frame_diff(r, o):
    if list(r.columns) != list(o.columns):
        return f"columns {list(r.columns)} vs {list(o.columns)}"
    if r.shape != o.shape:
        return f"shape {r.shape} vs {o.shape}"
    diffs = []
    for c in r.columns:
        a, b = r[c], o[c]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b) and a.dtype != bool:
            if (a.isna() != b.isna()).any():
                diffs.append(f"{c}: nulls differ")
            elif a.notna().any():
                d = float(np.nanmax(np.abs(a.to_numpy(float) - b.to_numpy(float))))
                if d > 1e-6:
                    diffs.append(f"{c}: max diff {d:.3g}")
        else:
            bad = sum(1 for x, y in zip(a, b) if not (str(x) == str(y) or (pd.isna(x) and pd.isna(y))))
            if bad:
                diffs.append(f"{c}: {bad} rows differ")
    return "equal" if not diffs else "; ".join(diffs)


def main():
    for ex in ("kinopt_run", "tfopt_run"):
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", ex], cwd=ROOT,
                       check=True)
    results, tamper, reference = [], [], {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tool, cases in (("kinopt", KINOPT_CASES), ("tfopt", TFOPT_CASES)):
            for i, (case, src, toml) in enumerate(cases):
                run = tmp / f"{tool}{i}"
                cfg = tmp / f"{tool}{i}.toml"
                cfg.write_text(toml)
                subprocess.run([str(ROOT / f"target/release/examples/{tool}_run"), str(src), str(run), str(cfg)],
                               check=True)
                zpath = run / f"{run.name}.{tool}.zip"
                m = json.loads(zipfile.ZipFile(zpath).read(f"{run.name}.{tool}/manifest.json"))
                r = check(zpath, tool, tmp if m["bundle_schema"] == "1.3" else None)
                results.append({"case": case, "bundle_schema": m["bundle_schema"], "check_bundle_ok": r["ok"], "errors": r["errors"],
                                "warnings": r["warnings"], "tables": sum(f["kind"] == "table" for f in m["files"]),
                                "missing": [x["item"] for x in m["missing"]],
                                "manifest_warning_codes": sorted({w.get("code") for w in m["warnings"]})})
                print(f"{case:50} check_bundle {r['ok']} {r['errors'][:2]}", file=sys.stderr)
                if m["bundle_schema"] == "1.3":
                    tamper += tampered(zpath, tmp, tool, "pareto_front", True)
                if i == 0:
                    tamper += tampered(zpath, tmp, tool)
                    reference[tool] = compare_reference(run, zpath, tool)
    ok = all(r["check_bundle_ok"] for r in results) and tamper and not any(t["check_ok"] for t in tamper)
    status = "pass" if ok else "fail"
    out = {"gate": "A6", "status": status, "contract": "1.2; 1.3 for the smooth cases", "command": ".ref-env/bin/python -I gates/a6_bundle.py",
           "results": results, "tamper_checks": tamper, "reference_comparison_information": reference}
    (ROOT / "gates/results/a6_bundle.json").write_text(json.dumps(out, indent=1))
    print(status)
    sys.exit(0 if status == "pass" else 1)


if __name__ == "__main__":
    main()
