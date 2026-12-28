"""Gate A3 (same optimum, static, defaults): per preset on the reference study,
F_sel,rust ≤ F_sel,py·(1 + 1e-8) + 1e-14; the selected start accepted (KKT pass); max |ŷ_rust − ŷ_py| ≤ 1e-6·max|y|
when |F_rust − F_py| ≤ 1e-8·F_py; constraints ≤ 1e-10. Rust lower by more than 1e-8 relative is reported, not failed.

Python's side is the reference run (task 0): the selected objective (run_config.json / multistart_params.npz) and the
Estimated and Observed sheets of its workbook.

Run: .ref-env/bin/python -I gates/a3_static.py [--study data/Pinto2023] [--ref-run runs/ref/Pinto2023]
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import openpyxl

ROOT = Path(__file__).resolve().parent.parent


def sheet(path, name, key_col, first_value_col, n):
    wb = openpyxl.load_workbook(path, read_only=True)
    rows = list(wb[name].iter_rows(values_only=True))
    head = rows[0]
    key = head.index(key_col)
    return {r[key]: [float(v) for v in r[first_value_col:first_value_col + n]] for r in rows[1:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=ROOT / "data/Pinto2023")
    ap.add_argument("--ref-run", type=Path, default=ROOT / "runs/ref/Pinto2023")
    args = ap.parse_args()
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "objective_eval"],
                   cwd=ROOT, check=True)
    binary = ROOT / "target/release/examples/objective_eval"
    results, failures = [], []
    for preset in ("kinopt", "tfopt"):
        ref = args.ref_run / preset
        rc = json.load(open(ref / "run_config.json"))
        sel = int(rc["selected_start"])
        if preset == "kinopt":
            npz = np.load(ref / "General/multistart_params.npz")
            f_py = float(npz["fun"][list(npz["start_id"]).index(sel)])
        else:
            f_py = float(rc["selected"]["objective"])
        t0 = time.perf_counter()
        out = subprocess.run([str(binary), preset, str(args.study), ""], input=json.dumps({"points": [], "solve": True}),
                             capture_output=True, text=True, check=True).stdout
        wall = time.perf_counter() - t0
        r = json.loads(out)
        if "error" in r:
            failures.append(f"{preset}: {r['error']}")
            continue
        s, lay = r["solve"], r["layout"]
        f_rs = s["selected"]["fun"]
        T = lay["t"]
        book = ref / f"{preset}_results.xlsx"
        key, first = ("Site ID", 2) if preset == "kinopt" else ("mRNA", 1)
        est = sheet(book, "Estimated", key, first, T)
        obs = sheet(book, "Observed", key, first, T)
        y_max = max(abs(v) for row in obs.values() for v in row)
        pred_diff = max(abs(a - b) for name, row in zip(lay["targets"], s["prediction"])
                        for a, b in zip(row, est[name]))
        rel = (f_rs - f_py) / abs(f_py)
        checks = {
            "objective": f_rs <= f_py * (1 + 1e-8) + 1e-14,
            "accepted": bool(s["selected"]["accepted"]) and bool(s["selected"]["kkt_passed"]),
            "constraints": s["selected"]["max_residual"] <= 1e-10,
            "prediction": (pred_diff <= 1e-6 * y_max) if abs(f_rs - f_py) <= 1e-8 * abs(f_py) else None,
        }
        res = {"preset": preset, "F_py": f_py, "F_rust": f_rs, "relative_difference": rel,
               "rust_lower_reported": rel < -1e-8, "selected_start_rust": s["selected"]["start_id"],
               "selected_start_py": sel, "accepted_starts_rust": sum(o["accepted"] for o in s["starts"]),
               "n_starts": len(s["starts"]), "max_residual": s["selected"]["max_residual"],
               "kkt_stationarity": s["selected"]["kkt_stationarity"], "max_prediction_difference": pred_diff,
               "max_abs_y": y_max, "kernel": r["kernel"], "wall_s_info": wall, "warning": s["warning"],
               "checks": checks}
        results.append(res)
        bad = [k for k, v in checks.items() if v is False]
        if bad:
            failures.append(f"{preset}: {', '.join(bad)}")
        print(f"{preset}: F_rust {f_rs!r} F_py {f_py!r} rel {rel:.3g} pred {pred_diff:.3g} "
              f"{'ok' if not bad else 'FAIL ' + ','.join(bad)}", file=sys.stderr)
    out = {"gate": "A3", "study": args.study.name, "status": "pass" if not failures else "fail",
           "failures": failures, "results": results}
    (ROOT / "gates/results/a3_static.json").write_text(json.dumps(out, indent=1))
    print(out["status"])
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
