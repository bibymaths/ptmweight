"""Gate A1 (PCHIP part): ptmweight's PCHIP against SciPy's PchipInterpolator, <= 1e-14 relative (ACCEPTANCE.md).

Run: .ref-env/bin/python -I gates/a1_pchip.py   (from the repository root). Writes gates/results/a1_pchip.json.
Cases: 2000 random series (2..15 points, uneven times, random signs and flat runs), queried at the knots, between
them and outside the grid (extrapolation, as SciPy does by default).
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.interpolate import PchipInterpolator

TOL = 1e-14
root = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261228)
cases = []
for i in range(2000):
    n = int(rng.integers(2, 16))
    x = np.cumsum(rng.uniform(0.01, 100.0, n)) - (rng.uniform(0, 50) if i % 3 else 0.0)
    y = rng.normal(0, 3, n) * (10.0 ** rng.integers(-3, 4))
    if i % 4 == 0 and n > 3:  # flat runs and repeated values: the zero-slope branches
        y[1:3] = y[1]
    q = np.concatenate([x, (x[:-1] + x[1:]) / 2, rng.uniform(x[0] - 20, x[-1] + 20, 5)])
    cases.append({"x": x.tolist(), "y": y.tolist(), "q": q.tolist()})

proc = subprocess.run(["cargo", "run", "-q", "--release", "-p", "ptmweight-core", "--example", "pchip_eval"],
                      input=json.dumps(cases), capture_output=True, text=True, cwd=root, check=True)
rust = json.loads(proc.stdout)
worst, n_values, n_bitwise = 0.0, 0, 0
for c, r in zip(cases, rust):
    want = PchipInterpolator(c["x"], c["y"])(c["q"])
    got = np.asarray(r)
    rel = np.abs(got - want) / np.maximum(np.abs(want), np.finfo(float).tiny)
    worst = max(worst, float(rel.max()))
    n_values += got.size
    n_bitwise += int(np.sum(got == want))
result = {"gate": "A1-pchip", "status": "pass" if worst <= TOL else "fail", "tolerance": TOL,
          "max_relative_error": worst, "values": n_values, "bitwise_equal": n_bitwise, "cases": len(cases),
          "scipy": scipy.__version__, "numpy": np.__version__}
(root / "gates/results/a1_pchip.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps(result))
sys.exit(0 if result["status"] == "pass" else 1)
