"""Gate A1 (objective at fixed points): |F_rust − F_py| ≤ 1e-12·max(1, |F_py|) at Python's selected x and at 100
random feasible x, per study, preset, loss and transform.

The Python objective is the one each tool builds in its own run: the multistart entry point is replaced by a function
that captures its arguments and stops the run. Python's x is mapped to ptmweight's θ by position (α per target in
edge order, b, then the β of regulators with several components); the layout is checked against the Rust layer.

Run: .ref-env/bin/python -I gates/a1_objective.py [--study data/Pinto2023] [--ref-run runs/ref/Pinto2023]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-12
N_RANDOM = 100


class Captured(Exception):
    pass


def kinopt_objective(study: Path, settings: dict):
    import kinopt.local.opt.optrun as optrun
    import kinopt.local.optcon as optcon
    from kinopt.api import run_study
    cap = {}
    orig_ms, orig_pm = optrun.multistart_run_optimization, optcon.precompute_mappings

    def ms(**kw):
        cap.update(kw)
        raise Captured

    def pm(P_initial, K_index):
        out = orig_pm(P_initial, K_index)
        cap["P_initial"], cap["K_index"], cap["mappings"] = P_initial, K_index, out
        return out
    optrun.multistart_run_optimization, optcon.precompute_mappings = ms, pm
    try:
        run_study(study, results_dir=Path(tempfile.mkdtemp()), quiet=True, **settings)
        raise RuntimeError("the run did not reach the multistart")
    except Captured:
        pass
    finally:
        optrun.multistart_run_optimization, optcon.precompute_mappings = orig_ms, orig_pm
    return cap


def tfopt_objective(study: Path, settings: dict):
    import tfopt.local.opt.optrun as optrun
    from tfopt.api import load_study, run
    from tfopt.local.objfn.minfn import objective_wrapper
    cap = {}
    orig = optrun.run_optimizer_multistart

    def ms(*args, **kw):
        cap["args"], cap["kw"] = args, kw
        raise Captured
    optrun.run_optimizer_multistart = ms
    try:
        run(load_study(study, results_dir=Path(tempfile.mkdtemp()), **settings), quiet=True)
        raise RuntimeError("the run did not reach the multistart")
    except Captured:
        pass
    finally:
        optrun.run_optimizer_multistart = orig
    a, cfg = cap["args"], cap["kw"]["cfg"]
    arrays = a[3:13]
    cap["fun"] = lambda x: float(objective_wrapper(np.asarray(x, dtype=float), *arrays,
                                                   prediction_transform=cfg.prediction_transform,
                                                   penalties=cfg.penalties))
    return cap


def rust(preset, study, toml, points, binary, solve=False):
    out = subprocess.run([str(binary), preset, str(study), toml], input=json.dumps({"points": points, "solve": solve}),
                         capture_output=True, text=True, check=True).stdout
    r = json.loads(out)
    if "error" in r:
        raise RuntimeError(r["error"])
    return r


# ---------------------------------------------------------------- layouts: Python x → ptmweight θ

def kinopt_map(cap, layout):
    """Index into Python's x for every θ entry, after checking that both layers agree."""
    P, K = cap["P_initial"], cap["K_index"]
    kinases, counts, a_starts, _, total_alpha, b_counts, b_starts = cap["mappings"]
    assert not layout["baseline_share"], "baseline_share: map b"
    assert [f"{g}" for g in range(len(P))] and len(P) == len(layout["targets"]), "targets"
    regs = layout["regulators"]
    idx = []
    for i, (key, v) in enumerate(P.items()):
        assert [regs[j] for j in layout["edges"][i]] == list(v["Kinases"]), f"edges of site {i}"
        idx += list(range(int(a_starts[i]), int(a_starts[i]) + int(counts[i])))
    kpos = {k: u for u, k in enumerate(kinases)}
    fixed = []
    for j, name in enumerate(regs):
        u = kpos[name]
        assert int(b_counts[u]) == layout["components"][j], f"components of {name}"
        rng = list(range(total_alpha + int(b_starts[u]), total_alpha + int(b_starts[u]) + int(b_counts[u])))
        (idx.extend(rng) if len(rng) > 1 else fixed.extend(rng))
    assert len(idx) == layout["n_params"]
    return idx, fixed


def kinopt_random(cap, rng, lb, ub):
    kinases, counts, a_starts, _, total_alpha, b_counts, b_starts = cap["mappings"]
    x = np.zeros(total_alpha + int(np.sum(b_counts)))
    for s, c in zip(a_starts, counts):
        w = rng.uniform(0.05, 1.0, int(c))
        w[rng.random(int(c)) < 0.2] = 0.0  # some α at the bound
        if w.sum() == 0:
            w[0] = 1.0
        x[s:s + c] = w / w.sum()
    for s, c in zip(b_starts, b_counts):
        b = rng.uniform(-1.5, 1.5, int(c))
        b[-1] += 1.0 - b.sum()
        x[total_alpha + s:total_alpha + s + c] = b if c > 1 else 1.0
    return x


def tfopt_map(cap, layout):
    _, _, _, _, regulators, _, _, n_reg, _, n_genes, starts, num_psites, _ = cap["args"]
    regulators = np.asarray(regulators)
    assert n_genes == len(layout["targets"]) and len(starts) == len(layout["regulators"]), "shape"
    assert not layout["baseline_share"], "baseline_share: map b"
    n_alpha = n_genes * n_reg
    idx = []
    for i in range(n_genes):
        valid = [j for j in range(n_reg) if regulators[i, j] >= 0]
        assert [int(regulators[i, j]) for j in valid] == layout["edges"][i], f"edges of target {i}"
        idx += [i * n_reg + j for j in valid]
    fixed = []
    for t, (s, c) in enumerate(zip(starts, num_psites)):
        ours = layout["components"][t]
        assert ours in (1, 1 + int(c)), f"components of TF {t}"
        rng = list(range(n_alpha + int(s), n_alpha + int(s) + ours))
        (idx.extend(rng) if ours > 1 else fixed.extend(rng))
    assert len(idx) == layout["n_params"]
    return idx, fixed


def tfopt_random(cap, layout, rng):
    x0 = np.asarray(cap["args"][0], dtype=float)
    _, _, _, _, regulators, _, _, n_reg, _, n_genes, starts, num_psites, _ = cap["args"]
    regulators = np.asarray(regulators)
    x = np.zeros_like(x0)
    for i in range(n_genes):
        valid = [i * n_reg + j for j in range(n_reg) if regulators[i, j] >= 0]
        w = rng.uniform(0.05, 1.0, len(valid))
        w[rng.random(len(valid)) < 0.2] = 0.0
        if w.sum() == 0:
            w[0] = 1.0
        x[valid] = w / w.sum()
    n_alpha = n_genes * n_reg
    for t, (s, c) in enumerate(zip(starts, num_psites)):
        ours = layout["components"][t]
        b = np.zeros(1 + int(c))
        if ours > 1:
            b = rng.uniform(-1.5, 1.5, 1 + int(c))
            b[-1] += 1.0 - b.sum()
        else:
            b[0] = 1.0
        x[n_alpha + s:n_alpha + s + 1 + int(c)] = b
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=ROOT / "data/Pinto2023")
    ap.add_argument("--ref-run", type=Path, default=ROOT / "runs/ref/Pinto2023")
    args = ap.parse_args()
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "objective_eval"],
                   cwd=ROOT, check=True)
    binary = ROOT / "target/release/examples/objective_eval"
    rng = np.random.default_rng(20261228)
    cases, worst, failures = [], 0.0, []
    kin_losses = ["base", "weighted", "softl1", "cauchy", "arctan"]
    for preset in ("kinopt", "tfopt"):
        losses = kin_losses if preset == "kinopt" else list(range(7))
        ref = json.load(open(args.ref_run / preset / "run_config.json"))
        npz = np.load(args.ref_run / preset / ("General/multistart_params.npz" if preset == "kinopt"
                                                else "multistart_params.npz"))
        sel = int(ref["selected_start"])
        x_sel = npz["params"][list(npz["start_id"]).index(sel)] if preset == "kinopt" \
            else npz["X"][list(npz["start_id"]).index(sel)]
        for loss in losses:
            for transform in ("none", "clip", "softplus"):
                settings = {"loss_type": loss, "prediction_transform": transform}
                toml = f'loss_type = {json.dumps(loss)}\nprediction_transform = "{transform}"'
                cap = (kinopt_objective if preset == "kinopt" else tfopt_objective)(args.study, settings)
                layout = rust(preset, args.study, toml, [], binary)["layout"]
                if preset == "kinopt":
                    fun = lambda x, f=cap["obj_fun"]: float(f(np.asarray(x, dtype=float)))
                    idx, fixed = kinopt_map(cap, layout)
                    lb, ub = cap["bounds"][-1] if len(cap["bounds"]) else (-4.0, 4.0)
                    points = [kinopt_random(cap, rng, lb, ub) for _ in range(N_RANDOM)]
                else:
                    fun = cap["fun"]
                    idx, fixed = tfopt_map(cap, layout)
                    points = [tfopt_random(cap, layout, rng) for _ in range(N_RANDOM)]
                points = [np.asarray(x_sel, dtype=float)] + points
                f_py = [fun(x) for x in points]
                thetas = [[float(x[i]) for i in idx] for x in points]
                f_rs = rust(preset, args.study, toml, thetas, binary)["F"]
                fixed_dev = max((abs(float(points[0][i]) - 1.0) for i in fixed), default=0.0)
                errs = [abs(a - b) / max(1.0, abs(b)) for a, b in zip(f_rs, f_py)]
                worst = max(worst, max(errs))
                bad = [i for i, e in enumerate(errs) if not e <= TOL]
                cases.append({"preset": preset, "loss": loss, "transform": transform, "points": len(points),
                              "max_scaled_error": max(errs), "F_py_selected": f_py[0], "F_rust_selected": f_rs[0],
                              "selected_fixed_beta_deviation": fixed_dev, "failures": len(bad)})
                if bad:
                    failures.append(f"{preset} {loss} {transform}: {len(bad)} points, worst {max(errs):.3g}")
                print(f"{preset:6} {str(loss):8} {transform:8} max {max(errs):.3g} {'ok' if not bad else 'FAIL'}",
                      file=sys.stderr)
    out = {"gate": "A1 (objective)", "study": args.study.name, "tolerance": "1e-12*max(1,|F_py|)",
           "status": "pass" if not failures else "fail", "max_scaled_error": worst, "failures": failures,
           "cases": cases}
    (ROOT / "gates/results/a1_objective.json").write_text(json.dumps(out, indent=1))
    print(out["status"], worst)
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
