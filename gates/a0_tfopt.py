"""Gate A0 (tfopt): parse parity with TFOpt 0.4.0 on a reference study (ACCEPTANCE.md: exact equality).

Run: .ref-env/bin/python -I gates/a0_tfopt.py [--study data/Pinto2023] [--ref-run runs/ref/Pinto2023/tfopt]
(from the repository root). Writes gates/results/a0_tfopt.json; exit 0 only on pass.

ptmweight's layer (`cargo run --release -p ptmweight-core --example dump_tfopt_inputs <study>`, with the settings of
the reference run's run_config.json) is compared with:

1. TFOpt's own result of the reference run: the Observed sheet (mRNA ids, order, time columns, values), Alpha Values
   (edge set and order, ids, genes, Conditional), Beta Values (components and order, Source, site_id, Status),
   Entities, unresolved_entities.csv, and the input records of run_config.json. The workbook stores numbers as
   XlsxWriter writes them ('%.16G'), so a sheet value must equal ours written the same way.
2. The arrays TFOpt builds in memory for the fit, bit for bit: ``prepare_study`` -> ``Prepared.write`` ->
   ``load_and_filter_data`` -> ``prepare_data``, as ``api.run`` calls them: expression matrix, regulators, base series
   and site series per TF (aligned ``by_time``: PCHIP over the MS grid where a time is not shared), and
   ``penalty_scale`` (JAX).
3. The same in-memory comparison on the invented example study of ``tfopt example`` (tests/fixtures), which has an
   RNA time the MS grid lacks (PCHIP), an mRNA fallback and a TF without data, under several settings.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--study", default=str(root / "data/Pinto2023"))
ap.add_argument("--ref-run", default=str(root / "runs/ref/Pinto2023/tfopt"))
args = ap.parse_args()
study, ref = Path(args.study).resolve(), Path(args.ref_run).resolve()
fixture = root / "crates/ptmweight-core/tests/fixtures/tfopt/example_study"

import jax  # noqa: E402
import tfopt  # noqa: E402
from tfopt.local.objfn.minfn import penalty_scale  # noqa: E402
from tfopt.local.optcon.filter import load_and_filter_data, prepare_data  # noqa: E402
from tfopt.processing.study import prepare_study  # noqa: E402

jax.config.update("jax_enable_x64", True)
subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "dump_tfopt_inputs"],
               cwd=root, check=True)
exe = root / "target/release/examples/dump_tfopt_inputs"


def dump(folder, settings):
    toml = "\n".join(f"{k} = {json.dumps(v)}" for k, v in settings.items() if v is not None)
    out = subprocess.run([str(exe), str(folder), toml], capture_output=True, text=True, check=True).stdout
    return json.loads(out)


checks = []


def check(case, name, ok, detail="", info=False):
    """A check; ``info`` marks one outside A0's rule, reported but not deciding the status."""
    checks.append({"case": case, "check": name, "pass": bool(ok), "detail": detail, **({"info": True} if info else {})})


def bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def g16(x):
    return float(f"{x:.16G}")


def in_memory(case, folder, settings, d):
    """Compare the dump with the arrays TFOpt builds for the fit (api.run's calls)."""
    try:
        prepared = prepare_study(folder, settings.get("condition"), bool(settings.get("fill_gaps", False)))
        with tempfile.TemporaryDirectory() as tmp:
            paths = prepared.write(tmp)
            (gene_ids, expr, _, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols, reg_map, sources,
             tf_data) = load_and_filter_data(
                **paths, source=settings.get("tf_protein_source", "protein_then_mrna"), alignment="by_time",
                ms_time_points=prepared.ms_time_points, rna_time_points=prepared.time_points, with_sources=True,
                tf_data_fallback=settings.get("tf_data_fallback", "drop"), with_tf_data=True)
    except ValueError as exc:
        check(case, "error text", d.get("error") == str(exc), f"python: {exc}; rust: {d.get('error')}")
        return
    if "error" in d:
        check(case, "runs", False, d["error"])
        return
    fixed, t_use = prepare_data(gene_ids, expr, tf_ids, tf_protein, tf_psite_data, tf_psite_labels, tf_time_cols,
                                reg_map)
    expression, regulators, protein, psites, n_reg, _, labels, num_psites = fixed
    check(case, "times", d["times"] == [float(t) for t in prepared.time_points])
    check(case, "targets (order)", d["targets"] == list(gene_ids))
    ok = np.array_equal(bits(d["observed"]), bits(expression)) if len(d["observed"]) else False
    check(case, "observed (bits)", ok)
    check(case, "regulators (order)", [t["tf"] for t in d["tfs"]] == list(tf_ids))
    regs = [[tf_ids[j] for j in row if j >= 0] for row in regulators]
    check(case, "edges per target (order)", [[tf_ids[j] for j in r] for r in d["edges_by_index"]] == regs)
    comps_ok, labels_ok, worst = True, True, ""
    for k, tf in enumerate(tf_ids):
        t = d["tfs"][k]
        want = [protein[k]] + [psites[k, j] for j in range(num_psites[k])]
        got = t["series"]
        same = len(got) == len(want) and all(np.array_equal(bits(a), bits(b)) for a, b in zip(got, want))
        comps_ok &= same
        from tfopt.processing.tfseries import base_row
        lab = [base_row(sources[tf])[0]] + list(labels[k][:num_psites[k]])
        labels_ok &= t["psites"] == lab
        if not same and not worst:
            worst = f"{tf}: {got} vs {[list(w) for w in want]}"
    check(case, "components per TF (bits, incl. PCHIP-aligned)", comps_ok, worst)
    check(case, "component labels (order)", labels_ok)
    ps = float(penalty_scale(expression, t_use))
    rel = abs(d["penalty_scale"] - ps) / abs(ps) if ps else abs(d["penalty_scale"])
    check(case, "penalty_scale (bits; not in A0's rule: a scale of the objective, checked by A1)",
          bits(d["penalty_scale"]) == bits(ps), f"python {ps!r}, rust {d['penalty_scale']!r}, relative {rel:.3g}",
          info=True)
    rec = d["record"]["tf_data"]
    for entry in (*tf_data["tfs_with_data"], *tf_data["tfs_without_data"]):
        entry["gene"] = prepared.genes.get(entry["tf"])
    check(case, "tf_data record", rec == json.loads(json.dumps(tf_data)))
    ents = [list(r) for r in prepared.entities.itertuples(index=False)]
    check(case, "entities", d["entities"] == [[a, b, c, None if g is None or (isinstance(g, float) and np.isnan(g))
                                                else g] for a, b, c, g in ents])
    check(case, "unresolved", d["unresolved"] == [list(r) for r in prepared.unresolved.itertuples(index=False)])


# ---------------------------------------------------------------------------------------- 1. the reference run
run_config = json.loads((ref / "run_config.json").read_text())
cfg = run_config["config"]
settings = {k: cfg.get(k) for k in ("tf_protein_source", "tf_data_fallback", "fill_gaps", "condition")}
case = f"{study.name} (reference run)"
d = dump(study, settings)
if "error" in d:
    check(case, "runs", False, d["error"])
else:
    book = pd.ExcelFile(ref / cfg["out_file"])
    obs = pd.read_excel(book, sheet_name="Observed")
    check(case, "Observed: mRNA ids and order", list(obs["mRNA"].astype(str)) == d["targets"])
    times = [str(c) for c in obs.columns[1:]]
    from tfopt.processing.timecols import format_time
    check(case, "Observed: time columns", times == [format_time(t) for t in d["times"]])
    check(case, "Observed: times = run_config time_points", d["times"] == cfg["time_points"])
    sheet = obs.iloc[:, 1:].to_numpy(dtype=float)
    ours = np.array([[g16(x) for x in row] for row in d["observed"]])
    check(case, "Observed: values (as the sheet stores them, %.16G)",
          sheet.shape == ours.shape and np.array_equal(bits(sheet), bits(ours)))
    alpha = pd.read_excel(book, sheet_name="Alpha Values")
    gene = {t["mrna"]: t["target_gene"] for t in d["targets_info"]}
    tfg = {t["tf"]: t["tf_gene"] for t in d["tfs"]}
    cond = {t["mrna"]: t["conditional"] for t in d["targets_info"]}
    want = [[m, t, m, t, gene[m], tfg[t], cond[m]] for m, t, _ in d["edges"]]
    got = alpha[["mRNA", "TF", "target_id", "source_id", "target_gene", "tf_gene", "Conditional"]].astype(object)
    got = [[None if isinstance(x, float) and np.isnan(x) else (bool(x) if isinstance(x, (bool, np.bool_)) else x)
            for x in r] for r in got.itertuples(index=False)]
    check(case, "Alpha Values: edges, order, ids, genes, Conditional", got == want,
          f"{len(got)} sheet rows, {len(want)} ours")
    beta = pd.read_excel(book, sheet_name="Beta Values").astype(object).where(lambda f: f.notna(), None)
    want = [[t["tf"], p or None, s, t["tf"], t["tf_gene"], sid, t["status"]]
            for t in d["tfs"] for p, s, sid in zip(t["psites"], t["sources"], t["site_ids"])]
    got = [list(r) for r in beta[["TF", "PSite", "Source", "source_id", "tf_gene", "site_id", "Status"]]
           .itertuples(index=False)]
    check(case, "Beta Values: components, order, Source, site_id, Status", got == want,
          f"{len(got)} sheet rows, {len(want)} ours")
    ent = pd.read_excel(book, sheet_name="Entities").astype(object).where(lambda f: f.notna(), None)
    check(case, "Entities sheet", [list(r) for r in ent.itertuples(index=False)] == d["entities"],
          f"{len(ent)} sheet rows, {len(d['entities'])} ours")
    unres = pd.read_csv(ref / "unresolved_entities.csv", dtype=str, keep_default_na=False)
    check(case, "unresolved_entities.csv", [list(r) for r in unres.itertuples(index=False)] == d["unresolved"])
    rec = d["record"]
    for key in ("study", "time", "values", "identifiers", "genes", "tf_sources", "gaps", "tf_data",
                "network_provenance", "network_folder", "weight_signs"):
        check(case, f"run_config.json {key}", rec[key] == run_config[key])
    given = [i for i in run_config["inputs"] if i["name"] == "ids" or i["name"].endswith("_source")]
    check(case, "run_config.json inputs (the user's files)", rec["inputs"] == given)
    in_memory(f"{study.name} (TFOpt in memory)", study, settings, d)

# ---------------------------------------------------------------------------------------- 3. invented example
for name, s in (("defaults", {}), ("tf_protein_source = mrna", {"tf_protein_source": "mrna"}),
                ("tf_data_fallback = drop_targets", {"tf_data_fallback": "drop_targets"}),
                ("tf_data_fallback = error", {"tf_data_fallback": "error"})):
    in_memory(f"example study, {name}", fixture, s, dump(fixture, s))

failed = [c for c in checks if not c["pass"] and not c.get("info")]
info = [c for c in checks if c.get("info")]
result = {"gate": "A0-tfopt", "status": "pass" if not failed else "fail", "rule": "exact equality (ACCEPTANCE A0)",
          "study": str(study), "ref_run": str(ref), "checks": len(checks), "failed": failed,
          "info_outside_rule": info, "details": checks,
          "tfopt": tfopt.__version__, "numpy": np.__version__, "pandas": pd.__version__, "jax": jax.__version__,
          "not_compared": ["inputs/input1.csv, input3.csv, input4.csv and their sha256 (ptmweight writes no model "
                           "input files; their contents are compared through the arrays TFOpt reads from them)"]}
(root / "gates/results").mkdir(parents=True, exist_ok=True)
(root / "gates/results/a0_tfopt.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=1))
sys.exit(0 if result["status"] == "pass" else 1)
