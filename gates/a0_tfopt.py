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
4. ptmcurve bundles as a layer's source (``[[observables]] bundle``): invented studies built in a temporary folder
   from the example study, a layer's sheet replaced by a bundle (formats 2 and 3; linear_fc, log2_fc, intensity and
   log2_intensity; reference time from contrasts.csv, one or per series, or statistics.ref_time; replicates,
   technical replicates, rows not used, a blank value, ids missing, a numbered isoform; where; [study.sources]); the
   same in-memory comparison plus the study record, and the error texts of bundles TFOpt refuses.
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


def _nan(g):
    return isinstance(g, float) and np.isnan(g)


def corrected_genes(folder, settings):
    """ACCEPTANCE amendment 11 (R120): the gene symbols of TFOpt with its one NaN line corrected (``if g`` in
    ``prepare.assemble`` skips NaN), built in this process only; TFOpt's files are not changed."""
    import inspect
    import types
    import tfopt.processing.prepare as prep
    import tfopt.processing.study as study
    src = inspect.getsource(prep)
    line = 'genes = {i.split("-")[0]: g for i, g in zip(entities["id"], entities["gene"]) if g}'
    assert src.count(line) == 1, "TFOpt's assemble line moved: amendment 11 cannot be applied"
    mod = types.ModuleType("tfopt.processing._a0_corrected_prepare")
    mod.__package__ = "tfopt.processing"
    sys.modules[mod.__name__] = mod  # dataclasses look their module up here
    exec(compile(src.replace(line, line[:-1] + " and not (isinstance(g, float) and g != g)}"), prep.__file__, "exec"),
         mod.__dict__)
    original = study.assemble
    study.assemble = mod.assemble
    try:
        fixed = prepare_study(folder, settings.get("condition"), bool(settings.get("fill_gaps", False)))
    finally:
        study.assemble = original
    return fixed.genes


known_differences = []


def known_gene(case, where, acc, python, rust, fixed):
    """Amendment 11: TFOpt's NaN where the accession carries a symbol in an earlier row and ptmweight has it, or
    where no row has one and ptmweight has null (widened, owner 2027-01-02)."""
    if _nan(python) and rust == fixed.get(acc) and (rust is None or isinstance(rust, str)):
        known_differences.append({"case": case, "field": where, "accession": acc, "tfopt": "NaN", "ptmweight": rust})
        return rust
    return python


def in_memory(case, folder, settings, d, study_record=False):
    """Compare the dump with the arrays TFOpt builds for the fit (api.run's calls); with ``study_record`` also the
    study record (run_config.json ``study``)."""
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
    fixed = corrected_genes(folder, settings)
    got = {e["tf"]: e["gene"] for e in (*rec["tfs_with_data"], *rec["tfs_without_data"])}
    for entry in (*tf_data["tfs_with_data"], *tf_data["tfs_without_data"]):
        entry["gene"] = known_gene(case, f"tf_data gene of {entry['tf']}", entry["tf"],
                                   prepared.genes.get(entry["tf"]), got.get(entry["tf"]), fixed)
    want = json.loads(json.dumps(tf_data))
    check(case, "tf_data record", rec == want, "" if rec == want else f"python {want}; rust {rec}")
    ents = [list(r) for r in prepared.entities.itertuples(index=False)]
    want = []
    for i, (a, b, c, g) in enumerate(ents):
        rust = d["entities"][i][3] if i < len(d["entities"]) else None
        g = known_gene(case, f"entities row {i} gene", c.split("-")[0], g, rust, fixed)
        want.append([a, b, c, None if g is None or _nan(g) else g])
    diff = next(((i, w, g) for i, (w, g) in enumerate(zip(want, d["entities"])) if w != g), None)
    check(case, "entities", d["entities"] == want,
          "" if d["entities"] == want else f"{len(want)} python, {len(d['entities'])} rust; first differing: {diff}")
    check(case, "unresolved", d["unresolved"] == [list(r) for r in prepared.unresolved.itertuples(index=False)])
    if study_record:
        want = json.loads(json.dumps(prepared.study))
        check(case, "study record", d["record"]["study"] == want,
              f"python {json.dumps(want, sort_keys=True)}; rust {json.dumps(d['record']['study'], sort_keys=True)}")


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

# ---------------------------------------------------------------------------------------- 4. ptmcurve bundles
import shutil  # noqa: E402

EX = {s: pd.read_excel(fixture / "data.xlsx", sheet_name=s) for s in ("mrna", "protein", "phospho", "meta")}
TIMES = [c for c in EX["protein"].columns if c not in ("protein", "gene")]


def bundle_study(tmp, name, sheets, bundles, observables, config=None):
    """A study folder: the example network, data.xlsx with the example's ``sheets`` (and meta rows for them), the
    bundle folders ``{folder: {file: text or JSON}}``, and mechanism.toml with ``observables``."""
    d = Path(tmp) / name
    d.mkdir()
    shutil.copytree(fixture / "network", d / "network")
    with pd.ExcelWriter(d / "data.xlsx") as w:
        for s in sheets:
            EX[s].to_excel(w, sheet_name=s, index=False)
        EX["meta"][EX["meta"]["sheet"].isin(sheets)].to_excel(w, sheet_name="meta", index=False)
    for folder, files in bundles.items():
        (d / folder).mkdir()
        for fname, content in files.items():
            (d / folder / fname).write_text(content if isinstance(content, str) else json.dumps(content))
    (d / "mechanism.toml").write_text(observables)
    if config:
        (d / "config.toml").write_text(config)
    return d


def csv(header, rows):
    return ",".join(header) + "\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows)


def phospho_obs(fmt=3, reps=("1", "2"), factor=1.0, log2=False, extra=(), tech=None, conds=("",)):
    """observations.csv of the example's phospho sheet: site_id TFA_S10 ..., a replicate r scaled by 1 + 0.01 (r - 1.5);
    format 3 with ptm_id and protein."""
    rows = []
    for _, r in EX["phospho"].iterrows():
        sid = f"{r['gene']}_{r['residue']}{int(r['position'])}"
        pid = f"{r['protein']}-{r['residue']}-{int(r['position'])}-phospho"
        for cond in conds:
            for rep in reps:
                for t in TIMES:
                    v = float(r[t]) * factor * (1 + 0.01 * (float(rep) - 1.5))
                    v = float(np.log2(v)) if log2 else v
                    row = [sid, cond, rep] + ([tech] if tech else []) + [t, repr(v), "true"]
                    rows.append(row + ([pid, r["protein"]] if fmt == 3 else []))
    rows += list(extra)
    head = ["site_id", "condition", "replicate"] + (["tech_replicate"] if tech else []) + ["time", "value", "used"]
    return csv(head + (["ptm_id", "protein"] if fmt == 3 else []), rows)


def meta_json(value_type, fmt=3, **more):
    return {"format_version": fmt, "version": "0.5.0", "dataset": {"time_unit": "min", "value_type": value_type},
            **more}


MS = ["mrna", "protein"]
PHOSPHO = '[[observables]]\nlayer = "mrna"\n[[observables]]\nlayer = "protein"\n[[observables]]\nlayer = "phospho"\n' \
          'bundle = "ptm"\n'
bundle_cases = []
with tempfile.TemporaryDirectory() as tmp:
    # format 3, linear fold changes: two replicates, a row not used, a blank value, a site without an id
    extra = [["TFA_S99", "", "1", 0, "1.0", "true", "", "Z9ZZT1"], ["TFA_S99", "", "1", 1, "1.1", "true", "", "Z9ZZT1"],
             ["TFA_S10", "", "1", 360, "9.0", "false", "Z9ZZT1-S-10-phospho", "Z9ZZT1"]]
    obs = phospho_obs(extra=extra).replace("TFC_Y7,,2,5,", "TFC_Y7,,2,5,x")
    bundle_cases.append(("format 3, linear_fc, replicates, unused row, blank value, site without id", bundle_study(
        tmp, "f3", MS, {"ptm": {"observations.csv": obs, "metadata.json": meta_json(
            "linear_fc", identifiers={"unresolved": {"no_match": 1}})}}, PHOSPHO)))
    # format 3, a protein layer as intensities, one ref_time in contrasts.csv
    prows = []
    for _, r in EX["protein"].iterrows():
        for rep in ("1", "2"):
            for t in TIMES:
                prows.append([r["gene"], "", rep, t, repr(float(r[t]) * 1000 * (1 + 0.01 * (float(rep) - 1.5))), "True",
                              "", r["protein"]])
    con = csv(["site_id", "condition", "ref_time", "log2fc"], [[g, "", 0, 0.1] for g in EX["protein"]["gene"]])
    prot = '[[observables]]\nlayer = "mrna"\n[[observables]]\nlayer = "protein"\nbundle = "prot"\n' \
           '[[observables]]\nlayer = "phospho"\n'
    bundle_cases.append(("format 3, protein layer, intensity, contrasts.csv one ref_time", bundle_study(
        tmp, "prot", ["mrna", "phospho"], {"prot": {
            "observations.csv": csv(["site_id", "condition", "replicate", "time", "value", "used", "ptm_id", "protein"],
                                    prows),
            "metadata.json": meta_json("intensity"), "contrasts.csv": con}}, prot)))
    # format 2 with ids.csv: ok, unknown, a numbered isoform
    ids = csv(["site_id", "input", "id", "status", "reason"], [
        ["TFA_S10", "Z9ZZT1 S10", "Z9ZZT1-S-10-phospho", "ok", ""],
        ["TFA_T20", "Z9ZZT1-2 T20", "Z9ZZT1-T-20-phospho", "ok", ""],
        ["TFC_S5", "Z9ZZT3 S5", "Z9ZZT3-S-5-phospho", "ok", ""],
        ["TFC_Y7", "TFCx Y7", "", "unknown", "no such gene"]])
    bundle_cases.append(("format 2, ids.csv (ok, unknown, numbered isoform), log2_fc", bundle_study(
        tmp, "f2", MS, {"ptm": {"observations.csv": phospho_obs(fmt=2, log2=True), "metadata.json": meta_json(
            "log2_fc", fmt=2), "ids.csv": ids}}, PHOSPHO)))
    # per-series ref_time (contrasts.csv), log2 intensities
    con = csv(["site_id", "condition", "ref_time"], [["TFA_S10", "", 0], ["TFA_T20", "", 1], ["TFC_S5", "", 0],
                                                      ["TFC_Y7", "", 2]])
    bundle_cases.append(("format 3, log2_intensity, ref_time per series", bundle_study(
        tmp, "per", MS, {"ptm": {"observations.csv": phospho_obs(factor=500, log2=True),
                                 "metadata.json": meta_json("log2_intensity"), "contrasts.csv": con}}, PHOSPHO)))
    # statistics.ref_time null (each series' first time), technical replicates
    bundle_cases.append(("format 3, intensity, statistics.ref_time null, technical replicates", bundle_study(
        tmp, "first", MS, {"ptm": {"observations.csv": phospho_obs(factor=500, tech="a"),
                                   "metadata.json": meta_json("intensity", statistics={"ref_time": None})}}, PHOSPHO)))
    # statistics.ref_time 5; where on a replicate; [study.sources] agreeing
    bundle_cases.append(("format 3, intensity, statistics.ref_time 5, where replicate, [study.sources]", bundle_study(
        tmp, "where", MS, {"ptm": {"observations.csv": phospho_obs(factor=500, reps=("1", "2", "3")),
                                   "metadata.json": meta_json("intensity", statistics={"ref_time": 5})}},
        PHOSPHO + 'where = {replicate = ["1", "3"]}\n', '[study.sources.ptm]\ntime_unit = "min"\n')))
    # ---- refused
    bad = {
        "format_version 4": {"observations.csv": phospho_obs(), "metadata.json": meta_json("linear_fc", fmt=4)},
        "no observations.csv": {"metadata.json": meta_json("linear_fc")},
        "observations.csv without used": {"observations.csv": phospho_obs().replace(",used,", ",usd,"),
                                          "metadata.json": meta_json("linear_fc")},
        "protein ids in a site layer": {"observations.csv": phospho_obs(fmt=2).replace("TFA_S10", "Z9ZZT1"),
                                        "metadata.json": meta_json("linear_fc", fmt=2)},
        "two values at one time": {"observations.csv": phospho_obs(extra=[["TFA_S10", "", "1", 0, "2.0", "true",
                                                                          "Z9ZZT1-S-10-phospho", "Z9ZZT1"]]),
                                   "metadata.json": meta_json("linear_fc")},
        "a site_id with two ptm_ids": {"observations.csv": phospho_obs(extra=[["TFA_S10", "", "3", 0, "2.0", "true",
                                                                              "Z9ZZT1-S-11-phospho", "Z9ZZT1"]]),
                                       "metadata.json": meta_json("linear_fc")},
        "ids.csv without a site_id": {"observations.csv": phospho_obs(fmt=2), "metadata.json": meta_json(
            "linear_fc", fmt=2), "ids.csv": "\n".join(ids.splitlines()[:-1]) + "\n"},
        "intensity without a reference time": {"observations.csv": phospho_obs(factor=500),
                                               "metadata.json": meta_json("intensity")},
        "no value_type": {"observations.csv": phospho_obs(), "metadata.json": {"format_version": 3,
                                                                              "dataset": {"time_unit": "min"}}},
        "contrasts.csv with two ref_times for a series": {
            "observations.csv": phospho_obs(factor=500), "metadata.json": meta_json("intensity"),
            "contrasts.csv": csv(["site_id", "condition", "ref_time"], [["TFA_S10", "", 0], ["TFA_S10", "", 1]])},
    }
    for k, (name, files) in enumerate(bad.items()):
        bundle_cases.append((f"refused: {name}", bundle_study(tmp, f"bad{k}", MS, {"ptm": files}, PHOSPHO)))
    bundle_cases.append(("refused: where names a column the bundle lacks", bundle_study(
        tmp, "badwhere", MS, {"ptm": {"observations.csv": phospho_obs(), "metadata.json": meta_json("linear_fc")}},
        PHOSPHO + 'where = {batch = "1"}\n')))
    bundle_cases.append(("refused: [study.sources] time_unit disagrees", bundle_study(
        tmp, "badsrc", MS, {"ptm": {"observations.csv": phospho_obs(), "metadata.json": meta_json("linear_fc")}},
        PHOSPHO, '[study.sources.ptm]\ntime_unit = "h"\n')))
    bundle_cases.append(("refused: a bundle and a sheet for one layer", bundle_study(
        tmp, "badboth", ["mrna", "protein", "phospho"], {"ptm": {"observations.csv": phospho_obs(),
                                                                 "metadata.json": meta_json("linear_fc")}}, PHOSPHO)))
    for name, folder in bundle_cases:
        in_memory(f"ptmcurve bundle, {name}", folder, {}, dump(folder, {}), study_record=True)
    refused = [c for c in checks if c["case"].startswith("ptmcurve bundle, refused") and c["check"] != "error text"]
    check("ptmcurve bundle", "every refused case is refused by TFOpt", not refused,
          "; ".join(f"{c['case']}: {c['check']}" for c in refused))

failed = [c for c in checks if not c["pass"] and not c.get("info")]
info = [c for c in checks if c.get("info")]
result = {"gate": "A0-tfopt", "status": "pass" if not failed else "fail", "rule": "exact equality (ACCEPTANCE A0), except the known gene-symbol difference of amendment 11 (R120)",
          "study": str(study), "ref_run": str(ref), "checks": len(checks), "failed": failed,
          "info_outside_rule": info, "known_differences": known_differences, "details": checks,
          "tfopt": tfopt.__version__, "numpy": np.__version__, "pandas": pd.__version__, "jax": jax.__version__,
          "not_compared": ["inputs/input1.csv, input3.csv, input4.csv and their sha256 (ptmweight writes no model "
                           "input files; their contents are compared through the arrays TFOpt reads from them)"]}
(root / "gates/results").mkdir(parents=True, exist_ok=True)
(root / "gates/results/a0_tfopt.json").write_text(json.dumps(result, indent=1) + "\n")
print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=1))
sys.exit(0 if result["status"] == "pass" else 1)
