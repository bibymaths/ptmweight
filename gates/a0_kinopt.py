"""Gate A0 (kinopt): parse parity with KinOpt 0.14.0 (ACCEPTANCE.md A0: exact equality).

Run from the repository root:

    .ref-env/bin/python -I gates/a0_kinopt.py [--study data/Pinto2023] [--ref-run runs/ref/Pinto2023/kinopt]

The reference study is compared twice: with KinOpt's own result (workbook sheets Observed, Alpha Values, Beta
Values, Dropped Kinase Edges, the file network_edges_not_fitted.csv and run_config.json), and with the in-memory
arrays and records that KinOpt's own functions build from the same folder (read_study, write_study_inputs,
prepare_inputs, load_and_scale_data, build_P_initial, build_K_data). Invented cases, written to a temporary folder
at run time (nothing of them is in git), exercise the rules the study does not reach: replicates, intensities and
time units, declared drives, fallbacks, phosphatase and unsigned edges, CSV and Parquet networks, ptmcurve bundles,
scaling, the α prior, control_protein and error messages. Floats are compared bit for bit.
Writes gates/results/a0_kinopt.json; exit 0 only on pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

import kinopt
from kinopt.api import RunConfig, _control_protein, _dropped_sheet, _study_settings, load_config
from kinopt.inputs import prepare_inputs, read_alpha_prior, read_study, write_study_inputs
from kinopt.local.optcon.construct import _build_K_data, _build_P_initial
from kinopt.local.utils.iodata import load_and_scale_data

root = Path(__file__).resolve().parents[1]


def norm(x):
    """A value as JSON writes and reads it (NaN as None), for comparing records."""
    def fix(v):
        if isinstance(v, float) and math.isnan(v):
            return None
        if isinstance(v, dict):
            return {k: fix(w) for k, w in v.items()}
        if isinstance(v, list):
            return [fix(w) for w in v]
        return v
    return fix(json.loads(json.dumps(x, default=str)))


def same_floats(a, b) -> bool:
    a = np.asarray([np.nan if v is None else v for v in np.ravel(a).tolist()], dtype=float)
    b = np.asarray([np.nan if v is None else v for v in np.ravel(b).tolist()], dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def nan_none(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


# ------------------------------------------------------------------------------------- KinOpt's side

def kinopt_side(kind: str, path: Path, condition=None) -> dict:
    """What KinOpt builds from a study folder or a config.toml, up to the arrays of the fit."""
    try:
        extra = {}
        if kind == "study":
            settings, source = _study_settings(path, None, {})
            study = read_study(path, condition)
            study.record["settings_file"] = None if source is None else str(source)
            out = Path(tempfile.mkdtemp())
            c = RunConfig(results_dir=out, **write_study_inputs(study, out / "study"), **settings)
            drive, extra["study"] = study.record["kinase_drive"], study.record
            from kinopt.api import _input_files
            extra["inputs_r19"] = {"study_files": study.record.get("files_sha256", {}), "folder": str(study.folder),
                                   "network": [f for f in _input_files(c) if f["name"].startswith("network_")]}
        else:
            c = load_config(path)
            drive = None
            from kinopt.api import _input_files
            extra["inputs"] = _input_files(c)
        p = prepare_inputs(c.input1, c.network, c.ids, c.time_unit, c.value_type, c.baseline, c.time_points,
                           kinase_data_fallback=c.kinase_data_fallback, kinase_drive=drive)
        if p.interactions.empty:
            gone = f" of a kinase with data; without data: {', '.join(p.missing_kinases)}" if p.missing_kinases else ""
            return {"error": f"no site of input1 has a phosphorylation edge in the network{gone}"}
        if p.missing_kinases and c.kinase_data_fallback == "error":
            return {"error": f"kinases without any input1 series: {', '.join(p.missing_kinases)}; add their series, or "
                             "set kinase_data_fallback to drop (only these kinases) or drop_sites (their sites)"}
        seg = c.segment_points if c.scaling_method == "segmented" else None
        full_df, interact_df, _ = load_and_scale_data(c.scaling_method, c.split_point, seg, p)
        P_initial, P_array = _build_P_initial(full_df, interact_df)
        control = _control_protein(c.control_protein, {g for g, _ in P_initial}, p.genes)
        K_index, K_array, _ = _build_K_data(full_df, interact_df, c.kinase_data_fallback == "error")
        prior = None
        if c.alpha_prior is not None:
            prior = read_alpha_prior(c.alpha_prior, c.alpha_prior_strength, {k: v["Kinases"] for k, v in P_initial.items()})
    except ValueError as exc:  # InputError and the ValueErrors of the run's input steps
        return {"error": str(exc)}
    driven = p.driven_kinases
    genes = p.genes
    kinases = sorted(K_index)
    record = {**p.record, **extra,
              "genes": {a: genes[a] for a in sorted({*p.series["GeneID"], *p.dropped_edges["kinase"]}) if a in genes},
              "control_protein": control,
              "alpha_prior": None if prior is None else {**prior.record, "means": [None if m != m else m for m in prior.mean.tolist()]}}
    dropped = _dropped_sheet(p)
    return {
        "times": list(map(float, p.time_points)),
        "sites": [{"GeneID": g, "Psite": s, "Conditional": (g, s) in p.conditional_sites} for g, s in P_initial],
        "observed": P_array,
        "edges": [[g, s, k] for (g, s), v in P_initial.items() for k in v["Kinases"]],
        "kinases": [{"Kinase": k, "Psite": [nan_none(ps) for ps, _ in K_index[k]],
                     "Status": "declared_drive" if k in driven else "fixed_single_series" if len(K_index[k]) == 1 else "fitted"}
                    for k in kinases],
        "components": [[ts for _, ts in K_index[k]] for k in kinases],
        "dropped_edges": [{k: nan_none(v) for k, v in r.items()} for r in dropped.to_dict("records")],
        "excluded_edges": p.excluded_edges.to_dict("records"),
        "alpha_prior": None if prior is None else prior.mean.tolist(),
        "control_protein": control,
        "record": record,
    }


# ------------------------------------------------------------------------------------- comparison

def rust_side(kind: str, path: Path, binary: Path, condition=None) -> dict:
    args = [str(binary), *(["--files", str(path)] if kind == "files" else [str(path)])]
    if condition:
        args += ["--condition", condition]
    return json.loads(subprocess.run(args, capture_output=True, text=True, check=True).stdout)


def compare(py: dict, rs: dict) -> list:
    """The differences, as text (empty: equal)."""
    if "error" in py or "error" in rs:
        return [] if py.get("error") == rs.get("error") else [f"error: python {py.get('error')!r} rust {rs.get('error')!r}"]
    diffs = []
    if not same_floats(py["times"], rs["times"]):
        diffs.append(f"times {py['times']} vs {rs['times']}")
    rs_sites = [{k: s[k] for k in ("GeneID", "Psite", "Conditional")} for s in rs["sites"]]
    if py["sites"] != rs_sites:
        diffs.append("sites (order, ids or Conditional) differ")
    if not same_floats(py["observed"], rs["observed"]):
        diffs.append("observed values differ")
    if py["edges"] != rs["edges"]:
        diffs.append("edges (Alpha Values order) differ")
    if py["kinases"] != [{k: x[k] for k in ("Kinase", "Psite", "Status")} for x in rs["kinases"]]:
        diffs.append(f"kinases / components (Beta Values order) differ: {py['kinases']} vs {rs['kinases']}")
    if len(py["components"]) != len(rs["components"]) or not all(
            same_floats(a, b) for a, b in zip(py["components"], rs["components"])):
        diffs.append("component series differ")
    if norm(py["dropped_edges"]) != norm(rs["dropped_edges"]):
        diffs.append(f"dropped edges differ: {py['dropped_edges']} vs {rs['dropped_edges']}")
    if norm(py["excluded_edges"]) != norm(rs["excluded_edges"]):
        diffs.append("excluded edges differ")
    if (py["alpha_prior"] is None) != (rs["alpha_prior"] is None) or (
            py["alpha_prior"] is not None and not same_floats(py["alpha_prior"], rs["alpha_prior"])):
        diffs.append("alpha prior means differ")
    if py["control_protein"] != rs["control_protein"]:
        diffs.append("control_protein differs")
    pr, rr = norm(py["record"]), norm(rs["record"])
    r19 = pr.pop("inputs_r19", None)
    if r19 is not None:
        # R19: a study run records the study's own files (study_<file>, the study record's sha256) and the network
        # files, where KinOpt records the intermediate study/input1.csv and ids.csv it writes; checked exactly so
        want = [{"name": f"study_{rel}", "path": str(Path(r19["folder"]) / rel), "sha256": h,
                 "bytes": (Path(r19["folder"]) / rel).stat().st_size} for rel, h in r19["study_files"].items()]
        want += r19["network"]
        if norm(want) != rr.get("inputs"):
            diffs.append(f"record['inputs'] (R19) differs: want {json.dumps(want)[:400]} rust {json.dumps(rr.get('inputs'))[:400]}")
        rr = {k: v for k, v in rr.items() if k != "inputs"}
    for key in sorted(set(pr) | set(rr)):
        if pr.get(key) != rr.get(key):
            diffs.append(f"record[{key!r}] differs: python {json.dumps(pr.get(key))[:400]} rust {json.dumps(rr.get(key))[:400]}")
    return diffs


def against_ref_run(rs: dict, ref: Path) -> tuple[list, dict]:
    """The dump against KinOpt's own result folder: workbook sheets, excluded edges and run_config.json."""
    diffs = []
    book = ref / "kinopt_results.xlsx"
    obs = pd.read_excel(book, sheet_name="Observed")
    alpha = pd.read_excel(book, sheet_name="Alpha Values")
    beta = pd.read_excel(book, sheet_name="Beta Values")
    dropped = pd.read_excel(book, sheet_name="Dropped Kinase Edges")
    times = [kinopt.local.utils.timecols.format_time(t) for t in rs["times"]]
    time_cols = [c for c in obs.columns if c not in ("GeneID", "Psite", "Site ID", "Gene Symbol")]
    if [str(c) for c in time_cols] != times:
        diffs.append(f"Observed times {time_cols} vs {times}")
    if list(zip(obs["GeneID"], obs["Psite"])) != [(s["GeneID"], s["Psite"]) for s in rs["sites"]]:
        diffs.append("Observed rows differ")
    # openpyxl writes a float as "%.16g", so the sheet holds the values to 16 significant digits; bit-exact
    # equality with the full values is checked against KinOpt's in-memory arrays
    sheet16 = [[float("%.16g" % v) for v in row] for row in rs["observed"]]
    if not same_floats(obs[time_cols].to_numpy(dtype=float), sheet16):
        diffs.append("Observed values differ (at the sheet's 16 significant digits)")
    if list(obs["Site ID"]) != [s["Site ID"] for s in rs["sites"]] or \
            [nan_none(g) for g in obs["Gene Symbol"]] != [s["Gene Symbol"] for s in rs["sites"]]:
        diffs.append("Observed Site ID / Gene Symbol differ")
    if [list(r) for r in zip(alpha["Gene"], alpha["Psite"], alpha["Kinase"])] != rs["edges"]:
        diffs.append("Alpha Values edges differ")
    cond = {(s["GeneID"], s["Psite"]): s["Conditional"] for s in rs["sites"]}
    if [bool(c) for c in alpha["Conditional"]] != [cond[(g, p)] for g, p, _ in rs["edges"]]:
        diffs.append("Alpha Values Conditional differs")
    rows = [(k["Kinase"], ps, k["Status"]) for k in rs["kinases"] for ps in k["Psite"]]
    if [(k, nan_none(p), s) for k, p, s in zip(beta["Kinase"], beta["Psite"], beta["Status"])] != rows:
        diffs.append(f"Beta Values rows differ: {beta.to_dict('records')} vs {rows}")
    if norm(dropped.to_dict("records")) != norm(rs["dropped_edges"]):
        diffs.append("Dropped Kinase Edges differ")
    excl = pd.read_csv(ref / "network_edges_not_fitted.csv") if (ref / "network_edges_not_fitted.csv").is_file() else \
        pd.read_csv(next(ref.rglob("network_edges_not_fitted.csv")))
    if norm(excl.to_dict("records")) != norm(rs["excluded_edges"]):
        diffs.append("network_edges_not_fitted.csv differs")
    rc = json.loads((ref / "run_config.json").read_text())
    compared = ["time", "values", "identifiers", "kinase_data", "network_provenance", "study", "genes",
                "control_protein", "alpha_prior"]
    for key in compared:
        if norm(rc.get(key)) != norm(rs["record"].get(key)):
            diffs.append(f"run_config.json[{key!r}] differs")
    counts = {"sites": len(obs), "alpha_rows": len(alpha), "beta_rows": len(beta), "dropped_rows": len(dropped),
              "excluded_edges": len(excl), "run_config_keys": compared}
    return diffs, counts


# ------------------------------------------------------------------------------------- invented cases

ACC = {"K1": "P0ZZK1", "K2": "P0ZZK2", "K3": "P0ZZK3", "K4": "P0ZZK4", "S1": "Q0ZZS1", "S2": "Q0ZZS2",
       "S3": "Q0ZZS3", "PP": "Q0ZZP1"}


def write_network(folder: Path, edges: list, parquet: bool):
    """An invented ptmweave-network/1 folder: edges ``(source gene, target id, edge_type, sign)``."""
    folder.mkdir(parents=True, exist_ok=True)
    ids = sorted({e[0] for e in edges} | {e[1] for e in edges})
    nodes = pd.DataFrame([{"id": i, "kind": "site" if "-" in i else "protein", "uniprot": i.split("-")[0],
                           "gene": next((g for g, a in ACC.items() if a == i.split("-")[0]), "TF")} for i in ids])
    edf = pd.DataFrame([{"source_id": s, "target_id": t, "edge_type": et, "sign": sg, "score": 1.0,
                         "evidence_class": "curated", "source_db": "inv", "licence": "CC0-1.0"} for s, t, et, sg in edges])
    if parquet:
        nodes.to_parquet(folder / "nodes.parquet", index=False)
        edf.to_parquet(folder / "edges.parquet", index=False)
    else:
        nodes.to_csv(folder / "nodes.csv", index=False)
        edf.to_csv(folder / "edges.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps({
        "format": "ptmweave-network/1", "ptmweave_version": "invented", "created": "2026-01-01",
        "input": {"file": None, "sha256": "0" * 64, "rows": len(ids)},
        "sources": {"inv": {"score_kind": "count", "score_range": [0, None], "version": "1", "licence": "CC0-1.0",
                            "non_commercial": False}},
        "unmapped": [], "licences": {"licences": ["CC0-1.0"], "non_commercial": False, "no_redistribution": False},
        "counts": {"nodes": len(nodes), "edges": len(edf)}}))


def site(g, r, p):
    return f"{ACC[g]}-{r}-{p}-phospho"


EDGES = [(ACC["K1"], site("S1", "S", 10), "enzyme->site", 1), (ACC["K2"], site("S1", "S", 10), "enzyme->site", 1),
         (ACC["PP"], site("S1", "S", 10), "enzyme->site", -1), (ACC["K2"], site("S2", "T", 20), "enzyme->site", 1),
         (ACC["K4"], site("S2", "T", 20), "enzyme->site", 1), (ACC["K4"], site("S3", "Y", 30), "enzyme->site", 1),
         (ACC["K1"], site("S3", "Y", 30), "enzyme->site", 0), (ACC["K3"], site("S1", "S", 11), "enzyme->site", 1),
         (ACC["K1"], site("S1", "S", 11), "enzyme->site", 1), (ACC["K2"], site("K1", "S", 5), "enzyme->site", 1),
         (ACC["K1"], site("K1", "S", 5), "enzyme->site", 1), (ACC["K1"], site("S2", "S", 99), "enzyme->site", 1),
         (ACC["K2"], ACC["S3"], "tf->gene", 1), (ACC["K1"], site("S2", "T", 20), "enzyme->site", 1),
         (ACC["K1"], site("S2", "T", 20), "enzyme->site", 1)]


def sheet(wb, name, header, rows):
    ws = wb.create_sheet(name)
    ws.append(header)
    for r in rows:
        ws.append(r)


def study_folder(base: Path, name: str, *, mechanism: str, sheets: dict, meta: list, parquet: bool,
                 kinopt_toml: str | None = None, extra=None) -> Path:
    folder = base / name
    folder.mkdir(parents=True)
    (folder / "config.toml").write_text(f'[study]\nname = "{name}"\nmechanism = "mechanism.toml"\n')
    (folder / "mechanism.toml").write_text(mechanism)
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for s, (header, rows) in sheets.items():
        sheet(wb, s, header, rows)
    if meta:
        sheet(wb, "meta", ["sheet", "time_unit", "value_type", "baseline"], meta)
    wb.save(folder / "data.xlsx")
    write_network(folder / "network", EDGES, parquet)
    if kinopt_toml:
        (folder / "kinopt.toml").write_text(kinopt_toml)
    if extra:
        extra(folder)
    return folder


def series(rng, n):
    return [round(float(v), 4) for v in rng.uniform(-1.5, 1.5, n)]


def invented_cases(base: Path) -> list:
    rng = np.random.default_rng(20261228)
    cases = []
    obs = """
[[observables]]
layer = "protein"
sheet = "prot"
[[observables]]
layer = "phospho"
sheet = "phospho"
where = { ptm = "phospho" }
"""
    drive_expr = obs + """
[[inputs]]
id = "kinase_drive"
kind = "expr"
value = "1 + 0.5*t/60 - 0.1*(t/60)^2 + max(0, t - 30)/100"
kinases = ["P0ZZK3"]
source = "invented"
"""
    # 1. log2 fold changes and log2 intensities in hours, replicates (contiguous and not, one value missing), an
    #    acetyl row left out by `where`, an expression drive, phosphatase / unsigned / unmeasured edges, CSV network.
    ph = ["protein", "gene", "residue", "position", "ptm", "replicate", 0, 0.5, 1, 2]
    prot_rows = [[ACC[g], g, *series(rng, 4)] for g in ("K1", "K2", "S1")]
    ph_rows = []
    for g, r, p in (("S1", "S", 10), ("S2", "T", 20), ("S3", "Y", 30)):
        for rep in ("a", "b"):
            ph_rows.append([ACC[g], g, r, p, "phospho", rep, *[round(float(v), 3) for v in rng.uniform(5, 15, 4)]])
    ph_rows.append([ACC["S1"], "S1", "S", 11, "phospho", "a", *[round(float(v), 3) for v in rng.uniform(5, 15, 4)]])
    ph_rows.append([ACC["K1"], "K1", "S", 5, "phospho", "a", *[round(float(v), 3) for v in rng.uniform(5, 15, 4)]])
    ph_rows.append([ACC["S1"], "S1", "S", 11, "phospho", "b", 9.5, None, 10.25, 11.0])
    ph_rows.append([ACC["K1"], "K1", "S", 5, "phospho", "b", *[round(float(v), 3) for v in rng.uniform(5, 15, 4)]])
    ph_rows.append([ACC["S2"], "S2", "K", 7, "acetyl", "a", 1, 2, 3, 4])
    cases.append(("study", study_folder(base, "inv_replicates_drive", mechanism=drive_expr, parquet=False,
                                        sheets={"prot": (["protein", "gene", 0, 0.5, 1, 2], prot_rows), "phospho": (ph, ph_rows)},
                                        meta=[["prot", "h", "log2_fc", None], ["phospho", "hours", "log2_intensity", "first"]]), None))
    # 2. intensities in seconds against a numeric baseline, a pchip drive, drop_sites, min_max scaling,
    #    control_protein by symbol, Parquet network, settings in kinopt.toml.
    drive_pchip = obs.replace('where = { ptm = "phospho" }\n', "") + """
[[inputs]]
id = "kinase_drive"
kind = "pchip"
knots = [0, 60, 120, 300]
values = { P0ZZK3 = [2.0, 3.0, 2.5, 1.0] }
"""
    t = [0, 30, 60, 120]
    prot_rows = [[ACC[g], g, *[round(float(v), 2) for v in rng.uniform(100, 900, 4)]] for g in ("K1", "K2", "S1", "S2")]
    ph_rows = [[ACC[g], g, f"{r}{p}", "p", *[round(float(v), 2) for v in rng.uniform(50, 500, 4)]]
               for g, r, p in (("S1", "S", 10), ("S2", "T", 20), ("S3", "Y", 30), ("S1", "S", 11), ("K1", "S", 5))]
    cases.append(("study", study_folder(base, "inv_intensity_pchip", mechanism=drive_pchip, parquet=True,
                                        sheets={"prot": (["protein", "gene", *t], prot_rows),
                                                "phospho": (["protein", "gene", "site", "ptm", *t], ph_rows)},
                                        meta=[["prot", "s", "intensity", 30], ["phospho", "s", "intensity", 30]],
                                        kinopt_toml='[kinopt]\nkinase_data_fallback = "drop_sites"\nscaling_method = "min_max"\n'
                                                    'control_protein = "S1"\n'), None))
    # 3. a ptmcurve bundle (format 3) for the phospho layer, two conditions, a sheet for the proteins.
    def bundle(folder):
        b = folder / "ptmcurve" / "ph"
        b.mkdir(parents=True)
        rows = []
        for cond in ("ctrl", "egf"):
            for g, r, p in (("S1", "S", 10), ("S2", "T", 20), ("K1", "S", 5)):
                for rep in ("1", "2"):
                    for tt in (0, 10, 20, 40):
                        rows.append({"site_id": f"{g}_{r}{p}", "condition": cond, "replicate": rep, "time": tt,
                                     "value": round(float(rng.uniform(-1, 1)), 4), "used": "True",
                                     "ptm_id": site(g, r, p), "protein": ACC[g], "sigma": 0.1})
        rows.append({"site_id": "X_S1", "condition": "ctrl", "replicate": "1", "time": 0, "value": 0.1, "used": "True",
                     "ptm_id": "", "protein": "", "sigma": ""})
        pd.DataFrame(rows).to_csv(b / "observations.csv", index=False)
        (b / "metadata.json").write_text(json.dumps({"format_version": 3, "version": "0.5.0",
                                                     "dataset": {"time_unit": "min", "value_type": "log2_fc"},
                                                     "identifiers": {"unresolved": {"X_S1": "no accession"}}}))
    bundle_mech = """
[[observables]]
layer = "protein"
sheet = "prot"
[[observables]]
layer = "phospho"
bundle = "ptmcurve/ph"
"""
    prot_rows = [[ACC[g], g, cond, *series(rng, 4)] for cond in ("ctrl", "egf") for g in ("K1", "K2", "S2")]
    for cond in ("egf", None):
        cases.append(("study", study_folder(base, f"inv_bundle_{cond}", mechanism=bundle_mech, parquet=True,
                                            sheets={"prot": (["protein", "gene", "condition", 0, 10, 20, 40], prot_rows)},
                                            meta=[["prot", "min", "log2_fc", None]], extra=bundle), cond))
    # 4. the example of KinOpt (separate files), as shipped and with a prior, cumulative scaling and "error".
    from kinopt.examples import write_example
    cases.append(("files", write_example(base / "example"), None))
    cfg = write_example(base / "example_prior")
    prior = base / "example_prior" / "data" / "prior"
    prior.mkdir()
    pe = pd.DataFrame({"source_id": ["Z9ZZK4", "Z9ZZK5", "Z9ZZK6", "Z9ZZK6", "Z9ZZK5"],
                       "target_id": ["Z9ZZS1-S-10-phospho", "Z9ZZS1-S-10-phospho", "Z9ZZS2-S-20-phospho",
                                     "Z9ZZS3-T-30-phospho", "Z9ZZS3-T-30-phospho"],
                       "score": [0.3, 0.6, 0.9, 0.2, 0.1], "score_kind": "probability"})
    pe.to_parquet(prior / "edges.parquet", index=False)
    (prior / "manifest.json").write_text(json.dumps({
        "format": "ptmlink-links/1", "edges": {"score_kind": "probability"}, "calibration": {"sha256": "c" * 64,
                                                                                            "licence": "CC0"},
        "outputs": [{"file": "edges.parquet", "sha256": hashlib.sha256((prior / "edges.parquet").read_bytes()).hexdigest()}],
        "licences": {"licences": ["CC0"]}, "generator": {"version": "0.2"}}))
    text = cfg.read_text().replace('value_type = "linear_fc"\n', 'value_type = "linear_fc"\nalpha_prior = "prior"\n'
                                   'alpha_prior_strength = 2.0\nscaling_method = "cumulative"\nkinase_data_fallback = "error"\n')
    cfg.write_text(text)
    cases.append(("files", cfg, None))
    # 5. errors: a positional time header (several conditions without --condition is inv_bundle_None).
    bad = write_example(base / "example_bad")
    csv = bad.parent / "data" / "input1.csv"
    csv.write_text(csv.read_text().replace(",0,1,", ",x1,1,", 1))
    cases.append(("files", bad, None))
    return cases


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", default=str(root / "data/Pinto2023"))
    ap.add_argument("--ref-run", default=str(root / "runs/ref/Pinto2023/kinopt"))
    a = ap.parse_args()
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", "dump_kinopt_inputs"],
                   cwd=root, check=True)
    binary = root / "target/release/examples/dump_kinopt_inputs"
    results, ok = [], True
    study = Path(a.study).resolve()
    rs = rust_side("study", study, binary)
    d_ref, counts = against_ref_run(rs, Path(a.ref_run)) if "error" not in rs else ([f"rust error {rs['error']}"], {})
    d_mem = compare(kinopt_side("study", study), rs)
    results.append({"case": f"reference study {study.name}", "against": "KinOpt result folder and in-memory arrays",
                    "status": "pass" if not d_ref + d_mem else "fail", "differences": d_ref + d_mem, **counts})
    with tempfile.TemporaryDirectory() as tmp:
        for kind, path, cond in invented_cases(Path(tmp)):
            py, rs = kinopt_side(kind, path, cond), rust_side(kind, path, binary, cond)
            diffs = compare(py, rs)
            results.append({"case": f"invented {path.parent.name if kind == 'files' else path.name}"
                                    + (f" --condition {cond}" if cond else ""),
                            "against": "in-memory arrays", "status": "pass" if not diffs else "fail",
                            "error": py.get("error"), "sites": len(py.get("sites", [])),
                            "dropped_rows": len(py.get("dropped_edges", [])), "excluded_edges": len(py.get("excluded_edges", [])),
                            "kinases": [k["Status"] for k in py.get("kinases", [])],
                            "prior_means": None if py.get("alpha_prior") is None else
                            sum(1 for m in py["alpha_prior"] if m == m), "differences": diffs})
    ok = all(r["status"] == "pass" for r in results)
    out = {"gate": "A0-kinopt", "status": "pass" if ok else "fail", "rule": "exact equality (ACCEPTANCE.md A0)",
           "kinopt": kinopt.__version__, "pandas": pd.__version__, "numpy": np.__version__,
           "not_compared": ["run_config.json 'inputs' of the study run (sha256 of the CSVs that KinOpt writes into "
                            "the results folder; ptmweight reads the study in memory)"],
           "cases": results}
    (root / "gates/results").mkdir(exist_ok=True)
    (root / "gates/results/a0_kinopt.json").write_text(json.dumps(out, indent=1) + "\n")
    for r in results:
        print(r["status"], r["case"], *r["differences"][:5], sep="\n  " if r["differences"] else " ")
    print(out["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
