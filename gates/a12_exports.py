"""Gate A12 (network exports, spec §5): for the Pinto2023 kinopt and tfopt static runs and the invented smooth
fixture (three transforms):
  - libSBML checkConsistency: 0 errors;
  - the SBGN file valid against libsbgn 0.3 SBGN.xsd;
  - TabularQual `to-sbml` on the CSVs succeeds and its SBML-qual has 0 libSBML errors;
  - ŷ evaluated from the SBML rules (parsed by libSBML) at every time point equals Estimated within 1e-12.

Needs python-libsbml and lxml (this interpreter), SBGN.xsd with render.xsd (--xsd) and TabularQual's `to-sbml`
(--to-sbml). Without TabularQual the gate is `not run`; the other checks are still recorded.

Run (a scratch venv, outside the repo: `python3.13 -m venv V && V/bin/pip install tabularqual==0.1.7 lxml`):
    V/bin/python -I gates/a12_exports.py --xsd <dir>/SBGN.xsd --to-sbml V/bin/to-sbml
(SBGN.xsd and render.xsd from https://github.com/sbgn/libsbgn/tree/master/resources)
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import libsbml
from lxml import etree

ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-12
NS = "{https://github.com/bibymaths/ptmweight/sbml/1}"


def sbml_errors(path):
    doc = libsbml.readSBMLFromFile(str(path))
    doc.checkConsistency()
    errs = [doc.getError(i) for i in range(doc.getNumErrors())]
    bad = [f"{e.getErrorId()}: {e.getShortMessage()} ({e.getMessage().strip()[:160]})" for e in errs
           if e.getSeverity() >= libsbml.LIBSBML_SEV_ERROR]
    warn = sorted({e.getErrorId() for e in errs if e.getSeverity() < libsbml.LIBSBML_SEV_ERROR})
    return doc, bad, warn


def evaluate(doc):
    """ŷ per y_* parameter and time, from the assignment rules as libSBML reads them."""
    m = doc.getModel()
    series = {}
    for p in m.getListOfParameters():
        ann = p.getAnnotation()
        if p.getId().startswith("X_"):
            node = etree.fromstring(p.getAnnotationString())
            series[p.getId()] = [float(t.get("value")) for t in node.iter(f"{NS}t")]
    times = len(next(iter(series.values())))
    consts = {p.getId(): p.getValue() for p in m.getListOfParameters() if p.getConstant()}
    funcs = {"ln": math.log, "exp": math.exp, "piecewise": lambda a, c, b: a if c else b}
    rules = [(r.getVariable(), libsbml.formulaToL3String(r.getMath())) for r in m.getListOfRules()]
    out = {}
    for i in range(times):
        env = {**consts, **{k: v[i] for k, v in series.items()}}
        for var, f in rules:
            env[var] = eval(re.sub(r"\^", "**", f), {"__builtins__": {}, **funcs}, env)
        for var, _ in rules:
            if var.startswith("y_"):
                out.setdefault(var, []).append(env[var])
    return out


def check(case, folder, expected, xsd, to_sbml):
    """expected: {y id: [ŷ per time]}."""
    res = {"case": case}
    doc, bad, warn = sbml_errors(folder / "network.sbml")
    res["sbml_errors"], res["sbml_warning_ids"] = bad, warn
    got = evaluate(doc)
    res["max_abs_yhat_difference"] = max(abs(a - b) for k in expected for a, b in zip(got[k], expected[k]))
    res["yhat_targets"] = [len(got), len(expected)]
    schema = etree.XMLSchema(etree.parse(str(xsd)))
    sbgn = etree.parse(str(folder / "network.sbgn"))
    res["sbgn_valid"] = schema.validate(sbgn)
    res["sbgn_errors"] = [str(e) for e in schema.error_log][:5]
    if to_sbml is None:
        res["tabularqual"] = "not run"
    else:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "qual.sbml"
            p = subprocess.run([to_sbml, str(folder / "qual"), str(out)], capture_output=True, text=True)
            if p.returncode != 0 or not out.exists():
                res["tabularqual"] = f"failed: {p.returncode} {p.stderr.strip()[-300:]}"
            else:
                _, qbad, _ = sbml_errors(out)
                res["tabularqual"] = "ok" if not qbad else f"{len(qbad)} libSBML errors: {qbad[:3]}"
    res["passed"] = (not bad and res["max_abs_yhat_difference"] <= TOL and res["yhat_targets"][0] == res["yhat_targets"][1]
                     and res["sbgn_valid"] and res["tabularqual"] in ("ok", "not run"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=ROOT / "data/Pinto2023")
    ap.add_argument("--xsd", type=Path, required=True)
    ap.add_argument("--to-sbml", default=shutil.which("to-sbml"))
    args = ap.parse_args()
    for ex in ("objective_eval", "network_fixture"):
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", "--example", ex], cwd=ROOT, check=True)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for preset in ("kinopt", "tfopt"):
            out = json.loads(subprocess.run(
                [str(ROOT / "target/release/examples/objective_eval"), preset, str(args.study), ""],
                input=json.dumps({"points": [], "solve": True, "export": str(tmp / preset)}),
                capture_output=True, text=True, check=True).stdout)
            # target ids in layer order, as the export writes them (y_ + sanitised name, deduped)
            doc = libsbml.readSBMLFromFile(str(tmp / preset / "network.sbml"))
            ys = [p.getId() for p in doc.getModel().getListOfParameters() if p.getId().startswith("y_")]
            expected = dict(zip(ys, out["solve"]["prediction"]))
            r = check(f"Pinto2023 {preset} static", tmp / preset, expected, args.xsd, args.to_sbml)
            r["export_warnings"] = len(out["export_warnings"])
            results.append(r)
        fx = json.loads(subprocess.run([str(ROOT / "target/release/examples/network_fixture"), str(tmp / "fixture")],
                                       capture_output=True, text=True, check=True).stdout)
        for transform, yhat in fx.items():
            results.append(check(f"fixture smooth {transform}", tmp / "fixture" / transform, {"y_T1_S_9": yhat[0]},
                                 args.xsd, args.to_sbml))
    for r in results:
        print(f"{r['case']:28} sbml errors {len(r['sbml_errors'])} ŷ {r['max_abs_yhat_difference']:.3g} "
              f"sbgn {r['sbgn_valid']} qual {r['tabularqual']}", file=sys.stderr)
    complete = all(r["tabularqual"] != "not run" for r in results)
    ok = all(r["passed"] for r in results)
    status = "fail" if not ok else ("pass" if complete else "not run")
    out = {"gate": "A12", "status": status, "tolerance": TOL, "libsbml": libsbml.getLibSBMLDottedVersion(),
           "note": None if complete else "TabularQual not available: its check is not run", "results": results}
    (ROOT / "gates/results/a12_exports.json").write_text(json.dumps(out, indent=1))
    print(status)
    sys.exit(0 if status == "pass" else 1)


if __name__ == "__main__":
    main()
