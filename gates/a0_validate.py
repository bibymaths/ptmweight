"""Gate A0 (validate): `validate`, `kinopt entities` and `tfopt ids-input` against KinOpt 0.14.0 and TFOpt 0.4.0
(spec §9: the Python tool's checks, statuses, wording, rows, columns, order, printed lines, messages and exit codes).

Run: .ref-env/bin/python -I gates/a0_validate.py (from the repository root; no data: every input is invented or is a
tool's `example` project). Writes gates/results/a0_validate.json; exit 0 only on pass.

Each case runs the Python command and ptmweight's with the same arguments in the same folder and compares the exit
code, stdout, stderr and the written CSV, byte for byte. One exception, marked ``python_traceback``: where the Python
tool ends in an uncaught exception, its stderr is a traceback, which is not a message of the tool; exit code, stdout
and CSV are still compared.

Cases: the example projects of both tools (Python's and ptmweight's `example`), gate a0_kinopt's invented study and
file cases, and invented broken copies of the examples.
"""
import csv
import datetime
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
result = root / "gates/results/a0_validate.json"
COMMAND = ".ref-env/bin/python -I gates/a0_validate.py"


def finish(status, **extra):
    result.write_text(json.dumps({"gate": "A0 validate, entities, ids-input", "status": status, "command": COMMAND,
                                  "date": datetime.date.today().isoformat(), "python": platform.python_version(),
                                  **extra}, indent=1) + "\n")
    print(f"A0 validate: {status} -> {result.relative_to(root)}")
    sys.exit(0 if status == "pass" else 1)


try:
    import openpyxl
    import pandas as pd
    import kinopt
    import tfopt
    spec = importlib.util.spec_from_file_location("a0_kinopt", root / "gates/a0_kinopt.py")
    a0k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a0k)
except ImportError as exc:
    finish("not run", reason=f"the reference environment cannot be imported: {exc}")

subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-cli"], cwd=root, check=True)
OURS = [str(root / "target/release/ptmweight")]
cases = []


def python(tool):
    return [sys.executable, "-I", "-c",
            f"import sys; from {tool}.cli import main; sys.exit(main(sys.argv[1:]))"]


def run(argv, cwd):
    return subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=600)


def compare(name, tool, py_args, cwd, rs_args=None, outfile=None):
    """One case: both commands with the same arguments in ``cwd``."""
    got = []
    for argv in (python(tool) + py_args, OURS + [tool] + (rs_args or py_args)):
        out = None if outfile is None else Path(cwd) / outfile
        if out is not None:
            out.unlink(missing_ok=True)
        p = run(argv, cwd)
        table = out.read_text() if out is not None and out.is_file() else None
        got.append({"exit": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "csv": table})
    py, rs = got
    traceback = "Traceback (most recent call last)" in py["stderr"]
    keys = ["exit", "stdout", "csv"] + ([] if traceback else ["stderr"])
    diff = {k: {"python": py[k], "ptmweight": rs[k]} for k in keys if py[k] != rs[k]}
    case = {"case": name, "command": f"{tool} {' '.join(py_args)}", "status": "fail" if diff else "pass",
            "exit": py["exit"], "lines": len(py["stdout"].splitlines())}
    if traceback:
        case["python_traceback"] = py["stderr"].strip().splitlines()[-1]
    if diff:
        case["differences"] = diff
    cases.append(case)


def validate(name, tool, target, cwd, extra=()):
    """`validate` of a config.toml (Python: --config) or a study folder."""
    is_file = (Path(cwd) / target).is_file() or str(target).endswith(".toml")
    py = ["validate"] + (["--config", str(target)] if is_file else [str(target)]) + list(extra)
    compare(name, tool, py, cwd, rs_args=["validate", str(target), *extra])


def edit(path, old, new, count=1):
    text = path.read_text()
    assert old in text, f"{path}: {old!r} not found"
    path.write_text(text.replace(old, new, count))


def rows_of(path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def save_rows(path, rows):
    with open(path, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)


def change_rows(path, fn):
    rows = rows_of(path)
    save_rows(path, fn(rows) or rows)


with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp).resolve()

    # ---------------------------------------------------------------- the examples, written by either side
    for side, exe in (("py", None), ("rs", OURS)):
        d = base / side
        d.mkdir()
        for tool, args in (("kinopt", ["example", "k"]), ("tfopt", ["example", "s"]),
                           ("tfopt", ["example", "f", "--separate-files"])):
            p = run((python(tool) if exe is None else exe + [tool]) + args, d)
            assert p.returncode == 0, p.stderr
        validate(f"{side} kinopt example", "kinopt", "k/config.toml", d)
        validate(f"{side} tfopt example study", "tfopt", "s", d)
        validate(f"{side} tfopt example files", "tfopt", "f/config.toml", d)
        compare(f"{side} ids-input study --out", "tfopt", ["ids-input", "s", "--out", "e.csv"], d, outfile="e.csv")
        compare(f"{side} ids-input study default", "tfopt", ["ids-input", "s"], d, outfile="s/ids_input.csv")
        compare(f"{side} ids-input files", "tfopt",
                ["ids-input", "--input1", "f/data/input1.csv", "--input3", "f/data/input3.csv"], d,
                outfile="ids_input.csv")

    # ---------------------------------------------------------------- gate a0_kinopt's invented cases
    for i, (kind, path, cond) in enumerate(a0k.invented_cases(base / "inv")):
        target = Path(path).relative_to(base)
        validate(f"kinopt invented {i} {target} {cond or ''}".strip(), "kinopt", str(target), base,
                 ["--condition", cond] if cond else [])

    # ---------------------------------------------------------------- broken KinOpt copies
    py = base / "py"

    def kinopt_case(name, change, extra=()):
        d = base / "kv" / name
        shutil.copytree(py / "k", d / "k")
        change(d / "k")
        validate(f"kinopt {name}", "kinopt", "k/config.toml", d, extra)

    def toml(k, line):
        edit(k / "config.toml", 'value_type = "linear_fc"\n', f'value_type = "linear_fc"\n{line}\n')

    def drop_kinase(k, fallback):
        change_rows(k / "data/input1.csv", lambda r: [x for x in r if x[0] != "AK"])
        change_rows(k / "data/ids.csv", lambda r: [x for x in r if x[0] != "AK"])
        if fallback:
            toml(k, f'kinase_data_fallback = "{fallback}"')

    kinopt_case("time header is not a time", lambda k: edit(k / "data/input1.csv", ",0,1,", ",x1,1,"))
    kinopt_case("no input1", lambda k: (k / "data/input1.csv").unlink())
    kinopt_case("no network", lambda k: shutil.rmtree(k / "data/network"))
    kinopt_case("ids without its columns", lambda k: (k / "data/ids.csv").write_text("series,id\nZK,Z9ZZK4\n"))

    def unresolved(k):
        change_rows(k / "data/ids.csv", lambda r: [x[:3] + [""] + x[4:9] + ["unknown", "not found"] if x[0] == "SUB3_T30"
                                                   else x for x in r])

    kinopt_case("unresolved row", unresolved)
    kinopt_case("missing value", lambda k: change_rows(
        k / "data/input1.csv", lambda r: r[1].__setitem__(3, "") or None))
    kinopt_case("intensity without its baseline value", lambda k: (
        edit(k / "config.toml", 'value_type = "linear_fc"', 'value_type = "intensity"\nbaseline = 0'),
        change_rows(k / "data/input1.csv", lambda r: r[2].__setitem__(1, "") or None)) and None)
    kinopt_case("time_points differ", lambda k: toml(k, "time_points = [0, 1, 2]"))
    for fallback in ("", "drop", "drop_sites", "error"):
        kinopt_case(f"kinase without series {fallback}".strip(), lambda k, f=fallback: drop_kinase(k, f))
    kinopt_case("no time_unit", lambda k: edit(k / "config.toml", 'time_unit  = "min"\n', ""))
    empty = base / "kv" / "empty"
    (empty / "study").mkdir(parents=True)
    validate("kinopt empty study folder", "kinopt", "study", empty)

    # ---------------------------------------------------------------- broken TFOpt copies (separate files)
    def tfopt_case(name, change):
        d = base / "tv" / name
        shutil.copytree(py / "f", d / "f")
        change(d / "f")
        validate(f"tfopt {name}", "tfopt", "f/config.toml", d)

    def tf_toml(f, line):
        edit(f / "config.toml", 'value_type = "linear_fc"\n', f'value_type = "linear_fc"\n{line}\n')

    def cell(f, name, row, col, value):
        change_rows(f / "data" / name, lambda r: r[row].__setitem__(col, value) or None)

    def repeat(f, name, row):
        change_rows(f / "data" / name, lambda r: r + [r[row]])

    def drop_tfb(f, fallback):
        change_rows(f / "data/input1.csv", lambda r: [x for x in r if x[0] != "Z9ZZT2"])
        if fallback:
            tf_toml(f, f'tf_data_fallback = "{fallback}"')

    tfopt_case("input3 value is not a number", lambda f: cell(f, "input3.csv", 2, 3, "abc"))
    tfopt_case("input1 value is blank", lambda f: cell(f, "input1.csv", 2, 5, ""))
    tfopt_case("input1 value is inf", lambda f: cell(f, "input1.csv", 2, 5, "inf"))
    tfopt_case("duplicated input1 row", lambda f: repeat(f, "input1.csv", 2))
    tfopt_case("duplicated input3 row", lambda f: repeat(f, "input3.csv", 1))
    tfopt_case("time grid differs", lambda f: tf_toml(f, "time_points = [1, 2, 3]"))
    tfopt_case("ms time grid differs", lambda f: tf_toml(f, "ms_time_points = [1, 2]"))
    tfopt_case("input4 given", lambda f: tf_toml(f, 'input4 = "input4.csv"'))
    tfopt_case("no input3", lambda f: (f / "data/input3.csv").unlink())
    tfopt_case("no network", lambda f: shutil.rmtree(f / "data/network"))
    tfopt_case("no time_unit", lambda f: edit(f / "config.toml", 'time_unit  = "min"\n', ""))
    tfopt_case("unknown setting", lambda f: tf_toml(f, 'tf_data_fallback = "nonsense"'))
    tfopt_case("a name that is not an accession", lambda f: cell(f, "input3.csv", 1, 0, "NOTANID"))
    for fallback in ("", "drop_targets", "error"):
        tfopt_case(f"TF without series {fallback}".strip(), lambda f, v=fallback: drop_tfb(f, v))
    tfopt_case("no target left", lambda f: change_rows(f / "data/input1.csv", lambda r: r[:1]))

    # ---------------------------------------------------------------- broken TFOpt copies (study folder)
    def study_case(name, change):
        d = base / "sv" / name
        shutil.copytree(py / "s", d / "s")
        book = openpyxl.load_workbook(d / "s/data.xlsx")
        change(book)
        book.save(d / "s/data.xlsx")
        validate(f"tfopt study {name}", "tfopt", "s", d)
        compare(f"tfopt study {name}: ids-input", "tfopt", ["ids-input", "s", "--out", "e.csv"], d, outfile="e.csv")

    def put(sheet, ref, value):
        return lambda b: b[sheet].__setitem__(ref, value)

    study_case("value is text", put("mrna", "D3", "abc"))
    study_case("blank value", put("protein", "E2", None))
    study_case("gap in a site series", put("phospho", "H2", None))
    study_case("duplicated row", lambda b: b["phospho"].append([c.value for c in b["phospho"][2]]))
    study_case("protein that is no accession", put("mrna", "A2", "NOTANID"))
    study_case("site row without a gene", put("phospho", "B2", None))
    study_case("no meta sheet", lambda b: b.remove(b["meta"]))
    study_case("no mrna sheet", lambda b: b.remove(b["mrna"]))
    empty = base / "sv" / "empty"
    (empty / "s").mkdir(parents=True)
    validate("tfopt empty study folder", "tfopt", "s", empty)
    compare("tfopt empty study folder: ids-input", "tfopt", ["ids-input", "s"], empty)
    compare("ids-input no folder", "tfopt", ["ids-input", "nothing"], empty)
    compare("ids-input nothing named", "tfopt", ["ids-input"], empty)
    validate("tfopt no config.toml", "tfopt", "nothing.toml", empty)

    # ---------------------------------------------------------------- entity tables of invented old files
    e = base / "ent"
    e.mkdir()
    (e / "input1.csv").write_text('GeneID,Psite,0\nG1,S_10,1\nG1,,1\n G2 ,bad,1\n,S_1,1\nG1,S_10,2\nG1,T_5;T_7,1\n'
                                  'NA,Y_3,1\n"a,b",S10,1\n')
    (e / "input2.csv").write_text('GeneID,Psite,Kinase\nG3,Y_7,"{K1, K2}"\nG1,S_10,K1\nG4,,{}\n')
    (e / "input3.csv").write_text('GeneID,0\nG1,1\nNA,1\n,1\n G1 ,2\n"a,b",1\n')
    (e / "input4.csv").write_text("Source,Target\nT2,G1\nG1,\n")
    (e / "sites.csv").write_text("GeneID,Psite,0\nT1,,1\nT1,S_10,1\nT1,bad,1\nT1, T_3 ,1\nT1,NA,1\n")
    (e / "other.csv").write_text("a,b\n1,2\n")
    for name, args in (("input1", ["--input1", "input1.csv"]), ("input2", ["--input2", "input2.csv"]),
                       ("both", ["--input1", "input1.csv", "--input2", "input2.csv"]), ("neither", []),
                       ("wrong columns", ["--input1", "other.csv"]), ("input2 without Kinase", ["--input2", "input1.csv"]),
                       ("no such file", ["--input1", "nothing.csv"])):
        compare(f"entities {name}", "kinopt", ["entities", *args, "-o", "entities.csv"], e, outfile="entities.csv")
    compare("entities default name", "kinopt", ["entities", "--input1", "input1.csv"], e, outfile="entities.csv")
    for name, args in (("sites", ["--input1", "sites.csv"]), ("input3", ["--input3", "input3.csv"]),
                       ("input4", ["--input4", "input4.csv"]),
                       ("all", ["--input1", "sites.csv", "--input3", "input3.csv", "--input4", "input4.csv"]),
                       ("wrong columns", ["--input1", "other.csv"]), ("no such file", ["--input3", "nothing.csv"])):
        compare(f"ids-input {name}", "tfopt", ["ids-input", *args, "--out", "ids.csv"], e, outfile="ids.csv")

failed = [c["case"] for c in cases if c["status"] != "pass"]
finish("fail" if failed else "pass", reference={"kinopt": kinopt.__version__, "tfopt": tfopt.__version__},
       rule="exit code, stdout, stderr and CSV equal byte for byte (stderr not compared where the Python tool ends in "
            "a traceback)", passed=len(cases) - len(failed), total=len(cases), failed=failed, cases=cases)
