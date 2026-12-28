"""Gate A13 (examples): `ptmweight kinopt example` and `ptmweight tfopt example` (study folder, and
`--separate-files`) write the same invented projects as KinOpt 0.14.0 `kinopt.examples.write_example` and TFOpt 0.4.0
`tfopt.examples.write_example_study` / `write_example` (n_starts 4 and 7).

What is compared, file by file (both sides into temporary folders):
  - the file set (relative paths);
  - text files (config.toml, tfopt.toml, *.csv): byte for byte;
  - manifest.json of the networks: byte for byte, except TFOpt's `created` (convert-input4 writes the clock's time),
    which is compared as a pattern (`YYYY-MM-DDTHH:MM:SS+00:00`) and then set equal;
  - Parquet (nodes, edges): the column names in order, the row count and every value (`to_pylist`; floats as their
    64-bit patterns; nulls in the same places). The Arrow types are recorded as information: pandas writes
    `large_string` and an all-None object column as `null`, ptmweight writes `string` (Parquet bytes cannot match
    pyarrow's writer);
  - data.xlsx: the sheet names in order and every cell's value and Python type (openpyxl, floats as 64-bit patterns).
    Cell styles are not compared.

Run with the reference env (kinopt 0.14.0, tfopt 0.4.0):
    .ref-env/bin/python -I gates/a13_examples.py
"""
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import openpyxl
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "target/release/ptmweight"
CREATED = re.compile(r'"created": "\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+00:00"')


def files(d):
    return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())


def bits(v):
    if isinstance(v, float):
        return ("f", struct.unpack("<Q", struct.pack("<d", v))[0])
    return (type(v).__name__, v)


def compare_file(rel, a, b):
    """'equal' or what differs; `a` Python's, `b` ours."""
    if rel.endswith(".parquet"):
        ta, tb = pq.read_table(a), pq.read_table(b)
        if ta.column_names != tb.column_names:
            return f"columns {ta.column_names} vs {tb.column_names}"
        if ta.num_rows != tb.num_rows:
            return f"rows {ta.num_rows} vs {tb.num_rows}"
        bad = [c for c in ta.column_names
               if [bits(v) for v in ta.column(c).to_pylist()] != [bits(v) for v in tb.column(c).to_pylist()]]
        return "equal" if not bad else f"values differ in {bad}"
    if rel.endswith(".xlsx"):
        wa, wb = openpyxl.load_workbook(a), openpyxl.load_workbook(b)
        if wa.sheetnames != wb.sheetnames:
            return f"sheets {wa.sheetnames} vs {wb.sheetnames}"
        for name in wa.sheetnames:
            ra = [[bits(c) for c in row] for row in wa[name].iter_rows(values_only=True)]
            rb = [[bits(c) for c in row] for row in wb[name].iter_rows(values_only=True)]
            if ra != rb:
                return f"sheet {name}: cells differ"
        return "equal"
    da, db = a.read_bytes(), b.read_bytes()
    if rel.endswith("manifest.json"):
        ma, mb = CREATED.findall(da.decode()), CREATED.findall(db.decode())
        if len(ma) != len(mb):
            return "created: one side has no clock time"
        if ma:
            da = CREATED.sub('"created": "T"', da.decode()).encode()
            db = CREATED.sub('"created": "T"', db.decode()).encode()
    return "equal" if da == db else "bytes differ"


def types(d):
    return {p.relative_to(d).as_posix(): {f.name: str(f.type) for f in pq.read_schema(p)}
            for p in sorted(d.rglob("*.parquet"))}


def main():
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-cli"], cwd=ROOT, check=True)
    from kinopt.examples import write_example as kinopt_example
    from tfopt.examples import write_example as tfopt_files, write_example_study as tfopt_study
    cases = []
    for n in (4, 7):
        cases += [
            (f"kinopt example, n_starts {n}", lambda d, n=n: kinopt_example(d, n_starts=n), ["kinopt", "example"], n),
            (f"tfopt example (study), n_starts {n}", lambda d, n=n: tfopt_study(d, n_starts=n), ["tfopt", "example"], n),
            (f"tfopt example --separate-files, n_starts {n}", lambda d, n=n: tfopt_files(d, n_starts=n),
             ["tfopt", "example", "--separate-files"], n),
        ]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for i, (case, python, args, n) in enumerate(cases):
            py, rs = tmp / f"py{i}", tmp / f"rs{i}"
            python(py)
            subprocess.run([str(BIN), *args, str(rs), "--n-starts", str(n)], check=True, capture_output=True)
            fa, fb = files(py), files(rs)
            per_file = {rel: compare_file(rel, py / rel, rs / rel) for rel in fa if rel in fb}
            ok = fa == fb and all(v == "equal" for v in per_file.values())
            results.append({"case": case, "ok": ok, "files_python": fa, "files_ptmweight": fb, "files": per_file,
                            "parquet_types_information": {"python": types(py), "ptmweight": types(rs)}})
            print(f"{case:50} {'ok' if ok else 'DIFFER'}", file=sys.stderr)
    status = "pass" if all(r["ok"] for r in results) else "fail"
    out = {"gate": "A13", "status": status, "command": ".ref-env/bin/python -I gates/a13_examples.py",
           "compared": __doc__.split("What is compared, file by file (both sides into temporary folders):")[1]
           .split("Run with")[0].strip(),
           "results": results}
    (ROOT / "gates/results/a13_examples.json").write_text(json.dumps(out, indent=1))
    print(status)
    sys.exit(0 if status == "pass" else 1)


if __name__ == "__main__":
    main()
