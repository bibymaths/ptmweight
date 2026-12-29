"""Gate A6, checker part: `ptmweight check-bundle` (Rust, contract 1.2 copied into
crates/ptmweight-core/contract) agrees with the Python tools' own `check_bundle` (`kinopt.bundle.contract`,
`tfopt.bundle.contract`).

Cases: the 10 bundles of `gates/a6_bundle.py` (2 smooth, contract 1.3) (both checkers must pass them, with the same error and warning
lists), and, for the first bundle of each tool, tampered copies that both checkers must fail: a changed table byte,
an unlisted file, a listed file removed, a wrong sha256 in the manifest. For every case the verdicts must agree, and
the error lists are compared text for text (recorded; a difference in wording is reported, the verdict decides).

Run with the reference env (kinopt 0.14.0, tfopt 0.4.0):
    .ref-env/bin/python -I gates/a6_check.py
"""
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "gates"))
from a6_bundle import KINOPT_CASES, TFOPT_CASES, check  # noqa: E402

BIN = ROOT / "target/release/ptmweight"


def ours(path):
    p = subprocess.run([str(BIN), "check-bundle", str(path)], capture_output=True, text=True)
    lines = p.stdout.splitlines()
    return {"ok": p.returncode == 0, "exit": p.returncode,
            "errors": [x[len("error: "):] for x in lines if x.startswith("error: ")],
            "warnings": [x[len("warning: "):] for x in lines if x.startswith("warning: ")]}


def tampered(zpath, tmp, tool):
    src = zipfile.ZipFile(zpath)
    names = src.namelist()
    root = names[0].split("/")[0]
    table = next(n for n in names if n.endswith("tables/edge_weights.parquet"))
    out = []
    for kind in ("changed table", "unlisted file", "missing file", "wrong sha256"):
        p = tmp / f"{tool}_{kind.replace(' ', '_')}.zip"
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            for n in names:
                data = src.read(n)
                if kind == "changed table" and n == table:
                    data = data[:-9] + bytes([data[-9] ^ 1]) + data[-8:]
                if kind == "missing file" and n == table:
                    continue
                if kind == "wrong sha256" and n == f"{root}/manifest.json":
                    m = json.loads(data)
                    m["files"][0]["sha256"] = "0" * 64
                    data = json.dumps(m, indent=2).encode()
                z.writestr(n, data)
            if kind == "unlisted file":
                z.writestr(f"{root}/tables/extra.parquet", b"x")
        out.append((kind, p))
    return out


def compare(case, tool, path, expect_ok, tmp=None):
    """`tmp`: a 1.3 bundle, checked by the tool's checker with ptmweight's 1.3 contract beside its own (A6)."""
    py, rs = check(path, tool, tmp), ours(path)
    return {"case": case, "tool": tool, "expected_ok": expect_ok, "python_ok": py["ok"], "ptmweight_ok": rs["ok"],
            "agree": py["ok"] == rs["ok"] == expect_ok, "errors_equal": py["errors"] == rs["errors"],
            "warnings_equal": py["warnings"] == rs["warnings"], "python_errors": py["errors"][:5],
            "ptmweight_errors": rs["errors"][:5]}


def main():
    for args in (["--example", "kinopt_run"], ["--example", "tfopt_run"]):
        subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-core", *args], cwd=ROOT, check=True)
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-cli"], cwd=ROOT, check=True)
    results = []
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
                schema = json.loads(zipfile.ZipFile(zpath).read(f"{run.name}.{tool}/manifest.json"))["bundle_schema"]
                c13 = tmp if schema == "1.3" else None
                results.append(compare(case, tool, zpath, True, c13))
                if i == 0 or c13:
                    for kind, p in tampered(zpath, tmp, tool):
                        results.append(compare(f"{case}: {kind}", tool, p, False, c13))
                print(f"{case:50} agree {results[-1]['agree']}", file=sys.stderr)
    status = "pass" if all(r["agree"] for r in results) else "fail"
    out = {"gate": "A6 (checker)", "status": status, "contract": "1.2; 1.3 for the smooth cases",
           "command": ".ref-env/bin/python -I gates/a6_check.py", "results": results,
           "error_lists_equal": sum(r["errors_equal"] for r in results), "cases": len(results)}
    (ROOT / "gates/results/a6_check.json").write_text(json.dumps(out, indent=1))
    print(status)
    sys.exit(0 if status == "pass" else 1)


if __name__ == "__main__":
    main()
