"""Gate A11 (speed, ACCEPTANCE.md): no pass rule. Wall time and peak memory (`/usr/bin/time -v`, maximum resident
set size) of the Python tools (kinopt 0.14.0, tfopt 0.4.0) and of `ptmweight` on the reference study, per tool and
mode, with the tools' defaults, plots and bundle included on both sides; the hardware, the load average before each
run, and the versions are recorded with the numbers.

Static mode is timed on both sides; smooth mode (`weight_time_mode = "smooth"`, ptmweight only: the Python tools
have none) on ptmweight. Every run works on a fresh copy of the study, so neither side reads the other's results.

Run with the reference env, on an otherwise idle machine:
    .ref-env/bin/python -I gates/a11_speed.py [--study data/Pinto2023] [--repeats 3] [--alpha-beta]
Results: gates/results/a11_speed.json; docs/BENCHMARKS.md quotes them.
"""
import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF_BIN = ROOT / ".ref-env/bin"
CLI = ROOT / "target/release/ptmweight"


def timed(cmd, cwd, log):
    """Run `cmd` under /usr/bin/time -v; (wall s, peak RSS bytes, exit code)."""
    tv = log.with_suffix(".time")
    load = os.getloadavg()
    with open(log, "w") as out:
        p = subprocess.run(["/usr/bin/time", "-v", "-o", str(tv), *map(str, cmd)], cwd=cwd, stdout=out,
                           stderr=subprocess.STDOUT)
    text = tv.read_text()
    wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text).group(1)
    secs = 0.0
    for part in wall.split(":"):
        secs = secs * 60 + float(part)
    rss = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text).group(1)) * 1024
    return {"wall_s": secs, "peak_rss_bytes": rss, "exit": p.returncode, "loadavg_before": list(load)}


def hardware():
    def first(path, key):
        for line in Path(path).read_text().splitlines():
            if line.startswith(key):
                return line.split(":", 1)[1].strip()
        return None
    return {"cpu": first("/proc/cpuinfo", "model name"), "logical_cpus": os.cpu_count(),
            "mem_total": first("/proc/meminfo", "MemTotal"), "kernel": platform.release(),
            "machine": platform.machine()}


def versions():
    def out(cmd):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return {"ptmweight_commit": out(["git", "rev-parse", "HEAD"]),
            "ptmweight_dirty": bool(out(["git", "status", "--porcelain", "--untracked-files=no"])),
            "rustc": out(["rustc", "--version"]), "python": sys.version.split()[0],
            "kinopt": out([str(REF_BIN / "python"), "-c", "import kinopt; print(kinopt.__version__)"]),
            "tfopt": out([str(REF_BIN / "python"), "-c", "import tfopt; print(tfopt.__version__)"])}


def cases(alpha_beta):
    out = []
    for tool in ("kinopt", "tfopt"):
        out.append((tool, "static", "python", None))
        out.append((tool, "static", "ptmweight", None))
        out.append((tool, "smooth alpha", "ptmweight", 'weight_time_mode = "smooth"\n'))
    if alpha_beta:
        out.append(("tfopt", "smooth alpha_beta", "ptmweight",
                    'weight_time_mode = "smooth"\nweight_time_vary = "alpha_beta"\n'))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study", type=Path, default=ROOT / "data/Pinto2023")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--alpha-beta", action="store_true", help="also tfopt smooth alpha_beta (about 30 min)")
    args = ap.parse_args()
    subprocess.run(["cargo", "build", "-q", "--release", "-p", "ptmweight-cli"], cwd=ROOT, check=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for tool, mode, side, settings in cases(args.alpha_beta):
            runs = []
            for r in range(args.repeats if mode == "static" else 1):
                case = tmp / f"{tool}-{mode.replace(' ', '_')}-{side}-{r}"
                study = case / "study"
                shutil.copytree(args.study, study)
                if settings:
                    (study / f"{tool}.toml").write_text(f"[{tool}]\n{settings}")
                if side == "python":
                    cmd = [REF_BIN / tool, "run", study, "--results-dir", case / "results"]
                else:
                    cmd = [CLI, tool, "run", study]
                m = timed(cmd, case, case / "log.txt")
                if m["exit"] != 0:
                    print((case / "log.txt").read_text()[-2000:], file=sys.stderr)
                runs.append(m)
                print(f"{tool:6} {mode:18} {side:9} run {r}: {m['wall_s']:8.1f} s  "
                      f"{m['peak_rss_bytes'] / 2**20:8.0f} MiB  exit {m['exit']}", file=sys.stderr)
            rows.append({"tool": tool, "mode": mode, "side": side, "runs": runs,
                         "median_wall_s": statistics.median(x["wall_s"] for x in runs),
                         "median_peak_rss_bytes": statistics.median(x["peak_rss_bytes"] for x in runs)})
    ok = all(x["exit"] == 0 for row in rows for x in row["runs"])
    out = {"gate": "A11", "status": "measured" if ok else "fail",
           "rule": "no pass rule (ACCEPTANCE.md): wall time and peak memory, Rust vs Python",
           "command": ".ref-env/bin/python -I gates/a11_speed.py" + (" --alpha-beta" if args.alpha_beta else ""),
           "study": args.study.name, "repeats_static": args.repeats, "hardware": hardware(), "versions": versions(),
           "settings": "tool defaults (n_jobs, plots, bundle as the study's tools set them)", "rows": rows}
    (ROOT / "gates/results/a11_speed.json").write_text(json.dumps(out, indent=1))
    print(out["status"])
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
