"""`ptmweight.KinOpt` / `ptmweight.TFOpt` (spec §9): runs on the invented fixtures, the result against the bundle
and against `ptmweight <tool> run`, threads, progress, refusals, and the Pinto2023 parity of `.estimated`."""
import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

import ptmweight
from ptmweight import KinOpt, TFOpt

from conftest import CASES, FIXED, FIXTURES, ROOT

TOOLS = {"kinopt": KinOpt, "tfopt": TFOpt}
#: Measured, not computed: wall time differs between two runs of the same input.
MEASURED = {"runtime_s"}


def open_case(tool, path):
    cls = TOOLS[tool]
    return cls.from_study(path) if path.is_dir() else cls.from_config(path)


def time_columns(sheet):
    def is_time(c):
        try:
            float(c)
            return True
        except ValueError:
            return False
    return [c for c in sheet if is_time(c)]


def same_bits(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return False
    na, nb = np.isnan(a), np.isnan(b)
    return bool((na == nb).all() and (a[~na].view(np.uint64) == b[~nb].view(np.uint64)).all())


def bundle_tables(zpath):
    z = zipfile.ZipFile(zpath)
    out = {}
    for n in z.namelist():
        rel = n.split("/", 1)[1]
        if rel.endswith(".parquet"):
            out[rel] = pq.read_table(io.BytesIO(z.read(n)))
        elif rel.endswith(".npy"):
            out[rel] = np.load(io.BytesIO(z.read(n)))
    return out


def all_files(d):
    return sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file())


def sheets(r):
    return {"observed": r.observed, "estimated": r.estimated, "residuals": r.residuals, "alpha": r.alpha,
            "beta": r.beta}


def assert_same_sheets(a, b):
    for name, sa in sheets(a).items():
        sb = sheets(b)[name]
        assert list(sa) == list(sb), name
        for col in sa:
            x, y = sa[col], sb[col]
            if x.dtype.kind == "f":
                assert same_bits(x, y), f"{name}.{col}"
            else:
                assert x.tolist() == y.tolist(), f"{name}.{col}"


# ------------------------------------------------------------------------------------------------- runs


@pytest.mark.parametrize("case", sorted(CASES))
def test_run_on_each_fixture(make_case, case):
    tool, path = make_case(case)
    r = open_case(tool, path).run(plots=False)
    assert r.tool == tool
    assert np.isfinite(r.objective)
    assert isinstance(r.selected_start, int)
    assert r.front is None
    for name, sheet in sheets(r).items():
        assert sheet, name
        n = {len(v) for v in sheet.values()}
        assert len(n) == 1 and n.pop() > 0, name
        assert all(isinstance(v, np.ndarray) for v in sheet.values()), name
    weight = "Alpha" if tool == "kinopt" else "Value"
    assert r.alpha[weight].dtype == np.float64
    assert any(w["code"] == "api_override" and w["message"].startswith("plots = false from plots=False")
               for w in r.warnings)
    m = r.manifest
    assert isinstance(m, dict)
    codes = [w["code"] for w in m["warnings"]]
    for w in r.warnings:
        assert w["code"] in codes
    assert r.created_utc == FIXED
    assert not r.results_dir.exists(), "run() writes nothing"


@pytest.mark.parametrize("case", sorted(CASES))
def test_arrays_equal_bundle_tables(make_case, case):
    tool, path = make_case(case)
    r = open_case(tool, path).run(plots=False)
    out = r.write()
    assert out == r.results_dir
    run = out.name
    t = bundle_tables(out / f"{run}.{tool}.zip")
    weight = "Alpha" if tool == "kinopt" else "Value"
    beta = "Beta" if tool == "kinopt" else "Value"
    assert same_bits(r.alpha[weight], t["tables/edge_weights.parquet"].column("alpha").to_numpy())
    assert same_bits(r.beta[beta], t["tables/regulator_weights.parquet"].column("beta").to_numpy())
    long = ["observed", "estimated"] + (["residuals"] if tool == "tfopt" else [])
    for name in long:
        sheet = sheets(r)[name]
        times = time_columns(sheet)
        # the bundle's long tables run time by time over the sheet's rows
        wide = np.concatenate([sheet[c] for c in times])
        table = t[f"tables/{name}.parquet"]
        assert same_bits(wide, table.column("value").to_numpy(zero_copy_only=False)), name
        assert np.array_equal(np.repeat([float(c) for c in times], len(sheet[times[0]])),
                              table.column("time").to_numpy())
    # the written manifest is `.manifest`
    with zipfile.ZipFile(out / f"{run}.{tool}.zip") as z:
        assert json.loads(z.read(f"{run}.{tool}/manifest.json")) == r.manifest


@pytest.mark.parametrize("case", ["kinopt-example", "tfopt-example-study", "tfopt-example-files"])
def test_write_equals_cli_run(make_case, cli, case):
    tool, path = make_case(case)
    plan = open_case(tool, path)
    dest = plan.results_dir
    runs = []
    for i in range(2):
        cli(tool, "run", path)
        runs.append(dest.parent / f"cli{i}")
        dest.rename(runs[-1])
        time.sleep(1.1)  # a clock-dependent byte shows up as a difference
    r = plan.run()
    assert r.write() == dest
    files = all_files(dest)
    assert files == all_files(runs[0]) == all_files(runs[1])
    byte_equal = 0
    for f in files:
        a, b = (runs[0] / f).read_bytes(), (runs[1] / f).read_bytes()
        if a == b:  # the CLI's own runs agree: so must ours
            assert (dest / f).read_bytes() == a, f
            byte_equal += 1
    assert byte_equal > len(files) // 2
    zname = f"{dest.name}.{tool}.zip"
    ours, theirs = bundle_tables(dest / zname), bundle_tables(runs[0] / zname)
    assert sorted(ours) == sorted(theirs)
    for k, v in ours.items():
        w = theirs[k]
        if isinstance(v, np.ndarray):
            assert v.dtype == w.dtype and v.shape == w.shape and v.tobytes() == w.tobytes(), k
            continue
        assert v.schema == w.schema, k
        for col in v.column_names:
            if col in MEASURED:
                continue
            assert v.column(col).equals(w.column(col)), f"{k}: {col}"


@pytest.mark.parametrize("case", ["kinopt-example", "tfopt-example-study"])
def test_threads_one_equals_default(make_case, case):
    tool, path = make_case(case)
    plan = open_case(tool, path)
    one, default = plan.run(threads=1, plots=False), plan.run(plots=False)
    assert one.objective == default.objective and one.selected_start == default.selected_start
    assert_same_sheets(one, default)
    assert any(w["message"].startswith("n_jobs = 1 from threads=1") for w in one.warnings)


def test_progress_callback(make_case):
    tool, path = make_case("kinopt-example")
    events = []
    r = KinOpt.from_config(path).run(plots=False, progress=events.append)
    assert events[0] == {"event": "stage", "stage": "inputs", "message": "reading the inputs"}
    starts = [e for e in events if e["event"] == "start"]
    assert sorted(e["done"] for e in starts) == [1, 2, 3]
    assert {e["total"] for e in starts} == {3}
    assert {"event": "stage", "stage": "fit", "message": "fitting the starts"} in events
    assert np.isfinite(r.objective)


def test_progress_exception_is_raised(make_case):
    tool, path = make_case("tfopt-example-study")

    def stop(e):
        if e["event"] == "start":
            raise KeyError("stop here")
    with pytest.raises(KeyError, match="stop here"):
        TFOpt.from_study(path).run(plots=False, progress=stop)


# --------------------------------------------------------------------------------------------- refusals


def test_refusal_raises_value_error_with_the_message(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[kinopt]\nvalue_type = "linear_fc"\n')
    with pytest.raises(ValueError, match=r"does not declare \[kinopt\] time_unit"):
        KinOpt.from_config(cfg)


def test_input_refusal_at_run_raises_value_error(make_case):
    tool, path = make_case("kinopt-example")
    text = path.read_text()
    assert 'loss_type = "weighted"' in text
    path.write_text(text.replace('loss_type = "weighted"', 'loss_type = "no such loss"'))
    with pytest.raises(ValueError, match="no such loss"):
        KinOpt.from_config(path).run(plots=False)


def test_front_end_refusals(make_case, tmp_path):
    tool, path = make_case("kinopt-example")
    plan = KinOpt.from_config(path)
    with pytest.raises(ValueError, match="kernel"):
        plan.run(kernel="nope")
    with pytest.raises(ValueError, match="threads must be a count"):
        plan.run(threads=0)
    with pytest.raises(ValueError, match="png=True"):
        plan.run(plots=False, png=True)
    with pytest.raises(FileNotFoundError):
        KinOpt.from_config(tmp_path / "missing.toml")
    with pytest.raises(ValueError, match="from_study"):
        KinOpt.from_config(path.parent)
    with pytest.raises(ValueError, match="from_config"):
        TFOpt.from_study(path)


def test_write_failure_raises_os_error(make_case, tmp_path):
    tool, path = make_case("tfopt-example-study")
    r = TFOpt.from_study(path).run(plots=False, bundle=False)
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    with pytest.raises(OSError):
        r.write(blocker / "results")


def test_version():
    assert ptmweight.__version__ == "0.1.0"


# --------------------------------------------------------------------------------------------- Pinto2023


def _pinto2023():
    if "PTMWEIGHT_PINTO2023" in os.environ:
        return Path(os.environ["PTMWEIGHT_PINTO2023"])
    local = ROOT / "data/Pinto2023"
    if local.is_dir():
        return local
    try:  # a worktree: the main checkout's data/
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                                capture_output=True, text=True, check=True).stdout.strip()
        return Path(common).parent / "data/Pinto2023"
    except (OSError, subprocess.CalledProcessError):
        return local


PINTO2023 = _pinto2023()


@pytest.mark.skipif(not PINTO2023.is_dir(), reason=f"the Pinto2023 study is absent ({PINTO2023}; it is git-ignored "
                                                     "data; set PTMWEIGHT_PINTO2023 to its folder)")
@pytest.mark.parametrize("tool", ["kinopt", "tfopt"])
def test_pinto2023_estimated_equals_cli(cli, tmp_path, tool):
    import openpyxl
    study = tmp_path / "Pinto2023"
    shutil.copytree(PINTO2023, study, ignore=shutil.ignore_patterns("results_*"))
    plan = TOOLS[tool].from_study(study)
    cli(tool, "run", study, "--no-plots", "--no-bundle")
    wb = openpyxl.load_workbook(plan.results_dir / f"{tool}_results.xlsx", read_only=True)
    rows = list(wb["Estimated"].iter_rows(values_only=True))
    header, body = [str(h) for h in rows[0]], rows[1:]
    est = plan.run(plots=False, bundle=False).estimated
    assert list(est) == header
    for j, col in enumerate(header):
        values = [row[j] for row in body]
        if est[col].dtype.kind == "f":
            assert same_bits(est[col], [np.nan if v is None else v for v in values]), col
        else:
            assert est[col].tolist() == values, col


def test_ctrl_c_stops_the_wait(make_case):
    """A SIGINT during the fit raises KeyboardInterrupt from the waiting thread (the GIL is released while it
    waits); here simulated from the progress callback, which then sleeps so the wait sees it."""
    import _thread
    tool, path = make_case("kinopt-example")

    def interrupt(e):
        if e["event"] == "start":
            _thread.interrupt_main()
            time.sleep(0.3)
    with pytest.raises(KeyboardInterrupt):
        KinOpt.from_config(path).run(plots=False, threads=1, progress=interrupt)


# ------------------------------------------------------------------------------------------------- smooth mode


def test_smooth_run_has_a_front_and_writes_contract_1_3(tmp_path):
    """weight_time_mode = "smooth" (spec §6): `.front` is the Pareto Front sheet; the bundle is contract 1.3."""
    shutil.copytree(FIXTURES / "kinopt/smooth_files", tmp_path / "data")
    cfg = tmp_path / "config.toml"
    cfg.write_text('[kinopt]\ntime_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 4\n'
                   'weight_time_mode = "smooth"\nweight_time_max_points = 8\n')
    r = KinOpt.from_config(cfg).run(plots=False)
    f = r.front
    assert f is not None
    n = {len(v) for v in f.values()}
    assert len(n) == 1 and n.pop() >= 2
    assert int(np.sum(f["selected"])) == 1
    out = tmp_path / "out"
    r.write(out)
    zpath = next(out.glob("*.kinopt.zip"))
    z = zipfile.ZipFile(zpath)
    m = json.loads(z.read(next(x for x in z.namelist() if x.endswith("/manifest.json"))))
    assert m["bundle_schema"] == "1.3"
    assert m["smooth"]["n_points"] == len(f["point"])
