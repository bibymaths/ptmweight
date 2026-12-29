"""Fixtures of the Python front end's tests: the invented examples (`ptmweight <tool> example`) and the core's
invented fixtures, in a temporary folder; the CLI binary to compare with (`cargo build --release -p
ptmweight-cli`). The run's time is fixed (PTMWEIGHT_CREATED_UTC) for the CLI and the module alike."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXED = "2026-12-28T00:00:00Z"
os.environ["PTMWEIGHT_CREATED_UTC"] = FIXED
FIXTURES = ROOT / "crates/ptmweight-core/tests/fixtures"


def cli_binary() -> Path:
    exe = Path(os.environ.get("PTMWEIGHT_CLI", ROOT / "target/release/ptmweight"))
    if not exe.is_file():
        pytest.fail(f"{exe} is missing: build it with `cargo build --release -p ptmweight-cli` (or set PTMWEIGHT_CLI)")
    return exe


@pytest.fixture(scope="session")
def cli():
    exe = cli_binary()

    def run(*args, check=True):
        p = subprocess.run([str(exe), *map(str, args)], capture_output=True, text=True,
                           env=dict(os.environ, PTMWEIGHT_CREATED_UTC=FIXED))
        if check and p.returncode != 0:
            raise AssertionError(f"ptmweight {' '.join(map(str, args))}: exit {p.returncode}\n{p.stdout}\n{p.stderr}")
        return p
    return run


#: (id, tool, kind, how to make it in a folder): kind is "config" (a file) or "study" (a folder).
def _kinopt_example(cli, d):
    cli("kinopt", "example", d, "--n-starts", "3")
    return d / "config.toml"


def _tfopt_example(cli, d):
    cli("tfopt", "example", d, "--n-starts", "3")
    return d


def _tfopt_example_files(cli, d):
    cli("tfopt", "example", d, "--n-starts", "3", "--separate-files")
    return d / "config.toml"


def _kinopt_files(cli, d):
    shutil.copytree(FIXTURES / "kinopt/files", d / "data")
    (d / "config.toml").write_text('[kinopt]\ntime_unit = "min"\nvalue_type = "linear_fc"\nn_starts = 4\n')
    return d / "config.toml"


def _tfopt_files(cli, d):
    shutil.copytree(FIXTURES / "tfopt/example_files", d, dirs_exist_ok=True)
    return d / "config.toml"


def _tfopt_study(cli, d):
    shutil.copytree(FIXTURES / "tfopt/example_study", d / "study")
    return d / "study"


CASES = {
    "kinopt-example": ("kinopt", _kinopt_example),
    "kinopt-files": ("kinopt", _kinopt_files),
    "tfopt-example-study": ("tfopt", _tfopt_example),
    "tfopt-example-files": ("tfopt", _tfopt_example_files),
    "tfopt-fixture-files": ("tfopt", _tfopt_files),
    "tfopt-fixture-study": ("tfopt", _tfopt_study),
}


@pytest.fixture
def make_case(cli, tmp_path):
    """make_case(name) -> (tool, path to the config.toml or study folder), in a fresh folder."""
    def make(name, sub="case"):
        tool, how = CASES[name]
        d = tmp_path / sub
        d.mkdir()
        return tool, how(cli, d)
    return make
