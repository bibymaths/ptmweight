"""ptmweight: KinOpt (kinase -> phosphosite) and TFOpt (TF -> mRNA) weights, in Rust.

Static mode, from the files the command line reads::

    from ptmweight import KinOpt, TFOpt
    result = KinOpt.from_config("config.toml").run()     # or KinOpt.from_study("study")
    result.alpha["Alpha"]                                  # NumPy arrays, KinOpt's row order
    result.write()                                         # what `ptmweight kinopt run config.toml` writes

`run` fits without writing; `write` writes the results folder, the run bundle, the figures and the network
exports exactly as `ptmweight <tool> run` does. Smooth mode is set in the config; `result.front` is then the
Pareto front. The sheets are dicts of columns (column name to a 1-D NumPy
array); text columns are object arrays. No pandas is needed.
"""
from __future__ import annotations

import errno
from os import PathLike
from pathlib import Path
from typing import Callable

from ptmweight._ptmweight import Planned, RunResult, __version__, plan as _plan

__all__ = ["KinOpt", "TFOpt", "RunResult", "__version__"]


class _Tool:
    _tool = ""

    def __init__(self, planned: Planned):
        self._planned = planned

    @classmethod
    def _open(cls, path, condition, folder: bool):
        p = Path(path).expanduser()
        if not p.exists():
            raise FileNotFoundError(errno.ENOENT, "no such file or folder", str(p))
        if p.is_dir() != folder:
            other = "from_study" if p.is_dir() else "from_config"
            raise ValueError(f"{p} is {'a folder' if p.is_dir() else 'a file'}: open it with {cls.__name__}.{other}")
        return cls(_plan(cls._tool, p, condition))

    @classmethod
    def from_config(cls, path: str | PathLike, condition: str | None = None):
        """The tool's config.toml, read as `ptmweight <tool> run config.toml` reads it.

        Args:
            path: The config.toml.
            condition: TFOpt: the condition of the study the config names, if it has several.
        """
        return cls._open(path, condition, folder=False)

    @classmethod
    def from_study(cls, path: str | PathLike, condition: str | None = None):
        """A study folder, read as `ptmweight <tool> run STUDY` reads it (results in the study's results folder).

        Args:
            path: The study folder.
            condition: The study's condition to fit, if it has several.
        """
        return cls._open(path, condition, folder=True)

    @property
    def results_dir(self) -> Path:
        """Where `write()` writes by default (as `ptmweight <tool> run`)."""
        return self._planned.results_dir

    def run(self, *, threads: int | None = None, kernel: str = "auto",
            progress: Callable[[dict], object] | None = None, plots: bool | None = None,
            bundle: bool | None = None, png: bool = False) -> RunResult:
        """Fit; nothing is written until `RunResult.write`.

        Args:
            threads: Threads of the multistart (overrides n_jobs; default: n_jobs, -1 = every core). Results do
                not depend on it.
            kernel: auto, scalar, avx2, neon or simd128 (all give the same bits).
            progress: Called with each progress event, a dict: ``{"event": "stage", "stage", "message"}``,
                ``{"event": "start", "done", "total"}``, ``{"event": "front_point", "done", "total"}`` (smooth mode). An exception in it stops the run and is raised.
            plots: Draw the figures (overrides the settings' plots).
            bundle: Write the run bundle (overrides the settings' bundle).
            png: Also draw the figures as PNG.

        Each override is a Warning (``api_override``) in ``warnings`` and in the manifest.
        """
        return self._planned.run(threads, kernel, progress, plots, bundle, png)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(results_dir={str(self.results_dir)!r})"


class KinOpt(_Tool):
    """KinOpt: kinase -> phosphosite weights, static (KinOpt 0.14.0's fit) or smooth (set in the config)."""

    _tool = "kinopt"


class TFOpt(_Tool):
    """TFOpt: TF -> mRNA weights, static (TFOpt 0.4.0's fit) or smooth (set in the config)."""

    _tool = "tfopt"
