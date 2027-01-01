"""The compiled module (Rust, PyO3). Use it through `ptmweight.KinOpt` and `ptmweight.TFOpt`."""

from os import PathLike
from pathlib import Path
from typing import Any, Callable

import numpy as np

__version__: str
"""The version of ptmweight (the Rust crates' version)."""

def plan(tool: str, path: str | PathLike, condition: str | None = None) -> Planned:
    """Read a config.toml or a study folder as `ptmweight <tool> run PATH` reads it.

    Args:
        tool: ``"kinopt"`` or ``"tfopt"``.
        path: The tool's config.toml, or a study folder.
        condition: The study's condition to fit, if it has several.
    """

class Planned:
    """A planned run: the settings and inputs of a config.toml or a study folder, as `ptmweight <tool> run` reads
    them."""

    @property
    def tool(self) -> str:
        """``"kinopt"`` or ``"tfopt"``."""
    @property
    def results_dir(self) -> Path:
        """The results folder of the plan (where `ptmweight <tool> run` writes)."""
    def run(self, threads: int | None = None, kernel: str = "auto",
            progress: Callable[[dict[str, Any]], object] | None = None, plots: bool | None = None,
            bundle: bool | None = None, png: bool = False) -> RunResult:
        """Fit; nothing is written until `RunResult.write`. The arguments are those of `ptmweight.KinOpt.run`."""

class RunResult:
    """The result of a run (`KinOpt.run`, `TFOpt.run`), static or smooth.

    The sheets are dicts of columns: column name to a 1-D NumPy array, in the Python tool's row order; float64
    (missing = NaN), int64 and bool when complete, otherwise object arrays (str, and None for a missing value).
    """

    @property
    def tool(self) -> str:
        """``"kinopt"`` or ``"tfopt"``."""
    @property
    def results_dir(self) -> Path:
        """The results folder of the plan; `write()` writes there by default."""
    @property
    def created_utc(self) -> str:
        """The run's time (``created_utc`` of run_config.json and the manifest)."""
    @property
    def observed(self) -> dict[str, np.ndarray]:
        """The Observed sheet."""
    @property
    def estimated(self) -> dict[str, np.ndarray]:
        """The Estimated sheet."""
    @property
    def residuals(self) -> dict[str, np.ndarray]:
        """The Residuals sheet."""
    @property
    def alpha(self) -> dict[str, np.ndarray]:
        """The Alpha Values sheet."""
    @property
    def beta(self) -> dict[str, np.ndarray]:
        """The Beta Values sheet."""
    @property
    def front(self) -> dict[str, np.ndarray] | None:
        """The smooth mode's front (the Pareto Front sheet, one row per point); None for a static run."""
    @property
    def objective(self) -> float:
        """The objective of the selected start."""
    @property
    def selected_start(self) -> int:
        """The start id of the selected start."""
    @property
    def success(self) -> bool:
        """The selected fit converged and is feasible (TFOpt's ``result.success``)."""
    @property
    def accepted(self) -> bool:
        """The selected fit is accepted (success, constraint residual and the KKT verdict)."""
    @property
    def warnings(self) -> list[dict[str, str]]:
        """Every change to the input and every override, as ``{"code", "message"}`` (they are in the manifest
        too)."""
    @property
    def manifest(self) -> dict[str, Any]:
        """The run bundle's manifest for the plan's results folder, as a dict (also with ``bundle = false``)."""
    def write(self, results_dir: str | PathLike | None = None) -> Path:
        """Write the results into ``results_dir`` (default: the plan's), exactly as `ptmweight <tool> run` does.

        Returns:
            The folder written.
        """
