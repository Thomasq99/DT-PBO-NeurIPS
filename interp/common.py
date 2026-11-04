from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable
import os
import random

import numpy as np

from optimization_test_functions import (
    braninmodif,
    dejong5,
    hart6_not_scaled,
    holder,
    levy_nD,
    michalewicz_utility,
    rosen,
    schwefel,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "interpretability"
DATASET_ROOT = RESULTS_ROOT / "datasets"
TABLES_ROOT = PROJECT_ROOT / "tables"
FIGURES_ROOT = PROJECT_ROOT / "figures"
METRIC_SEED_BASE = 1000


@dataclass(frozen=True)
class Benchmark:
    name: str
    display_name: str
    dim: int
    bounds: tuple[tuple[float, float], ...]
    utility: Callable[[np.ndarray], np.ndarray]


BENCHMARKS: tuple[Benchmark, ...] = (
    Benchmark("hart6D", "Hartmann 6D", 6, ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)), hart6_not_scaled),
    Benchmark("Rosenbrock5D", "Rosenbrock 5D", 5, ((-5.0, 10.0), (-5.0, 10.0), (-5.0, 10.0), (-5.0, 10.0), (-5.0, 10.0)), rosen),
    Benchmark("Branin2D", "Branin 2D", 2, ((-5.0, 10.0), (0.0, 15.0)), braninmodif),
    Benchmark("Schwefel5D", "Schwefel 5D", 5, ((-500.0, 500.0), (-500.0, 500.0), (-500.0, 500.0), (-500.0, 500.0), (-500.0, 500.0)), schwefel),
    Benchmark("Levy2D", "Levy 2D", 2, ((-10.0, 10.0), (-10.0, 10.0)), levy_nD),
    Benchmark("Michalewicz5D", "Michalewicz 5D", 5, ((0.0, float(np.pi)),) * 5, michalewicz_utility),
    Benchmark("Holder2D", "Holder 2D", 2, ((-10.0, 10.0), (-10.0, 10.0)), holder),
    Benchmark(
        "DeJong2D",
        "De Jong N.5 2D",
        2,
        ((-65.536, 65.536), (-65.536, 65.536)),
        dejong5,
    ),
)

BENCHMARK_BY_NAME = {problem.name: problem for problem in BENCHMARKS}


def metric_seed(run_id: int) -> int:
    return METRIC_SEED_BASE + int(run_id)


def seed_everything(seed: int) -> None:
    """Set the random sources used by the repository without requiring torch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)


def ensure_output_dirs(
    results_root: Path = RESULTS_ROOT,
    tables_root: Path = TABLES_ROOT,
    figures_root: Path = FIGURES_ROOT,
) -> None:
    for path in (results_root, results_root / "datasets", tables_root, figures_root):
        path.mkdir(parents=True, exist_ok=True)


def select_benchmarks(names: Iterable[str] | None) -> tuple[Benchmark, ...]:
    if not names:
        return BENCHMARKS
    selected = []
    for name in names:
        if name not in BENCHMARK_BY_NAME:
            choices = ", ".join(BENCHMARK_BY_NAME)
            raise ValueError(f"Unknown benchmark {name!r}; choose from {choices}.")
        selected.append(BENCHMARK_BY_NAME[name])
    return tuple(selected)


def configure_worker_threads(n_threads: int = 1) -> None:
    """Prevent process-level parallelism from multiplying BLAS/Torch threads."""
    n_threads = max(1, int(n_threads))
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(n_threads)
    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(n_threads)
    if hasattr(torch, "set_num_interop_threads"):
        try:
            torch.set_num_interop_threads(n_threads)
        except RuntimeError:
            pass
