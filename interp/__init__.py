"""Quantitative interpretability evaluation for DT-PBO.

The package is intentionally separate from the optimization runners: metrics
operate on saved comparison datasets. The phases kept here refit only the
final surrogate of each run. Every metric is grounded in a published
evaluation procedure; see ``interp/METHODS.md`` for the metric-to-source map
and :mod:`interp.run_all` for the command-line entry point.
"""

from .common import BENCHMARKS, METRIC_SEED_BASE, Benchmark

__all__ = ["BENCHMARKS", "METRIC_SEED_BASE", "Benchmark"]
