from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence
import json

import numpy as np
import pandas as pd

from .artifacts import DatasetArtifact
from .common import RESULTS_ROOT
from .models import fit_dt


CORE_METRICS = (
    "n_leaves",
    "n_internal_nodes",
    "max_depth",
    "n_features_used",
    "n_features_used_over_d",
    "avg_decision_path_length",
)


def unwrap_tree(tree_or_wrapper: Any) -> Any:
    """Restore the wrapper handling used by the historical tree-stats code."""
    tree = tree_or_wrapper
    while hasattr(tree, "tree"):
        next_tree = getattr(tree, "tree")
        if next_tree is tree:
            break
        tree = next_tree
    return tree


def iter_nodes(
    tree_or_wrapper: Any,
    *,
    depth: int = 0,
    path: str = "",
) -> Iterator[tuple[Any, int, str]]:
    tree = unwrap_tree(tree_or_wrapper)
    yield tree, depth, path
    if not tree.is_leaf:
        if tree.left is not None:
            yield from iter_nodes(tree.left, depth=depth + 1, path=path + "L")
        if tree.right is not None:
            yield from iter_nodes(tree.right, depth=depth + 1, path=path + "R")


def collect_split_counts(tree_or_wrapper: Any) -> dict[int, int]:
    """Use the original model traversal when available, with a public fallback."""
    tree = unwrap_tree(tree_or_wrapper)
    if hasattr(tree, "_collect_split_counts_recursive"):
        counts = {}
        tree._collect_split_counts_recursive(counts)
        return {int(key): int(value) for key, value in counts.items()}
    return dict(
        Counter(
            int(node.split_feature_idx)
            for node, _, _ in iter_nodes(tree)
            if not node.is_leaf
        )
    )


def collect_path_feature_signatures(tree_or_wrapper: Any) -> set[tuple[str, int]]:
    return {
        (path, int(node.split_feature_idx))
        for node, _, path in iter_nodes(tree_or_wrapper)
        if not node.is_leaf
    }


def node_depth_for_point(tree_or_wrapper: Any, point: np.ndarray) -> int:
    node = unwrap_tree(tree_or_wrapper)
    point = np.asarray(point, dtype=float)
    depth = 0
    while not node.is_leaf:
        feature_value = point[int(node.split_feature_idx)]
        if node.split_set is not None:
            node = node.left if feature_value in node.split_set else node.right
        else:
            node = node.left if feature_value < node.split_value else node.right
        if node is None:
            raise RuntimeError("Tree traversal reached a missing child.")
        depth += 1
    return depth


def manual_tree_predict(tree_or_wrapper: Any, points: np.ndarray) -> np.ndarray:
    """Independent traversal used for the fidelity-1-by-construction assertion."""
    tree = unwrap_tree(tree_or_wrapper)
    predictions = []
    for point in np.asarray(points, dtype=float):
        node = tree
        while not node.is_leaf:
            value = point[int(node.split_feature_idx)]
            if node.split_set is not None:
                node = node.left if value in node.split_set else node.right
            else:
                node = node.left if value < node.split_value else node.right
            if node is None:
                raise RuntimeError("Tree traversal reached a missing child.")
        predictions.append(float(node.prediction))
    return np.asarray(predictions, dtype=float)


def _continuous_leaf_depth_weights(
    node: Any,
    bounds: np.ndarray,
    *,
    depth: int = 0,
) -> list[tuple[int, float]]:
    if node.is_leaf:
        widths = np.maximum(bounds[:, 1] - bounds[:, 0], 0.0)
        return [(depth, float(np.prod(widths)))]
    if node.split_set is not None:
        raise ValueError(
            "Exact hypervolume path length does not apply to categorical splits; provide discrete evaluation_points."
        )

    feature = int(node.split_feature_idx)
    split = float(node.split_value)
    left_bounds = bounds.copy()
    right_bounds = bounds.copy()
    left_bounds[feature, 1] = np.clip(
        split,
        left_bounds[feature, 0],
        left_bounds[feature, 1],
    )
    right_bounds[feature, 0] = np.clip(
        split,
        right_bounds[feature, 0],
        right_bounds[feature, 1],
    )

    weighted = []
    if node.left is not None:
        weighted.extend(
            _continuous_leaf_depth_weights(node.left, left_bounds, depth=depth + 1)
        )
    if node.right is not None:
        weighted.extend(
            _continuous_leaf_depth_weights(node.right, right_bounds, depth=depth + 1)
        )
    return weighted


def average_decision_path_length(
    tree_or_wrapper: Any,
    bounds: Sequence[Sequence[float]],
    *,
    evaluation_points: np.ndarray | None = None,
) -> float:
    """Expected root-to-leaf depth under volume or an empirical item measure."""
    tree = unwrap_tree(tree_or_wrapper)
    if evaluation_points is not None:
        points = np.asarray(evaluation_points, dtype=float)
        if points.ndim != 2 or len(points) == 0:
            raise ValueError("evaluation_points must be a non-empty 2D array")
        return float(np.mean([node_depth_for_point(tree, point) for point in points]))

    bounds_array = np.asarray(bounds, dtype=float)
    depth_weights = _continuous_leaf_depth_weights(tree, bounds_array)
    total_volume = sum(weight for _, weight in depth_weights)
    if total_volume <= 0:
        raise ValueError("bounds must define a positive-volume domain")
    return float(
        sum(depth * weight for depth, weight in depth_weights) / total_volume
    )


def extract_tree_statistics(
    tree_or_wrapper: Any,
    *,
    bounds: Sequence[Sequence[float]],
    evaluation_points: np.ndarray | None = None,
) -> dict[str, Any]:
    """Extended version of the removed ``dt_tree_statistics.py`` extractor."""
    tree = unwrap_tree(tree_or_wrapper)
    nodes = list(iter_nodes(tree))
    leaves = [node for node, _, _ in nodes if node.is_leaf]
    internal = [node for node, _, _ in nodes if not node.is_leaf]
    split_counts = collect_split_counts(tree)
    d = int(tree.n_features)
    return {
        "n_leaves": len(leaves),
        "n_internal_nodes": len(internal),
        "max_depth": int(tree.get_max_depth()),
        "n_features_used": len(split_counts),
        "d": d,
        "n_features_used_over_d": len(split_counts) / d,
        "avg_decision_path_length": average_decision_path_length(
            tree,
            bounds,
            evaluation_points=evaluation_points,
        ),
        "feature_split_counts": split_counts,
        "path_feature_signatures": collect_path_feature_signatures(tree),
    }


def complexity_row(tree: Any, artifact: DatasetArtifact) -> dict[str, Any]:
    stats = extract_tree_statistics(
        tree,
        bounds=artifact.bounds,
        evaluation_points=artifact.evaluation_points
        if artifact.input_kind == "discrete"
        else None,
    )
    row = {
        "problem": artifact.problem,
        "display_name": artifact.display_name,
        "model": "DT-PBO",
        "run_id": artifact.run_id,
        "data_seed": artifact.seed,
        "d": stats["d"],
        **{metric: stats[metric] for metric in CORE_METRICS},
        "feature_split_counts": json.dumps(
            stats["feature_split_counts"],
            sort_keys=True,
        ),
    }
    for feature_idx in range(stats["d"]):
        row[f"feature_{feature_idx}_split_count"] = stats[
            "feature_split_counts"
        ].get(feature_idx, 0)
    return row


def summarize_complexity(per_run: pd.DataFrame) -> pd.DataFrame:
    if per_run.empty:
        return pd.DataFrame()
    rows = []
    for (problem, display_name), group in per_run.groupby(
        ["problem", "display_name"],
        sort=False,
    ):
        d = int(group["d"].iloc[0])
        row = {
            "problem": problem,
            "display_name": display_name,
            "model": "DT-PBO",
            "n_runs": len(group),
            "d": d,
        }
        for metric in CORE_METRICS:
            values = group[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=0))
        feature_summary = {}
        for feature_idx in range(d):
            column = f"feature_{feature_idx}_split_count"
            values = (
                group[column].fillna(0).to_numpy(dtype=float)
                if column in group
                else np.zeros(len(group), dtype=float)
            )
            row[f"{column}_mean"] = float(np.mean(values))
            row[f"{column}_std"] = float(np.std(values, ddof=0))
            feature_summary[str(feature_idx)] = {
                "mean": row[f"{column}_mean"],
                "std": row[f"{column}_std"],
            }
        row["feature_split_counts"] = json.dumps(feature_summary, sort_keys=True)
        rows.append(row)
    return pd.DataFrame(rows)


def run_complexity(
    artifacts: Iterable[DatasetArtifact],
    *,
    results_root: Path = RESULTS_ROOT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit final DT models and write per-run plus aggregate complexity CSVs."""
    rows = []
    for artifact in artifacts:
        if artifact.model not in {"DT-PBO", "shared"}:
            continue
        tree = fit_dt(
            artifact.comparisons,
            artifact.bounds,
            categorical_feature_indices=artifact.categorical_feature_indices,
            min_split_score=float(artifact.metadata.get("min_split_score", 1.0)),
            min_samples_split=int(artifact.metadata.get("min_samples_split", 1)),
            max_depth=int(artifact.metadata.get("max_depth", 50)),
            noise_prior_ratio=float(
                artifact.metadata.get("noise_prior_ratio", 0.25)
            ),
        )
        rows.append(complexity_row(tree, artifact))
    per_run = pd.DataFrame(rows)
    summary = summarize_complexity(per_run)
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    per_run.to_csv(results_root / "complexity_runs.csv", index=False)
    summary.to_csv(results_root / "complexity.csv", index=False)
    return per_run, summary
