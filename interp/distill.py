from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence
from functools import partial
import math

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.tree import DecisionTreeRegressor

from .artifacts import DatasetArtifact
from .common import (
    BENCHMARKS,
    FIGURES_ROOT,
    RESULTS_ROOT,
    configure_worker_threads,
    metric_seed,
)
from .complexity import manual_tree_predict
from .models import fit_dt, fit_gp, predict_dt, predict_gp_mean_std


# Uncapped relative to the earlier 256-leaf grid: the budget now extends until
# the 0.90/0.95 agreement thresholds are crossed, so threshold estimates are no
# longer censored by construction. Craven & Shavlik (1996) motivate letting the
# extracted tree grow ("it may require very large trees to describe networks to
# a high level of fidelity") while treating a size limit purely as a
# comprehensibility control, not an evaluation cap.
DEFAULT_LEAF_GRID = (2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)

# Minimum expected training points per requested leaf. Distillation data is
# scaled as max(n_train, MIN_OBS_PER_LEAF * max(leaf_grid)) so that deep trees
# never starve for oracle-labelled data: TREPAN queries the oracle until at
# least S_min instances back every split (Craven & Shavlik, 1996), Bastani et
# al. (2017) draw a fresh oracle-labelled sample per node for the same reason,
# and Herbinger et al. (2023) enforce a minimum node size of 50 observations.
DEFAULT_MIN_OBS_PER_LEAF = 50

GP_MEAN_MODEL = "GP-qEUBO distilled tree"
GP_MEAN_MATCHED_MODEL = "GP-qEUBO distilled tree (size-matched)"
GP_STD_MODEL = "GP-qEUBO std distilled tree"
CONTROL_MODEL = "DT-PBO self-distilled tree"
CONTROL_MATCHED_MODEL = "DT-PBO self-distilled tree (size-matched)"


def all_unordered_pairs(n_items: int) -> np.ndarray:
    if n_items < 2:
        raise ValueError("At least two points are required for pairwise fidelity.")
    left, right = np.triu_indices(n_items, k=1)
    return np.column_stack((left, right))


def random_pairs(n_items: int, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    if n_items < 2:
        raise ValueError("At least two points are required for pairwise fidelity.")
    first = rng.integers(0, n_items, size=int(n_pairs))
    second = rng.integers(0, n_items - 1, size=int(n_pairs))
    second += second >= first
    return np.column_stack((first, second))


def pairwise_agreement(
    candidate: np.ndarray,
    reference: np.ndarray,
    pair_indices: np.ndarray,
    *,
    atol: float = 1e-12,
) -> float:
    """Agreement of the preference relations the two models induce on pairs.

    Ties are treated symmetrically, following the tie convention of Kendall's
    tau-b (Kendall, 1945): a pair both models call indifferent counts as
    agreement, a pair exactly one model calls indifferent scores 0.5, and
    otherwise the score is the sign agreement. For continuous reference
    surfaces (GP posterior mean or std) reference ties have measure zero, so
    this coincides with half-credit-for-candidate-ties scoring there; the
    symmetric form additionally lets a perfect copy of a piecewise-constant
    target reach agreement 1, which the self-distillation control requires.
    """
    candidate = np.asarray(candidate, dtype=float).reshape(-1)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    pair_indices = np.asarray(pair_indices, dtype=int)
    if candidate.shape != reference.shape:
        raise ValueError("candidate and reference predictions must have equal shape")
    candidate_diff = (
        candidate[pair_indices[:, 0]] - candidate[pair_indices[:, 1]]
    )
    reference_diff = (
        reference[pair_indices[:, 0]] - reference[pair_indices[:, 1]]
    )
    candidate_tie = np.isclose(candidate_diff, 0.0, atol=atol, rtol=0.0)
    reference_tie = np.isclose(reference_diff, 0.0, atol=atol, rtol=0.0)
    score = np.zeros(len(pair_indices), dtype=float)
    score[candidate_tie & reference_tie] = 1.0
    score[candidate_tie ^ reference_tie] = 0.5
    neither = ~candidate_tie & ~reference_tie
    score[neither] = (
        np.sign(candidate_diff[neither]) == np.sign(reference_diff[neither])
    )
    return float(np.mean(score))


def _evaluation_design(
    artifact: DatasetArtifact,
    *,
    n_train: int,
    n_eval: int,
    n_pairs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(metric_seed(artifact.run_id))
    if artifact.input_kind == "discrete":
        if artifact.evaluation_points is None:
            raise ValueError(f"{artifact.problem} has no discrete evaluation points.")
        points = np.asarray(artifact.evaluation_points, dtype=float)
        return points, points.copy(), all_unordered_pairs(len(points))
    low, high = artifact.bounds[:, 0], artifact.bounds[:, 1]
    training = rng.uniform(low, high, size=(int(n_train), len(low)))
    evaluation = rng.uniform(low, high, size=(int(n_eval), len(low)))
    return training, evaluation, random_pairs(len(evaluation), n_pairs, rng)


def _cart_fidelity_row(
    artifact: DatasetArtifact,
    model_name: str,
    requested_leaves: int,
    *,
    training: np.ndarray,
    target_train: np.ndarray,
    evaluation: np.ndarray,
    target_eval: np.ndarray,
    pairs: np.ndarray,
) -> tuple[dict, "DecisionTreeRegressor"]:
    """Fit one CART surrogate and score its fidelity to the oracle target.

    Fidelity is scored as (i) pairwise preference agreement on held-out pairs
    (the behavioural agreement notion of Craven & Shavlik, 1996, adapted to
    preference outputs, since PBO consumes utilities only through comparisons)
    and (ii) R-squared with respect to the oracle predictions, the fidelity
    measure of Herbinger et al. (2023).
    """
    surrogate = DecisionTreeRegressor(
        max_leaf_nodes=max(2, int(requested_leaves)),
        random_state=metric_seed(artifact.run_id),
    )
    surrogate.fit(training, target_train)
    distilled = surrogate.predict(evaluation)
    row = {
        "problem": artifact.problem,
        "display_name": artifact.display_name,
        "run_id": artifact.run_id,
        "data_seed": artifact.seed,
        "model": model_name,
        "requested_max_leaves": int(requested_leaves),
        "n_leaves": int(surrogate.get_n_leaves()),
        "pair_agreement": pairwise_agreement(distilled, target_eval, pairs),
        "r2": float(r2_score(target_eval, distilled)),
        "n_training_points": len(training),
        "n_evaluation_points": len(evaluation),
        "n_evaluation_pairs": len(pairs),
    }
    return row, surrogate


def distill_one_run(
    gp_artifact: DatasetArtifact,
    dt_artifact: DatasetArtifact,
    *,
    leaf_grid: Sequence[int] = DEFAULT_LEAF_GRID,
    n_train: int = 50000,
    n_eval: int = 10000,
    n_pairs: int = 20000,
    prediction_batch_size: int = 1024,
    min_obs_per_leaf: int = DEFAULT_MIN_OBS_PER_LEAF,
) -> pd.DataFrame:
    if (gp_artifact.problem, gp_artifact.run_id) != (
        dt_artifact.problem,
        dt_artifact.run_id,
    ):
        raise ValueError("GP and DT artifacts must refer to the same problem/run.")
    n_train_effective = max(
        int(n_train),
        int(min_obs_per_leaf) * int(max(leaf_grid)),
    )
    training, evaluation, pairs = _evaluation_design(
        gp_artifact,
        n_train=n_train_effective,
        n_eval=n_eval,
        n_pairs=n_pairs,
    )

    dt = fit_dt(
        dt_artifact.comparisons,
        dt_artifact.bounds,
        categorical_feature_indices=dt_artifact.categorical_feature_indices,
        min_split_score=float(dt_artifact.metadata.get("min_split_score", 1.0)),
        min_samples_split=int(dt_artifact.metadata.get("min_samples_split", 1)),
        max_depth=int(dt_artifact.metadata.get("max_depth", 50)),
        noise_prior_ratio=float(dt_artifact.metadata.get("noise_prior_ratio", 0.25)),
    )
    dt_leaves = len(dt.leaf_nodes)
    dt_eval = predict_dt(dt, evaluation)
    traversal_prediction = manual_tree_predict(dt, evaluation)
    np.testing.assert_allclose(
        traversal_prediction,
        dt_eval,
        rtol=0.0,
        atol=1e-12,
        err_msg="DT model prediction differs from explicit tree traversal",
    )
    dt_train = predict_dt(dt, training)

    gp = fit_gp(
        gp_artifact.comparisons,
        gp_artifact.bounds,
        seed=metric_seed(gp_artifact.run_id),
    )
    gp_train, gp_train_std = predict_gp_mean_std(
        gp,
        training,
        batch_size=prediction_batch_size,
    )
    gp_eval, gp_eval_std = predict_gp_mean_std(
        gp,
        evaluation,
        batch_size=prediction_batch_size,
    )

    rows = []
    for requested_leaves in leaf_grid:
        # Posterior-mean fidelity curve (as in the earlier study, uncapped).
        row, _ = _cart_fidelity_row(
            gp_artifact,
            GP_MEAN_MODEL,
            requested_leaves,
            training=training,
            target_train=gp_train,
            evaluation=evaluation,
            target_eval=gp_eval,
            pairs=pairs,
        )
        rows.append(row)
        # Posterior-std fidelity curve: the epistemic uncertainty is part of
        # the explanation target for a BO surrogate (Chakraborty et al., 2026,
        # build their rule explanations from the GP posterior mean AND std and
        # encode the std in every rule consequent), so a faithful post-hoc
        # account of GP-qEUBO must also convey sigma(x). DT-PBO carries its
        # uncertainty on the same partition as its mean (one Laplace-posterior
        # std per leaf), at zero additional structural cost.
        row, _ = _cart_fidelity_row(
            gp_artifact,
            GP_STD_MODEL,
            requested_leaves,
            training=training,
            target_train=gp_train_std,
            evaluation=evaluation,
            target_eval=gp_eval_std,
            pairs=pairs,
        )
        rows.append(row)
        # Positive control: the identical pipeline pointed at DT-PBO's own
        # utility surface. Ribeiro et al. (2016) validate explanation
        # faithfulness on models that are themselves interpretable, where the
        # ground truth is known; here the control bounds the CART-induced bias
        # of the pipeline, because the target is exactly representable by an
        # axis-aligned tree of dt_leaves leaves.
        row, _ = _cart_fidelity_row(
            dt_artifact,
            CONTROL_MODEL,
            requested_leaves,
            training=training,
            target_train=dt_train,
            evaluation=evaluation,
            target_eval=dt_eval,
            pairs=pairs,
        )
        rows.append(row)

    # Size-matched comparison rows: fidelity at exactly DT-PBO's leaf budget,
    # following Herbinger et al. (2023), who compare tree surrogates at equal
    # leaf counts because leaf count drives comprehensibility.
    for model_name, target_train, target_eval in (
        (GP_MEAN_MATCHED_MODEL, gp_train, gp_eval),
        (CONTROL_MATCHED_MODEL, dt_train, dt_eval),
    ):
        row, _ = _cart_fidelity_row(
            gp_artifact if model_name == GP_MEAN_MATCHED_MODEL else dt_artifact,
            model_name,
            dt_leaves,
            training=training,
            target_train=target_train,
            evaluation=evaluation,
            target_eval=target_eval,
            pairs=pairs,
        )
        rows.append(row)

    rows.append(
        {
            "problem": dt_artifact.problem,
            "display_name": dt_artifact.display_name,
            "run_id": dt_artifact.run_id,
            "data_seed": dt_artifact.seed,
            "model": "DT-PBO",
            "requested_max_leaves": np.nan,
            "n_leaves": dt_leaves,
            "pair_agreement": 1.0,
            "r2": 1.0,
            "n_training_points": len(training),
            "n_evaluation_points": len(evaluation),
            "n_evaluation_pairs": len(pairs),
        }
    )
    return pd.DataFrame(rows)


def _distill_worker(
    artifact_pair: tuple[DatasetArtifact, DatasetArtifact],
    *,
    leaf_grid: Sequence[int],
    n_train: int,
    n_eval: int,
    n_pairs: int,
    prediction_batch_size: int,
    min_obs_per_leaf: int,
) -> pd.DataFrame:
    configure_worker_threads(1)
    return distill_one_run(
        artifact_pair[0],
        artifact_pair[1],
        leaf_grid=leaf_grid,
        n_train=n_train,
        n_eval=n_eval,
        n_pairs=n_pairs,
        prediction_batch_size=prediction_batch_size,
        min_obs_per_leaf=min_obs_per_leaf,
    )


def minimum_leaves_for_threshold(
    leaves: Sequence[float],
    agreement: Sequence[float],
    threshold: float,
    *,
    maximum: int = 256,
) -> float:
    """First crossing with linear interpolation between adjacent leaf-grid points."""
    leaves_array = np.asarray(leaves, dtype=float)
    agreement_array = np.asarray(agreement, dtype=float)
    order = np.argsort(leaves_array, kind="stable")
    leaves_array = leaves_array[order]
    agreement_array = agreement_array[order]
    unique_leaves = np.unique(leaves_array)
    unique_agreement = np.asarray(
        [np.max(agreement_array[leaves_array == value]) for value in unique_leaves]
    )
    crossing = np.flatnonzero(unique_agreement >= threshold)
    if crossing.size == 0:
        return float("nan")
    index = int(crossing[0])
    if index == 0:
        return float(unique_leaves[0])
    x0, x1 = unique_leaves[index - 1 : index + 1]
    y0, y1 = unique_agreement[index - 1 : index + 1]
    if y1 <= y0 or y0 >= threshold:
        return float(x1)
    interpolated = x0 + (threshold - y0) * (x1 - x0) / (y1 - y0)
    return float(min(interpolated, maximum))


def headline_leaf_counts(
    distillation: pd.DataFrame,
    *,
    maximum: int = 256,
    model_name: str = GP_MEAN_MODEL,
    thresholds: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Interpolated first crossings of fidelity thresholds per run and problem.

    The summary reports the minimum tree size needed for a given fidelity
    level, i.e. one point on the fidelity-versus-leaves trade-off curve that
    Herbinger et al. (2023) analyse; censored runs are counted, never dropped.
    """
    if thresholds is None:
        thresholds = {"L90": 0.9, "L95": 0.95}
    per_run_rows = []
    for (problem, display_name, run_id), group in distillation.groupby(
        ["problem", "display_name", "run_id"],
        sort=False,
    ):
        curve_rows = group[group["model"] == model_name]
        dt_rows = group[group["model"] == "DT-PBO"]
        if curve_rows.empty or dt_rows.empty:
            continue
        row = {
            "problem": problem,
            "display_name": display_name,
            "run_id": int(run_id),
            "dt_n_leaves": float(dt_rows["n_leaves"].iloc[0]),
        }
        for label, threshold in thresholds.items():
            row[label] = minimum_leaves_for_threshold(
                curve_rows["n_leaves"],
                curve_rows["pair_agreement"],
                threshold,
                maximum=maximum,
            )
        per_run_rows.append(row)
    per_run = pd.DataFrame(per_run_rows)

    summary_rows = []
    for (problem, display_name), group in per_run.groupby(
        ["problem", "display_name"],
        sort=False,
    ):
        row = {
            "problem": problem,
            "display_name": display_name,
            "n_runs": len(group),
            "dt_n_leaves_mean": float(group["dt_n_leaves"].mean()),
            "dt_n_leaves_std": float(group["dt_n_leaves"].std(ddof=0)),
        }
        for column in thresholds:
            reached = group[column].dropna()
            row[f"{column}_mean"] = (
                float(reached.mean()) if not reached.empty else np.nan
            )
            row[f"{column}_std"] = (
                float(reached.std(ddof=0)) if not reached.empty else np.nan
            )
            row[f"{column}_reached_n"] = len(reached)
            row[f"{column}_censored_n"] = int(group[column].isna().sum())
            row[f"{column}_maximum"] = maximum
        summary_rows.append(row)
    return per_run, pd.DataFrame(summary_rows)


def matched_size_summary(
    distillation: pd.DataFrame,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fidelity at exactly DT-PBO's leaf budget (Herbinger et al., 2023,
    compare tree surrogates at equal leaf counts)."""
    per_run = distillation[distillation["model"] == model_name][
        [
            "problem",
            "display_name",
            "run_id",
            "requested_max_leaves",
            "n_leaves",
            "pair_agreement",
            "r2",
        ]
    ].copy()
    summary_rows = []
    for (problem, display_name), group in per_run.groupby(
        ["problem", "display_name"],
        sort=False,
    ):
        summary_rows.append(
            {
                "problem": problem,
                "display_name": display_name,
                "n_runs": len(group),
                "matched_leaves_mean": float(group["n_leaves"].mean()),
                "matched_leaves_std": float(group["n_leaves"].std(ddof=0)),
                "pair_agreement_mean": float(group["pair_agreement"].mean()),
                "pair_agreement_std": float(group["pair_agreement"].std(ddof=0)),
                "r2_mean": float(group["r2"].mean()),
                "r2_std": float(group["r2"].std(ddof=0)),
            }
        )
    return per_run, pd.DataFrame(summary_rows)


def pair_model_artifacts(
    artifacts: Iterable[DatasetArtifact],
) -> list[tuple[DatasetArtifact, DatasetArtifact]]:
    artifacts = list(artifacts)
    dt = {
        (artifact.problem, artifact.run_id): artifact
        for artifact in artifacts
        if artifact.model in {"DT-PBO", "shared"}
    }
    gp_sources = [
        artifact
        for artifact in artifacts
        if artifact.model in {"GP-qEUBO", "shared"}
    ]
    pairs = []
    for gp_artifact in gp_sources:
        key = (gp_artifact.problem, gp_artifact.run_id)
        if key not in dt:
            raise FileNotFoundError(
                f"No DT/shared artifact matches {gp_artifact.problem} run "
                f"{gp_artifact.run_id}."
            )
        pairs.append((gp_artifact, dt[key]))
    return sorted(pairs, key=lambda pair: (pair[0].problem, pair[0].run_id))


def plot_distillation_grid(distillation: pd.DataFrame, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    observed = list(dict.fromkeys(distillation["problem"]))
    paper_order = {problem.name: index for index, problem in enumerate(BENCHMARKS)}
    problems = sorted(
        observed,
        key=lambda problem: (paper_order.get(problem, len(paper_order)), problem),
    )

    n_cols = 4
    n_rows = math.ceil(len(problems) / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(20, 3.5 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    curve_styles = (
        (GP_MEAN_MODEL, "GP mean distillation", "-", "o"),
        (GP_STD_MODEL, "GP posterior-std distillation", "--", "s"),
        (CONTROL_MODEL, "DT-PBO self-distillation (control)", ":", "^"),
    )
    for axis, problem in zip(axes.flat, problems):
        frame = distillation[distillation["problem"] == problem]
        for model_name, label, linestyle, marker in curve_styles:
            model_frame = frame[frame["model"] == model_name]
            if model_frame.empty:
                continue
            curve = (
                model_frame.groupby("requested_max_leaves")["pair_agreement"]
                .agg(["mean", "std"])
                .reset_index()
            )
            x = curve["requested_max_leaves"].to_numpy(dtype=float)
            mean = curve["mean"].to_numpy(dtype=float)
            std = curve["std"].fillna(0).to_numpy(dtype=float)
            axis.plot(
                x,
                mean,
                linewidth=3,
                marker=marker,
                linestyle=linestyle,
                label=label,
            )
            axis.fill_between(x, mean - std, mean + std, alpha=0.2)
        dt = frame[frame["model"] == "DT-PBO"]
        axis.scatter(
            dt["n_leaves"],
            dt["pair_agreement"],
            marker="*",
            s=110,
            color="#d62728",
            alpha=0.65,
            label="DT-PBO",
            zorder=4,
        )
        axis.axhline(0.9, color="0.5", linestyle="--", linewidth=1)
        axis.axhline(0.95, color="0.5", linestyle=":", linewidth=1)
        axis.set_xscale("log", base=2)
        axis.set_ylim(0.45, 1.02)
        axis.grid(True, alpha=0.35)
        axis.tick_params(labelsize=16)
        axis.set_title(str(frame["display_name"].iloc[0]), fontsize=18)
    for axis in axes.flat[len(problems):]:
        axis.axis("off")
    fig.supxlabel("Surrogate-tree leaves", fontsize=17)
    fig.supylabel("Pairwise preference agreement", fontsize=17)
    if problems:
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="outside upper center",
            ncol=4,
            fontsize=16,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run_distillation(
    artifacts: Iterable[DatasetArtifact],
    *,
    results_root: Path = RESULTS_ROOT,
    figures_root: Path = FIGURES_ROOT,
    leaf_grid: Sequence[int] = DEFAULT_LEAF_GRID,
    n_train: int = 50000,
    n_eval: int = 10000,
    n_pairs: int = 20000,
    prediction_batch_size: int = 1024,
    n_jobs: int = 1,
    min_obs_per_leaf: int = DEFAULT_MIN_OBS_PER_LEAF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    artifact_pairs = pair_model_artifacts(artifacts)
    worker = partial(
        _distill_worker,
        leaf_grid=tuple(leaf_grid),
        n_train=n_train,
        n_eval=n_eval,
        n_pairs=n_pairs,
        prediction_batch_size=prediction_batch_size,
        min_obs_per_leaf=min_obs_per_leaf,
    )
    if max(1, int(n_jobs)) == 1:
        frames = [worker(artifact_pair) for artifact_pair in artifact_pairs]
    else:
        with ProcessPoolExecutor(max_workers=max(1, int(n_jobs))) as executor:
            frames = list(executor.map(worker, artifact_pairs))
    distillation = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    maximum = max(int(value) for value in leaf_grid)
    per_run, summary = headline_leaf_counts(distillation, maximum=maximum)
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    if not distillation.empty:
        for problem, frame in distillation.groupby("problem", sort=False):
            frame.to_csv(results_root / f"distill_{problem}.csv", index=False)
        distillation.to_csv(results_root / "distill_all.csv", index=False)
        plot_distillation_grid(
            distillation,
            Path(figures_root) / "distill_fidelity_grid.pdf",
        )
        sigma_runs, sigma_summary = headline_leaf_counts(
            distillation,
            maximum=maximum,
            model_name=GP_STD_MODEL,
        )
        sigma_runs.to_csv(
            results_root / "distill_sigma_thresholds_runs.csv",
            index=False,
        )
        sigma_summary.to_csv(
            results_root / "distill_sigma_thresholds.csv",
            index=False,
        )
        control_runs, control_summary = headline_leaf_counts(
            distillation,
            maximum=maximum,
            model_name=CONTROL_MODEL,
            thresholds={"L99": 0.99},
        )
        control_runs.to_csv(
            results_root / "distill_control_thresholds_runs.csv",
            index=False,
        )
        control_summary.to_csv(
            results_root / "distill_control_thresholds.csv",
            index=False,
        )
        for model_name, stem in (
            (GP_MEAN_MATCHED_MODEL, "distill_matched"),
            (CONTROL_MATCHED_MODEL, "distill_control_matched"),
        ):
            matched_runs, matched = matched_size_summary(distillation, model_name)
            matched_runs.to_csv(results_root / f"{stem}_runs.csv", index=False)
            matched.to_csv(results_root / f"{stem}.csv", index=False)
    per_run.to_csv(results_root / "distill_thresholds_runs.csv", index=False)
    summary.to_csv(results_root / "distill_thresholds.csv", index=False)
    return distillation, per_run, summary
