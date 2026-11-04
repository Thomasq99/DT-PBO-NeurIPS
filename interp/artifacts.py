from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence
import json
import os

import numpy as np
import pandas as pd

from .common import (
    BENCHMARK_BY_NAME,
    DATASET_ROOT,
    Benchmark,
    configure_worker_threads,
    seed_everything,
)
from .models import validate_comparisons


ARTIFACT_VERSION = 1
VALID_MODELS = {"shared", "DT-PBO", "GP-qEUBO"}


@dataclass
class DatasetArtifact:
    problem: str
    display_name: str
    model: str
    run_id: int
    seed: int
    comparisons: np.ndarray
    bounds: np.ndarray
    input_kind: str = "continuous"
    evaluation_points: np.ndarray | None = None
    feature_names: tuple[str, ...] = ()
    categorical_feature_indices: tuple[int, ...] = ()
    metadata: dict = field(default_factory=dict)

    def validate(self) -> "DatasetArtifact":
        self.comparisons = validate_comparisons(self.comparisons)
        self.bounds = np.asarray(self.bounds, dtype=float)
        d = self.comparisons.shape[-1]
        if self.bounds.shape != (d, 2):
            raise ValueError(f"bounds must have shape ({d}, 2), got {self.bounds.shape}")
        if self.model not in VALID_MODELS:
            raise ValueError(f"model must be one of {sorted(VALID_MODELS)}")
        if self.input_kind not in {"continuous", "discrete"}:
            raise ValueError("input_kind must be 'continuous' or 'discrete'")
        if self.evaluation_points is not None:
            self.evaluation_points = np.asarray(self.evaluation_points, dtype=float)
            if self.evaluation_points.ndim != 2 or self.evaluation_points.shape[1] != d:
                raise ValueError("evaluation_points must have shape (n_points, d)")
        if self.feature_names and len(self.feature_names) != d:
            raise ValueError("feature_names must be empty or have one name per feature")
        return self


def artifact_path(problem: str, model: str, run_id: int, root: Path = DATASET_ROOT) -> Path:
    model_slug = model.lower().replace("-", "_")
    return Path(root) / problem / f"{model_slug}_run{int(run_id):02d}.npz"


def save_artifact(artifact: DatasetArtifact, root: Path = DATASET_ROOT) -> Path:
    artifact.validate()
    path = artifact_path(artifact.problem, artifact.model, artifact.run_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "artifact_version": ARTIFACT_VERSION,
        "problem": artifact.problem,
        "display_name": artifact.display_name,
        "model": artifact.model,
        "run_id": int(artifact.run_id),
        "seed": int(artifact.seed),
        "input_kind": artifact.input_kind,
        "feature_names": list(artifact.feature_names),
        "categorical_feature_indices": list(artifact.categorical_feature_indices),
        "metadata": artifact.metadata,
    }
    temporary = path.with_suffix(".tmp.npz")
    arrays = {
        "comparisons": artifact.comparisons,
        "bounds": artifact.bounds,
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }
    if artifact.evaluation_points is not None:
        arrays["evaluation_points"] = artifact.evaluation_points
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)
    return path


def load_artifact(path: Path | str) -> DatasetArtifact:
    path = Path(path)
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(str(payload["metadata_json"].item()))
        if metadata.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError(
                f"Unsupported artifact version in {path}: "
                f"{metadata.get('artifact_version')}"
            )
        evaluation_points = (
            np.asarray(payload["evaluation_points"], dtype=float)
            if "evaluation_points" in payload
            else None
        )
        artifact = DatasetArtifact(
            problem=metadata["problem"],
            display_name=metadata["display_name"],
            model=metadata["model"],
            run_id=int(metadata["run_id"]),
            seed=int(metadata["seed"]),
            comparisons=np.asarray(payload["comparisons"], dtype=float),
            bounds=np.asarray(payload["bounds"], dtype=float),
            input_kind=metadata["input_kind"],
            evaluation_points=evaluation_points,
            feature_names=tuple(metadata.get("feature_names", ())),
            categorical_feature_indices=tuple(
                int(value)
                for value in metadata.get("categorical_feature_indices", ())
            ),
            metadata=dict(metadata.get("metadata", {})),
        )
    return artifact.validate()


def discover_artifacts(
    root: Path = DATASET_ROOT,
    *,
    problems: Iterable[str] | None = None,
    models: Iterable[str] | None = None,
) -> list[DatasetArtifact]:
    root = Path(root)
    problem_filter = set(problems or ())
    model_filter = set(models or ())
    artifacts = []
    if not root.exists():
        return artifacts
    for path in sorted(root.glob("*/*.npz")):
        artifact = load_artifact(path)
        if problem_filter and artifact.problem not in problem_filter:
            continue
        if model_filter and artifact.model not in model_filter:
            continue
        artifacts.append(artifact)
    return sorted(artifacts, key=lambda item: (item.problem, item.model, item.run_id))


def audit_legacy_results(project_root: Path) -> pd.DataFrame:
    """Document what current experiment files do and do not preserve."""
    rows = []
    templates = {
        "DT-PBO": "experimental_results/DT_results/regret/results_DT_EUBO_{name}_ratio=0.25_noise=0.0.csv",
        "GP-qEUBO": "experimental_results/GP_results/regret/results_GP_EUBO_{name}_kernel=RBF_noise=0.0.csv",
    }
    for problem in BENCHMARK_BY_NAME.values():
        for model, template in templates.items():
            path = project_root / template.format(name=problem.name)
            if not path.exists() and problem.name == "Schwefel5D":
                path = project_root / template.format(name="schwefel5D")
            if path.exists():
                frame = pd.read_csv(path)
                n_runs, n_iterations = frame.shape
                status = "trajectory_only"
            else:
                n_runs = n_iterations = 0
                status = "missing"
            rows.append(
                {
                    "problem": problem.name,
                    "model": model,
                    "path": str(path.relative_to(project_root)),
                    "status": status,
                    "n_runs": n_runs,
                    "n_iterations": n_iterations,
                    "has_final_comparisons": False,
                    "has_seed_ids": False,
                }
            )
    return pd.DataFrame(rows)


def _generate_synthetic_worker(payload: dict) -> DatasetArtifact:
    configure_worker_threads(1)
    problem = BENCHMARK_BY_NAME[payload["problem"]]
    model = payload["model"]
    run_id = int(payload["run_id"])
    seed = int(payload["seed"])
    n_initial = int(payload["n_initial"])
    n_iterations = int(payload["n_iterations"])
    seed_everything(seed)
    if model == "DT-PBO":
        from PC_BDT import BayesianPairwiseTree
        from bayesian_optimization_loop import OptimizationLoopWrapper

        tree = BayesianPairwiseTree(
            bounds=list(problem.bounds),
            noise_prior_ratio=float(payload["noise_prior_ratio"]),
        )
        optimizer = OptimizationLoopWrapper(
            tree=tree,
            utility_func=problem.utility,
            noise_level=0.0,
            n_comparisons_initial=n_initial,
            seed=seed,
        )
        optimizer.run_optimization(
            n_iterations=n_iterations,
            acquisition_params={},
            verbose=False,
        )
        comparisons = np.asarray(optimizer.comparison_history, dtype=float)
    elif model == "GP-qEUBO":
        import torch
        from bayesian_optimization_gp import PreferenceBOOptimizer
        from utils import numpy_to_torch_utility

        torch_bounds = torch.tensor(
            np.asarray(problem.bounds, dtype=float).T,
            dtype=torch.double,
        )
        optimizer = PreferenceBOOptimizer(
            utility_func=numpy_to_torch_utility(problem.utility),
            dim=problem.dim,
            bounds=torch_bounds,
            noise=0.0,
            q=2,
            n_comp_initial=n_initial,
            algos=["EUBO"],
            kernel="RBF",
            seed=seed,
        )
        optimizer.run_optimization(num_batches=n_iterations)
        final_x, final_comp = optimizer.final_data["EUBO"]
        comparisons = (
            final_x[final_comp].detach().cpu().numpy().astype(float, copy=False)
        )
    else:
        raise ValueError(f"Cannot regenerate synthetic model {model!r}")
    expected = n_initial + n_iterations
    if len(comparisons) != expected:
        raise RuntimeError(
            f"{problem.name}/{model}/seed={seed} produced {len(comparisons)} comparisons; expected "
            f"{expected}."
        )
    return DatasetArtifact(
        problem=problem.name,
        display_name=problem.display_name,
        model=model,
        run_id=run_id,
        seed=seed,
        comparisons=comparisons,
        bounds=np.asarray(problem.bounds, dtype=float),
        input_kind="continuous",
        feature_names=tuple(f"$x_{idx + 1}$" for idx in range(problem.dim)),
        metadata={
            "n_initial": n_initial,
            "n_iterations": n_iterations,
            "noise": 0.0,
            "noise_prior_ratio": float(payload["noise_prior_ratio"]),
            "kernel": "RBF" if model == "GP-qEUBO" else None,
            "source": "regenerated_original_acquisition_loop",
        },
    )


def _generate_synthetic_with_retries(payload: dict) -> DatasetArtifact:
    """Retry a failed original seed while preserving a stable run ID."""
    first_seed = int(payload["seed"])
    stride = max(1, int(payload.get("seed_stride", 1)))
    max_attempts = max(1, int(payload.get("max_seed_attempts", 100)))
    failures = []
    for attempt in range(max_attempts):
        attempted = dict(payload)
        attempted["seed"] = first_seed + attempt * stride
        try:
            artifact = _generate_synthetic_worker(attempted)
            artifact.metadata["seed_attempt"] = attempt
            artifact.metadata["failed_seed_errors"] = failures
            return artifact
        except Exception as exc:
            failures.append(
                {
                    "seed": attempted["seed"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    raise RuntimeError(
        f"All {max_attempts} seed attempts failed; first failures: {failures[:3]}"
    )


def prepare_synthetic_artifacts(
    problems: Sequence[Benchmark],
    *,
    models: Sequence[str] = ("DT-PBO", "GP-qEUBO"),
    n_runs: int = 20,
    n_initial: int = 20,
    n_iterations: int = 200,
    noise_prior_ratio: float = 0.25,
    n_jobs: int = 1,
    root: Path = DATASET_ROOT,
    overwrite: bool = False,
) -> list[Path]:
    """Regenerate and save final D_T datasets, resuming existing artifacts."""
    tasks = []
    for problem in problems:
        for model in models:
            if model not in {"DT-PBO", "GP-qEUBO"}:
                raise ValueError(f"Unsupported synthetic acquisition model {model!r}")
            for run_id in range(int(n_runs)):
                path = artifact_path(problem.name, model, run_id, root)
                if path.exists() and not overwrite:
                    continue
                tasks.append(
                    {
                        "problem": problem.name,
                        "model": model,
                        "run_id": run_id,
                        "seed": run_id,
                        "n_initial": n_initial,
                        "n_iterations": n_iterations,
                        "noise_prior_ratio": noise_prior_ratio,
                        "seed_stride": n_runs,
                        "max_seed_attempts": 100,
                    }
                )
    saved = []
    if max(1, int(n_jobs)) == 1:
        for task in tasks:
            saved.append(
                save_artifact(_generate_synthetic_with_retries(task), root)
            )
        return saved
    with ProcessPoolExecutor(max_workers=max(1, int(n_jobs))) as executor:
        futures = {
            executor.submit(_generate_synthetic_with_retries, task): task
            for task in tasks
        }
        for future in as_completed(futures):
            task = futures[future]
            try:
                artifact = future.result()
            except Exception as exc:
                raise RuntimeError(
                    f"Dataset regeneration failed for {task['problem']}/"
                    f"{task['model']}/run="
                    f"{task['run_id']}: "
                    f"{exc}"
                ) from exc
            saved.append(save_artifact(artifact, root))
    return sorted(saved)


def prepare_sushi_artifacts(
    *,
    n_users: int = 20,
    root: Path = DATASET_ROOT,
    overwrite: bool = False,
) -> list[Path]:
    """Create full-ranking per-user Dataset A artifacts (45 pairs over 10 items)."""
    from use_cases.sushi_application.sushi_utils import (
        convert_rankings_to_pairwise,
        read_item_features,
        translate_indices,
    )
    from use_cases.sushi_application.sushi_pref_no_user import (
        SUSHI_PLOT_FEATURE_NAMES,
    )
    from .common import PROJECT_ROOT

    data_dir = PROJECT_ROOT / "use_cases" / "sushi_application"
    required_files = (
        data_dir / "sushi3.idata",
        data_dir / "sushi3a.5000.10.order",
    )
    missing = [
        path for path in required_files
        if not path.exists() or path.stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError(
            "Sushi Dataset A preparation requires non-empty source files. This checkout has missing/placeholder files: "
            + ", ".join(str(path) for path in missing)
            + ". Download the Sushi Preference Dataset as described in README.md."
        )
    item_features = read_item_features(required_files[0]).to_numpy(dtype=float)
    rankings = np.genfromtxt(
        required_files[1],
        delimiter=" ",
        skip_header=1,
        dtype=int,
    )
    rankings = np.delete(rankings, [0, 1], axis=1)
    bounds = np.asarray(
        [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)],
        dtype=float,
    )
    saved = []
    for user_id, ranking in enumerate(rankings[: int(n_users)]):
        path = artifact_path("SushiA", "shared", user_id, root)
        if path.exists() and not overwrite:
            continue
        item_indices = translate_indices(ranking, "a")
        index_pairs = convert_rankings_to_pairwise(item_indices)
        comparisons = np.stack(
            (item_features[index_pairs[:, 0]], item_features[index_pairs[:, 1]]),
            axis=1,
        )
        artifact = DatasetArtifact(
            problem="SushiA",
            display_name="Sushi A",
            model="shared",
            run_id=user_id,
            seed=user_id,
            comparisons=comparisons,
            bounds=bounds,
            input_kind="discrete",
            evaluation_points=item_features[item_indices],
            feature_names=tuple(SUSHI_PLOT_FEATURE_NAMES),
            categorical_feature_indices=(2,),
            metadata={
                "user_id": user_id,
                "n_items": 10,
                "source": "full_user_ranking",
                "min_split_score": 0.0,
                "min_samples_split": 1,
                "max_depth": 15,
            },
        )
        saved.append(save_artifact(artifact, root))
    return saved


def prepare_pmr_artifact(
    parquet_path: Path | str,
    *,
    cache_dir: Path | str,
    registry_dir: Path | str,
    root: Path = DATASET_ROOT,
    overwrite: bool = False,
) -> Path:
    """Create the INBOX_A artifact, requiring labels and cached features."""
    from use_cases.PMR.pmr import (
        encode_features,
        load_cache_for_specs,
        load_pmr_dataset,
        load_registry,
        pair_vectors,
    )

    dataset = load_pmr_dataset(parquet_path)
    if dataset.name.upper() != "INBOX_A":
        raise ValueError(
            f"Expected INBOX_A, but {parquet_path!s} resolved to {dataset.name!r}."
        )
    path = artifact_path("PMR_INBOX_A", "shared", 0, root)
    if path.exists() and not overwrite:
        return path
    specs = load_registry(registry_dir)
    features = load_cache_for_specs(cache_dir, specs)
    patient_ids = sorted(dataset.patients)
    missing = [patient_id for patient_id in patient_ids if patient_id not in features]
    if missing:
        raise RuntimeError(
            f"PMR cache is missing {len(missing)}/{len(patient_ids)} INBOX_A patients. Run PMR feature extraction before interpretability metrics."
        )
    encoded = encode_features(patient_ids, features, specs)
    artifact = DatasetArtifact(
        problem="PMR_INBOX_A",
        display_name="PMR INBOX_A",
        model="shared",
        run_id=0,
        seed=0,
        comparisons=pair_vectors(dataset.pairs, encoded),
        bounds=np.asarray(encoded.bounds, dtype=float),
        input_kind="discrete",
        evaluation_points=encoded.matrix,
        feature_names=tuple(encoded.feature_names),
        categorical_feature_indices=tuple(encoded.categorical_feature_indices),
        metadata={
            "n_pairs": len(dataset.pairs),
            "n_patients": len(patient_ids),
            "source": str(parquet_path),
            "min_split_score": 1.0,
            "min_samples_split": 2,
            "max_depth": 4,
        },
    )
    return save_artifact(artifact, root)
