from __future__ import annotations

import argparse
from pathlib import Path
import json

import pandas as pd

from .artifacts import (
    artifact_path,
    audit_legacy_results,
    discover_artifacts,
    prepare_pmr_artifact,
    prepare_sushi_artifacts,
    prepare_synthetic_artifacts,
)
from .common import (
    DATASET_ROOT,
    FIGURES_ROOT,
    PROJECT_ROOT,
    RESULTS_ROOT,
    TABLES_ROOT,
    ensure_output_dirs,
    select_benchmarks,
)
from .complexity import run_complexity
from .distill import (
    DEFAULT_LEAF_GRID,
    DEFAULT_MIN_OBS_PER_LEAF,
    run_distillation,
)
from .latex_out import (
    generate_latex_outputs,
    write_complexity_table,
    write_l90_l95_table,
)


PHASES = (
    "all",
    "audit",
    "prepare",
    "complexity",
    "distill",
    "latex",
)


def _power_of_two_grid(maximum: int) -> tuple[int, ...]:
    grid = []
    value = 2
    while value < int(maximum):
        grid.append(value)
        value *= 2
    grid.append(int(maximum))
    return tuple(grid)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible Tier-1 interpretability metrics for DT-PBO versus GP-qEUBO. Full synthetic regeneration is opt-in because the original CSVs did not save final comparison datasets."
    )
    parser.add_argument("--phase", choices=PHASES, default="all")
    parser.add_argument(
        "--problems",
        nargs="*",
        help="Synthetic problem IDs; default: all eight benchmarks.",
    )
    parser.add_argument("--n-runs", type=int, default=20)
    parser.add_argument("--n-initial", type=int, default=20)
    parser.add_argument("--n-iterations", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--acquisition-models",
        nargs="+",
        choices=("DT-PBO", "GP-qEUBO"),
        default=("DT-PBO", "GP-qEUBO"),
        help="Synthetic final datasets to regenerate.",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate missing synthetic DT and GP final datasets.",
    )
    parser.add_argument("--overwrite-artifacts", action="store_true")
    parser.add_argument("--include-sushi", action="store_true")
    parser.add_argument("--sushi-users", type=int, default=20)
    parser.add_argument("--pmr-parquet", type=Path)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DATASET_ROOT,
    )
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--tables-root", type=Path, default=TABLES_ROOT)
    parser.add_argument("--figures-root", type=Path, default=FIGURES_ROOT)
    parser.add_argument("--train-points", type=int, default=50000)
    parser.add_argument("--eval-points", type=int, default=10000)
    parser.add_argument("--pair-samples", type=int, default=20000)
    parser.add_argument(
        "--leaf-grid-max",
        type=int,
        default=max(DEFAULT_LEAF_GRID),
        help="Largest distillation leaf budget; the grid is powers of two up to this value so threshold estimates are uncensored in practice.",
    )
    parser.add_argument(
        "--min-obs-per-leaf",
        type=int,
        default=DEFAULT_MIN_OBS_PER_LEAF,
        help="Training points are scaled to at least this many oracle samples per requested leaf (TREPAN's S_min rationale; Herbinger et al. use a 50-observation node minimum).",
    )
    parser.add_argument("--prediction-batch-size", type=int, default=1024)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Run metrics on a partial artifact set (intended for smoke tests).",
    )
    return parser


def _write_audit(results_root: Path) -> pd.DataFrame:
    audit = audit_legacy_results(PROJECT_ROOT)
    results_root.mkdir(parents=True, exist_ok=True)
    audit.to_csv(results_root / "artifact_audit.csv", index=False)
    return audit


def _prepare(args: argparse.Namespace, problems) -> None:
    if args.regenerate:
        prepare_synthetic_artifacts(
            problems,
            models=tuple(args.acquisition_models),
            n_runs=args.n_runs,
            n_initial=args.n_initial,
            n_iterations=args.n_iterations,
            n_jobs=args.jobs,
            root=args.dataset_root,
            overwrite=args.overwrite_artifacts,
        )
    if args.include_sushi:
        prepare_sushi_artifacts(
            n_users=args.sushi_users,
            root=args.dataset_root,
            overwrite=args.overwrite_artifacts,
        )
    if args.pmr_parquet is not None:
        pmr_dir = PROJECT_ROOT / "use_cases" / "PMR"
        prepare_pmr_artifact(
            args.pmr_parquet,
            cache_dir=pmr_dir / "pmr_cache",
            registry_dir=pmr_dir,
            root=args.dataset_root,
            overwrite=args.overwrite_artifacts,
        )


def _validate_artifact_gate(args: argparse.Namespace, problems, artifacts) -> None:
    if args.allow_incomplete:
        return
    missing = []
    required_models = (
        ("DT-PBO",)
        if args.phase == "complexity"
        else ("DT-PBO", "GP-qEUBO")
    )
    for problem in problems:
        for model in required_models:
            for run_id in range(args.n_runs):
                path = artifact_path(
                    problem.name,
                    model,
                    run_id,
                    args.dataset_root,
                )
                if not path.exists():
                    missing.append(path)
    if missing:
        preview = ", ".join(str(path) for path in missing[:3])
        raise FileNotFoundError(
            f"Missing {len(missing)} final-dataset artifacts ({preview}). The legacy result CSVs contain trajectories only. Re-run with --regenerate --jobs N, or use --allow-incomplete for a deliberate partial analysis."
        )
    if not artifacts:
        raise FileNotFoundError("No dataset artifacts were discovered.")


def _write_results_notes(results_root: Path, artifacts) -> Path:
    lines = [
        "# Interpretability results",
        "",
        f"Artifacts analyzed: {len(artifacts)}.",
        "",
        "The legacy numerical-experiment CSVs store regret/time trajectories, not final winner/loser datasets or seed identifiers. Synthetic artifacts in `datasets/` were therefore regenerated from the original acquisition loops and are versioned, resumable `.npz` files.",
        "",
    ]
    threshold_path = results_root / "distill_thresholds.csv"
    if threshold_path.exists():
        thresholds = pd.read_csv(threshold_path)
        lines.extend(["", "## Result-direction audit", ""])
        for _, row in thresholds.iterrows():
            maximum = int(row.get("L95_maximum", 0))
            if int(row["L95_reached_n"]) == 0:
                verdict = (
                    f"all runs were censored above the {maximum}-leaf grid"
                )
            elif float(row["L95_mean"]) > float(row["dt_n_leaves_mean"]):
                verdict = "GP L95 exceeded DT-PBO's mean leaf count"
            else:
                verdict = (
                    "exception: GP L95 did not exceed DT-PBO's mean leaf count"
                )
            lines.append(f"- {row['display_name']}: {verdict}.")
    lines.extend(
        [
            "",
            "SkewGP-HB-EI is intentionally out of scope: repeated perturbation refits are too costly for the rebuttal window, while GP-qEUBO provides the required post-hoc comparison.",
        ]
    )
    output = results_root / "RESULTS.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    problems = select_benchmarks(args.problems)
    ensure_output_dirs(args.results_root, args.tables_root, args.figures_root)
    _write_audit(args.results_root)

    if args.phase in {"prepare", "all"}:
        _prepare(args, problems)
    if args.phase == "audit":
        return 0
    if args.phase == "prepare":
        return 0
    if args.phase == "latex":
        generate_latex_outputs(
            results_root=args.results_root,
            tables_root=args.tables_root,
        )
        return 0

    artifacts = discover_artifacts(args.dataset_root)
    selected_problem_names = {problem.name for problem in problems}
    artifacts = [
        artifact
        for artifact in artifacts
        if artifact.problem in selected_problem_names
        or artifact.problem in {"SushiA", "PMR_INBOX_A"}
    ]
    _validate_artifact_gate(args, problems, artifacts)

    if args.phase in {"complexity", "all"}:
        _, complexity_summary = run_complexity(
            artifacts,
            results_root=args.results_root,
        )
        write_complexity_table(
            complexity_summary,
            args.tables_root / "complexity_table.tex",
        )
    if args.phase in {"distill", "all"}:
        _, _, threshold_summary = run_distillation(
            artifacts,
            results_root=args.results_root,
            figures_root=args.figures_root,
            leaf_grid=_power_of_two_grid(args.leaf_grid_max),
            n_train=args.train_points,
            n_eval=args.eval_points,
            n_pairs=args.pair_samples,
            prediction_batch_size=args.prediction_batch_size,
            n_jobs=args.jobs,
            min_obs_per_leaf=args.min_obs_per_leaf,
        )
        write_l90_l95_table(
            threshold_summary,
            args.tables_root / "L90_L95_table.tex",
        )
    if args.phase == "all":
        generate_latex_outputs(
            results_root=args.results_root,
            tables_root=args.tables_root,
        )
    _write_results_notes(args.results_root, artifacts)
    manifest = {
        "n_artifacts": len(artifacts),
        "problems": sorted({artifact.problem for artifact in artifacts}),
        "metric_seed_policy": "1000 + run_id",
        "skewgp_in_scope": False,
    }
    (args.results_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
