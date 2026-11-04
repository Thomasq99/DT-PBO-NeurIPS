from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .common import RESULTS_ROOT, TABLES_ROOT


def latex_escape(value: object) -> str:
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


def mean_std(mean: object, std: object, decimals: int = 2) -> str:
    if pd.isna(mean):
        return "--"
    if pd.isna(std):
        return f"{float(mean):.{decimals}f}"
    return f"${float(mean):.{decimals}f} \\pm {float(std):.{decimals}f}$"


def _write(path: Path, lines: Iterable[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_complexity_table(summary: pd.DataFrame, path: Path) -> Path:
    lines = [
        "% Requires \\usepackage{booktabs}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{DT-PBO model complexity at the final optimization iteration (mean $\\pm$ standard deviation over runs). The decision-path length is weighted by domain volume for continuous benchmarks and by the empirical item distribution for discrete data.}",
        "\\label{tab:complexity}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Problem & $d$ & Leaves & Internal nodes & Depth & Features used / $d$ & Path length \\\\",
        "\\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                latex_escape(row["display_name"]),
                int(row["d"]),
                mean_std(row["n_leaves_mean"], row["n_leaves_std"]),
                mean_std(
                    row["n_internal_nodes_mean"],
                    row["n_internal_nodes_std"],
                ),
                mean_std(row["max_depth_mean"], row["max_depth_std"]),
                mean_std(
                    row["n_features_used_over_d_mean"],
                    row["n_features_used_over_d_std"],
                ),
                mean_std(
                    row["avg_decision_path_length_mean"],
                    row["avg_decision_path_length_std"],
                ),
            )
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])

    lines.extend(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Per-feature DT-PBO split counts (mean $\\pm$ standard deviation). Feature indices follow the input ordering documented with each benchmark.}",
            "\\label{tab:complexity_feature_splits}",
            "\\begin{tabular}{llr}",
            "\\toprule",
            "Problem & Feature & Split count \\\\",
            "\\midrule",
        ]
    )
    for _, row in summary.iterrows():
        for feature in range(int(row["d"])):
            lines.append(
                "{} & {} & {} \\\\".format(
                    latex_escape(row["display_name"]),
                    feature + 1,
                    mean_std(
                        row[f"feature_{feature}_split_count_mean"],
                        row[f"feature_{feature}_split_count_std"],
                    ),
                )
            )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return _write(path, lines)


def _threshold_cell(row: pd.Series, prefix: str) -> str:
    reached = int(row[f"{prefix}_reached_n"])
    censored = int(row[f"{prefix}_censored_n"])
    maximum = int(row[f"{prefix}_maximum"])
    if reached == 0:
        return f"$>{maximum}$ (all)"
    formatted = mean_std(row[f"{prefix}_mean"], row[f"{prefix}_std"])
    if censored:
        formatted += f"; $>{maximum}$ for {censored}/{reached + censored}"
    return formatted


def write_l90_l95_table(summary: pd.DataFrame, path: Path) -> Path:
    maximum = (
        int(summary["L95_maximum"].max())
        if "L95_maximum" in summary and len(summary)
        else 0
    )
    lines = [
        "% Requires \\usepackage{booktabs}",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Complexity required for faithful GP-qEUBO distillation. "
        "$L90$ and $L95$ are linearly interpolated first crossings of 0.90 and "
        "0.95 pairwise preference agreement; censored runs did not cross by "
        f"the largest tested budget of {maximum} leaves.}}",
        "\\label{tab:l90_l95}",
        "\\begin{tabular}{lrrr}",
        "\\toprule",
        "Problem & DT-PBO leaves & GP $L90$ & GP $L95$ \\\\",
        "\\midrule",
    ]
    for _, row in summary.iterrows():
        lines.append(
            "{} & {} & {} & {} \\\\".format(
                latex_escape(row["display_name"]),
                mean_std(row["dt_n_leaves_mean"], row["dt_n_leaves_std"]),
                _threshold_cell(row, "L90"),
                _threshold_cell(row, "L95"),
            )
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return _write(path, lines)


def write_distill_extended_table(
    matched: pd.DataFrame,
    control: pd.DataFrame,
    sigma: pd.DataFrame,
    path: Path,
) -> Path:
    """Size-matched fidelity, positive control, and posterior-std cost.

    Columns: fidelity of the best size-matched post-hoc tree at DT-PBO's own
    leaf budget (equal-leaf-count comparison, Herbinger et al., 2023); the
    self-distillation positive control that bounds the CART bias of the
    pipeline (validation on an interpretable gold-standard model, Ribeiro et
    al., 2016); and the additional leaves needed to also explain the GP
    posterior standard deviation, which is part of the explanation target for
    BO surrogates (Chakraborty et al., 2026).
    """
    control_lookup = {row["problem"]: row for _, row in control.iterrows()}
    sigma_lookup = {row["problem"]: row for _, row in sigma.iterrows()}
    maximum = (
        int(sigma["L90_maximum"].max())
        if "L90_maximum" in sigma and len(sigma)
        else 0
    )
    lines = [
        "% Requires \\usepackage{booktabs}",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Extended distillation diagnostics. $F@L_{DT}$ is the "
        "held-out pairwise agreement of a post-hoc tree given exactly "
        "DT-PBO's leaf budget. The control column applies the identical "
        "pipeline to DT-PBO's own utility surface and reports $L99$, the "
        "budget needed for 0.99 agreement with this tree-representable "
        "target; values close to the DT-PBO leaf count bound the "
        "distiller-induced bias of the pipeline. $\\sigma$-$L90$ is the "
        "budget needed to reach 0.90 agreement on the GP posterior standard "
        "deviation, which a faithful account of the surrogate must also "
        f"convey; censoring is at {maximum} leaves.}}",
        "\\label{tab:distill_extended}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Problem & DT-PBO leaves & GP $F@L_{DT}$ & Control $L99$ & "
        "GP $\\sigma$-$L90$ \\\\",
        "\\midrule",
    ]
    for _, row in matched.iterrows():
        control_row = control_lookup.get(row["problem"])
        sigma_row = sigma_lookup.get(row["problem"])
        lines.append(
            "{} & {} & {} & {} & {} \\\\".format(
                latex_escape(row["display_name"]),
                mean_std(
                    row["matched_leaves_mean"],
                    row["matched_leaves_std"],
                ),
                mean_std(
                    row["pair_agreement_mean"],
                    row["pair_agreement_std"],
                ),
                _threshold_cell(control_row, "L99")
                if control_row is not None
                else "--",
                _threshold_cell(sigma_row, "L90")
                if sigma_row is not None
                else "--",
            )
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
    return _write(path, lines)


def generate_latex_outputs(
    *,
    results_root: Path = RESULTS_ROOT,
    tables_root: Path = TABLES_ROOT,
) -> list[Path]:
    results_root, tables_root = Path(results_root), Path(tables_root)
    required = {
        "complexity": results_root / "complexity.csv",
        "thresholds": results_root / "distill_thresholds.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Cannot generate LaTeX; missing metric outputs: " + ", ".join(missing)
        )
    complexity = pd.read_csv(required["complexity"])
    thresholds = pd.read_csv(required["thresholds"])
    outputs = [
        write_complexity_table(
            complexity,
            tables_root / "complexity_table.tex",
        ),
        write_l90_l95_table(
            thresholds,
            tables_root / "L90_L95_table.tex",
        ),
    ]
    extended = {
        "matched": results_root / "distill_matched.csv",
        "control": results_root / "distill_control_thresholds.csv",
        "sigma": results_root / "distill_sigma_thresholds.csv",
    }
    if all(path.exists() for path in extended.values()):
        outputs.append(
            write_distill_extended_table(
                pd.read_csv(extended["matched"]),
                pd.read_csv(extended["control"]),
                pd.read_csv(extended["sigma"]),
                tables_root / "distill_extended_table.tex",
            )
        )
    return outputs
