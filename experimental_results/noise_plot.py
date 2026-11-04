import os
import sys
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))

from baselines_comparison.protocol import estimate_median_gap  # torch-free copy of utils.estimate_median_gap
from optimization_test_functions import (
    levy_nD, rosen, michalewicz_utility, hart6_not_scaled,
    schwefel, braninmodif, holder, dejong5,
)

DT_FOLDER     = BASE / "DT_results"     / "regret"
GP_FOLDER     = BASE / "GP_results"     / "regret"
SKEWGP_FOLDER = BASE / "skewGP_results" / "regret"
# r = 0 is the main POP-BO run; r > 0 comes from
# baselines_comparison/run_popbo_paper_studies.py --studies noise.
POPBO_FOLDERS = [BASE / "POPBO_results" / "regret", BASE / "POPBO_paper_studies" / "regret"]

# Ratios (noise / median_gap).  0.0 is plotted at X_ZERO on log scale.
RATIOS       = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
X_ZERO       = 0.02          # symbolic x position for ratio=0 on log axis
X_POSITIONS  = [X_ZERO, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0]
RATIO_LABELS = ["0", "0.05", "0.1", "0.25", "0.5", "1.0", "2.0"]

MODELS = {
    "DT":     {"color": "tab:blue",   "marker": "o"},
    "GP":     {"color": "tab:orange", "marker": "s"},
    "SkewGP": {"color": "tab:green",  "marker": "^"},
    "POP-BO": {"color": "tab:purple", "marker": "D"},
}

# (problem token, display title, optimum, dim, bounds, utility_func, row, col)
FUNCTIONS = [
    ("hart6D",        "Hartmann 6D",    3.32237,   6, [*[(0, 1)]*6],                           hart6_not_scaled,    0, 0),
    ("Rosenbrock5D",  "Rosenbrock 5D",  0.0,       5, [*[(-5, 10)]*5],                         rosen,               0, 1),
    ("Branin2D",      "Branin 2D",      -0.397887, 2, [(-5, 10), (0, 15)],                     braninmodif,         0, 2),
    ("Schwefel5D",    "Schwefel 5D",    5.6876582, 5, [*[(-500, 500)]*5],                       schwefel,            0, 3),
    ("Levy2D",        "Levy 2D",        0.0,       2, [(-10, 10), (-10, 10)],                   levy_nD,             1, 0),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658,  5, [*[(0, np.pi)]*5],                        michalewicz_utility, 1, 1),
    ("Holder2D",      "Holder 2D",      19.2085,   2, [(-10, 10), (-10, 10)],                   holder,              1, 2),
    ("DeJong2D",      "De Jong N.5 2D", -0.9980,   2, [(-65.536, 65.536), (-65.536, 65.536)],  dejong5,             1, 3),
]


def get_regret(filepath, optimum):
    df = pd.read_csv(filepath)
    values = -1.0 * df.to_numpy(dtype=float)
    return np.abs(values[:, -1] - optimum)


def discover_noise_files(folder, pattern_str):
    """Return dict {noise_val: filepath} for all matching files.

    Case-insensitive: DT/GP/SkewGP wrote Schwefel5D as 'schwefel5D'."""
    pattern = re.compile(pattern_str, re.IGNORECASE)
    result = {}
    if not folder.exists():
        return result
    for fname in os.listdir(folder):
        m = pattern.match(fname)
        if m:
            result[float(m.group(1))] = folder / fname
    return result


def match_files_to_ratios(noise_file_dict, target_noise_levels):
    """
    For each (ratio, target) pair return (x_position, filepath) or None.
    ratio=0 → exact lookup for noise=0.0.
    """
    matched = []
    for ratio, x_pos, target in zip(RATIOS, X_POSITIONS, target_noise_levels):
        if target == 0.0:
            if 0.0 in noise_file_dict:
                matched.append((x_pos, noise_file_dict[0.0]))
        else:
            available = {k: v for k, v in noise_file_dict.items() if k != 0.0}
            if not available:
                continue
            closest = min(available, key=lambda v: abs(v - target) / (target + 1e-12))
            if abs(closest - target) / (target + 1e-12) < 0.55:
                matched.append((x_pos, available[closest]))
    return matched


def noise_plot(problem, ax, optimum, target_noises):
    dt_files = discover_noise_files(
        DT_FOLDER,
        rf"results_DT_EUBO_{re.escape(problem)}_ratio=0\.25_noise=([\d.]+)\.csv$"
    )
    skewgp_files = discover_noise_files(
        SKEWGP_FOLDER,
        rf"results_skewGP_HB_EI_{re.escape(problem)}_kernel=RBF_noise=([\d.]+)\.csv$"
    )
    gp_files = discover_noise_files(
        GP_FOLDER,
        rf"results_GP_EUBO_{re.escape(problem)}_kernel=RBF_noise=([\d.]+)\.csv$"
    )

    popbo_files = {}
    for folder in POPBO_FOLDERS:
        popbo_files.update(discover_noise_files(
            folder, rf"results_POPBO_{re.escape(problem)}_noise=([\d.]+)\.csv$"))

    model_data = {
        "DT":     match_files_to_ratios(dt_files,     target_noises),
        "GP":     match_files_to_ratios(gp_files,     target_noises),
        "SkewGP": match_files_to_ratios(skewgp_files, target_noises),
        "POP-BO": match_files_to_ratios(popbo_files, target_noises),
    }

    for model, matched in model_data.items():
        if not matched:
            continue
        style = MODELS[model]
        xs    = np.array([x for x, _ in matched])
        means = np.array([get_regret(fp, optimum).mean() for _, fp in matched])
        stds  = np.array([get_regret(fp, optimum).std()  for _, fp in matched])

        ax.plot(xs, means, linewidth=4, label=model,
                color=style["color"], marker=style["marker"], markersize=10)
        ax.fill_between(xs, means - stds, means + stds, alpha=0.3, color=style["color"])



def compare_noise():
    fig, axes = plt.subplots(2, 4, figsize=(20, 7), constrained_layout=True)

    for problem, title, optimum, dim, bounds, utility_func, row, col in FUNCTIONS:
        ax = axes[row][col]

        median_gap    = estimate_median_gap(utility_func, dim=dim, bounds=bounds)
        target_noises = [r * median_gap / np.sqrt(2) for r in RATIOS]

        noise_plot(problem, ax, optimum, target_noises)

        ax.set_xscale("log")
        ax.set_xticks(X_POSITIONS)
        ax.set_xticklabels(RATIO_LABELS)
        ax.set_xlim(X_ZERO * 0.6, 2.0 * 1.15)
        ax.set_title(title, fontsize=18)
        ax.set_ylim(bottom=0)
        ax.grid(True)
        ax.tick_params(labelsize=16)

    fig.supxlabel("r", fontsize=17)
    fig.supylabel("Regret", fontsize=17)

    lines, labels = [], []
    for ax in axes.ravel():
        for line, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                lines.append(line)
                labels.append(label)
    fig.legend(lines, labels, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 1.07), fontsize=16)

    plt.savefig(BASE / "noise_final_regret_plot.pdf", bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    compare_noise()

