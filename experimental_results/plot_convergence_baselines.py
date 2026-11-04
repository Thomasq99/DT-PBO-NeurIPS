import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

DT_TEMPLATE        = "results_DT_EUBO_{problem}_ratio=0.25_noise=0.0.csv"
MAXMINLCB_TEMPLATE = "results_MaxMinLCB_{problem}_arms={arms}_noise=0.0.csv"

DT_FOLDER        = BASE / "DT_results" / "regret"
MAXMINLCB_FOLDER = BASE / "MaxMinLCB_results" / "regret"

# Default number of arms: 100 for the 2D problems, 200 for the 5D/6D problems
DEFAULT_ARMS = {
    "hart6D": 200, "Rosenbrock5D": 200, "Schwefel5D": 200, "Michalewicz5D": 200,
    "Branin2D": 100, "Levy2D": 100, "Holder2D": 100, "DeJong2D": 100,
}

# (file problem token, display title, optimum, row, col)
FUNCTIONS = [
    ("hart6D",        "Hartmann 6D",    3.32237,    0, 0),
    ("Rosenbrock5D",  "Rosenbrock 5D",  0.0,        0, 1),
    ("Branin2D",      "Branin 2D",      -0.397887,  0, 2),
    ("Schwefel5D",    "Schwefel 5D",    5.6876582,  0, 3),
    ("Levy2D",        "Levy 2D",        0.0,        1, 0),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658,   1, 1),
    ("Holder2D",      "Holder 2D",      19.2085,    1, 2),
    ("DeJong2D",      "De Jong N.5 2D", -0.9980,    1, 3),
]

YLIMS = {
    "hart6D":        (0, None),
    "Rosenbrock5D":  (0, 3000),
    "Branin2D":      (0, 0.4),
    "Schwefel5D":    (0, None),
    "Levy2D":        (0, 0.3),
    "Michalewicz5D": (0, 4),
    "Holder2D":      (0, 5),
    "DeJong2D":      (0, 40),
}


def plot_curve(ax, filepath, optimum, label):
    if not filepath.exists():
        print(f"[{label}] File not found: {filepath}")
        return
    regret = np.abs(optimum - (-1.0 * pd.read_csv(filepath)))
    mean = regret.mean(axis=0).values
    std = regret.std(axis=0).values
    x = np.arange(len(mean))
    ax.plot(x, mean, linewidth=4, label=label)
    ax.fill_between(x, mean - std, mean + std, alpha=0.3)


def convergence_plot(problem, ax, optimum):
    runs = [
        ("DT-PBO", DT_FOLDER / DT_TEMPLATE.format(problem=problem)),
        ("MaxMinLCB (400 arms)",
         MAXMINLCB_FOLDER / MAXMINLCB_TEMPLATE.format(problem=problem, arms=400)),
        ("MaxMinLCB (default values)",
         MAXMINLCB_FOLDER / MAXMINLCB_TEMPLATE.format(problem=problem, arms=DEFAULT_ARMS[problem])),
    ]
    for label, filepath in runs:
        plot_curve(ax, filepath, optimum, label)


def compare_convergence():
    fig, axes = plt.subplots(2, 4, figsize=(20, 7), sharex=True, constrained_layout=True)

    for problem, title, optimum, row, col in FUNCTIONS:
        ax = axes[row][col]
        convergence_plot(problem, ax, optimum)
        ax.set_title(title, fontsize=18)
        ax.set_ylim(YLIMS[problem])
        ax.set_xlim([0, None])
        ax.grid(True)
        ax.tick_params(labelsize=16)

    fig.supxlabel("Iterations", fontsize=17)
    fig.supylabel("Regret", fontsize=17)

    lines, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(lines, labels, loc='upper center', ncol=len(labels),
               bbox_to_anchor=(0.5, 1.07), fontsize=16)

    plt.savefig(BASE / 'convergence_plot_DT_vs_MaxMinLCB.pdf', bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    compare_convergence()
