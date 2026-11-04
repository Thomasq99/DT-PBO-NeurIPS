import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

# File templates for each model
DT_TEMPLATE      = "results_DT_EUBO_{problem}_ratio=0.25_noise=0.0.csv"
GP_TEMPLATE      = "results_GP_EUBO_{problem}_kernel=RBF_noise=0.0.csv"
SKEWGP_TEMPLATE  = "results_skewGP_HB_EI_{problem}_kernel=RBF_noise=0.0.csv"
# POP-BO with its default Matérn-5/2 kernel (baselines_comparison/run_popbo.py).
POPBO_TEMPLATE   = "results_POPBO_{problem}_noise=0.0.csv"

FOLDERS = {
    "DT":     BASE / "DT_results"     / "regret",
    "GP":     BASE / "GP_results"     / "regret",
    "SkewGP": BASE / "skewGP_results" / "regret",
    "POP-BO": BASE / "POPBO_results"  / "regret",
}

TEMPLATES = {
    "DT":     DT_TEMPLATE,
    "GP":     GP_TEMPLATE,
    "SkewGP": SKEWGP_TEMPLATE,
    "POP-BO": POPBO_TEMPLATE,
}

# Explicit so line and band colours match; POP-BO as in the dimension/noise plots.
COLORS = {"DT": "tab:blue", "GP": "tab:orange", "SkewGP": "tab:green", "POP-BO": "tab:purple"}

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


def resolve_case(filepath):
    """DT/GP wrote Schwefel5D as 'schwefel5D'; match file names case-insensitively."""
    if filepath.exists() or not filepath.parent.is_dir():
        return filepath
    matches = [f for f in filepath.parent.iterdir() if f.name.lower() == filepath.name.lower()]
    return matches[0] if len(matches) == 1 else filepath


def convergence_plot(problem, ax, optimum):
    n_iters = None
    for model, folder in FOLDERS.items():
        filename = TEMPLATES[model].format(problem=problem)
        filepath = resolve_case(folder / filename)
        if not filepath.exists():
            print(f"[{model}] File not found: {filepath}")
            continue

        iterations = pd.read_csv(filepath)
        iterations = -1.0 * iterations
        regret = np.abs(optimum - iterations)
        mean = regret.mean(axis=0).values
        std  = regret.std(axis=0).values
        n_iters = len(mean)

        x = np.arange(n_iters)
        color = COLORS[model]
        ax.plot(x, mean, linewidth=4, label=model, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.3, color=color)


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

    plt.savefig(BASE / 'convergence_plot.pdf', bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    compare_convergence()
