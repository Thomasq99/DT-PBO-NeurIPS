import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

FOLDERS = {
    "DT":     BASE / "DT_results"     / "regret",
    "GP":     BASE / "GP_results"     / "regret",
    "SkewGP": BASE / "skewGP_results" / "regret",
}

# POP-BO's default Matérn-5/2 runs are the main results; the other kernels come from
# baselines_comparison/run_popbo_kernel_sweep.py.
POPBO_FILES = {
    "RBF":        BASE / "POPBO_kernel_sweep" / "rbf" / "regret" / "results_POPBO_kernel=rbf_{problem}_noise=0.0.csv",
    "Matern(12)": BASE / "POPBO_kernel_sweep" / "matern12" / "regret" / "results_POPBO_kernel=matern12_{problem}_noise=0.0.csv",
    "Matern(32)": BASE / "POPBO_kernel_sweep" / "matern32" / "regret" / "results_POPBO_kernel=matern32_{problem}_noise=0.0.csv",
    "Matern(52)": BASE / "POPBO_results" / "regret" / "results_POPBO_{problem}_noise=0.0.csv",
}

KERNELS = ["RBF", "Matern(12)", "Matern(32)", "Matern(52)"]

# (file problem token, display title, optimum, row, col)
FUNCTIONS = [
    ("hart6D",        "Hartmann 6D",    3.32237,   0, 0),
    ("Rosenbrock5D",  "Rosenbrock 5D",  0.0,       0, 1),
    ("Branin2D",      "Branin 2D",      -0.397887, 0, 2),
    ("Schwefel5D",    "Schwefel 5D",    5.6876582, 0, 3),
    ("Levy2D",        "Levy 2D",        0.0,       1, 0),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658,  1, 1),
    ("Holder2D",      "Holder 2D",      19.2085,   1, 2),
    ("DeJong2D",      "De Jong N.5 2D", -0.9980,   1, 3),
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

DT_COLOR = "#2c2c2c"
KERNEL_COLORS = {
    "RBF":        "#1f77b4",
    "Matern(12)": "#ff7f0e",
    "Matern(32)": "#2ca02c",
    "Matern(52)": "#d62728",
}
KERNEL_LABELS = {
    "RBF":        "RBF",
    "Matern(12)": "Matérn-1/2",
    "Matern(32)": "Matérn-3/2",
    "Matern(52)": "Matérn-5/2",
}


def resolve_case(filepath):
    """DT/GP/SkewGP wrote Schwefel5D as 'schwefel5D'; match file names case-insensitively."""
    if filepath.exists() or not filepath.parent.is_dir():
        return filepath
    matches = [f for f in filepath.parent.iterdir() if f.name.lower() == filepath.name.lower()]
    return matches[0] if len(matches) == 1 else filepath


def load_regret(filepath, optimum):
    filepath = resolve_case(filepath)
    if not filepath.exists():
        print(f"  [skip] Not found: {filepath.name}")
        return None, None
    df = pd.read_csv(filepath)
    iterations = -1.0 * df
    regret = np.abs(optimum - iterations)
    return regret.mean(axis=0).values, regret.std(axis=0).values


def plot_kernel_comparison(fig, axes, model_name, problem, optimum, row, col):
    ax = axes[row][col]

    # DT baseline
    dt_path = FOLDERS["DT"] / f"results_DT_EUBO_{problem}_ratio=0.25_noise=0.0.csv"
    mean, std = load_regret(dt_path, optimum)
    if mean is not None:
        x = np.arange(len(mean))
        ax.plot(x, mean, color=DT_COLOR, linewidth=3, label="DT", zorder=5)
        ax.fill_between(x, mean - std, mean + std, color=DT_COLOR, alpha=0.2)

    # Model lines per kernel
    for kernel in KERNELS:
        if model_name == "POP-BO":
            path = Path(str(POPBO_FILES[kernel]).format(problem=problem))
        else:
            if model_name == "GP":
                fname = f"results_GP_EUBO_{problem}_kernel={kernel}_noise=0.0.csv"
            else:
                fname = f"results_skewGP_HB_EI_{problem}_kernel={kernel}_noise=0.0.csv"
            path = FOLDERS[model_name] / fname
        mean, std = load_regret(path, optimum)
        if mean is None:
            continue
        x = np.arange(len(mean))
        color = KERNEL_COLORS[kernel]
        label = f"{model_name} ({KERNEL_LABELS[kernel]})"
        ax.plot(x, mean, color=color, linewidth=3, label=label)
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.2)


def make_figure(model_name, save_name):
    fig, axes = plt.subplots(2, 4, figsize=(22, 8), sharex=True, constrained_layout=True)

    for problem, title, optimum, row, col in FUNCTIONS:
        plot_kernel_comparison(fig, axes, model_name, problem, optimum, row, col)
        ax = axes[row][col]
        ax.set_title(title, fontsize=18)
        ax.set_ylim(YLIMS[problem])
        ax.set_xlim([0, None])
        ax.grid(True, alpha=0.4)
        ax.tick_params(labelsize=14)

    fig.supxlabel("Iterations", fontsize=16)
    fig.supylabel("Regret", fontsize=16)

    # Unique labels over all panels: a kernel may be missing from the first panel
    # while its POP-BO sweep is still running.
    lines, labels = [], []
    for ax in axes.ravel():
        for line, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                lines.append(line)
                labels.append(label)
    fig.legend(lines, labels, loc='upper center', ncol=len(labels),
               bbox_to_anchor=(0.5, 1.07), fontsize=16)

    out = BASE / save_name
    plt.savefig(out, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.show()


if __name__ == "__main__":
    make_figure("GP",     "kernel_plot_GP_vs_DT.pdf")
    make_figure("SkewGP", "kernel_plot_SkewGP_vs_DT.pdf")
    make_figure("POP-BO", "kernel_plot_POPBO_vs_DT.pdf")

