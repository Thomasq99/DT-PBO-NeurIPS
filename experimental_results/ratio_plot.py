from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Optima for each problem (negated where needed, same sign convention as plot_convergence.py)
OPTIMA = {
    "Branin2D": -0.397887,
    "DeJong2D": -0.9980,
    "hart6D": 3.32237,
    "Holder2D": 19.2085,
    "Levy2D": 0.0,
    "Michalewicz5D": 4.6876582,
    "Rosenbrock5D": 0.0,
    "Schwefel5D": 5.6876582,
}

# (problem token in filename, legend label) – only problems with varying ratio
FUNCTIONS = [
    ("hart6D",        "Hartmann 6D"),
    ("Rosenbrock5D",  "Rosenbrock 5D"),
    ("Branin2D",      "Branin 2D"),
    ("Schwefel5D",    "Schwefel 5D"),
    ("Levy2D",        "Levy 2D"),
    ("Michalewicz5D", "Michalewicz 5D"),
    ("Holder2D",      "Holder 2D"),
    ("DeJong2D",      "De Jong N.5 2D"),
]

YLIMS = {
    "Levy2D":   (0.0, 0.02),
    "Branin2D": (0.0, 0.2),
}

# Regex to extract ratio from filenames like:
# results_DT_EUBO_{Problem}_ratio={ratio}_noise={noise}.csv
FILE_PATTERN = re.compile(r"results_DT_EUBO_(.+)_ratio=([0-9.eE+\-]+)_noise=([0-9.eE+\-]+)\.csv")


def load_regret_folder(regret_dir: Path):
    """
    Returns a dict: {problem_token: [(ratio, csv_path), ...]} 
    Only includes files with noise=0.0.
    """
    data = {}
    for csv_path in regret_dir.glob("*.csv"):
        m = FILE_PATTERN.match(csv_path.name)
        if not m:
            continue
        problem, ratio_str, noise_str = m.group(1), m.group(2), m.group(3)
        if float(noise_str) != 0.0:
            continue
        data.setdefault(problem, []).append((float(ratio_str), csv_path))
    # sort by ratio
    for problem in data:
        data[problem].sort(key=lambda x: x[0])
    return data


def compute_final_regret(csv_path: Path, optimum: float):
    iterations = pd.read_csv(csv_path).to_numpy(dtype=float)
    values = -1.0 * iterations
    regrets = np.abs(optimum - values)
    best_regret_per_run = np.min(regrets, axis=1)
    return float(np.mean(best_regret_per_run)), float(np.std(best_regret_per_run))


def plot_ratio_vs_final_regret(base_dir: Path):
    regret_dir = base_dir / "DT_results" / "regret"
    if not regret_dir.exists():
        raise FileNotFoundError(f"Regret folder not found: {regret_dir}")

    all_data = load_regret_folder(regret_dir)

    # ── Per-benchmark 2 × 4 grid ─────────────────────────────────────────────
    n_funcs = len(FUNCTIONS)
    n_rows = 2
    n_cols = (n_funcs + 1) // n_rows
    fig2, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten()

    for idx, (function_token, label) in enumerate(FUNCTIONS):
        ax2 = axes[idx]
        if function_token not in all_data or function_token not in OPTIMA:
            ax2.set_visible(False)
            continue

        x_ratios, y_mean, y_std = [], [], []
        for ratio, csv_path in all_data[function_token]:
            mean_regret, std_regret = compute_final_regret(csv_path, OPTIMA[function_token])
            x_ratios.append(ratio)
            y_mean.append(mean_regret)
            y_std.append(std_regret)

        x = np.asarray(x_ratios)
        y = np.asarray(y_mean)
        s = np.asarray(y_std)

        ax2.plot(x, y, marker="o", linewidth=2, color="steelblue")
        ax2.fill_between(x, np.maximum(y - s, 0.0), y + s, alpha=0.2, color="steelblue")
        ax2.set_xscale("log")
        ax2.set_title(label, fontsize=16)
        ylim = YLIMS.get(function_token, (0.0, None))
        ax2.set_ylim(ylim)
        ax2.grid(True, linestyle="--", alpha=0.4)

    for idx in range(n_funcs, len(axes)):
        axes[idx].set_visible(False)

    fig2.supxlabel("Noise/Prior", fontsize=16)
    fig2.supylabel("Final Regret", fontsize=16)

    out_path2 = base_dir / "ratio_plot_per_benchmark.pdf"
    fig2.tight_layout(rect=[0.03, 0.03, 1, 1])
    fig2.savefig(out_path2, bbox_inches="tight", dpi=400)
    print(f"Saved: {out_path2}")

    plt.show()


if __name__ == "__main__":
    plot_ratio_vs_final_regret(Path(__file__).resolve().parent)
