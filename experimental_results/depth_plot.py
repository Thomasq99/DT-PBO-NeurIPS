import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE = Path(__file__).resolve().parent
DT_REGRET_DIR = BASE / "DT_results" / "regret"

# Pattern: results_DT_EUBO_{Problem}_ratio=0.25_noise=0.0_max_depth={depth}.csv
DT_DEPTH_PATTERN = re.compile(
    r"results_DT_EUBO_([A-Za-z0-9]+)_ratio=[\d.]+_noise=0\.0_max_depth=(\d+)\.csv"
)

# (problem token, display title, optimum) — same order as convergence_plot
FUNCTIONS = [
    ("hart6D",        "Hartmann 6D",    3.32237),
    ("Rosenbrock5D",  "Rosenbrock 5D",  0.0),
    ("Branin2D",      "Branin 2D",      -0.397887),
    ("Schwefel5D",    "Schwefel 5D",    5.6876582),
    ("Levy2D",        "Levy 2D",        0.0),
    ("Michalewicz5D", "Michalewicz 5D", 4.6876582),
    ("Holder2D",      "Holder 2D",      19.2085),
    ("DeJong2D",      "De Jong N.5 2D", -0.9980),
]

COLOR = "tab:blue"


def _load_depth_data(regret_dir):
    """Return {problem_token: {depth: (mean_regret, std_regret)}}."""
    data = {}
    optima = {tok: opt for tok, _, opt in FUNCTIONS}

    for fname in os.listdir(regret_dir):
        m = DT_DEPTH_PATTERN.match(fname)
        if not m:
            continue
        problem, depth_str = m.group(1), m.group(2)
        depth = int(depth_str)

        if problem not in optima:
            continue

        optimum = optima[problem]
        df = pd.read_csv(regret_dir / fname)
        if df.empty:
            continue

        values = -1.0 * df.to_numpy(dtype=float)
        regret = np.abs(values[:, -1] - abs(optimum))
        data.setdefault(problem, {})[depth] = (regret.mean(), regret.std())

    return data


def depth_plot():
    data = _load_depth_data(DT_REGRET_DIR)

    fig, axes = plt.subplots(2, 4, figsize=(24, 10), constrained_layout=True)
    axes_flat = axes.flatten()

    for ax, (problem, title, _) in zip(axes_flat, FUNCTIONS):
        if problem not in data or not data[problem]:
            ax.text(0.5, 0.5, f'No data for {problem}',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(title, fontsize=18)
            ax.tick_params(labelsize=16)
            ax.grid(True)
            continue

        depth_dict = data[problem]
        depths = np.array(sorted(depth_dict.keys()))
        means  = np.array([depth_dict[d][0] for d in depths])
        stds   = np.array([depth_dict[d][1] for d in depths])

        ax.plot(depths, means, linewidth=4, color=COLOR)
        ax.fill_between(depths, means - stds, means + stds, alpha=0.3, color=COLOR)

        ax.set_title(title, fontsize=18)
        ax.set_xticks(depths)
        ax.tick_params(labelsize=16)
        ax.grid(True)

    fig.supxlabel("Max Depth", fontsize=17)
    fig.supylabel("Regret", fontsize=17)

    out_path = BASE / "depth_plot.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved plot to {out_path}")
    plt.show()


if __name__ == "__main__":
    depth_plot()

