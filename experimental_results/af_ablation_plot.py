from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REGRET_DIR = BASE / "acquisition_ablation_study" / "regret"

# Matches files like:
# [results_DT_pairwise_expected_improvement_Levy2D_ratio=0.25_noise=0.0.csv](http://_vscodecontentref_/3)
FNAME_RE = re.compile(
    r"^results_DT_(?P<af>.+)_(?P<problem>[^_]+)_ratio=0.25_noise=0.0.csv$"
)

PROBLEMS = [
    ("hart6D", "Hartmann 6D", 3.32237),
    ("Rosenbrock5D", "Rosenbrock 5D", 0.0),
    ("Branin2D", "Branin 2D", -0.397887),
    ("Schwefel5D", "Schwefel 5D", 5.6876582),
    ("Levy2D", "Levy 2D", 0.0),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658),
    ("Holder2D", "Holder 2D", 19.2085),
    ("DeJong2D", "De Jong N.5 2D", -0.9980),
]

YLIMS = {
    "hart6D": (0, None),
    "Rosenbrock5D": (0, 3000),
    "Branin2D": (0, 0.4),
    "Schwefel5D": (0, None),
    "Levy2D": (0, 0.3),
    "Michalewicz5D": (0, 4),
    "Holder2D": (0, 5),
    "DeJong2D": (0, 40),
}

AF_LABELS = {
    "EUBO": "EUBO",
    "pairwise_expected_improvement": "Pairwise EI",
    "pairwise_thompson_sampling": "Pairwise TS",
    "MPES": "MPES",
    "random": "Random",
}

AF_COLORS = {
    "EUBO": "#1f77b4",
    "pairwise_expected_improvement": "#2ca02c",
    "pairwise_thompson_sampling": "#d62728",
    "MPES": "#ff7f0e",
    "random": "#9467bd",
}


def collect_files():
    files_by_problem = {}
    for f in REGRET_DIR.glob("results_DT_*.csv"):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        af = m.group("af")
        problem = m.group("problem")
        files_by_problem.setdefault(problem, {})[af] = f
    return files_by_problem


def plot_problem(ax, problem_key, title, optimum, files_by_problem):
    af_files = files_by_problem.get(problem_key, {})
    plotted_any = False

    for af, path in sorted(af_files.items()):
        df = pd.read_csv(path)

        # Stored values are negative utility in these experiment files.
        values = -1.0 * df.values
        regret = np.abs(optimum - values)

        mean = regret.mean(axis=0)
        std = regret.std(axis=0)
        print(f"Problem: {problem_key}, AF: {af}, Mean regret: {mean[-1]:.4f}, std: {std[-1]:.4f}")

        x = np.arange(mean.shape[0])

        label = AF_LABELS.get(af, af)
        color = AF_COLORS.get(af, None)

        ax.plot(x, mean, linewidth=2.5, label=label, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.20, color=color)
        plotted_any = True

    ax.set_title(title, fontsize=14)
    ax.set_ylim(YLIMS.get(problem_key, (0, None)))
    # ax.set_xlim([0, None])
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)

    if not plotted_any:
        ax.text(
            0.5, 0.5, "No DT ablation data",
            ha="center", va="center", transform=ax.transAxes, fontsize=11
        )


def make_plot():
    files_by_problem = collect_files()

    fig, axes = plt.subplots(2, 4, figsize=(20, 7), sharex=True, constrained_layout=True)

    for idx, (problem, title, optimum) in enumerate(PROBLEMS):
        r, c = divmod(idx, 4)
        plot_problem(axes[r, c], problem, title, optimum, files_by_problem)

    fig.supxlabel("Iterations", fontsize=14)
    fig.supylabel("Regret", fontsize=14)

    # Build legend from all axes, unique labels in first-seen order.
    handles, labels = [], []
    for ax in axes.ravel():
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)

    if labels:
        fig.legend(
            handles, labels,
            loc="upper center",
            ncol=len(labels),
            bbox_to_anchor=(0.5, 1.05),
            fontsize=12
        )

    out_path = BASE / "af_ablation_plot.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    make_plot()