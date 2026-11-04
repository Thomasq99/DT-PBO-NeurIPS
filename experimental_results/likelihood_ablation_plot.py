from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
REGRET_DIR = BASE / "likelihood_ablation_study" / "regret"
# POP-BO's native likelihood is Bradley-Terry (logistic): the main runs. The probit
# variant comes from baselines_comparison/run_popbo_paper_studies.py --studies likelihood.
POPBO_FILES = {
    "logistic": BASE / "POPBO_results" / "regret" / "results_POPBO_{problem}_noise=0.0.csv",
    "probit": BASE / "POPBO_paper_studies" / "regret" / "results_POPBO_lik=probit_{problem}_noise=0.0.csv",
}

# Matches files like:
# results_DT_EUBO_logistic_Levy2D_ratio=0.25_noise=0.0.csv
FNAME_RE = re.compile(
    r"^results_DT_EUBO_(?P<likelihood>.+?)_(?P<problem>[^_]+)_ratio=.*_noise=.*\.csv$"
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

LIKELIHOOD_LABELS = {
    "logistic": "Logistic",
    "probit": "Probit",
    "gaussian": "Gaussian",
    "student_t": "Student-t",
}

METHOD_LINESTYLES = {"DT-PBO": "-", "POP-BO": "--"}

LIKELIHOOD_COLORS = {
    "logistic": "#1f77b4",
    "probit": "#2ca02c",
    "gaussian": "#d62728",
    "student_t": "#ff7f0e",
}


def collect_files():
    files_by_problem = {}
    for f in REGRET_DIR.glob("results_DT_EUBO_*.csv"):
        m = FNAME_RE.match(f.name)
        if not m:
            continue
        likelihood = m.group("likelihood")
        problem = m.group("problem")
        files_by_problem.setdefault(problem, {})[("DT-PBO", likelihood)] = f
    for likelihood, pattern in POPBO_FILES.items():
        for problem, _, _ in PROBLEMS:
            f = Path(str(pattern).format(problem=problem))
            if f.exists():
                files_by_problem.setdefault(problem, {})[("POP-BO", likelihood)] = f
            else:
                print(f"  [skip] Not found: {f.relative_to(BASE)}")
    return files_by_problem


def plot_problem(ax, problem_key, title, optimum, files_by_problem):
    likelihood_files = files_by_problem.get(problem_key, {})
    plotted_any = False

    for (method, likelihood), path in sorted(likelihood_files.items()):
        df = pd.read_csv(path)

        # Stored values are negative utility in these experiment files.
        values = -1.0 * df.values
        regret = np.abs(optimum - values)

        mean = regret.mean(axis=0)
        std = regret.std(axis=0)
        print(
            f"Problem: {problem_key}, Method: {method}, Likelihood: {likelihood}, "
            f"Mean regret: {mean[-1]:.4f}, std: {std[-1]:.4f}"
        )

        x = np.arange(mean.shape[0])

        label = f"{method} ({LIKELIHOOD_LABELS.get(likelihood, likelihood)})"
        color = LIKELIHOOD_COLORS.get(likelihood, None)

        ax.plot(x, mean, linewidth=2.5, label=label, color=color,
                linestyle=METHOD_LINESTYLES[method])
        ax.fill_between(x, mean - std, mean + std, alpha=0.20, color=color)
        plotted_any = True

    ax.set_title(title, fontsize=14)
    ax.set_ylim(YLIMS.get(problem_key, (0, None)))
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)

    if not plotted_any:
        ax.text(
            0.5,
            0.5,
            "No likelihood ablation data",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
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
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            bbox_to_anchor=(0.5, 1.05),
            fontsize=12,
        )

    out_path = BASE / "likelihood_ablation_plot.pdf"
    plt.savefig(out_path, bbox_inches="tight")
    plt.show()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    make_plot()
