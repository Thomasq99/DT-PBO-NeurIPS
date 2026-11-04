import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_FOLDERS = {
    "DT": os.path.join(BASE_DIR, "DT_results", "time"),
    "GP": os.path.join(BASE_DIR, "GP_results", "time"),
    "SkewGP": os.path.join(BASE_DIR, "skewGP_results", "time"),
    "POPBO": os.path.join(BASE_DIR, "POPBO_results", "time"),
}

# Maps display name -> substring to match in filename
FUNCTION_MAP = {
    "Levy 2D": "Levy2D",
    "Branin 2D": "Branin2D",
    "Rosenbrock 5D": "Rosenbrock5D",
    "Hartmann 6D": "hart6D",
    "Holder 2D": "Holder2D",
    "De Jong N.5 2D": "DeJong2D",
    "Michalewicz 5D": "Michalewicz5D",
    "Schwefel 5D": "Schwefel5D",
}

LAYOUT = [
    # (row, col, display_name)
    (0, 0, "Hartmann 6D"),
    (0, 1, "Rosenbrock 5D"),
    (0, 2, "Branin 2D"),
    (0, 3, "Schwefel 5D"),
    (1, 0, "Levy 2D"),
    (1, 1, "Michalewicz 5D"),
    (1, 2, "Holder 2D"),
    (1, 3, "De Jong N.5 2D"),
]

# Plot cumulative time on a logarithmic y-axis.
LOG_TIME = True

MODEL_COLORS = {"DT": "tab:blue", "GP": "tab:orange", "SkewGP": "tab:green", "POPBO": "tab:red"}


def load_time(model, problem_substr):
    folder = MODEL_FOLDERS[model]
    if not os.path.isdir(folder):
        return None, None
    # Case-insensitive (some files use 'schwefel5D'); only the noise-free run,
    # excluding noisy and q-batch variants.
    for f in sorted(os.listdir(folder)):
        if problem_substr.lower() in f.lower() and f.endswith("noise=0.0.csv"):
            df = pd.read_csv(os.path.join(folder, f))
            return df.mean(axis=0).values, df.std(axis=0).values
    return None, None


def running_time_plot_appendix():
    fig, axes = plt.subplots(2, 4, figsize=(20, 7), sharex=False, constrained_layout=True)

    for row, col, display_name in LAYOUT:
        ax = axes[row][col]
        problem_substr = FUNCTION_MAP[display_name]
        print(f"\n{display_name}:")
        for model, color in MODEL_COLORS.items():
            mean, std = load_time(model, problem_substr)
            if mean is None:
                print(f"  {model}: no data found")
                continue
            print(f"  {model}: final avg time = {mean[-1]:.2f}s (±{std[-1]:.2f}s)")
            x = np.arange(len(mean))
            ax.plot(x, mean, label=model, color=color, linewidth=2)
            ax.fill_between(x, mean - std, mean + std, alpha=0.3, color=color)
        ax.set_title(display_name, fontsize=18)
        if LOG_TIME:
            ax.set_yscale("log")
        ax.grid(True)
        ax.tick_params(labelsize=16)

    fig.supxlabel("Iterations", fontsize=17)
    fig.supylabel("Log Cumulative Time (s)" if LOG_TIME else "Cumulative Time (s)", fontsize=17)

    handles, labels = [], []
    for model, color in MODEL_COLORS.items():
        handles.append(plt.Line2D([0], [0], color=color, linewidth=2))
        labels.append(model)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.07), fontsize=16)

    plt.savefig(os.path.join(BASE_DIR, "time_plot_appendix.pdf"), bbox_inches="tight")
    # plt.show()


if __name__ == "__main__":
    running_time_plot_appendix()
