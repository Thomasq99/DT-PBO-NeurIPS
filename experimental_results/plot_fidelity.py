"""Render the paper's GP-to-tree fidelity figure from saved results; no fitting.

Run from the repository root: python experimental_results/plot_fidelity.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    with (ROOT / "results/interpretability/distill_all.csv").open() as source:
        rows = list(csv.DictReader(source))
    problems = list(dict.fromkeys(row["problem"] for row in rows))
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.5), sharex=True, sharey=True)
    for axis, problem in zip(axes.flat, problems):
        cell = [row for row in rows if row["problem"] == problem]
        gp = [row for row in cell if row["model"] == "GP-qEUBO distilled tree"]
        dt = [row for row in cell if row["model"] == "DT-PBO"]
        leaves = sorted({int(row["n_leaves"]) for row in gp})
        values = np.array([
            [float(row["pair_agreement"]) for row in gp if int(row["n_leaves"]) == size]
            for size in leaves
        ])
        assert values.shape == (12, 20) and len(dt) == 20
        mean, std = values.mean(axis=1), values.std(axis=1, ddof=0)
        axis.plot(leaves, mean, "o-", color="#0072B2", markersize=3,
                  linewidth=1.4, label="Tree fitted to GP mean")
        axis.fill_between(leaves, np.maximum(0, mean - std),
                          np.minimum(1, mean + std), color="#0072B2", alpha=0.18)
        axis.scatter([int(row["n_leaves"]) for row in dt],
                     [float(row["pair_agreement"]) for row in dt],
                     marker="*", s=28, color="#D55E00", alpha=0.7,
                     label="DT-PBO (own tree)", zorder=4)
        axis.axhline(0.90, color="0.5", linestyle="--", linewidth=0.7)
        axis.axhline(0.95, color="0.5", linestyle=":", linewidth=0.7)
        axis.set_xscale("log", base=2)
        axis.set_xticks([2, 16, 256, 4096], ["2", "16", "256", "4096"])
        axis.set_ylim(0.45, 1.04)
        axis.set_yticks([0.5, 0.7, 0.9, 1.0])
        axis.tick_params(labelsize=8)
        axis.set_title(cell[0]["display_name"], fontsize=10)
        axis.grid(alpha=0.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Tree leaves (log scale)", fontsize=10)
    fig.supylabel("Pairwise fidelity to own model", fontsize=10)
    fig.tight_layout(rect=(0.025, 0.025, 1, 0.93), h_pad=1.2, w_pad=0.6)
    output = ROOT / "figures/gp_tree_fidelity.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {output} from saved fidelity results.")


if __name__ == "__main__":
    main()
