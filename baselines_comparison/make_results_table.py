"""Build a cross-method results table from the regret/time CSVs in experimental_results/.

Reports final regret (mean +/- std over seeds) and mean wall-clock time per seed for
every method that has results for a given benchmark. Emits Markdown and LaTeX.

Run in any env with pandas:
    ~/miniconda3/envs/bdt_env/bin/python make_results_table.py
    ~/miniconda3/envs/bdt_env/bin/python make_results_table.py --format latex
"""
import argparse
import os

import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "experimental_results")

# (file token, display name, optimum) -- optima as used by plot_convergence.py
FUNCTIONS = [
    ("Branin2D", "Branin 2D", -0.397887),
    ("Levy2D", "Levy 2D", 0.0),
    ("Holder2D", "Holder 2D", 19.2085),
    ("DeJong2D", "De Jong N.5 2D", -0.9980),
    ("Rosenbrock5D", "Rosenbrock 5D", 0.0),
    ("Michalewicz5D", "Michalewicz 5D", 4.687658),
    ("Schwefel5D", "Schwefel 5D", 5.6876582),
    ("hart6D", "Hartmann 6D", 3.32237),
]

# Default arm counts of the first MaxMinLCB sweep (by problem dimension), and the
# larger uniform arm set used for the fairer second sweep.
MAXMINLCB_ARMS = {"2": 100, "5": 200, "6": 200}
MAXMINLCB_ARMS_LARGE = 400

# DT-PBO and GP-qEUBO are read from the '_head' directories: the re-run of both
# methods at the current code, which is what the paper's cross-method table
# reports. The legacy DT_results/GP_results directories hold the older run that
# the convergence figures were made from; --legacy-dt-gp selects those instead.
DT_GP_SUFFIX = "_head"

# (display name, folder, regret template, time template, arms override or None)
METHODS = [
    ("DT-PBO", "DT_results" + DT_GP_SUFFIX, "results_DT_EUBO_{p}_ratio=0.25_noise=0.0.csv",
     "time_DT_EUBO_{p}_ratio=0.25_noise=0.0.csv", None),
    ("GP-qEUBO", "GP_results" + DT_GP_SUFFIX, "results_GP_EUBO_{p}_kernel=RBF_noise=0.0.csv",
     "time_GP_EUBO_{p}_kernel=RBF_noise=0.0.csv", None),
    ("SkewGP-HB-EI", "skewGP_results", "results_skewGP_HB_EI_{p}_kernel=RBF_noise=0.0.csv",
     "time_skewGP_HB_EI_{p}_kernel=RBF_noise=0.0.csv", None),
    ("POP-BO", "POPBO_results", "results_POPBO_{p}_noise=0.0.csv",
     "time_POPBO_{p}_noise=0.0.csv", None),
    ("MaxMinLCB", "MaxMinLCB_results", "results_MaxMinLCB_{p}_arms={a}_noise=0.0.csv",
     "time_MaxMinLCB_{p}_arms={a}_noise=0.0.csv", None),
    ("MaxMinLCB-400", "MaxMinLCB_results", "results_MaxMinLCB_{p}_arms={a}_noise=0.0.csv",
     "time_MaxMinLCB_{p}_arms={a}_noise=0.0.csv", MAXMINLCB_ARMS_LARGE),
]


def resolve(folder, subdir, filename):
    """Resolve a results file, tolerating the case inconsistency in the stored
    filenames (DT/GP wrote 'schwefel5D', skewGP wrote 'Schwefel5D')."""
    directory = os.path.join(BASE, folder, subdir)
    path = os.path.join(directory, filename)
    if os.path.exists(path):
        return path
    if not os.path.isdir(directory):
        return None
    target = filename.lower()
    for entry in os.listdir(directory):
        if entry.lower() == target:
            return os.path.join(directory, entry)
    return None


def load_final_regret(folder, template, problem, optimum, arms_override=None):
    dim = problem.rstrip("D")[-1]
    arms = arms_override or MAXMINLCB_ARMS.get(dim, 100)
    path = resolve(folder, "regret", template.format(p=problem, a=arms))
    if path is None:
        return None
    df = -1.0 * pd.read_csv(path)
    regret = np.abs(optimum - df)
    final = regret.iloc[:, -1].values
    return final


def load_mean_time(folder, template, problem, arms_override=None):
    dim = problem.rstrip("D")[-1]
    arms = arms_override or MAXMINLCB_ARMS.get(dim, 100)
    path = resolve(folder, "time", template.format(p=problem, a=arms))
    if path is None:
        return None
    df = pd.read_csv(path)
    return float(df.iloc[:, -1].mean())  # cumulative seconds at the last iteration


def build_frames():
    regret_rows, time_rows = [], []
    for token, display, optimum in FUNCTIONS:
        r_row, t_row = {"Function": display}, {"Function": display}
        for name, folder, r_tpl, t_tpl, arms in METHODS:
            final = load_final_regret(folder, r_tpl, token, optimum, arms)
            if final is None:
                r_row[name] = None
            else:
                r_row[name] = (float(np.nanmean(final)), float(np.nanstd(final)), len(final))
            t_row[name] = load_mean_time(folder, t_tpl, token, arms)
        regret_rows.append(r_row)
        time_rows.append(t_row)
    return regret_rows, time_rows


def fmt_regret(cell):
    if cell is None:
        return "--"
    mean, std, n = cell
    return f"{mean:.3g} ± {std:.2g}"


def fmt_time(v):
    if v is None:
        return "--"
    if v < 60:
        return f"{v:.1f}s"
    if v < 3600:
        return f"{v / 60:.1f}m"
    return f"{v / 3600:.2f}h"


def markdown(regret_rows, time_rows):
    names = [m[0] for m in METHODS]
    out = ["### Final regret after 200 queries (mean ± std over seeds; lower is better)", ""]
    out.append("| Function | " + " | ".join(names) + " |")
    out.append("|" + "---|" * (len(names) + 1))
    for row in regret_rows:
        cells = [fmt_regret(row[n]) for n in names]
        # bold the best available method
        vals = [(row[n][0] if row[n] else np.inf) for n in names]
        if np.isfinite(min(vals)):
            b = int(np.argmin(vals))
            cells[b] = f"**{cells[b]}**"
        out.append(f"| {row['Function']} | " + " | ".join(cells) + " |")
    out += ["", "### Mean wall-clock time per seed (200 queries)", ""]
    out.append("| Function | " + " | ".join(names) + " |")
    out.append("|" + "---|" * (len(names) + 1))
    for row in time_rows:
        out.append(f"| {row['Function']} | " + " | ".join(fmt_time(row[n]) for n in names) + " |")
    seeds = {row["Function"]: [row[n][2] for n in names if row[n]] for row in regret_rows}
    out += ["", "Seeds per cell: " + ", ".join(
        f"{k}={set(v)}" for k, v in seeds.items() if v)]
    return "\n".join(out)


def _sci(value, sig):
    """Render a float as LaTeX math, using a\\times10^{b} for extreme magnitudes."""
    s = f"{value:.{sig}g}"
    if "e" not in s:
        return s
    mantissa, exponent = s.split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def latex(regret_rows, _time_rows):
    names = [m[0] for m in METHODS]
    out = [r"\begin{tabular}{l" + "c" * len(names) + "}", r"\toprule",
           "Function & " + " & ".join(names) + r" \\", r"\midrule"]
    for row in regret_rows:
        cells = []
        vals = [(row[n][0] if row[n] else np.inf) for n in names]
        best = int(np.argmin(vals)) if np.isfinite(min(vals)) else -1
        for i, n in enumerate(names):
            if row[n] is None:
                cells.append("--")
                continue
            mean, std = _sci(row[n][0], 3), _sci(row[n][1], 2)
            # \mathbf inside math mode; \textbf{$...$} would not bold the content.
            cells.append(f"$\\mathbf{{{mean} \\pm {std}}}$" if i == best
                         else f"${mean} \\pm {std}$")
        out.append(f"{row['Function']} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=["markdown", "latex", "both"], default="markdown")
    parser.add_argument("--legacy-dt-gp", action="store_true",
                        help="Read DT-PBO/GP-qEUBO from the older DT_results/GP_results directories.")
    args = parser.parse_args()
    if args.legacy_dt_gp:
        for i, method in enumerate(METHODS):
            if method[0] in ("DT-PBO", "GP-qEUBO"):
                METHODS[i] = (method[0], method[1][: -len(DT_GP_SUFFIX)], *method[2:])
    regret_rows, time_rows = build_frames()
    if args.format in ("markdown", "both"):
        print(markdown(regret_rows, time_rows))
    if args.format == "both":
        print()
    if args.format in ("latex", "both"):
        print(latex(regret_rows, time_rows))


if __name__ == "__main__":
    main()
