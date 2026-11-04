import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

METHOD_STYLES = {
    'DT':     {'color': 'tab:blue',   'label': 'DT'},
    'GP':     {'color': 'tab:orange', 'label': 'GP'},
    'SkewGP': {'color': 'tab:green',  'label': 'SkewGP'},
    'POP-BO': {'color': 'tab:purple', 'label': 'POP-BO'},
}

SUPPORTED_FUNCTIONS = ('Rosenbrock', 'Levy', 'Schwefel', 'Michalewicz')

# Regexes for the new filenames
# ratio=0.25 is the default DT-PBO setting; other ratios are the ratio-ablation runs.
DT_PATTERN     = re.compile(r"results_DT_EUBO_([A-Za-z]+)(\d+)D_ratio=0\.25_noise=0\.0\.csv")
GP_PATTERN     = re.compile(r"results_GP_EUBO_([A-Za-z]+)(\d+)D_kernel=RBF_noise=0\.0\.csv")
SKEWGP_PATTERN = re.compile(r"results_skewGP_HB_EI_([A-Za-z]+)(\d+)D_kernel=RBF_noise=0\.0\.csv")
# Default (Matérn-5/2, Bradley-Terry) POP-BO runs; kernel/likelihood variants carry tags.
POPBO_PATTERN  = re.compile(r"results_POPBO_([A-Za-z]+)(\d+)D_noise=0\.0\.csv")


def _get_optimum(func_name: str, dim: int):
    if func_name.lower() == 'levy':
        return 0.0
    if func_name.lower() == 'rosenbrock':
        return 0.0
    if func_name.lower() == 'michalewicz':
        # see https://arxiv.org/pdf/2003.09867
        MICHALEWICZ_OPTIMA = {
            2: -1.8013034, 3: -2.7603947, 4: -3.6988571, 5: -4.6876582,
            6: -5.6876582, 7: -6.6808853, 8: -7.6637574, 9: -8.6601517,
            10: -9.6601517, 11: -10.598, 12: -11.544, 13: -12.489,
            14: -13.435, 15: -14.380,
        }
        return MICHALEWICZ_OPTIMA.get(dim)
    if func_name.lower() in ('schwefel', 'schwefel5d'):
        # global optimum of Schwefel is 0 (when function returns negative values)
        return 0.0
    return None


def _load_regret_array(csv_path, func_name, dim):
    print(csv_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"Skipping {os.path.basename(csv_path)}: empty CSV")
        return None
    optimum = _get_optimum(func_name, dim)
    if optimum is None:
        print(f"Skipping {os.path.basename(csv_path)}: no known optimum for {func_name} dim={dim}")
        return None
    values = -1.0 * df.to_numpy(dtype=float)
    return np.abs(values - optimum)


def _load_method_data(results_dirs, pattern, method_name):
    """Load dimension-varying data for all supported functions from one or more results folders."""
    data_by_function = {
        fn: {'dims': [], 'means': [], 'stds': []}
        for fn in SUPPORTED_FUNCTIONS
    }
    if isinstance(results_dirs, (str, os.PathLike)) or results_dirs is None:
        results_dirs = [results_dirs]
    files = [os.path.join(d, f) for d in results_dirs if d and os.path.isdir(d) for f in os.listdir(d)]

    for path in files:
        fname = os.path.basename(path)
        m = pattern.match(fname)
        if not m:
            continue
        func_name_raw, dim_str = m.group(1), m.group(2)
        dim = int(dim_str)

        # Normalise to canonical name
        func_name = next(
            (fn for fn in SUPPORTED_FUNCTIONS if fn.lower() == func_name_raw.lower()),
            None
        )
        if func_name is None:
            continue

        if dim in data_by_function[func_name]['dims']:
            print(f"Skipping {fname}: {func_name} dim={dim} already loaded")
            continue

        regret = _load_regret_array(path, func_name, dim)
        if regret is None:
            continue

        data_by_function[func_name]['dims'].append(dim)
        data_by_function[func_name]['means'].append(regret[:, -1].mean())
        data_by_function[func_name]['stds'].append(regret[:, -1].std())

    return data_by_function



def dimension_plot(dt_results_dir, gp_results_dir=None, skewgp_results_dir=None, popbo_results_dirs=None):
    dt_data = _load_method_data(dt_results_dir, DT_PATTERN, 'DT')
    gp_data = _load_method_data(gp_results_dir, GP_PATTERN, 'GP')
    skewgp_data = _load_method_data(skewgp_results_dir, SKEWGP_PATTERN, 'SkewGP') if skewgp_results_dir else {}
    popbo_data = _load_method_data(popbo_results_dirs, POPBO_PATTERN, 'POP-BO') if popbo_results_dirs else {}
    data_by_method = {'DT': dt_data, 'GP': gp_data, 'SkewGP': skewgp_data, 'POP-BO': popbo_data}

    funcs_to_plot = [fn for fn in SUPPORTED_FUNCTIONS
                     if any(d and d[fn]['dims'] for d in data_by_method.values())]

    n_funcs = len(funcs_to_plot)
    if n_funcs == 0:
        print("No valid files found.")
        return

    fig, axes = plt.subplots(1, n_funcs, figsize=(6 * n_funcs, 5), sharey=False, constrained_layout=True)
    if n_funcs == 1:
        axes = [axes]

    for ax, func_name in zip(axes, funcs_to_plot):
        xticks = set()
        plotted_any = False

        for method in ('DT', 'GP', 'SkewGP', 'POP-BO'):
            if not data_by_method[method]:
                continue
            d = data_by_method[method][func_name]
            if not d['dims']:
                continue
            order = np.argsort(d['dims'])
            dims  = np.array(d['dims'])[order]
            means = np.array(d['means'])[order]
            stds  = np.array(d['stds'])[order]
            style = METHOD_STYLES[method]
            # A single dimension (e.g. POP-BO before its dimension runs finish) needs a marker to show.
            ax.plot(dims, means, linewidth=4, color=style['color'], label=style['label'],
                    marker='o' if len(dims) == 1 else None, markersize=10)
            ax.fill_between(dims, means - stds, means + stds, alpha=0.3, color=style['color'])
            xticks.update(dims.tolist())
            plotted_any = True

        if not plotted_any:
            ax.text(0.5, 0.5, f'No valid {func_name} files found',
                    ha='center', va='center', transform=ax.transAxes)

        ax.set_title(func_name, fontsize=18)
        ax.set_xticks(sorted(xticks))
        ax.tick_params(labelsize=16)
        ax.grid(True)

    fig.supxlabel('Dimension', fontsize=17)
    fig.supylabel('Regret', fontsize=17)

    lines, labels = [], []
    for ax in axes:
        for line, label in zip(*ax.get_legend_handles_labels()):
            if label not in labels:
                lines.append(line)
                labels.append(label)
    fig.legend(lines, labels, loc='upper center', ncol=len(labels),
               bbox_to_anchor=(0.5, 1.07), fontsize=16)

    out_path = BASE / 'dimension_plot.pdf'
    plt.savefig(out_path, bbox_inches='tight')
    print(f"Saved plot to {out_path}")
    plt.show()

if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent
    dt_dir = str(BASE / "DT_results" / "regret")
    gp_dir = str(BASE / "GP_results" / "regret")
    skewgp_dir = str(BASE / "skewGP_results" / "regret")
    # Levy2D and the 5D members are the main POP-BO runs; the rest come from
    # baselines_comparison/run_popbo_paper_studies.py --studies dimension.
    popbo_dirs = [str(BASE / "POPBO_results" / "regret"), str(BASE / "POPBO_paper_studies" / "regret")]
    dimension_plot(dt_dir, gp_dir if os.path.isdir(gp_dir) else None, skewgp_dir if os.path.isdir(skewgp_dir) else None,
                   popbo_dirs)
