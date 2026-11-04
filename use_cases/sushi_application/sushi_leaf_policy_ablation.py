"""Paired SUSHI-A ablation of eligible leaves and within-leaf pair selection.

Run with sequential BLAS, e.g.:
    MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      python -m use_cases.sushi_application.sushi_leaf_policy_ablation --jobs 4

Top-k ranks ALL item-containing leaves by posterior mean, including leaves
whose pairs are exhausted. Choose uniformly among eligible leaves with an
unqueried pair. If none remain, use qEUBO on between-leaf pairs. If no such
pair remains either, use qEUBO on the remaining pool to complete the budget.
Pair distance is mean range-normalized absolute feature difference, with
categorical mismatch (0/1) for the nominal minor-group feature. Pair and
leaf ties are independent of the user's true ranking.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .sushi_lambda_ablation import (
    ITEM_BOUNDS, _mean_ci, load_sushi, run_single_trajectory,
)
from .sushi_utils import translate_indices

SCOPES = {"top1": 1, "top3": 3, "all": None}
SAMPLERS = ("uniform", "closest", "farthest")


class LeafPairSelector:
    def __init__(self, items, scope, sampler, seed):
        self.items = np.asarray(items)
        self.top_k = SCOPES[scope]
        if sampler not in SAMPLERS:
            raise ValueError(sampler)
        self.sampler = sampler
        self.rng = np.random.default_rng(seed)
        self.records = []
        self.initial_digest = None

    @staticmethod
    def pair_key(pair):
        # Never use order in the true ranking to resolve acquisition ties.
        return tuple(sorted(tuple(np.asarray(x, dtype=float)) for x in pair))

    @staticmethod
    def distance(pair):
        widths = np.diff(np.asarray(ITEM_BOUNDS), axis=1).ravel()
        delta = np.abs(np.asarray(pair[0]) - np.asarray(pair[1])) / widths
        delta[2] = float(pair[0][2] != pair[1][2])
        return float(np.mean(delta))

    def choose_pair(self, pairs, indices):
        indices = sorted(indices, key=lambda i: self.pair_key(pairs[i]))
        if self.sampler != "uniform":
            distances = np.array([self.distance(pairs[i]) for i in indices])
            target = distances.min() if self.sampler == "closest" else distances.max()
            indices = [i for i, d in zip(indices, distances)
                       if np.isclose(d, target, rtol=0, atol=1e-12)]
        return int(self.rng.choice(indices))

    def __call__(self, wrapper, scored):
        if self.initial_digest is None:
            self.initial_digest = hashlib.sha256(
                np.asarray(wrapper.comparison_history, dtype=float).tobytes()).hexdigest()
        pairs = scored["pairs"]
        leaves = {wrapper.get_leaf_node(x).leaf_id: wrapper.get_leaf_node(x)
                  for x in self.items}
        ranked = sorted(leaves, key=lambda i: (-leaves[i].prediction, i))
        allowed = set(ranked if self.top_k is None else ranked[:self.top_k])
        within = {}
        between = []
        for i, pair in enumerate(pairs):
            a, b = (wrapper.get_leaf_node(x).leaf_id for x in pair)
            if a != b:
                between.append(i)
            elif a in allowed:
                within.setdefault(a, []).append(i)
        if within:
            leaf = int(self.rng.choice(sorted(within)))
            selected = self.choose_pair(pairs, within[leaf])
            mode = "eligible_within"
        else:
            candidates = between or list(range(len(pairs)))
            values = np.asarray(scored["scores"])
            maximum = max(values[i] for i in candidates)
            ties = [i for i in candidates if values[i] == maximum]
            ties.sort(key=lambda i: self.pair_key(pairs[i]))
            selected = int(self.rng.choice(ties))
            mode = "between_fallback" if between else "pool_fallback"
        self.records.append({"selection_mode": mode,
                             "eligible_leaf_count": len(within),
                             "selected_leaf_rank": (ranked.index(leaf) + 1
                                                    if mode == "eligible_within" else 0),
                             "pair_distance": self.distance(pairs[selected])})
        return selected


def run_user(task):
    features, ranking, user, base_seed = task
    order = translate_indices(ranking, 'a')
    rows, designs = [], {}
    for scope in SCOPES:
        for sampler in SAMPLERS:
            arm = f"{scope}_{sampler}"
            selector = LeafPairSelector(features[order], scope, sampler, 10000 + base_seed + user)
            trace = run_single_trajectory(features, order, (2,), seed=base_seed + user,
                                          pair_selector=selector)
            if len(trace['rho_regret']) != 40 or len(set(trace['selected_pair'])) != 40:
                raise RuntimeError(f"Incomplete or duplicate queries: {user}, {arm}")
            designs[arm] = selector.initial_digest
            for t, diagnostics in enumerate(selector.records):
                rows.append(dict(arm=arm, scope=scope, sampler=sampler, user=user,
                                 seed=base_seed + user, budget=4+t,
                                 rho_regret=trace['rho_regret'][t],
                                 top1_error=trace['top1_error'][t],
                                 within_leaf_pick=trace['within_leaf_pick'][t],
                                 item_a=trace['selected_pair'][t][0],
                                 item_b=trace['selected_pair'][t][1], **diagnostics))
    if len(set(designs.values())) != 1:
        raise RuntimeError(f"Initial designs are not paired for user {user}")
    return rows, {"user": user, "initial_comparisons_sha256": next(iter(designs.values()))}


def summarize(frame):
    rows = []
    for arm, g in frame.groupby('arm', sort=False, observed=True):
        row = dict(arm=arm, scope=g.scope.iloc[0], sampler=g.sampler.iloc[0],
                   n_users=g.user.nunique())
        for metric in ('rho_regret', 'top1_error', 'within_leaf_pick'):
            values = g.groupby('user')[metric].mean()
            row[metric], row[metric+'_ci'] = _mean_ci(values)
        row['pool_fallback_fraction'] = float((g.selection_mode == 'pool_fallback').mean())
        rows.append(row)
    return pd.DataFrame(rows)


def latex_table(summary):
    lines = [r'\begin{tabular}{llccc}', r'\toprule',
             r'Eligible leaves & Pair rule & $\rho$-regret & Top-1 error & Within-leaf picks \\',
             r'\midrule']
    for _, r in summary.iterrows():
        label = {'top1': 'Top 1', 'top3': 'Top 3', 'all': 'All'}[r.scope]
        lines.append(f"{label} & {r.sampler.capitalize()} & "
                     rf"${r.rho_regret:.3f} \pm {r.rho_regret_ci:.3f}$ & "
                     rf"${r.top1_error:.3f} \pm {r.top1_error_ci:.3f}$ & "
                     rf"${100*r.within_leaf_pick:.1f}\%$ \\")
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', default='use_cases/sushi_application')
    parser.add_argument('--out-dir', default='use_cases/sushi_application/results')
    parser.add_argument('--n-runs', type=int, default=20)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--base-seed', type=int, default=0)
    args = parser.parse_args()
    features, rankings = load_sushi(args.data_dir)
    if not 1 <= args.n_runs <= len(rankings):
        parser.error('n-runs must be between 1 and the number of available users')
    tasks = [(features.to_numpy(), rankings[i], i, args.base_seed) for i in range(args.n_runs)]
    rows, designs = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_user, task) for task in tasks]
        for future in as_completed(futures):
            user_rows, design = future.result()
            rows.extend(user_rows)
            designs.append(design)
            print(f"Completed user {design['user']+1}: {len(designs)}/{args.n_runs}", flush=True)
    order = [f'{s}_{p}' for s in SCOPES for p in SAMPLERS]
    frame = pd.DataFrame(rows)
    frame['arm'] = pd.Categorical(frame.arm, categories=order, ordered=True)
    frame = frame.sort_values(['arm', 'user', 'budget'])
    summary = summarize(frame)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / 'sushi_leaf_policy_ablation'
    frame.to_csv(str(prefix)+'_runs.csv', index=False)
    summary.to_csv(str(prefix)+'_summary.csv', index=False)
    Path(str(prefix)+'_table.tex').write_text(latex_table(summary))
    paths = [Path(args.data_dir)/f for f in ('sushi3.idata', 'sushi3a.5000.10.order')]
    paths += [Path(__file__), Path(__file__).with_name('sushi_lambda_ablation.py'),
              Path(__file__).with_name('sushi_pref_no_user.py'), Path('PC_BDT.py')]
    config = dict(vars(args), scopes=SCOPES, samplers=SAMPLERS,
                  n_initial=4, n_holdout=1, queries=40, max_depth=15,
                  noise_prior_ratio=0.1, confidence_interval='mean +/- 1.96 * SE across users',
                  policy_rng='numpy.default_rng(10000 + base_seed + user)',
                  data_source='https://www.kamishima.net/asset/sushi3-2016.zip',
                  versions={name: version(name) for name in ('numpy', 'pandas', 'scipy', 'torch', 'botorch')},
                  paired_designs=sorted(designs, key=lambda x: x['user']),
                  sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    Path(str(prefix)+'_config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
