"""Rerun DT and score-scale on identical random SUSHI-A comparison histories.

Only the four reported budgets require fitting: random acquisition does not
depend on model predictions. Preserve four coverage-selected initial pairs
and one held-out pair, then sample without replacement from the remaining pool.

Example (from the repository root):
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      python -m use_cases.sushi_application.paired_static_score_baseline \
      --data-dir /tmp/dt-pbo-sushi-data --jobs 16
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from PC_BDT import BayesianPairwiseTree
from .sushi_utils import (
    calculate_true_best_regret,
    select_initial_pairwise_comparisons,
    read_item_features,
    convert_rankings_to_pairwise,
    regret_calculation,
    translate_indices,
)


BUDGETS = (9, 15, 20, 43)
ROOT = Path(__file__).resolve().parents[2]
ITEM_BOUNDS = [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)]
TREE_SETTINGS = dict(noise_prior_ratio=0.1, min_split_score=0,
                     min_samples_split=1, max_depth=15,
                     categorical_feature_indices=[2], bounds=ITEM_BOUNDS)


def comparison_design(order, seed):
    """Return one held-out pair and a shared ordered training pool of 44 pairs."""
    np.random.seed(seed)
    pairs = convert_rankings_to_pairwise(order)
    np.random.shuffle(pairs)
    heldout, pool = pairs[0], pairs[1:]
    initial = select_initial_pairwise_comparisons(pool, order, 4, strategy='coverage')
    seen = {tuple(pair) for pair in initial}
    remaining = np.array([pair for pair in pool if tuple(pair) not in seen], dtype=int)
    np.random.shuffle(remaining)
    history = np.concatenate([initial, remaining])
    assert history.shape == (44, 2)
    assert len({tuple(sorted(pair)) for pair in history}) == 44
    assert tuple(sorted(heldout)) not in {tuple(sorted(pair)) for pair in history}
    positions = {int(item): rank for rank, item in enumerate(order)}
    assert all(positions[int(w)] < positions[int(l)] for w, l in history)
    return heldout, history


def metrics(prediction):
    return (float(regret_calculation(rankdata(-prediction, method='min'), 3)),
            int(calculate_true_best_regret(prediction, tie_mode='strict')))


def run_user(task):
    user, seed, features, order, history = task
    rows = []
    for budget in BUDGETS:
        # Both estimators consume this exact prefix, including its outcomes.
        comparisons = history[:budget]
        digest = hashlib.sha256(comparisons.astype('<i8').tobytes()).hexdigest()
        tree = BayesianPairwiseTree(**TREE_SETTINGS)
        tree.fit(features[comparisons], verbose=False)
        dt_prediction = np.asarray(tree.predict_utility(features[order])[0])
        scores = np.zeros(len(features))
        np.add.at(scores, comparisons[:, 0], 2)
        for method, prediction in [('DT (random)', dt_prediction),
                                   ('Score-scale (random)', scores[order])]:
            if not np.isfinite(prediction).all():
                raise ValueError(f'Nonfinite predictions: user {user}, budget {budget}, {method}')
            rho, top1 = metrics(prediction)
            rows.append(dict(user=user, seed=seed, budget=budget, method=method,
                             comparison_sha256=digest, rho_regret=rho, top1_error=top1))
    return rows


def summarize(runs):
    rows = []
    for budget in BUDGETS:
        cell = runs[runs.budget == budget]
        for metric in ['rho_regret', 'top1_error']:
            paired = cell.pivot(index='user', columns='method', values=metric)
            assert not paired.isna().any().any()
            dt = paired['DT (random)'].to_numpy()
            score = paired['Score-scale (random)'].to_numpy()
            delta = dt - score
            se = delta.std(ddof=1) / np.sqrt(len(delta))
            rows.append(dict(budget=budget, metric=metric, n_users=len(delta),
                             dt_mean=dt.mean(), dt_std=dt.std(ddof=1),
                             score_mean=score.mean(), score_std=score.std(ddof=1),
                             paired_delta_mean=delta.mean(),
                             paired_delta_ci95_low=delta.mean()-1.96*se,
                             paired_delta_ci95_high=delta.mean()+1.96*se,
                             dt_better_fraction=float(np.mean(delta < 0)),
                             tied_fraction=float(np.mean(delta == 0))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=16)
    parser.add_argument('--n-users', type=int, default=5000)
    parser.add_argument('--base-seed', type=int, default=42)
    parser.add_argument('--out-dir', type=Path,
                        default=ROOT / 'use_cases/sushi_application/results')
    args = parser.parse_args()
    features = read_item_features(args.data_dir / 'sushi3.idata').to_numpy(dtype=float)
    rankings = np.loadtxt(args.data_dir / 'sushi3a.5000.10.order', skiprows=1, dtype=int)[:, 2:]
    if not 2 <= args.n_users <= len(rankings) or args.jobs < 1:
        raise ValueError('Require 2 <= n-users <= available users, and jobs >= 1.')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_dir / 'sushi_static_paired'
    tasks, history_rows = [], []
    for user in range(args.n_users):
        order = translate_indices(rankings[user], 'a')
        seed = args.base_seed + user
        heldout, history = comparison_design(order, seed)
        tasks.append((user, seed, features, order, history))
        for position, pair in enumerate(np.vstack([heldout, history])):
            history_rows.append(dict(user=user, seed=seed, position=position,
                                     role='heldout' if position == 0 else
                                          'initial' if position <= 4 else 'random',
                                     winner=int(pair[0]), loser=int(pair[1])))
    pd.DataFrame(history_rows).to_csv(f'{prefix}_comparisons.csv', index=False)
    print(f'Paired rerun: {args.n_users} users, budgets {BUDGETS}, {args.jobs} workers.', flush=True)
    started = time.monotonic()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        with open(f'{prefix}_runs.csv', 'w', newline='') as output:
            writer = None
            for completed, rows in enumerate(executor.map(run_user, tasks, chunksize=10), 1):
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                all_rows.extend(rows)
                if completed % 250 == 0 or completed == args.n_users:
                    output.flush()
                    print(f'{completed}/{args.n_users} users complete ({time.monotonic()-started:.1f}s)', flush=True)
    runs = pd.DataFrame(all_rows)
    assert len(runs) == args.n_users * len(BUDGETS) * 2
    assert runs.groupby(['user', 'budget']).comparison_sha256.nunique().eq(1).all()
    summary = summarize(runs)
    summary.to_csv(f'{prefix}_summary.csv', index=False)
    paths = [args.data_dir/'sushi3.idata', args.data_dir/'sushi3a.5000.10.order',
             Path(__file__), ROOT/'PC_BDT.py',
             ROOT/'use_cases/sushi_application/sushi_pref_no_user.py',
             ROOT/'use_cases/sushi_application/sushi_utils.py']
    config = dict(n_users=args.n_users, budgets=BUDGETS, jobs=args.jobs,
                  base_seed=args.base_seed, seed_policy='base_seed + zero-based user row',
                  n_initial=4, n_holdout=1, sampling='coverage initialization, then uniform without replacement',
                  fitting='independent refit at each reported budget; no active selection',
                  tree_settings=TREE_SETTINGS, std_ddof=1,
                  paired_ci='normal 95% CI across users for DT minus score-scale',
                  elapsed_seconds=time.monotonic()-started,
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    Path(f'{prefix}_config.json').write_text(json.dumps(config, indent=2)+'\n')
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
