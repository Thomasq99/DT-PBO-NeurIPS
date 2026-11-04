"""Best-of-q preference queries (q > 2) on SUSHI-A.

The sushi experiments in the paper ask *pairwise* queries: the user sees two
items and says which one they prefer. The natural generalization is a best-of-q
query -- the user sees ``q`` items and names their favourite -- which is the
setting qEUBO was introduced for (Astudillo et al., 2023).

The point this script makes is that the preference model needs no modification.
A best-of-q answer "item w is the best of {w, l_1, ..., l_{q-1}}" is exactly the
conjunction of ``q - 1`` pairwise statements ``w > l_i``, so
``BayesianPairwiseTree`` consumes best-of-q feedback unchanged; only the
acquisition function generalizes. For pairs the tree-side acquisition has the
closed form used by ``AcquisitionFunctionWrapper.suggest``,

    qEUBO(A, B) = E[max(f_A, f_B)] = mu_B + (mu_A - mu_B) Phi(z) + s phi(z),

with ``s = sd(f_A - f_B)`` and ``z = (mu_A - mu_B) / s``. For ``q > 2`` there is
no closed form, so ``E[max_i f_i]`` is estimated by Monte Carlo from the tree's
joint leaf posterior ``N(mu_leafs, covariance_matrix)``: one sample matrix is
drawn per iteration and shared across all candidate subsets (common random
numbers), which makes the *ranking* of candidates far more stable than the
individual estimates. Items that fall in the same leaf share a sample column,
which is correct -- the model is indifferent within a leaf.

Protocol. Every arm and every ``q`` is paired: at a given run index they see the
same user, the same comparison shuffle, and the same ``n_initial`` coverage-
selected *pairwise* comparisons as the seed design, so only the acquired queries
differ. Each arm then spends a fixed budget of ``n_queries`` best-of-q queries (a
query budget rather than run-to-exhaustion, since the subset pool is never
exhausted for q > 2) and reports rho-regret and top-1 rank error after every
query.

Two conventions keep the ``q = 2`` column an honest reproduction of the published
pairwise arm rather than a re-implementation of it:

  * at ``q = 2`` the DT arm scores candidates with the analytic formula above,
    ordering and filtering candidates exactly as ``suggest`` does and breaking
    ties with a plain ``argmax``, so it selects the same pairs as
    ``suggest(strategy='eubo', prioritize='none')`` -- the acquisition behind
    Figure 3. ``tests/test_q_ablation.py`` locks this down against the real
    method; ``--q2-mc`` forces the Monte-Carlo estimator instead, as a check on
    the MC machinery at scale.
  * at ``q = 2`` the seed design and the held-out pair are excluded from the
    candidate set. For ``q > 2`` a subset is not a pair, so nothing is
    pre-excluded and the held-out pair only shapes the seed design.

The GP baseline uses BoTorch's Monte-Carlo ``qExpectedUtilityOfBestOption`` at
every ``q`` -- including ``q = 2``, where it replaces the analytic acquisition of
Figure 3 so that the acquisition rule is uniform across the q grid -- and is
seeded with the same coverage design as the DT arms (``sushi_pref_gp`` instead
takes the first ``n_initial`` shuffled pairs, which would break the pairing).

Usage (from the repository root):

    python -m use_cases.sushi_application.sushi_q_ablation --n-runs 100 --n-jobs 16

The SUSHI files are not redistributed with the repository; ``--data-dir`` points
at the directory holding ``sushi3.idata`` and ``sushi3a.5000.10.order``.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from botorch.acquisition.preference import qExpectedUtilityOfBestOption
from botorch.sampling.normal import SobolQMCNormalSampler
from matplotlib import pyplot as plt
from scipy.stats import norm, rankdata, wilcoxon

from PC_BDT import BayesianPairwiseTree
from use_cases.sushi_application.sushi_pref_no_user import (
    AcquisitionFunctionWrapper,
    calculate_true_best_regret,
    fit_gp_preference_model_laplace,
    select_initial_pairwise_comparisons,
)
from use_cases.sushi_application.sushi_utils import (
    convert_rankings_to_pairwise,
    read_item_features,
    regret_calculation,
    translate_indices,
)

# Item-feature bounds: style, major group, minor group, oiliness, frequently
# eaten, normalized price, commonness. Bounds only shape leaf-region reporting,
# not fitting or acquisition, so they do not affect the metrics below.
ITEM_BOUNDS = [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)]
N_ITEMS = 10
RHO_TOP_K = 3

Q_GRID = (2, 3, 4)
DEFAULT_N_QUERIES = 25
DEFAULT_MC_SAMPLES = 512
DEFAULT_QEUBO_SAMPLES = 512
TREE_ARMS = ('tree_qeubo', 'tree_random', 'tree_within')
GP_ARMS = ('gp_qeubo',)

ARM_LABELS = {
    'tree_qeubo': 'DT qEUBO',
    'gp_qeubo': 'GP qEUBO',
    'tree_random': 'DT random',
    'tree_within': 'DT within-leaf',
}

# Identity is carried three ways so it never rests on hue alone: colour and
# marker encode q, line style encodes the model. The hues are the first three of
# the Okabe-Ito categorical order (colourblind-safe, distinct in print).
Q_COLORS = ('#0072B2', '#D55E00', '#009E73')
Q_MARKERS = ('o', 's', '^')
ARM_LINESTYLES = {
    'tree_qeubo': '-',
    'gp_qeubo': (0, (4, 3)),
    'tree_random': (0, (1, 2)),
    'tree_within': (0, (6, 2, 1, 2)),
}

TRACE_METRICS = ('rho_regret', 'top1_error')


def arm_key(arm, q):
    """Plain-text key for one (arm, q) cell (CSV/JSON friendly)."""
    return f'{arm}_q{q}'


def arm_label(arm, q):
    """Legend/table label for one (arm, q) cell."""
    return f'{ARM_LABELS.get(arm, arm)} (q={q})'


def load_sushi(data_dir, a_or_b='a'):
    """Read the sushi item features and the per-user ranking matrix."""
    data_dir = Path(data_dir)
    item_features = read_item_features(data_dir / 'sushi3.idata')
    order_file = data_dir / f'sushi3{a_or_b}.5000.10.order'
    rankings = np.genfromtxt(order_file, delimiter=' ', skip_header=1, dtype=int)
    if rankings.ndim != 2:
        raise ValueError(f'Could not read rankings from {order_file}; is the file present and non-empty?')
    return item_features, np.delete(rankings, [0, 1], axis=1)


def rank_positions(argsort):
    """Map item index -> rank position, 0 being the user's favourite."""
    return {int(item): position for position, item in enumerate(argsort)}


def oracle_best(subset, rank_of):
    """The item of ``subset`` the user ranks highest -- the best-of-q answer.

    SUSHI-A gives a complete ranking per user, so the answer to any best-of-q
    query is exact ground truth rather than a sampled response.
    """
    return min((int(item) for item in subset), key=rank_of.__getitem__)


def best_of_q_to_pairs(winner, subset):
    """Decompose a best-of-q answer into its ``q - 1`` implied pairwise wins."""
    return [(int(winner), int(item)) for item in subset if int(item) != int(winner)]


def enumerate_subsets(argsort, q):
    """All ``C(10, q)`` candidate subsets, in the published path's pair order.

    ``itertools.combinations`` is applied to ``argsort`` (not to the sorted item
    indices) so that at ``q = 2`` the candidate ordering -- and hence argmax tie
    breaking -- matches the enumeration used by ``sushi_pref_no_user``.
    """
    return [tuple(int(item) for item in subset) for subset in itertools.combinations(argsort, q)]


def comparison_features(item_features, index_pairs):
    """Stack (winner, loser) item-index pairs into tree comparison features."""
    index_pairs = np.asarray(index_pairs, dtype=int).reshape(-1, 2)
    return np.stack([item_features[index_pairs[:, 0]], item_features[index_pairs[:, 1]]], axis=1).astype(float)


def sample_leaf_utilities(mu_leafs, covariance_matrix, n_samples, rng):
    """Draw ``n_samples`` joint leaf-utility vectors from the tree posterior.

    The posterior is conditioned on the leaf utilities summing to zero
    (``BayesianPairwiseTree.conditional_multivariate_normal_sum_zero``), so the
    covariance is rank deficient and numerical round-off in ``inv(H)`` can leave
    slightly negative eigenvalues. Sampling therefore goes through a symmetric
    eigendecomposition with the spectrum clipped at zero; a Cholesky factor does
    not exist.
    """
    mu = np.asarray(mu_leafs, dtype=float).reshape(-1)
    covariance = np.asarray(covariance_matrix, dtype=float)
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    return mu + rng.standard_normal((n_samples, mu.size)) @ factor.T


def mc_expected_max(leaf_samples, subset_leaf_ids):
    """Monte-Carlo ``E[max_i f_i]`` for every candidate subset.

    Args:
        leaf_samples: ``(n_samples, n_leaves)`` draws of the leaf utilities.
        subset_leaf_ids: ``(n_candidates, q)`` leaf id of each subset member.

    All candidates share one sample matrix (common random numbers), so the
    induced ranking is much more stable than the individual estimates.
    """
    return leaf_samples[:, subset_leaf_ids].max(axis=2).mean(axis=0)


def argmax_with_ties(scores, rng):
    """Index of the maximum, breaking exact ties uniformly at random.

    Subsets that lie entirely inside one leaf receive identical Monte-Carlo
    scores, so a bare ``argmax`` would systematically favour whichever of them
    comes first in the enumeration.
    """
    scores = np.asarray(scores, dtype=float)
    maximizers = np.flatnonzero(scores >= np.nanmax(scores) - 1e-12)
    if maximizers.size == 1:
        return int(maximizers[0])
    return int(rng.choice(maximizers))


def analytic_pair_eubo(wrapper, item_features, candidate_pairs):
    """Score candidate pairs with the analytic qEUBO of the published pairwise arm.

    Reproduces ``AcquisitionFunctionWrapper.suggest(strategy='eubo',
    prioritize='none')`` exactly -- the same within-leaf-then-between-leaf
    candidate ordering, the same drop of pairs whose leaves carry no prediction,
    and the same closed form -- but returns the scores instead of only the
    argmax, so the sweep can record the acquisition value it acted on.
    """
    within_leaf, between_leaf = [], []
    for idx, pair in enumerate(candidate_pairs):
        leaf_A = wrapper.get_leaf_node(item_features[pair[0]])
        leaf_B = wrapper.get_leaf_node(item_features[pair[1]])
        if leaf_A and leaf_B and leaf_A.leaf_id is not None and leaf_B.leaf_id is not None:
            (within_leaf if leaf_A.leaf_id == leaf_B.leaf_id else between_leaf).append(idx)
    ordered = within_leaf + between_leaf
    if not ordered:
        return None

    valid = []
    for idx in ordered:
        pair = candidate_pairs[idx]
        probability, var_diff, mu_A, mu_B = wrapper._predict_comparison_probability(
            item_features[pair[0]], item_features[pair[1]])
        if probability is not None:
            valid.append((idx, var_diff, mu_A, mu_B))
    if not valid:
        return None

    var_diffs = np.array([entry[1] for entry in valid], dtype=float)
    mu_As = np.array([entry[2] for entry in valid], dtype=float)
    mu_Bs = np.array([entry[3] for entry in valid], dtype=float)
    mean_diff = mu_As - mu_Bs
    std_diff = np.sqrt(var_diffs + 1e-9)
    z = np.divide(mean_diff, std_diff, out=np.zeros_like(mean_diff), where=std_diff != 0)
    scores = np.nan_to_num(mean_diff * norm.cdf(z) + std_diff * norm.pdf(z) + mu_Bs, nan=mu_Bs)
    return {'subsets': [candidate_pairs[entry[0]] for entry in valid], 'scores': scores}


def score_subsets_tree(wrapper, item_features, candidates, rng, strategy='eubo_mc',
                       mc_samples=DEFAULT_MC_SAMPLES, prioritize='none', use_analytic=False):
    """Score candidate q-subsets under the tree posterior.

    Returns a dict with ``subsets`` and the aligned ``scores``, or ``None`` when
    the posterior is not usable yet (an item whose leaf carries no prediction),
    in which case the caller spends the query on a random subset so that paired
    budgets stay aligned across arms.
    """
    if not candidates:
        return None
    if strategy == 'random':
        return {'subsets': list(candidates), 'scores': rng.random(len(candidates))}
    if use_analytic:
        return analytic_pair_eubo(wrapper, item_features, candidates)
    if strategy != 'eubo_mc':
        raise ValueError(f'Unknown tree acquisition strategy: {strategy}')

    leaf_id_by_item = {}
    for subset in candidates:
        for item in subset:
            if item not in leaf_id_by_item:
                leaf_id_by_item[item] = wrapper.get_leaf_index_for_point(item_features[item])
    if any(leaf_id is None for leaf_id in leaf_id_by_item.values()):
        return None

    subset_leaf_ids = np.array([[leaf_id_by_item[item] for item in subset] for subset in candidates], dtype=int)
    if prioritize == 'within':
        within_leaf = np.array([len(set(row)) == 1 for row in subset_leaf_ids])
        if within_leaf.any():
            candidates = [subset for subset, keep in zip(candidates, within_leaf) if keep]
            subset_leaf_ids = subset_leaf_ids[within_leaf]
    elif prioritize != 'none':
        raise ValueError("prioritize must be one of {'none', 'within'}")

    mu_leafs = getattr(wrapper.tree, 'mu_leafs', None)
    covariance_matrix = getattr(wrapper.tree, 'covariance_matrix', None)
    if mu_leafs is None or covariance_matrix is None:
        return None
    leaf_samples = sample_leaf_utilities(mu_leafs, covariance_matrix, mc_samples, rng)
    return {'subsets': list(candidates), 'scores': mc_expected_max(leaf_samples, subset_leaf_ids)}


def prepare_run(argsort, n_initial=4, n_holdout=1, seed=None, initialization_strategy='coverage'):
    """Shuffle the user's comparisons and pick the shared seed design.

    Consumes the legacy global ``np.random`` stream for the shuffle and the
    coverage design, so every arm and every ``q`` starts from an identical tree
    state at a given seed. Monte-Carlo draws and tie breaking use a separate
    ``default_rng`` stream so they cannot perturb this initialization.
    """
    if seed is not None:
        np.random.seed(seed)
    pairwise_comparisons = convert_rankings_to_pairwise(argsort)
    np.random.shuffle(pairwise_comparisons)
    test_pairs = pairwise_comparisons[:n_holdout]
    pool_pairs = pairwise_comparisons[n_holdout:]
    initial_indices = select_initial_pairwise_comparisons(pool_pairs, argsort, n_initial,
                                                         strategy=initialization_strategy)
    return initial_indices, test_pairs, pool_pairs


def _initial_asked_set(q, initial_indices, test_pairs):
    """Subsets excluded before acquisition starts (``q = 2`` only)."""
    if q != 2:
        return set()
    asked = {frozenset((int(a), int(b))) for a, b in initial_indices}
    asked |= {frozenset((int(w), int(l))) for w, l in test_pairs}
    return asked


def _empty_trace():
    trace = {metric: [] for metric in TRACE_METRICS}
    trace['selected_subset'] = []
    trace['acquisition_value'] = []
    trace['fit_failures'] = 0
    return trace


def _record_metrics(trace, prediction, best_tie_mode):
    """Append rho-regret and top-1 rank error for the current model state.

    Item 0 of the user's ``argsort`` is their true favourite, so the target
    ranking is ``1..10`` -- the same convention as the other sushi scripts.
    """
    if prediction is None:
        for metric in TRACE_METRICS:
            trace[metric].append(np.nan)
        return
    ranking_prediction = rankdata(-prediction, method='min')
    trace['rho_regret'].append(regret_calculation(ranking_prediction, RHO_TOP_K))
    trace['top1_error'].append(calculate_true_best_regret(prediction, tie_mode=best_tie_mode))


def run_single_trajectory_q(item_features, argsort, categorical_indices, q, arm='tree_qeubo',
                            n_queries=DEFAULT_N_QUERIES, n_initial=4, n_holdout=1, seed=None,
                            mc_samples=DEFAULT_MC_SAMPLES, best_tie_mode='strict', max_depth=15,
                            initialization_strategy='coverage', q2_analytic=True):
    """Run one best-of-q active-learning trajectory for a single user (tree model).

    Each iteration refits the tree on the accumulated pairwise comparisons,
    records the metrics for the current model, asks one best-of-q query, and
    feeds the ``q - 1`` implied comparisons back. Metric index ``k`` therefore
    reflects the model after ``k`` answered queries, i.e. after
    ``n_initial + k * (q - 1)`` pairwise comparisons; the effect of the final
    query is deliberately not measured.

    Returns:
        dict of per-iteration metric traces, the queries asked, and a count of
        iterations whose refit failed.
    """
    item_features = np.asarray(item_features, dtype=float)
    argsort = np.asarray(argsort, dtype=int)
    if len(argsort) != N_ITEMS:
        raise ValueError(f'Expected {N_ITEMS} ranked items, got {len(argsort)}.')
    if not 2 <= q <= N_ITEMS:
        raise ValueError(f'q must lie in [2, {N_ITEMS}], got {q}.')
    if arm not in TREE_ARMS:
        raise ValueError(f'{arm} is not a tree arm; expected one of {TREE_ARMS}.')

    initial_indices, test_pairs, _ = prepare_run(argsort, n_initial=n_initial, n_holdout=n_holdout,
                                                 seed=seed, initialization_strategy=initialization_strategy)
    rng = np.random.default_rng(seed)

    base_tree = BayesianPairwiseTree(bounds=ITEM_BOUNDS, categorical_feature_indices=list(categorical_indices),
                                     min_split_score=0, min_samples_split=1, max_depth=max_depth)
    wrapper = AcquisitionFunctionWrapper(tree=base_tree,
                                         initial_comparisons=comparison_features(item_features, initial_indices))

    rank_of = rank_positions(argsort)
    all_subsets = enumerate_subsets(argsort, q)
    asked = _initial_asked_set(q, initial_indices, test_pairs)

    strategy = 'random' if arm == 'tree_random' else 'eubo_mc'
    prioritize = 'within' if arm == 'tree_within' else 'none'
    use_analytic = q == 2 and q2_analytic and arm == 'tree_qeubo'

    trace = _empty_trace()
    for _ in range(n_queries):
        try:
            wrapper.fit(wrapper.comparison_history, verbose=False)
            fitted = True
        except (ValueError, np.linalg.LinAlgError):
            # A degenerate refit (e.g. the single-leaf case) must not cost this
            # arm a query, or the paired budgets would drift apart.
            fitted = False
            trace['fit_failures'] += 1

        _record_metrics(trace, wrapper.predict_utility(item_features[argsort])[0] if fitted else None,
                        best_tie_mode)

        candidates = [subset for subset in all_subsets if frozenset(subset) not in asked]
        if not candidates:
            break

        scored = score_subsets_tree(wrapper, item_features, candidates, rng, strategy=strategy,
                                    mc_samples=mc_samples, prioritize=prioritize,
                                    use_analytic=use_analytic) if fitted else None
        if scored is None:
            subset = candidates[int(rng.integers(len(candidates)))]
            trace['acquisition_value'].append(np.nan)
        else:
            # The analytic path keeps the published implementation's plain argmax.
            best_idx = int(np.argmax(scored['scores'])) if use_analytic else argmax_with_ties(scored['scores'], rng)
            subset = scored['subsets'][best_idx]
            trace['acquisition_value'].append(float(scored['scores'][best_idx]))

        winner = oracle_best(subset, rank_of)
        wrapper.add_comparison(comparison_features(item_features, best_of_q_to_pairs(winner, subset)))
        asked.add(frozenset(subset))
        trace['selected_subset'].append(tuple(sorted(subset)))

    return trace


def run_single_trajectory_gp_q(item_features, argsort, q, n_queries=DEFAULT_N_QUERIES, n_initial=4,
                               n_holdout=1, seed=None, best_tie_mode='strict',
                               initialization_strategy='coverage', dtype=torch.double,
                               qeubo_samples=DEFAULT_QEUBO_SAMPLES):
    """Run one best-of-q trajectory for a single user with the PairwiseGP baseline.

    Mirrors ``run_single_trajectory_q`` -- same seed design, same budget, same
    metrics, same oracle -- with BoTorch's Monte-Carlo qEUBO as the acquisition
    and ``q - 1`` comparison rows appended per answered query.
    """
    item_features = np.asarray(item_features, dtype=float)
    argsort = np.asarray(argsort, dtype=int)
    if len(argsort) != N_ITEMS:
        raise ValueError(f'Expected {N_ITEMS} ranked items, got {len(argsort)}.')
    if not 2 <= q <= N_ITEMS:
        raise ValueError(f'q must lie in [2, {N_ITEMS}], got {q}.')

    initial_indices, test_pairs, _ = prepare_run(argsort, n_initial=n_initial, n_holdout=n_holdout,
                                                 seed=seed, initialization_strategy=initialization_strategy)
    rng = np.random.default_rng(seed)
    if seed is not None:
        torch.manual_seed(int(seed))

    item_features_torch = torch.from_numpy(item_features).to(dtype)
    bounds_torch = torch.tensor(ITEM_BOUNDS, dtype=dtype).T
    train_comp = torch.tensor(np.asarray(initial_indices, dtype=np.int64), dtype=torch.long)

    rank_of = rank_positions(argsort)
    all_subsets = enumerate_subsets(argsort, q)
    asked = _initial_asked_set(q, initial_indices, test_pairs)

    trace = _empty_trace()
    for _ in range(n_queries):
        try:
            model = fit_gp_preference_model_laplace(item_features_torch, train_comp, bounds_torch)
        except Exception:
            model = None
            trace['fit_failures'] += 1

        if model is None:
            _record_metrics(trace, None, best_tie_mode)
        else:
            with torch.no_grad():
                posterior = model.posterior(item_features_torch[argsort].unsqueeze(1))
                prediction = posterior.mean.reshape(-1).cpu().numpy()
            _record_metrics(trace, prediction, best_tie_mode)

        candidates = [subset for subset in all_subsets if frozenset(subset) not in asked]
        if not candidates:
            break

        if model is None:
            subset = candidates[int(rng.integers(len(candidates)))]
            trace['acquisition_value'].append(np.nan)
        else:
            candidate_tensor = item_features_torch[torch.as_tensor(np.asarray(candidates, dtype=np.int64))]
            sampler = SobolQMCNormalSampler(sample_shape=torch.Size([qeubo_samples]),
                                            seed=None if seed is None else int(seed))
            acquisition = qExpectedUtilityOfBestOption(pref_model=model, sampler=sampler)
            with torch.no_grad():
                values = acquisition(candidate_tensor).cpu().numpy().reshape(-1)
            best_idx = argmax_with_ties(values, rng)
            subset = candidates[best_idx]
            trace['acquisition_value'].append(float(values[best_idx]))

        winner = oracle_best(subset, rank_of)
        train_comp = torch.cat([train_comp,
                                torch.tensor(best_of_q_to_pairs(winner, subset), dtype=torch.long)], dim=0)
        asked.add(frozenset(subset))
        trace['selected_subset'].append(tuple(sorted(subset)))

    return trace


def _configure_torch_worker():
    """Keep pooled GP workers single-threaded (mirrors the numerical-experiment driver)."""
    torch.set_num_threads(1)
    if hasattr(torch, 'set_num_interop_threads'):
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Torch only allows configuring interop threads before parallel work starts.
            pass


def _gp_trajectory_task(payload):
    """Process-pool entry point for one GP trajectory."""
    key, run_idx, item_features, argsort, q, kwargs = payload
    _configure_torch_worker()
    return key, run_idx, run_single_trajectory_gp_q(item_features, argsort, q, **kwargs)


def run_q_sweep(item_features_df, rankings, a_or_b='a', categorical_indices=(2,), qs=Q_GRID,
                arms=('tree_qeubo', 'gp_qeubo'), n_runs=20, n_queries=DEFAULT_N_QUERIES, n_initial=4,
                n_holdout=1, base_seed=0, mc_samples=DEFAULT_MC_SAMPLES,
                qeubo_samples=DEFAULT_QEUBO_SAMPLES, q2_analytic=True, n_jobs=1, verbose=True):
    """Run every (arm, q) cell on ``n_runs`` paired users.

    Run ``i`` of every cell uses user ``i`` and seed ``base_seed + i``, hence the
    same shuffle and the same seed design -- the pairing the Wilcoxon tests and
    the CI bands rely on. Tree cells run inline; GP cells optionally fan out over
    ``n_jobs`` processes.
    """
    item_features = item_features_df.to_numpy()
    cells = [(arm, q) for arm in arms for q in qs]
    results = {arm_key(arm, q): {'label': arm_label(arm, q), 'arm': arm, 'q': int(q),
                                 'runs': [None] * n_runs}
               for arm, q in cells}

    gp_payloads = []
    for run_idx in range(n_runs):
        argsort = translate_indices(rankings[run_idx], a_or_b)
        seed = base_seed + run_idx
        for arm, q in cells:
            key = arm_key(arm, q)
            if arm in TREE_ARMS:
                results[key]['runs'][run_idx] = run_single_trajectory_q(
                    item_features, argsort, categorical_indices, q, arm=arm, n_queries=n_queries,
                    n_initial=n_initial, n_holdout=n_holdout, seed=seed, mc_samples=mc_samples,
                    q2_analytic=q2_analytic)
            elif arm in GP_ARMS:
                gp_payloads.append((key, run_idx, item_features, argsort, int(q),
                                    dict(n_queries=n_queries, n_initial=n_initial, n_holdout=n_holdout,
                                         seed=seed, qeubo_samples=qeubo_samples)))
            else:
                raise ValueError(f'Unknown arm: {arm}')
        if verbose and any(arm in TREE_ARMS for arm, _ in cells):
            finished_keys = [key for key in results if results[key]['runs'][run_idx] is not None]
            print(f'  tree run {run_idx + 1}/{n_runs} done ' +
                  ' | '.join(f"{key}: rho_auc={np.nanmean(results[key]['runs'][run_idx]['rho_regret']):.3f}"
                             for key in finished_keys), flush=True)

    if gp_payloads:
        if verbose:
            print(f'  running {len(gp_payloads)} GP trajectories on {n_jobs} process(es)', flush=True)
        if n_jobs > 1:
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                for finished, (key, run_idx, trace) in enumerate(
                        executor.map(_gp_trajectory_task, gp_payloads), start=1):
                    results[key]['runs'][run_idx] = trace
                    if verbose and finished % max(1, len(gp_payloads) // 20) == 0:
                        print(f'    GP {finished}/{len(gp_payloads)} trajectories done', flush=True)
        else:
            _configure_torch_worker()
            for finished, payload in enumerate(gp_payloads, start=1):
                key, run_idx, trace = _gp_trajectory_task(payload)
                results[key]['runs'][run_idx] = trace
                if verbose:
                    print(f"    GP {finished}/{len(gp_payloads)}: {key} run {run_idx} "
                          f"rho_auc={np.nanmean(trace['rho_regret']):.3f}", flush=True)

    for key, cell in results.items():
        if any(run is None for run in cell['runs']):
            raise RuntimeError(f'Cell {key} has missing runs.')
    return results


def _stack_metric(runs, metric):
    """Stack per-run traces into a (n_runs, n_iterations) array, padding short runs with NaN."""
    traces = [np.asarray(run[metric], dtype=float) for run in runs]
    max_len = max(len(trace) for trace in traces)
    padded = np.full((len(traces), max_len), np.nan)
    for row, trace in enumerate(traces):
        padded[row, :len(trace)] = trace
    return padded


def _mean_ci(values):
    """Mean and half-width of the 95% CI of the mean over runs."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return np.nan, np.nan
    stderr = values.std(ddof=1) / np.sqrt(values.size) if values.size > 1 else 0.0
    return float(values.mean()), float(1.96 * stderr)


def summarize_sweep_q(results, n_initial=4, checkpoint_queries=(5, 10, 20), reference_q=2):
    """Build the per-(arm, q) summary table with AUC, checkpoints, and paired tests.

    ``{metric}_auc`` averages a metric over the whole query budget within a run,
    then over runs. Checkpoint column ``{metric}_at_k`` is the metric after ``k``
    answered queries. Each ``q`` is tested against ``reference_q`` *within its own
    arm* by a paired Wilcoxon signed-rank test on per-run AUC.
    """
    reference_auc = {}
    for cell in results.values():
        if cell['q'] == reference_q:
            reference_auc[cell['arm']] = {metric: np.nanmean(_stack_metric(cell['runs'], metric), axis=1)
                                          for metric in TRACE_METRICS}

    rows = []
    for key, cell in results.items():
        stacked = {metric: _stack_metric(cell['runs'], metric) for metric in TRACE_METRICS}
        n_iterations = stacked['rho_regret'].shape[1]
        row = {
            'key': key,
            'arm': cell['arm'],
            'q': cell['q'],
            'label': cell['label'],
            'n_runs': stacked['rho_regret'].shape[0],
            'implied_per_query': cell['q'] - 1,
            'implied_at_end': n_initial + n_iterations * (cell['q'] - 1),
            'fit_failures': int(sum(run.get('fit_failures', 0) for run in cell['runs'])),
        }
        for metric, values in stacked.items():
            auc = np.nanmean(values, axis=1)
            row[f'{metric}_auc'], row[f'{metric}_auc_ci'] = _mean_ci(auc)
            for budget in checkpoint_queries:
                if 0 <= budget < n_iterations:
                    row[f'{metric}_at_{budget}'], row[f'{metric}_at_{budget}_ci'] = _mean_ci(values[:, budget])
            reference = reference_auc.get(cell['arm'], {}).get(metric)
            if reference is not None and cell['q'] != reference_q:
                paired = np.isfinite(auc) & np.isfinite(reference)
                row[f'{metric}_auc_delta_vs_q{reference_q}'] = float(np.mean(auc[paired] - reference[paired]))
                row[f'{metric}_auc_p_vs_q{reference_q}'] = (
                    float(wilcoxon(auc[paired], reference[paired]).pvalue)
                    if paired.any() and np.any(auc[paired] != reference[paired]) else 1.0)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['arm', 'q']).reset_index(drop=True)


def sweep_to_long_frame_q(results, n_initial=4):
    """Flatten every trajectory into a tidy per-query frame."""
    records = []
    for key, cell in results.items():
        for run_idx, run in enumerate(cell['runs']):
            for query, (rho, top1) in enumerate(zip(run['rho_regret'], run['top1_error'])):
                records.append({
                    'key': key,
                    'arm': cell['arm'],
                    'q': cell['q'],
                    'label': cell['label'],
                    'run': run_idx,
                    'query': query,
                    'implied_comparisons': n_initial + query * (cell['q'] - 1),
                    'rho_regret': rho,
                    'top1_error': top1,
                    'selected_subset': (run['selected_subset'][query]
                                        if query < len(run['selected_subset']) else None),
                })
    return pd.DataFrame(records)


def _apply_paper_style(font_size=20):
    plt.rcParams.update({
        'font.size': font_size,
        'axes.titlesize': font_size,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'legend.fontsize': font_size - 2,
        'axes.linewidth': 0.8,
        'grid.linewidth': 0.6,
    })


def plot_q_curves(results, qs=Q_GRID, n_initial=4, x_axis='queries', filename='sushi_q_curves.pdf',
                  plot_dir='plots', font_size=20):
    """Two panels -- rho-regret and top-1 rank error -- one curve per (arm, q).

    ``x_axis='queries'`` puts the user's effort on the x-axis (one best-of-q
    query counts once); ``x_axis='comparisons'`` re-plots the same traces against
    the implied pairwise comparisons ``n_initial + k * (q - 1)``, the cost-matched
    view. Colour and marker encode ``q``, line style encodes the model.
    """
    _apply_paper_style(font_size)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    panels = (('rho_regret', r'$\rho$-regret'), ('top1_error', 'Top-1 rank error'))
    ordered_keys = sorted(results, key=lambda key: (results[key]['arm'], results[key]['q']))

    for ax, (metric, ylabel) in zip(axes, panels):
        for series_idx, key in enumerate(ordered_keys):
            cell = results[key]
            values = _stack_metric(cell['runs'], metric)
            mean = np.nanmean(values, axis=0)
            counts = np.maximum(np.sum(np.isfinite(values), axis=0), 1)
            half_width = 1.96 * np.nanstd(values, axis=0, ddof=1) / np.sqrt(counts)
            queries = np.arange(len(mean))
            x = queries if x_axis == 'queries' else n_initial + queries * (cell['q'] - 1)
            q_idx = list(qs).index(cell['q']) if cell['q'] in qs else series_idx
            color = Q_COLORS[q_idx % len(Q_COLORS)]
            ax.plot(x, mean, color=color, linewidth=2, linestyle=ARM_LINESTYLES.get(cell['arm'], '-'),
                    marker=Q_MARKERS[q_idx % len(Q_MARKERS)], markersize=7,
                    markevery=(series_idx, 5), label=cell['label'])
            ax.fill_between(x, np.clip(mean - half_width, 0, None), mean + half_width,
                            color=color, alpha=0.12, linewidth=0)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Best-of-$q$ queries' if x_axis == 'queries' else 'Implied pairwise comparisons')
        ax.grid(alpha=0.4)
        ax.set_axisbelow(True)

    # Legends fill column-major, so order the entries by q to put one query size
    # per column rather than splitting a model across two of them.
    handles, labels = axes[0].get_legend_handles_labels()
    legend_order = sorted(range(len(ordered_keys)),
                          key=lambda idx: (results[ordered_keys[idx]]['q'], results[ordered_keys[idx]]['arm']))
    fig.legend([handles[idx] for idx in legend_order], [labels[idx] for idx in legend_order],
               loc='upper center', ncol=max(1, len(labels) // 2), frameon=False,
               handlelength=2.4, columnspacing=1.1)
    fig.text(0.01, 0.01, 'shaded: 95% CI of the mean over paired runs', fontsize=font_size - 8, color='#555555')
    plt.tight_layout(rect=[0, 0.03, 1, 0.84])
    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plot_dir) / filename)
    plt.close(fig)


def summary_to_latex_q(summary, checkpoint_queries=(5, 10, 20), reference_q=2):
    """Rebuttal-ready LaTeX table: budget-averaged and checkpoint metrics per (arm, q)."""
    n_metric_columns = len(checkpoint_queries) + 1
    budget_header = ' & '.join(rf'$n{{=}}{budget}$' for budget in checkpoint_queries)
    lines = [
        r'% Best-of-q queries on SUSHI-A. A best-of-q answer is fed back as q-1 pairwise',
        r'% comparisons; the preference model is unchanged, only the acquisition generalizes.',
        r'% "mean" averages over the whole query budget; n is the number of answered queries.',
        rf'% +- is the 95% CI of the mean over paired runs; deltas are tested vs q={reference_q}.',
        r'\begin{tabular}{ll' + 'c' * (2 * n_metric_columns) + '}',
        r'\toprule',
        r'& & \multicolumn{' + str(n_metric_columns) + r'}{c}{$\rho$-regret} & '
        r'\multicolumn{' + str(n_metric_columns) + r'}{c}{Top-1 rank error} \\',
        rf'\cmidrule(lr){{3-{n_metric_columns + 2}}} \cmidrule(lr){{{n_metric_columns + 3}-{2 * n_metric_columns + 2}}}',
        rf'model & $q$ & mean & {budget_header} & mean & {budget_header} \\',
        r'\midrule',
    ]
    for arm, arm_rows in summary.groupby('arm', sort=False):
        for position, (_, row) in enumerate(arm_rows.sort_values('q').iterrows()):
            cells = [ARM_LABELS.get(arm, arm) if position == 0 else '', str(row['q'])]
            for metric in TRACE_METRICS:
                cells.append(rf"{row[f'{metric}_auc']:.3f} $\pm$ {row[f'{metric}_auc_ci']:.3f}")
                cells += [f"{row[f'{metric}_at_{budget}']:.3f}" if f'{metric}_at_{budget}' in row else '--'
                          for budget in checkpoint_queries]
            lines.append(' & '.join(cells) + r' \\')
        lines.append(r'\midrule')
    lines[-1] = r'\bottomrule'
    lines.append(r'\end{tabular}')
    return '\n'.join(lines)


def print_summary_q(summary, checkpoint_queries=(5, 10, 20), reference_q=2):
    """Print the sweep result: AUC per cell, checkpoints, and paired tests vs q=2."""
    print('\n' + '=' * 104)
    print('best-of-q sweep on SUSHI-A  (a best-of-q answer enters the model as q-1 pairwise comparisons)')
    print('=' * 104)
    header = (f"{'arm':>16} | {'q':>2} | {'rho-regret (mean +- 95% CI)':>31} | "
              f"{'top-1 error (mean +- 95% CI)':>31} | {'cmp/query':>9}")
    print(header)
    print('-' * len(header))
    for _, row in summary.iterrows():
        print(f"{row['arm']:>16} | {row['q']:>2} | "
              f"{row['rho_regret_auc']:>14.3f} +- {row['rho_regret_auc_ci']:<14.3f} | "
              f"{row['top1_error_auc']:>14.3f} +- {row['top1_error_auc_ci']:<14.3f} | "
              f"{row['implied_per_query']:>9}")

    print('\nregret after a fixed number of answered queries')
    for metric, name in (('rho_regret', 'rho-regret'), ('top1_error', 'top-1 error')):
        print(f'  {name}:')
        for _, row in summary.iterrows():
            checkpoints = '  '.join(f"@{budget}: {row[f'{metric}_at_{budget}']:.3f}"
                                    for budget in checkpoint_queries if f'{metric}_at_{budget}' in row)
            print(f"    {row['arm']:>16} q={row['q']} | {checkpoints}")

    print(f'\npaired Wilcoxon on per-run mean, each q vs q={reference_q} within the same arm')
    for _, row in summary.iterrows():
        if row['q'] == reference_q:
            continue
        parts = []
        for metric, name in (('rho_regret', 'rho'), ('top1_error', 'top1')):
            delta = row.get(f'{metric}_auc_delta_vs_q{reference_q}', np.nan)
            pvalue = row.get(f'{metric}_auc_p_vs_q{reference_q}', np.nan)
            parts.append(f'{name}: delta={delta:+.3f}, p={pvalue:.4g}')
        print(f"  {row['arm']:>16} q={row['q']} | " + ' | '.join(parts))

    total_failures = int(summary['fit_failures'].sum())
    if total_failures:
        print(f'\nrefit failures (query still spent, metrics recorded as NaN): {total_failures}')
    print('=' * 104 + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', default='use_cases/sushi_application',
                        help='directory containing sushi3.idata and sushi3a.5000.10.order')
    parser.add_argument('--a-or-b', default='a', choices=['a', 'b'], help='sushi dataset variant')
    parser.add_argument('--qs', type=int, nargs='+', default=list(Q_GRID), help='query sizes to sweep')
    parser.add_argument('--n-runs', type=int, default=20, help='number of paired runs (users) per cell')
    parser.add_argument('--n-queries', type=int, default=DEFAULT_N_QUERIES, help='best-of-q queries per run')
    parser.add_argument('--n-initial', type=int, default=4, help='initial pairwise comparisons (shared seed design)')
    parser.add_argument('--n-holdout', type=int, default=1, help='pairs withheld from the seed design')
    parser.add_argument('--base-seed', type=int, default=0, help='seed of the first run; cells share seeds')
    parser.add_argument('--mc-samples', type=int, default=DEFAULT_MC_SAMPLES,
                        help='Monte-Carlo samples for the tree E[max] acquisition')
    parser.add_argument('--qeubo-samples', type=int, default=DEFAULT_QEUBO_SAMPLES,
                        help='Sobol samples for the GP qEUBO acquisition')
    parser.add_argument('--no-gp', action='store_true', help='skip the PairwiseGP arm')
    parser.add_argument('--include-random', action='store_true', help='add a random-subset control arm')
    parser.add_argument('--include-within', action='store_true',
                        help='add the within-leaf prioritization arm (all q items in one leaf)')
    parser.add_argument('--q2-mc', action='store_true',
                        help='use the Monte-Carlo estimator at q=2 too (default: the analytic path)')
    parser.add_argument('--n-jobs', type=int, default=1, help='processes for the GP arm')
    parser.add_argument('--out-dir', default='use_cases/sushi_application/results',
                        help='directory for CSV/LaTeX output')
    parser.add_argument('--plot-dir', default='plots', help='directory for figures')
    parser.add_argument('--tag', default='sushi_q_ablation', help='basename for the output files')
    args = parser.parse_args()

    arms = ['tree_qeubo']
    if args.include_within:
        arms.append('tree_within')
    if args.include_random:
        arms.append('tree_random')
    if not args.no_gp:
        arms.append('gp_qeubo')

    qs = tuple(args.qs)
    item_features, rankings = load_sushi(args.data_dir, args.a_or_b)
    if args.n_runs > rankings.shape[0]:
        raise ValueError(f'--n-runs {args.n_runs} exceeds the {rankings.shape[0]} available users.')
    print(f'sushi-{args.a_or_b}: {item_features.shape[0]} items, {rankings.shape[0]} users; '
          f'arms {arms} x q in {list(qs)} over {args.n_runs} paired runs, '
          f'{args.n_queries} queries each')

    results = run_q_sweep(item_features, rankings, a_or_b=args.a_or_b, qs=qs, arms=tuple(arms),
                          n_runs=args.n_runs, n_queries=args.n_queries, n_initial=args.n_initial,
                          n_holdout=args.n_holdout, base_seed=args.base_seed, mc_samples=args.mc_samples,
                          qeubo_samples=args.qeubo_samples, q2_analytic=not args.q2_mc, n_jobs=args.n_jobs)

    n_iterations = min(len(cell['runs'][0]['rho_regret']) for cell in results.values())
    checkpoint_queries = tuple(budget for budget in (5, 10, 20) if budget < n_iterations)
    summary = summarize_sweep_q(results, n_initial=args.n_initial, checkpoint_queries=checkpoint_queries)
    print_summary_q(summary, checkpoint_queries=checkpoint_queries)

    out_dir, plot_dir = Path(args.out_dir), Path(args.plot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / f'{args.tag}_summary.csv', index=False)
    sweep_to_long_frame_q(results, n_initial=args.n_initial).to_csv(out_dir / f'{args.tag}_runs.csv', index=False)
    (out_dir / f'{args.tag}_table.tex').write_text(
        summary_to_latex_q(summary, checkpoint_queries=checkpoint_queries))

    np.savez(plot_dir / f'{args.tag}.npz',
             config=json.dumps({**vars(args), 'arms': arms, 'qs': list(qs)}),
             cells=np.array(list(results), dtype=object),
             rho_regret=np.array([_stack_metric(results[key]['runs'], 'rho_regret') for key in results], dtype=object),
             top1_error=np.array([_stack_metric(results[key]['runs'], 'top1_error') for key in results], dtype=object))

    plot_q_curves(results, qs=qs, n_initial=args.n_initial, x_axis='queries',
                  filename=f'{args.tag}_curves_queries.pdf', plot_dir=args.plot_dir)
    plot_q_curves(results, qs=qs, n_initial=args.n_initial, x_axis='comparisons',
                  filename=f'{args.tag}_curves_comparisons.pdf', plot_dir=args.plot_dir)
    print(f'wrote {out_dir}/{args.tag}_{{summary,runs}}.csv, {out_dir}/{args.tag}_table.tex, '
          f'{plot_dir}/{args.tag}_curves_{{queries,comparisons}}.pdf')


if __name__ == '__main__':
    main()
