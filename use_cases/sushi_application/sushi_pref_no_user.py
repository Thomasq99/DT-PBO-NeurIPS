from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import itertools
from pathlib import Path

from PC_BDT import BayesianPairwiseTree
from scipy.stats import rankdata, kendalltau, norm

import torch

from botorch.fit import fit_gpytorch_mll
from botorch.models.pairwise_gp import PairwiseGP
from botorch.acquisition.preference import AnalyticExpectedUtilityOfBestOption
from botorch.models.transforms.input import Normalize
from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood

from use_cases.sushi_application.sushi_utils import convert_rankings_to_pairwise, read_item_features, read_user_features, regret_calculation, translate_indices
from utils import BayesianTreeWrapper
from use_cases.sushi_application.sushi_utils import (
    build_pairwise_lookup, select_initial_pairwise_comparisons, calculate_true_best_regret,
)


SUSHI_PLOT_FEATURE_NAMES = [
    "style",
    "major group",
    "minor group",
    "oiliness",
    "frequently eaten",
    "normalized price",
    "commonness",
]

SUSHI_PLOT_BINARY_FEATURE_INDICES = [0, 1]

SUSHI_PLOT_CATEGORY_DECODERS = {
    0: {
        0: "maki",
        1: "otherwise",
    },
    1: {
        0: "seafood",
        1: "otherwise",
    },
    2: {
        0: "aomono",
        1: "akami",
        2: "shiromi",
        3: "tare",
        4: "clam or shell",
        5: "squid or octopus",
        6: "shrimp or crab",
        7: "roe",
        8: "other seafood",
        9: "egg",
        10: "meat other than fish",
        11: "vegetables",
    },
}


class AcquisitionFunctionWrapper(BayesianTreeWrapper):
    def __init__(self, tree, initial_comparisons=None):
        super().__init__(tree)
        self.comparison_history = np.array([] if initial_comparisons is None else initial_comparisons)

    def add_comparison(self, new_comparison):
        self.comparison_history = new_comparison if self.comparison_history.size == 0 else np.vstack((self.comparison_history, new_comparison))

    def _predict_comparison_probability(self, x_A, x_B):
        leaf_A, leaf_B = self.get_leaf_node(x_A), self.get_leaf_node(x_B)
        if leaf_A is None or leaf_B is None or leaf_A.prediction is None or leaf_B.prediction is None:
            return None, None, None, None
        mu_A, mu_B = leaf_A.prediction, leaf_B.prediction
        if leaf_A.leaf_id == leaf_B.leaf_id:
            return 0.5, 0.0, mu_A, mu_B
        cov_AB = 0.0 if self.covariance_matrix is None else self.covariance_matrix[leaf_A.leaf_id, leaf_B.leaf_id]
        var_diff = leaf_A.std**2 + leaf_B.std**2 - 2 * cov_AB
        if var_diff <= 1e-9:
            return float(mu_A >= mu_B), 0.0, mu_A, mu_B
        return norm.cdf((mu_A - mu_B) / np.sqrt(var_diff)), var_diff, mu_A, mu_B

    def _best_consistency_score(self, comparisons):
        """Best within-node consistency score attainable on the item features."""
        if comparisons is None or len(comparisons) == 0 or self.tree.n_item_features is None:
            return 0.0
        return float(self.tree._find_best_item_feature_score(np.asarray(comparisons, dtype=float)))

    def structural_gain(self, x_A, x_B, base_score_cache=None):
        """I_struct: expected change in the within-leaf consistency score from observing (A, B).

        Only a pair whose two items share a leaf can enter the comparison set of a
        leaf, so between-leaf pairs leave every leaf's split score untouched and get
        I_struct = 0 by construction. Within a leaf the utility model is indifferent
        (p = 1/2), so the expectation averages the two possible answers.
        """
        leaf_A, leaf_B = self.get_leaf_node(x_A), self.get_leaf_node(x_B)
        if (leaf_A is None or leaf_B is None or leaf_A.leaf_id is None
                or leaf_B.leaf_id is None or leaf_A.leaf_id != leaf_B.leaf_id):
            return 0.0
        x_A, x_B = np.asarray(x_A, dtype=float), np.asarray(x_B, dtype=float)
        leaf_comparisons = leaf_A._node_comparisons
        if leaf_comparisons is None or len(leaf_comparisons) == 0:
            leaf_comparisons = np.empty((0, 2, x_A.shape[0]), dtype=float)
        else:
            leaf_comparisons = np.asarray(leaf_comparisons, dtype=float)
        if base_score_cache is not None and leaf_A.leaf_id in base_score_cache:
            base_score = base_score_cache[leaf_A.leaf_id]
        else:
            base_score = self._best_consistency_score(leaf_comparisons)
            if base_score_cache is not None:
                base_score_cache[leaf_A.leaf_id] = base_score
        prob_A_wins = self._predict_comparison_probability(x_A, x_B)[0]
        if prob_A_wins is None:
            prob_A_wins = 0.5
        gain_A_wins = self._best_consistency_score(np.vstack((leaf_comparisons, np.stack((x_A, x_B))[np.newaxis]))) - base_score
        gain_B_wins = self._best_consistency_score(np.vstack((leaf_comparisons, np.stack((x_B, x_A))[np.newaxis]))) - base_score
        return float(prob_A_wins * gain_A_wins + (1.0 - prob_A_wins) * gain_B_wins)

    def _partition_candidates_by_leaf(self, candidate_pairs, prioritize):
        """Split candidate q-tuples into within-/between-leaf sets and apply ``prioritize``.

        A candidate is 'within leaf' when all of its q items land in the same leaf.
        For q = 2 this is the pairwise rule used by the published acquisition.
        """
        within_leaf_candidates, between_leaf_candidates = [], []
        for candidate in candidate_pairs:
            leaves = [self.get_leaf_node(x) for x in candidate]
            if all(leaf and leaf.leaf_id is not None for leaf in leaves):
                (within_leaf_candidates if len({leaf.leaf_id for leaf in leaves}) == 1
                 else between_leaf_candidates).append(candidate)
        if prioritize == 'within':
            target_candidates = within_leaf_candidates or between_leaf_candidates
        elif prioritize == 'between':
            target_candidates = between_leaf_candidates or within_leaf_candidates
        elif prioritize == 'none':
            target_candidates = within_leaf_candidates + between_leaf_candidates
        else:
            raise ValueError("prioritize must be one of {'within','between','none'}")
        return target_candidates, within_leaf_candidates, between_leaf_candidates

    def _sample_leaf_utilities(self, n_samples):
        # The leaf posterior is conditioned on the utilities summing to zero, so the
        # covariance is rank deficient and has no Cholesky factor; sample through an
        # eigendecomposition with the spectrum clipped at zero.
        if getattr(self.tree, 'mu_leafs', None) is None or self.covariance_matrix is None:
            return None
        mu = np.asarray(self.mu_leafs, dtype=float).reshape(-1)
        covariance = np.asarray(self.covariance_matrix, dtype=float)
        covariance = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        return mu + np.random.standard_normal((n_samples, mu.size)) @ factor.T

    def _suggest_best_of_q(self, strategy, target_candidates, q, mc_samples, verbose):
        if strategy == 'random':
            scores = np.random.rand(len(target_candidates))
        elif strategy == 'eubo':
            # E[max_i f_i] has no closed form for q > 2, so it is estimated by Monte
            # Carlo from the joint leaf posterior; one sample matrix is shared by all
            # candidates (common random numbers) to stabilize their ranking.
            leaf_samples = self._sample_leaf_utilities(mc_samples)
            if leaf_samples is None:
                return None
            leaf_ids = np.array([[self.get_leaf_node(x).leaf_id for x in candidate] for candidate in target_candidates])
            scores = leaf_samples[:, leaf_ids].max(axis=2).mean(axis=0)
        else:
            raise ValueError(f'Unknown acquisition strategy: {strategy}')
        best_idx = int(np.argmax(scores))
        if verbose:
            print(f"Selected new best-of-{q} query with score: {scores[best_idx]:.4f} using '{strategy}' strategy.")
        return target_candidates[best_idx]

    def score_candidates(self, strategy='eubo', candidate_pairs=None, prioritize='none', lam=None):
        """Score candidate pairs with alpha_DT = qEUBO + lam * I_struct.

        ``lam=None`` reproduces the plain qEUBO acquisition on the candidate subset
        selected by ``prioritize``. Passing ``lam`` instead scores every candidate
        (``prioritize`` must be 'none'): ``lam=0`` is plain qEUBO over all pairs and
        ``lam=np.inf`` is the lexicographic limit that maximizes I_struct first and
        breaks ties on qEUBO.

        Returns a dict with the retained pairs and their qEUBO values, structural
        gains, within-leaf flags, and combined scores (None if nothing is scorable).
        """
        if not candidate_pairs:
            return None
        if lam is not None and prioritize != 'none':
            raise ValueError("lam and prioritize are alternative interfaces: use prioritize='none' with lam.")
        target_candidates, within_leaf_candidates, between_leaf_candidates = \
            self._partition_candidates_by_leaf(candidate_pairs, prioritize)
        if not target_candidates:
            return None
        scored = [(pair, *self._predict_comparison_probability(pair[0], pair[1])) for pair in target_candidates]
        if not any(score[1] is not None for score in scored):
            return None
        valid_pairs, probs, var_diffs, mu_As, mu_Bs = zip(*[score for score in scored if score[1] is not None])
        if strategy == 'random':
            acquisition_values = np.random.rand(len(valid_pairs))
        elif strategy == 'eubo':
            mean_diff = np.array(mu_As) - np.array(mu_Bs)
            std_diff = np.sqrt(np.array(var_diffs) + 1e-9)
            z = np.divide(mean_diff, std_diff, out=np.zeros_like(mean_diff), where=std_diff != 0)
            acquisition_values = np.nan_to_num((mean_diff * norm.cdf(z) + std_diff * norm.pdf(z)) + np.array(mu_Bs), nan=np.array(mu_Bs))
        else:
            raise ValueError(f'Unknown acquisition strategy: {strategy}')
        within_leaf_mask = np.array([self.get_leaf_node(pair[0]).leaf_id == self.get_leaf_node(pair[1]).leaf_id
                                     for pair in valid_pairs])
        if lam is None:
            structural_gains = np.zeros(len(valid_pairs))
            scores = acquisition_values
        else:
            base_score_cache = {}
            structural_gains = np.array([self.structural_gain(pair[0], pair[1], base_score_cache) for pair in valid_pairs])
            if np.isinf(lam):
                if lam < 0:
                    raise ValueError('lam must be non-negative.')
                # lam -> inf: I_struct dominates, qEUBO only breaks ties among the maximizers.
                is_maximizer = structural_gains >= structural_gains.max() - 1e-9
                scores = np.where(is_maximizer, acquisition_values, -np.inf)
            else:
                scores = acquisition_values + lam * structural_gains
        return {
            'pairs': valid_pairs,
            'scores': scores,
            'acquisition_values': acquisition_values,
            'structural_gains': structural_gains,
            'within_leaf': within_leaf_mask,
            'n_within_leaf_candidates': len(within_leaf_candidates),
            'n_between_leaf_candidates': len(between_leaf_candidates),
        }

    def suggest(self, strategy='eubo', candidate_pairs=None, prioritize='none', lam=None, verbose=True,
                mc_samples=512):
        if not candidate_pairs:
            return None
        q = len(candidate_pairs[0])
        if q > 2:
            # Best-of-q query: the structural term is defined on pairs only.
            if lam is not None:
                raise ValueError('lam is only defined for pairwise queries (q=2).')
            target_candidates = self._partition_candidates_by_leaf(candidate_pairs, prioritize)[0]
            if not target_candidates:
                return None
            return self._suggest_best_of_q(strategy, target_candidates, q, mc_samples, verbose)
        scored = self.score_candidates(strategy=strategy, candidate_pairs=candidate_pairs,
                                       prioritize=prioritize, lam=lam)
        if scored is None:
            return None
        best_idx = int(np.argmax(scored['scores']))
        if verbose:
            print(f"Selected new pair with score: {scored['scores'][best_idx]:.4f} using '{strategy}' strategy.")
        return scored['pairs'][best_idx]


def fit_gp_preference_model_laplace(all_item_features, train_comp, bounds):
    """
    Initializes and fits a PairwiseGP model using Laplace approximation.

    This method aligns with the fitting strategy in the provided
    bayesian_optimization_gp.py script.

    Args:
        all_item_features: A (num_items, dim) tensor of all unique item features.
        train_comp: A (num_comparisons, 2) tensor of indices where
                    train_comp[i, 0] is preferred over train_comp[i, 1].
        bounds: A (2, dim) tensor of lower and upper bounds for the features.

    Returns:
        A fitted PairwiseGP model.
    """
    # Use Normalize as an input transform for better GP performance
    input_transform = Normalize(d=all_item_features.shape[-1], bounds=bounds)
    model = PairwiseGP(all_item_features, train_comp, input_transform=input_transform)

    # Use PairwiseLaplaceMarginalLogLikelihood for inference
    mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)

    # Fit the model's hyperparameters
    fit_gpytorch_mll(mll)

    return model

def test_regret_calculation():
    # Test cases for the regret_calculation function
    test_cases = [
        (np.array([1, 1, 3, 4, 1, 1, 2, 5, 6, 7]), 3, 8/3),
        (np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1]), 3, 7),
        (np.array([1, 4, 5, 2, 3, 6, 7, 8, 9, 10]), 3, 10/7),
        (np.array([10, 9, 8, 7, 6, 5, 4, 3, 2, 1]), 3, 4 + 4/7), 
        (np.array([1, 1, 1, 4, 5, 6, 7, 8, 9, 10]), 3, 0.0), 
        (np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 3, 0.0),  # Perfect prediction
    ]

    for i, (predicted_ranking, n_top, expected_regret) in enumerate(test_cases):
        calculated_regret = regret_calculation(predicted_ranking, n_top)
        assert abs(calculated_regret - float(expected_regret)) < 1e-6,\
            f"Test case {i+1} failed: expected {expected_regret}, got {calculated_regret}"
    print("All test cases passed!")

def plot_regret_side_by_side(
    regret_sets,       # list of list of regrets: [[rho_dt, rho_gp, rho_random], [kt_dt, kt_gp, kt_random]]
    labels,            # shared labels for all plots
    titles,            # titles for subplots
    start_iter=3,
    filename='sushi_pref_regret.png',
    data_filename=None,
    font_size=23  
):
    if data_filename is None:
        data_filename = str(Path("plots") / Path(filename).with_suffix(".npz"))

    Path("plots").mkdir(parents=True, exist_ok=True)
    Path(data_filename).parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        data_filename,
        regret_sets=np.array(regret_sets, dtype=object),
        labels=np.array(labels, dtype=object),
        titles=np.array(titles, dtype=object),
        start_iter=start_iter,
    )

    plt.rcParams.update({
        "font.size": font_size,       # base font size
        "axes.titlesize": font_size,  # subplot titles
        "axes.labelsize": font_size,  # x/y labels
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "legend.fontsize": font_size,
    })
    fig, axes = plt.subplots(1, len(regret_sets), figsize=(12, 5))

    if len(regret_sets) == 1:
        axes = [axes]  # ensure iterable if only one subplot

    for ax, regrets, title in zip(axes, regret_sets, titles):
        for regret, label in zip(regrets, labels):
            mean, std = summarize_ragged_regret_runs(regret)
            iterations = np.arange(len(mean))

            ax.plot(iterations + start_iter, mean, label=label)
            lower_fill = mean - 1.96 * std
            lower_fill[lower_fill < 0] = 0
            ax.fill_between(iterations + start_iter, lower_fill, mean + 1.96 * std, alpha=0.2)
        # if ax == axes[0]:
        #     ax.set_ylim([0,2])
        ax.set_ylabel(title)
        ax.set_xlabel('Iterations')
        ax.grid()

    # one legend for all subplots
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels))
    plt.tight_layout(rect=[0, 0, 1, 0.92])  # leave room for legend
    plt.savefig(f'plots/{filename}')
    plt.close()


def summarize_ragged_regret_runs(regret_runs):
    """Aggregate per-user regret traces even when some runs are shorter."""
    regret_runs = [np.asarray(run, dtype=float).reshape(-1) for run in regret_runs if len(run) > 0]
    if not regret_runs:
        return np.array([]), np.array([])

    max_len = max(len(run) for run in regret_runs)
    padded = np.full((len(regret_runs), max_len), np.nan, dtype=float)
    for row_idx, run in enumerate(regret_runs):
        padded[row_idx, :len(run)] = run

    valid_columns = ~np.all(np.isnan(padded), axis=0)
    padded = padded[:, valid_columns]
    return np.nanmean(padded, axis=0), np.nanstd(padded, axis=0)


def replot_regret_side_by_side(data_filename, filename='sushi_pref_regret_replot.png', font_size=23):
    saved = np.load(data_filename, allow_pickle=True)
    plot_regret_side_by_side(
        regret_sets=saved["regret_sets"].tolist(),
        labels=saved["labels"].tolist(),
        titles=saved["titles"].tolist(),
        start_iter=int(saved["start_iter"]),
        filename=filename,
        data_filename=data_filename,
        font_size=font_size,
    )

def sushi_pref_no_user(item_features_df, rankings, a_or_b, categorical_indices, n_initial=3, acquisition_strategy='eubo',
                       verbose=False, num_users=50, prioritize='within', test_frac=0.0, initialization_strategy='coverage', best_tie_mode='strict'):
    bounds = [(0, 1), (0, 4), (0, 3), (1, 4.5), (0, 1), ((0, 1), ) * 12]
    item_features = item_features_df.to_numpy()
    if a_or_b =='a':
        all_item_indices = translate_indices(np.arange(10), 'a')
    else:
        all_item_indices = np.arange(100)

    all_possible_pairs = list(itertools.combinations(all_item_indices, 2))
    regret_by_order_per_user = []
    regret_by_best_per_user = []
    kandalls_tau_per_user = []
    regret_rho_per_user = []
    correct_per_user = []
    for argsort in rankings[:num_users, :]:
        argsort = translate_indices(argsort, a_or_b)
        current_item_indices = all_item_indices if a_or_b == 'a' else np.asarray(argsort)
        regret_by_order_list = []
        regret_by_best_list = []
        kandalls_tau_list = []
        regret_rho_list = []
        correct_list = []
        pairwise_comparisons = convert_rankings_to_pairwise(argsort)
        np.random.shuffle(pairwise_comparisons)

        n_test = max(1, int(round(test_frac * len(pairwise_comparisons))))
        test_pairs = pairwise_comparisons[:n_test]
        pool_pairs = pairwise_comparisons[n_test:]
        initial_indices = select_initial_pairwise_comparisons(pool_pairs, current_item_indices, n_initial, strategy=initialization_strategy)
        initial_features = item_features[initial_indices]

        base_tree = BayesianPairwiseTree(bounds=bounds, categorical_feature_indices=categorical_indices, min_split_score=0, min_samples_split=1, max_depth=15)
        tree_with_af = AcquisitionFunctionWrapper(tree=base_tree, initial_comparisons=initial_features)

        compared_indices_set = {tuple(sorted(p)) for p in initial_indices}
        test_index_set = {tuple(sorted((int(w), int(l)))) for w, l in test_pairs}
        excluded_set = compared_indices_set | test_index_set

        num_comparisons_to_run = len(pool_pairs) - n_initial
        for _ in range(num_comparisons_to_run):
            # 1. Fit the model on its current, internal history
            tree_with_af.fit(tree_with_af.comparison_history, verbose=False)

            # Regret by order calculation
            prediction = tree_with_af.predict_utility(item_features[argsort])[0]
            ranking_prediction = rankdata(-prediction, method='min')
            regret_by_order = np.sum(np.abs(np.arange(1, 11) - ranking_prediction))
            regret_by_order_list.append(regret_by_order)

            # Regret by best calculation
            regret_by_best = calculate_true_best_regret(prediction, tie_mode=best_tie_mode)
            regret_by_best_list.append(regret_by_best)

            # Kendalls tau
            kendalls_tau, _ = kendalltau(ranking_prediction, np.arange(1, 11))
            kandalls_tau_list.append(kendalls_tau)

            regret_rho = regret_calculation(ranking_prediction, 3)
            regret_rho_list.append(regret_rho)

            # Held-out pair accuracy on the fixed test set.
            test_correct = 0
            for w_idx, l_idx in test_pairs:
                u_w, _ = tree_with_af.predict_utility(item_features[w_idx])
                u_l, _ = tree_with_af.predict_utility(item_features[l_idx])
                test_correct += int(u_w > u_l)
            correct_list.append(test_correct / len(test_pairs))

            # 2. Suggest a new pair
            candidate_indices = [p for p in all_possible_pairs if p not in excluded_set]
            if not candidate_indices:
                print("All possible pairs have been compared.")
                break

            candidate_features = [(item_features[p[0]], item_features[p[1]]) for p in candidate_indices]
            suggested_pair_features = tree_with_af.suggest(strategy=acquisition_strategy, candidate_pairs=candidate_features, verbose=verbose, prioritize=prioritize)

            if suggested_pair_features is None:
                print("Warning: Suggest method returned no pair. Stopping.")
                break

            idx1 = np.where((item_features == suggested_pair_features[0]).all(axis=1))[0][0]
            idx2 = np.where((item_features == suggested_pair_features[1]).all(axis=1))[0][0]
            suggested_indices = tuple(sorted((int(idx1), int(idx2))))
            print(f"Suggested pair: {suggested_indices}") if verbose else None

            # 3. Find the ground truth and add the result back to the wrapper
            if np.any(np.all(pool_pairs == [suggested_indices[0], suggested_indices[1]], axis=1)):
                winner_idx, loser_idx = suggested_indices[0], suggested_indices[1]
            elif np.any(np.all(pool_pairs == [suggested_indices[1], suggested_indices[0]], axis=1)):
                winner_idx, loser_idx = suggested_indices[1], suggested_indices[0]
            else:
                raise ValueError(f"Suggested comparison {suggested_indices} not in the training pool.")

            new_comp_features = np.vstack((item_features[winner_idx], item_features[loser_idx]))[np.newaxis]
            tree_with_af.add_comparison(new_comp_features)
            excluded_set.add(suggested_indices)
            

        regret_by_order_per_user.append(regret_by_order_list)
        regret_by_best_per_user.append(regret_by_best_list)
        kandalls_tau_per_user.append(kandalls_tau_list)
        regret_rho_per_user.append(regret_rho_list)
        correct_per_user.append(correct_list)
        pd.DataFrame(np.array(regret_rho_per_user[1:])).to_csv('use_cases/sushi_application/results/sushi_no_user_regret.csv', header=False, index=False)

    return regret_rho_per_user, kandalls_tau_per_user, correct_per_user, regret_by_best_per_user

def sushi_pref_gp(item_features, rankings, a_or_b, n_initial=3,
                  verbose=True, num_users=10, dtype=torch.double, best_tie_mode='strict'):
    """
    Performs active learning for sushi preferences using a Gaussian Process model.

    This version is updated to use the same fitting methodology (Laplace
    approximation and input normalization) as the provided bayesian_optimization_gp.py.
    """
    # Convert pandas DataFrame to a torch tensor
    item_features_torch = torch.from_numpy(item_features.to_numpy()).to(dtype)
    
    # Define and process feature bounds for the Normalization transform
    # This matches the bounds from your original decision tree function.
    num_minor_groups = item_features['minor_group'].nunique()
    
    item_bounds = (
        [(0, 1)] +                      # style (binary)
        [(0, 1)] +                      # major_group (binary)
        [(0, num_minor_groups - 1)] +   # minor_group_encoded (integer, 0 to N-1)
        [(0, 4)] +                      # oiliness (0-4)
        [(0, 3)] +                      # frequently_eat (0-3)
        [(0, 4.5)] +          # normalized_price (float)
        [(0, 1)]                        # commonness (binary)
    )
    bounds_torch = torch.tensor(item_bounds, dtype=dtype).T



    if a_or_b == 'a':
        all_item_indices = translate_indices(np.arange(10), 'a')
    else:
        all_item_indices = np.arange(100)
        
    all_possible_pairs = list(itertools.combinations(all_item_indices, 2))
    
    regret_by_order_per_user, regret_by_best_per_user = [], []
    kandalls_tau_per_user, regret_rho_per_user = [], []

    for user_idx, argsort in enumerate(rankings[:num_users, :]):
        if verbose:
            print(f"\nProcessing User {user_idx + 1}/{num_users}...")
        
        argsort = translate_indices(argsort, a_or_b)
        
        regret_by_order_list, regret_by_best_list = [], []
        kandalls_tau_list, regret_rho_list = [], []
        
        pairwise_comparisons = convert_rankings_to_pairwise(argsort)
        np.random.shuffle(pairwise_comparisons)
        
        # Prepare Initial Data: A tensor of (winner, loser) index pairs
        initial_comparison_indices = pairwise_comparisons[:n_initial]
        train_comp = torch.tensor(initial_comparison_indices, dtype=torch.long)
        
        compared_indices_set = {tuple(sorted(p)) for p in initial_comparison_indices}
        num_comparisons_to_run = len(pairwise_comparisons) - n_initial

        for i in range(num_comparisons_to_run):
            # 1. Fit the GP model on all features and the current history of comparisons
            try:
                model = fit_gp_preference_model_laplace(item_features_torch, train_comp, bounds_torch)
            except Exception as e:
                print(f"GP fitting failed at iteration {i+1} for user {user_idx+1}: {e}")
                continue

            # 2. Calculate Regret and other metrics
            with torch.no_grad():
                posterior = model.posterior(item_features_torch[argsort].unsqueeze(1))
                prediction_mean = posterior.mean.squeeze().cpu().numpy()

            ranking_prediction = rankdata(-prediction_mean, method='min')
            
            regret_by_order_list.append(np.sum(np.abs(np.arange(1, 11) - ranking_prediction)))
            regret_by_best_list.append(calculate_true_best_regret(prediction_mean, tie_mode=best_tie_mode))
            kendalls_tau, _ = kendalltau(ranking_prediction, np.arange(1, 11))
            kandalls_tau_list.append(kendalls_tau)
            regret_rho_list.append(regret_calculation(ranking_prediction, 3))

            # 3. Suggest a new pair by maximizing the acquisition function
            candidate_indices = [p for p in all_possible_pairs if tuple(sorted(p)) not in compared_indices_set]
            if not candidate_indices:
                if verbose:
                    print("All possible pairs have been compared.")
                break
                
            # Prepare all candidate pairs for acquisition function evaluation
            candidate_features_torch = torch.stack(
                [torch.stack((item_features_torch[p[0]], item_features_torch[p[1]])) for p in candidate_indices]
            )
            
            acq_func = AnalyticExpectedUtilityOfBestOption(pref_model=model)
            with torch.no_grad():
                acq_values = acq_func(candidate_features_torch)
            
            best_pair_local_idx = torch.argmax(acq_values).item()
            suggested_indices = tuple(sorted(candidate_indices[best_pair_local_idx]))

            if verbose:
                print(f"  Iteration {i+1}: Suggested pair {suggested_indices} with acq value {acq_values.max():.4f}")

            # 4. Find the ground truth and add the result back to the training data
            winner, loser = -1, -1
            for w, l in pairwise_comparisons:
                if (w, l) == suggested_indices or (l, w) == suggested_indices:
                    winner, loser = w, l 
                    break
            
            if winner == -1:
                raise ValueError(f"Suggested comparison {suggested_indices} not found in user's pairwise list.")

            # Append the new comparison *indices* for the next iteration's refit
            new_comp_indices = torch.tensor([[winner, loser]], dtype=torch.long)
            train_comp = torch.cat([train_comp, new_comp_indices], dim=0)
            compared_indices_set.add(suggested_indices)

        regret_by_order_per_user.append(regret_by_order_list)
        regret_by_best_per_user.append(regret_by_best_list)
        kandalls_tau_per_user.append(kandalls_tau_list)
        regret_rho_per_user.append(regret_rho_list)
    
    return regret_rho_per_user, kandalls_tau_per_user, regret_by_best_per_user


def _sushi_comparison_features(item_features, pairwise_index_pairs):
    """Convert winner/loser item-index pairs to tree comparison features."""
    pairwise_index_pairs = np.asarray(pairwise_index_pairs, dtype=int)
    return np.stack(
        [
            item_features[pairwise_index_pairs[:, 0]],
            item_features[pairwise_index_pairs[:, 1]],
        ],
        axis=1,
    ).astype(float)


def _sushi_pairwise_summary(tree, item_features, pairwise_index_pairs):
    """Return accuracy plus counts of correct, tied, and wrong sushi comparisons."""
    pairwise_index_pairs = np.asarray(pairwise_index_pairs, dtype=int)
    if len(pairwise_index_pairs) == 0:
        raise ValueError("pairwise_index_pairs must be non-empty.")

    correct = 0
    tied = 0
    for w_idx, l_idx in pairwise_index_pairs:
        u_w, _ = tree.predict_utility(item_features[w_idx])
        u_l, _ = tree.predict_utility(item_features[l_idx])
        if u_w > u_l:
            correct += 1
        elif u_w == u_l:
            tied += 1
    wrong = len(pairwise_index_pairs) - correct - tied
    accuracy = (correct + 0.5 * tied) / len(pairwise_index_pairs)
    return accuracy, correct, tied, wrong


def _sushi_gp_pairwise_summary(model, item_features, comparison_pairs):
    """Return GP pairwise accuracy plus correct, tied, and wrong counts."""
    if len(comparison_pairs) == 0:
        raise ValueError("comparison_pairs must be non-empty.")

    with torch.no_grad():
        posterior = model.posterior(item_features.unsqueeze(1))
        utilities = posterior.mean.reshape(-1)

    winners = comparison_pairs[:, 0]
    losers = comparison_pairs[:, 1]
    winner_utils = utilities[winners]
    loser_utils = utilities[losers]
    tied_mask = torch.isclose(winner_utils, loser_utils, atol=1e-12, rtol=0.0)
    correct_mask = winner_utils > loser_utils

    correct = int(correct_mask.sum().item())
    tied = int(tied_mask.sum().item())
    wrong = int(len(comparison_pairs) - correct - tied)
    accuracy = (correct + 0.5 * tied) / len(comparison_pairs)
    return accuracy, correct, tied, wrong

def sushi_tree_per_user(
    item_features_df,
    rankings,
    a_or_b,
    categorical_indices,
    num_users=50,
    test_frac=0.1,
    max_depth=15,
    min_samples_split=1,
    min_split_score=0,
    shuffle=True,
    random_state=None,
    verbose=True,
):
    """Fit one sushi tree per user and report train/test pairwise accuracy.

    This mirrors ``presidential_tree_per_user`` for the sushi ranking data.
    Each user's ranking is converted to pairwise winner/loser comparisons,
    optionally shuffled, split into fixed test and train sets, and fitted with
    a single ``BayesianPairwiseTree`` for that user.

    Returns a list of per-user result dicts with the fitted tree and train/test
    accuracy summaries.
    """

    bounds = [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)]
    item_features = item_features_df.to_numpy()
    rng = np.random.default_rng(random_state)

    per_user_results = []

    for user_idx, argsort in enumerate(rankings[:num_users, :]):
        translated_argsort = translate_indices(argsort, a_or_b)
        pairwise_comparisons = convert_rankings_to_pairwise(translated_argsort)

        if shuffle:
            pairwise_comparisons = pairwise_comparisons[
                rng.permutation(len(pairwise_comparisons))
            ]

        if len(pairwise_comparisons) < 2:
            if verbose:
                print(f"Skipping sushi user {user_idx}: fewer than 2 comparisons.")
            continue

        n_test = max(1, int(round(test_frac * len(pairwise_comparisons))))
        if len(pairwise_comparisons) <= n_test:
            if verbose:
                print(
                    f"Skipping sushi user {user_idx}: not enough comparisons for "
                    f"test_frac={test_frac}."
                )
            continue

        test_pairs = pairwise_comparisons[:n_test]
        train_pairs = pairwise_comparisons[n_test:]
        train_comparisons = _sushi_comparison_features(item_features, train_pairs)

        tree = BayesianPairwiseTree(
            min_samples_split=min_samples_split,
            max_depth=max_depth,
            min_split_score=min_split_score,
            bounds=bounds,
            categorical_feature_indices=categorical_indices,
        )
        tree.fit(train_comparisons, verbose=False)

        train_acc, train_correct, train_tied, train_wrong = _sushi_pairwise_summary(
            tree, item_features, train_pairs
        )
        test_acc, test_correct, test_tied, test_wrong = _sushi_pairwise_summary(
            tree, item_features, test_pairs
        )

        result = {
            "user": user_idx,
            "tree": tree,
            "n_train": len(train_pairs),
            "n_test": len(test_pairs),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "train_counts": {
                "correct": train_correct,
                "tied": train_tied,
                "wrong": train_wrong,
            },
            "test_counts": {
                "correct": test_correct,
                "tied": test_tied,
                "wrong": test_wrong,
            },
        }
        per_user_results.append(result)

        if verbose:
            print(
                f"Sushi user {user_idx}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(f"Users processed: {len(per_user_results)}")
        print(
            f"Mean train accuracy: {np.mean(train_accs):.2%} "
            f"(std: {np.std(train_accs):.2%})"
        )
        print(
            f"Mean test accuracy: {np.mean(test_accs):.2%} "
            f"(std: {np.std(test_accs):.2%})"
        )

    return per_user_results

def sushi_gp_per_user(
    item_features_df,
    rankings,
    a_or_b,
    num_users=50,
    test_frac=0.1,
    shuffle=True,
    random_state=None,
    verbose=True,
    dtype=torch.double,
):
    """Fit one sushi GP per user and report train/test pairwise accuracy."""

    bounds_torch = torch.tensor(
        [
            (0, 1),
            (0, 1),
            (0, 11),
            (0, 4),
            (0, 3),
            (0, 4.5),
            (0, 1),
        ],
        dtype=dtype,
    ).T
    item_features_torch = torch.from_numpy(item_features_df.to_numpy()).to(dtype)
    rng = np.random.default_rng(random_state)

    per_user_results = []

    for user_idx, argsort in enumerate(rankings[:num_users, :]):
        translated_argsort = translate_indices(argsort, a_or_b)
        pairwise_comparisons = convert_rankings_to_pairwise(translated_argsort)

        if shuffle:
            pairwise_comparisons = pairwise_comparisons[
                rng.permutation(len(pairwise_comparisons))
            ]

        if len(pairwise_comparisons) < 2:
            if verbose:
                print(f"Skipping sushi user {user_idx}: fewer than 2 comparisons.")
            continue

        n_test = max(1, int(round(test_frac * len(pairwise_comparisons))))
        if len(pairwise_comparisons) <= n_test:
            if verbose:
                print(
                    f"Skipping sushi user {user_idx}: not enough comparisons for "
                    f"test_frac={test_frac}."
                )
            continue

        train_pairs = pairwise_comparisons[n_test:]
        test_pairs = pairwise_comparisons[:n_test]
        train_comp = torch.tensor(train_pairs, dtype=torch.long)
        test_comp = torch.tensor(test_pairs, dtype=torch.long)

        try:
            model = fit_gp_preference_model_laplace(
                item_features_torch,
                train_comp,
                bounds_torch,
            )
        except Exception as exc:
            if verbose:
                print(f"Skipping sushi user {user_idx}: GP fitting failed ({exc}).")
            continue

        train_acc, train_correct, train_tied, train_wrong = _sushi_gp_pairwise_summary(
            model, item_features_torch, train_comp
        )
        test_acc, test_correct, test_tied, test_wrong = _sushi_gp_pairwise_summary(
            model, item_features_torch, test_comp
        )

        result = {
            "user": user_idx,
            "model": model,
            "n_train": len(train_pairs),
            "n_test": len(test_pairs),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "train_counts": {
                "correct": train_correct,
                "tied": train_tied,
                "wrong": train_wrong,
            },
            "test_counts": {
                "correct": test_correct,
                "tied": test_tied,
                "wrong": test_wrong,
            },
        }
        per_user_results.append(result)

        if verbose:
            print(
                f"Sushi user {user_idx}: "
                f"train_acc={train_acc:.2%} ({train_correct}/{len(train_pairs)} + {train_tied} ties), "
                f"test_acc={test_acc:.2%} ({test_correct}/{len(test_pairs)} + {test_tied} ties)"
            )

    if verbose and per_user_results:
        train_accs = [result["train_accuracy"] for result in per_user_results]
        test_accs = [result["test_accuracy"] for result in per_user_results]
        print(f"Users processed: {len(per_user_results)}")
        print(
            f"Mean train accuracy: {np.mean(train_accs):.2%} "
            f"(std: {np.std(train_accs):.2%})"
        )
        print(
            f"Mean test accuracy: {np.mean(test_accs):.2%} "
            f"(std: {np.std(test_accs):.2%})"
        )

    return per_user_results


def plot_sushi_user_tree(item_features_df, rankings, a_or_b, categorical_indices,
                         user_index=0, filename=None, max_depth=None, verbose=False):
    """Fit a BDT on a single sushi user's full ranking and plot the result.

    Args:
        item_features_df: DataFrame from read_item_features().
        rankings: integer array of shape (n_users, n_items) from the .order file.
        a_or_b: dataset variant ('a' or 'b').
        categorical_indices: list of categorical feature indices (e.g. [2]).
        user_index: row index into rankings to select the user.
        filename: path to save the figure (e.g. 'plots/sushi_user0_tree.pdf').
            If None the plot is shown interactively.
        max_depth: truncate the plot below this depth; full tree is still fit.
        verbose: print tree text during fitting.

    Returns:
        (tree, fig, ax)
    """
    from matplotlib import pyplot as plt

    bounds = [(0, 1), (0, 1), (0, 11), (0, 4), (0, 3), (0, 4.5), (0, 1)]
    item_features = item_features_df.to_numpy()
    feature_names = SUSHI_PLOT_FEATURE_NAMES

    argsort = rankings[user_index, :]
    argsort = translate_indices(argsort, a_or_b)
    print(f"User {user_index}  |  ranking: {argsort}")

    pairwise_index_pairs = convert_rankings_to_pairwise(argsort)
    comparisons = np.stack(
        [item_features[pairwise_index_pairs[:, 0]],
         item_features[pairwise_index_pairs[:, 1]]],
        axis=1,
    ).astype(float)

    tree = BayesianPairwiseTree(
        bounds=bounds,
        categorical_feature_indices=categorical_indices,
        min_split_score=0,
        min_samples_split=1,
        max_depth=3,
    )
    tree.fit(comparisons, verbose=verbose)

    print(f"Tree: {len(tree.leaf_nodes)} leaves, max depth {tree.get_max_depth()}")
    print(tree)

    fig, ax = tree.plot(
        feature_names=feature_names,
        binary_feature_indices=SUSHI_PLOT_BINARY_FEATURE_INDICES,
        category_decoders=SUSHI_PLOT_CATEGORY_DECODERS,
        max_depth=max_depth,
        # title=f"Sushi preference tree  —  user {user_index}  (N={len(comparisons)} comparisons)",
        show_counts=False,
        filename=filename,
    )
    plt.tight_layout()
    if filename is None:
        plt.show()
    return tree, fig, ax

def _sushi_gp_pairwise_summary(model, item_features, comparison_pairs):
    """Return GP pairwise accuracy plus correct, tied, and wrong counts."""
    if len(comparison_pairs) == 0:
        raise ValueError("comparison_pairs must be non-empty.")

    with torch.no_grad():
        posterior = model.posterior(item_features.unsqueeze(1))
        utilities = posterior.mean.reshape(-1)

    winners = comparison_pairs[:, 0]
    losers = comparison_pairs[:, 1]
    winner_utils = utilities[winners]
    loser_utils = utilities[losers]
    tied_mask = torch.isclose(winner_utils, loser_utils, atol=1e-12, rtol=0.0)
    correct_mask = winner_utils > loser_utils

    correct = int(correct_mask.sum().item())
    tied = int(tied_mask.sum().item())
    wrong = int(len(comparison_pairs) - correct - tied)
    accuracy = (correct + 0.5 * tied) / len(comparison_pairs)
    return accuracy, correct, tied, wrong





if __name__ == "__main__":
    np.random.seed(42)
    a_or_b = 'a'  # or 'b' depending on the dataset
    print('Using sushi dataset:', a_or_b)
    item_features_file = 'use_cases/sushi_application/sushi3.idata'
    order_file = f'use_cases/sushi_application/sushi3{a_or_b}.5000.10.order'
    item_features = read_item_features(item_features_file)
    rankings = np.genfromtxt(order_file, delimiter=' ', skip_header=1, dtype=int)
    rankings = np.delete(rankings, [0, 1], axis=1)
    user_features = read_user_features('use_cases/sushi_application/sushi3.udata')
    categorical_item_indices = [2]

    user_cat_cols = ['prefecture_id_youth', 'region_id_youth', 
                    'prefecture_id_current', 'region_id_current']
    # Find their indices in the final user dataframe and shift by n_item_features
    categorical_user_indices = [user_features.columns.get_loc(c) for c in user_cat_cols]


    test_regret_calculation()

    # --- Plot tree for a single user ---
    tree, fig, ax = plot_sushi_user_tree(
        item_features, rankings, a_or_b, categorical_item_indices,
        user_index=0,
        filename='plots/sushi_user0_tree.pdf',
    )

    # --- Run active learning simulations (no user features) to create Figure 3.---
    num_users = 5000
    n_initial = 4
    regret_rho_eubo, kt_eubo, correct_eubo, regret_best_eubo = sushi_pref_no_user(item_features, rankings, a_or_b, categorical_item_indices, acquisition_strategy='eubo', verbose=True, num_users=num_users, n_initial=n_initial)
    final_accs = [c[-1] for c in correct_eubo if c]
    print(f"Mean final test accuracy: {np.mean(final_accs):.2%}")
    regret_rho_gp, kt_gp, regret_best_gp = sushi_pref_gp(item_features, rankings, a_or_b, num_users=num_users, n_initial=n_initial)
    regret_rho_random, kt_random, correct_random, regret_best_random = sushi_pref_no_user(item_features, rankings, a_or_b, categorical_item_indices, acquisition_strategy='random', verbose=True, prioritize='none', num_users=num_users, n_initial=n_initial)
    plot_regret_side_by_side(
        regret_sets=[
            [regret_rho_eubo, regret_rho_gp, regret_rho_random],
            [regret_best_eubo, regret_best_gp, regret_best_random]
        ],
        labels=['DT (qEUBO)', 'GP (qEUBO)', 'DT (random)'],
        titles=['ρ-regret', 'Top-1 rank error'],
        start_iter=n_initial,
        filename='sushi_no_user_combined.pdf'
)

    # --- Run additional simulations to compare within-leaf prioritization vs no prioritization (Figure 7) ---
    num_users = 5000
    n_initial = 4
    regret_rho_within, kt_eubo, correct_within, regret_best_within = sushi_pref_no_user(item_features, rankings, a_or_b, categorical_item_indices, acquisition_strategy='eubo', verbose=True, num_users=num_users, n_initial=n_initial, prioritize='within')
    regret_rho_none, kt_none, correct_none, regret_best_none = sushi_pref_no_user(item_features, rankings, a_or_b, categorical_item_indices, acquisition_strategy='eubo', verbose=True, num_users=num_users, n_initial=n_initial, prioritize='none')
    plot_regret_side_by_side(
        regret_sets=[
            [regret_rho_within, regret_rho_none],
            [regret_best_within, regret_best_none]
        ],
        labels=['Within leaf prioritization', 'No prioritization'],
        titles=['ρ-regret', 'Top-1 rank error'],
        start_iter=n_initial,
        filename='sushi_no_user_leaf_priority.pdf'
    )
    
    # --- Regular preference learning comparison ---
    tree_results = sushi_tree_per_user(
        item_features,
        rankings,
        "a",
        categorical_item_indices,
        num_users=5000,
        test_frac=0.1,
        random_state=42,
    )
    mean_train = sum(r["train_accuracy"] for r in tree_results) / len(tree_results)
    mean_test = sum(r["test_accuracy"] for r in tree_results) / len(tree_results)
    print(f"Tree mean train accuracy: {mean_train:.2%}")
    print(f"Tree mean test accuracy: {mean_test:.2%}")
    gp_results = sushi_gp_per_user(
        item_features,
        rankings,
        "a",
        num_users=5000,
        test_frac=0.1,
        random_state=42,
    )
    mean_train_gp = sum(r["train_accuracy"] for r in gp_results) / len(gp_results)
    mean_test_gp = sum(r["test_accuracy"] for r in gp_results) / len(gp_results)
    print(f"GP mean train accuracy: {mean_train_gp:.2%}")
    print(f"GP mean test accuracy: {mean_test_gp:.2%}")
