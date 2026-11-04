from fractions import Fraction
import numpy as np
import pandas as pd
import itertools
from scipy.stats import rankdata, kendalltau

def sushi_user_loop(num_comparisons_to_run, tree_with_af, translated_argsort, pairwise_comparisons, compared_indices_set, all_possible_pairs, item_features_numpy, acquisition_strategy, prioritize, use_prior=True, mu_leafs=None, covariance=None, new_comp_weight=1, remove_reverse=True, verbose=True):
    regret_by_order_list = []
    regret_by_best_list = []
    kandalls_tau_list = []
    regret_rho_list = []
    all_possible_pairs = list(itertools.combinations(translated_argsort, 2))
    for _ in range(num_comparisons_to_run):
        # 1. Fit the model on its current, internal history
        if use_prior:
            collected_leaves = []
            tree_with_af._collect_leaves_recursive(collected_leaves)
            tree_with_af.fit_leafs(tree_with_af.comparison_history, collected_leaves, tree_with_af.sigma, tree_with_af.prior_std, prior={'mu': mu_leafs, 'cov': covariance}, verbose=False)
            pass
        else:
            tree_with_af.fit(tree_with_af.comparison_history, verbose=False)

        # Regret by order calculation
        prediction, _ = tree_with_af.predict_utility(item_features_numpy[translated_argsort])
        ranking_prediction = rankdata(-prediction, method='min')
        regret_by_order = np.sum(np.abs(np.arange(1, 11) - ranking_prediction))
        regret_by_order_list.append(regret_by_order)

        # Regret by best calculation
        regret_by_best = ranking_prediction[0] - 1
        regret_by_best_list.append(regret_by_best)

        # Kendalls tau
        kendalls_tau, _ = kendalltau(ranking_prediction, np.arange(1, 11))
        kandalls_tau_list.append(kendalls_tau)

        regret_rho = regret_calculation(ranking_prediction, 3)
        regret_rho_list.append(regret_rho)

        # 2. Suggest a new pair
        candidate_indices = [p for p in all_possible_pairs if p not in compared_indices_set and p[::-1] not in compared_indices_set]
        if not candidate_indices:
            print("All possible pairs have been compared.")
            break
            
        candidate_features = [(item_features_numpy[p[0]], item_features_numpy[p[1]]) for p in candidate_indices]
        suggested_pair_features = tree_with_af.suggest(strategy=acquisition_strategy, candidate_pairs=candidate_features, verbose=verbose, prioritize=prioritize)
        
        if suggested_pair_features is None:
            print("Warning: Suggest method returned no pair. Stopping.")
            break

        idx1 = np.where((item_features_numpy == suggested_pair_features[0]).all(axis=1))[0][0]
        idx2 = np.where((item_features_numpy == suggested_pair_features[1]).all(axis=1))[0][0]
        suggested_indices = tuple(sorted((int(idx1), int(idx2))))
        print(f"Suggested pair: {suggested_indices}") if verbose else None

        # 3. Find the ground truth and add the result back to the wrapper
        if np.any(np.all(pairwise_comparisons == [suggested_indices[0], suggested_indices[1]], axis=1)):
            new_comp_features = np.vstack((item_features_numpy[suggested_indices[0]], item_features_numpy[suggested_indices[1]]))[np.newaxis]
        elif np.any(np.all(pairwise_comparisons == [suggested_indices[1], suggested_indices[0]], axis=1)):
            new_comp_features = np.vstack((item_features_numpy[suggested_indices[1]], item_features_numpy[suggested_indices[0]]))[np.newaxis]
        else:
            raise ValueError(f"Suggested comparison {suggested_indices} not in the original pairwise list.")
        for _ in range(new_comp_weight):
            tree_with_af.add_comparison(new_comp_features)
        if remove_reverse:
            tree_with_af.comparison_history = tree_with_af.comparison_history[~np.all(np.all(tree_with_af.comparison_history == new_comp_features[:, [1, 0], :] , axis=2), axis=1)]
        compared_indices_set.add(suggested_indices)
    return regret_by_order_list, regret_by_best_list, kandalls_tau_list, regret_rho_list

def read_item_features(item_features_file):
    col_names = ['item_id', 'name', 'style', 'major_group', 'minor_group', 'oiliness', 'frequently_eat', 'normalized_price', 'commonness']
    item_features = pd.read_csv(item_features_file, delimiter='\t', names=col_names)
    item_features = item_features.drop(columns=['item_id', 'name'])
    return item_features

def read_user_features(user_features_file):
    col_names = ['user_id', 'gender', 'age_group', 'questionnaire_time', 'prefecture_id_youth', 'region_id_youth', 'ew_id_youth',  'prefecture_id_current', 'region_id_current', 'ew_id_current', 'youth_current_equal']
    user_features = pd.read_csv(user_features_file, delimiter='\t', names=col_names)
    user_features = user_features.drop(columns=['user_id', 'questionnaire_time'])
    return user_features

def convert_rankings_to_pairwise(ranked_items) -> np.ndarray:
    preferences = []
    num_items = len(ranked_items)

    # Iterate through each item in the list
    for i in range(num_items):
        # The current item is preferred over all subsequent items
        preferred_item = ranked_items[i]

        # Iterate through all the items that come after the current item
        for j in range(i + 1, num_items):
            less_preferred_item = ranked_items[j]
            # Add the preference pair to the list
            preferences.append((preferred_item, less_preferred_item))

    return np.array(preferences)

def translate_indices(indices:list, dataset_a_or_b:str):
    a_to_b_dict = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 7, 7: 8, 8: 26, 9: 29}
    if dataset_a_or_b == 'a':
        max_key = max(a_to_b_dict.keys())
        lookup_array = np.zeros(max_key + 1, dtype=int)
        for k, v in a_to_b_dict.items():
            lookup_array[k] = v
        indices = lookup_array[indices]
    return indices

def regret_calculation(predicted_ranking, n_top):
    # Assumes the ranking we want is [1,2,3...8,9,10]
    penalties = np.array([Fraction(n , (n_top)) for n in range(n_top, 0, -1)] + [Fraction(n, (10-n_top)) for n in range(1, 10-n_top+1)])
    top_lst = list(predicted_ranking[:n_top])
    regret_lst = []
    i = 0
    bottom_lst = list(predicted_ranking[n_top:])
    for i in range(1, n_top+1):
        regret_lst.append(penalties[i-1] * bottom_lst.count(i))
    for i in range(n_top + 1, 11):
        regret_lst.append(penalties[i-1] * top_lst.count(i))
    regret_per_user = np.sum(regret_lst)
    return float(regret_per_user)


def build_pairwise_lookup(pairwise_comparisons):
    return {tuple(sorted((int(w), int(l)))): (int(w), int(l)) for w, l in pairwise_comparisons}


def select_initial_pairwise_comparisons(pairwise_comparisons, item_indices, n_initial, strategy='coverage'):
    if n_initial <= 0:
        return np.empty((0, 2), dtype=int)
    lookup = build_pairwise_lookup(pairwise_comparisons)
    unordered_pairs = list(lookup)
    n_initial = min(n_initial, len(unordered_pairs))
    if strategy == 'random':
        return np.array([lookup[unordered_pairs[i]] for i in np.random.permutation(len(unordered_pairs))[:n_initial]], dtype=int)
    if strategy != 'coverage':
        raise ValueError("strategy must be one of {'random', 'coverage'}")
    item_counts = {int(idx): 0 for idx in np.asarray(item_indices).tolist()}
    remaining_pairs, selected_pairs = unordered_pairs.copy(), []
    while remaining_pairs and len(selected_pairs) < n_initial:
        coverage_scores = np.array([int(item_counts[p[0]] == 0) + int(item_counts[p[1]] == 0) for p in remaining_pairs])
        candidate_pairs = [p for p, score in zip(remaining_pairs, coverage_scores) if score == coverage_scores.max()]
        min_count_sum = min(item_counts[p[0]] + item_counts[p[1]] for p in candidate_pairs)
        chosen_pair = [p for p in candidate_pairs if item_counts[p[0]] + item_counts[p[1]] == min_count_sum][np.random.randint(sum(item_counts[p[0]] + item_counts[p[1]] == min_count_sum for p in candidate_pairs))]
        selected_pairs.append(lookup[chosen_pair])
        item_counts[chosen_pair[0]] += 1
        item_counts[chosen_pair[1]] += 1
        remaining_pairs.remove(chosen_pair)
    return np.array(selected_pairs, dtype=int)


def calculate_true_best_regret(prediction, true_best_idx=0, tie_mode='competition', atol=1e-12):
    prediction = np.asarray(prediction).reshape(-1)
    true_best_score = prediction[true_best_idx]
    strictly_better = np.sum(prediction > true_best_score + atol)
    tied_with_best = np.sum(np.isclose(prediction, true_best_score, atol=atol, rtol=0.0))
    if tie_mode == 'weak':
        return int(strictly_better)
    if tie_mode == 'competition':
        return int(strictly_better)
    if tie_mode == 'strict':
        return int(strictly_better + tied_with_best - 1)
    raise ValueError("tie_mode must be one of {'weak', 'competition', 'strict'}")
