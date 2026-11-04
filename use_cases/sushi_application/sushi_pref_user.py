from collections import defaultdict
import numpy as np
import pandas as pd
from typing import Any, Dict, Optional, Tuple, Callable, List
import itertools
from PC_BDT import BayesianPairwiseTree
from bayesian_optimization_loop import OptimizationLoopWrapper
from use_cases.sushi_application.sushi_utils import convert_rankings_to_pairwise, read_item_features, read_user_features, sushi_user_loop, translate_indices

class UserTree:
    def __init__(self,
        leaf_model_cls: Callable[..., Any],                 # BayesianPairwiseTree
        leaf_model_kwargs: Optional[Dict[str, Any]] = None,
        item_features: Optional[np.ndarray] = None,
        categorical_user_feature_indices: Optional[List[int]] = [],
        max_depth: int = 20,
        min_samples_split: int = 5,
        min_split_score: int = 0,

    ):
        self.leaf_model_cls = leaf_model_cls
        self.leaf_model_kwargs = leaf_model_kwargs or {}
        self.item_features = item_features
        self.categorical_user_feature_indices = categorical_user_feature_indices
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_split_score = min_split_score
        self.split_feature_idx = None
        self.split_value = None
        self.split_set = None 
        self.leaf_id = None 
        self.is_leaf = False
        self.n_item_features = None  # will be set during fit

        self.sub_tree = None 
        self._node_comparisons = None

    def _calculate_user_consistency_score(self, user_comparisons, feature_idx, split):
        left_arr = np.vstack([comp for user_comp in user_comparisons.values()
                            if user_comp['features'][feature_idx] <= split
                            for comp in user_comp['comparisons']])

        right_arr = np.vstack([comp for user_comp in user_comparisons.values()
                            if user_comp['features'][feature_idx] > split
                            for comp in user_comp['comparisons']])
        return self._calculate_score(left_arr, right_arr)

    # def __getattr__(self, name: str):
    #     return getattr(self._sub_tree, name)

    def _calculate_user_consistency_score_categorical(self, user_comparisons, feature_idx, left_set):
        left_arr = np.vstack([comp for user_comp in user_comparisons.values()
                    if user_comp['features'][feature_idx] in left_set
                    for comp in user_comp['comparisons']])

        right_arr = np.vstack([comp for user_comp in user_comparisons.values()
                            if user_comp['features'][feature_idx] not in left_set
                            for comp in user_comp['comparisons']])
        return self._calculate_score(left_arr, right_arr)

    @staticmethod
    def _calculate_score(left_arr, right_arr):
        unique_comps = np.unique(np.sort(np.unique(np.vstack((left_arr,right_arr)), axis=0), axis=1), axis=0)
        score = 0
        for comp in unique_comps:
            score += abs(np.sum((left_arr == comp).all(axis=1)) - np.sum((left_arr == comp[::-1]).all(axis=1)))
            score += abs(np.sum((right_arr == comp).all(axis=1)) - np.sum((right_arr == comp[::-1]).all(axis=1)))

        return score


    @staticmethod
    def _get_categorical_partitions(categories, max_subset_size=np.inf):
        """Generator for all unique binary partitions of a set of categories,
        but limit subset size to max 4."""
        n = len(categories)
        max_size = min(max_subset_size, n // 2)
        for i in range(1, max_size + 1):
            for subset in itertools.combinations(categories, i):
                yield set(subset)

    def fit_structure(self, user_comparisons, depth=0, verbose=True):
        n_users = 0 if user_comparisons is None else len(user_comparisons)
        if not user_comparisons: # Handle empty dict
            self._set_leaf(user_comparisons)
            return
            
        self.n_features = len(user_comparisons[next(iter(user_comparisons))]['features'])
        if depth >= self.max_depth or n_users < self.min_samples_split:
            reason = []
            if depth >= self.max_depth: reason.append("Max depth")
            if n_users < self.min_samples_split: reason.append(f"N_users < min_split ({n_users}<{self.min_samples_split})")
            self._set_leaf(user_comparisons)
            if verbose: print(f"{'  ' * depth} -> Leaf ({', '.join(reason)})")
            return

        best_gain = -1.0
        best_split = None
        best_feature_idx = None
        
        all_features = np.array([comp['features'] for comp in user_comparisons.values()])
        
        for feature_idx in range(self.n_features):
            unique_values = np.unique(all_features[:, feature_idx])
            if len(unique_values) < 2:
                continue

            is_categorical = feature_idx in self.categorical_user_feature_indices
            potential_splits = []
            if is_categorical:
                # Note: This can be very slow for >12 categories
                if len(unique_values) > 12:
                    potential_splits = list(self._get_categorical_partitions(unique_values, max_subset_size=2))
                else:
                    potential_splits = list(self._get_categorical_partitions(unique_values))
            else:
                sorted_unique_values = np.sort(unique_values)
                potential_splits = (sorted_unique_values[:-1] + sorted_unique_values[1:]) / 2.0
            
            for split in potential_splits:
                left_size = 0
                right_size = 0
                if is_categorical:
                    for user_comp in user_comparisons.values():
                        if user_comp['features'][feature_idx] in split:
                            left_size += 1
                        else:
                            right_size += 1
                else: # Numerical
                    for user_comp in user_comparisons.values():
                        if user_comp['features'][feature_idx] <= split:
                            left_size += 1
                        else:
                            right_size += 1

                if left_size < self.min_samples_split or right_size < self.min_samples_split:
                    continue 

                if is_categorical:
                    current_gain = self._calculate_user_consistency_score_categorical(user_comparisons, feature_idx, split)
                else:
                    current_gain = self._calculate_user_consistency_score(user_comparisons, feature_idx, split)

                if current_gain > best_gain:
                    best_gain = current_gain
                    best_split = split
                    best_feature_idx = feature_idx

        if best_feature_idx is not None and best_gain >= self.min_split_score:
            self.split_feature_idx = best_feature_idx
            
            is_categorical_split = self.split_feature_idx in self.categorical_user_feature_indices
            if is_categorical_split:
                self.split_set = best_split
                split_info = f"in {str(self.split_set)[:50]}"
                left_comparisons = {k: v for k, v in user_comparisons.items() if v['features'][best_feature_idx] in best_split}
                right_comparisons = {k: v for k, v in user_comparisons.items() if v['features'][best_feature_idx] not in best_split}
            else:
                self.split_value = best_split
                split_info = f"at {self.split_value:.3f}"
                left_comparisons = {k: v for k, v in user_comparisons.items() if v['features'][best_feature_idx] <= best_split}
                right_comparisons = {k: v for k, v in user_comparisons.items() if v['features'][best_feature_idx] > best_split}

            if verbose:
                print(f"{'  ' * depth}Split on Feat {best_feature_idx} {split_info} (Gain={best_gain:.2f}) -> L:{len(left_comparisons)}, R:{len(right_comparisons)}")

            common_params = {
            'leaf_model_cls': self.leaf_model_cls, 'min_samples_split': self.min_samples_split,
            'max_depth': self.max_depth, 'min_split_score': self.min_split_score, 
            'categorical_user_feature_indices': self.categorical_user_feature_indices,
            'item_features': self.item_features,
            }
            
            self.left = UserTree(**common_params)
            self.left.fit_structure(left_comparisons, depth + 1, verbose=verbose)
            
            self.right = UserTree(**common_params)
            self.right.fit_structure(right_comparisons, depth + 1, verbose=verbose)
            return

        else: # No valid split was found that improved the score
            reason = f"Best valid gain {best_gain:.2f} < min_score {self.min_split_score}" if best_feature_idx is not None else "No valid split found"
            self._set_leaf(user_comparisons)
            if verbose: print(f"{'  ' * depth} -> Leaf ({reason})")

    def _set_leaf(self, comparisons):
        self.is_leaf = True
        self.prediction = None  # Prediction set later by optimization
        self._node_comparisons = comparisons  # Keep track of comparisons reaching the leaf
        self.split_feature_idx = None
        self.split_value = None

    def _collect_leaves_recursive(self, leaf_list):
        if self.is_leaf:
            leaf_list.append(self)
        else:
            if self.left: self.left._collect_leaves_recursive(leaf_list)
            if self.right: self.right._collect_leaves_recursive(leaf_list)

    def _user_to_item_comparisons(self, user_comparisons):
        keys = sorted(user_comparisons)
        item_comparisons = []
        for k in keys:
            c = np.asarray(user_comparisons[k]['comparisons'])
            if c.ndim == 1:          # handle single pair [i, j]
                c = c[None, :]
            item_comparisons.append(c)
        return self.item_features[np.vstack(item_comparisons).astype(int)]

    def fit_leafs(self, collected_leaves):
        print("\n--- Fitting Leaf Models ---") 
        for i, leaf in enumerate(collected_leaves):
            leaf.leaf_id = i # Assign an ID for easy tracking
            if leaf._node_comparisons and len(leaf._node_comparisons) > 0:
                item_comparisons = self._user_to_item_comparisons(leaf._node_comparisons)
                
                num_comps = item_comparisons.shape[0]
                print(f"Leaf ID {leaf.leaf_id}: Found {len(leaf._node_comparisons)} users with a total of {num_comps} item comparisons.")

                if num_comps > 0:
                    leaf.sub_tree = self.leaf_model_cls(**self.leaf_model_kwargs)
                    leaf.sub_tree.fit(item_comparisons)
                else:
                    print(f"  -> WARNING: Leaf ID {leaf.leaf_id} has no item comparisons. It will predict the prior.")
            else:
                print(f"Leaf ID {leaf.leaf_id}: No users assigned to this leaf.")
        print("---------------------------\n")


    def fit(self, user_comparisons):
        self.fit_structure(user_comparisons)
        collected_leaves = []
        self._collect_leaves_recursive(collected_leaves)
        self.fit_leafs(collected_leaves)

    def predict_utility(self, x):
        """
        Predicts utility and std. Handles simple leaves and leaves that delegate
        to a sub-tree. Works for 1D, 2D, and 3D+ inputs.
        """
        x = np.asarray(x)
        original_shape = x.shape

        if x.ndim == 1:
            was_scalar = True
            x_reshaped = x.reshape(1, -1)
        else:
            was_scalar = False
            n_features = original_shape[-1]
            x_reshaped = x.reshape(-1, n_features)

        n_samples = x_reshaped.shape[0]
        predictions = np.full(n_samples, np.nan)
        stds = np.full(n_samples, np.nan)

        for i, x_single in enumerate(x_reshaped):
            leaf = self.get_leaf_node(x_single)

            if leaf is None:
                continue 
            if hasattr(leaf, 'sub_tree') and leaf.sub_tree is not None:

                sub_tree_features = x_single[-leaf.item_features.shape[1]:]
                
                pred, std = leaf.sub_tree.predict_utility(sub_tree_features)
                if pred == 0.0:
                    # `i` is the flattened index. You might want to get the original multi-dim index
                    # For a 3D input, original_idx = np.unravel_index(i, original_shape[:-1])
                    print(f"DEBUG: Prediction is ZERO for sample index {i}.")
                    print(f"  -> Handled by Leaf ID: {getattr(leaf, 'leaf_id', 'Unknown')}")
                    print(f"  -> Item Features causing this: {sub_tree_features}")
                    # Optional: Check if the features are all zero
                    if np.all(sub_tree_features == 0):
                        print("  -> WARNING: Item features are all zero!")
                predictions[i] = pred
                stds[i] = std
                
            elif leaf.is_leaf and leaf.prediction is not None:
                predictions[i] = leaf.prediction
                stds[i] = leaf.std

        if was_scalar:
            return predictions[0], stds[0]
        else:
            output_shape = original_shape[:-1]
            return predictions.reshape(output_shape), stds.reshape(output_shape)

    def get_leaf_node(self, x):
        """Find the leaf node, handling both numerical and categorical splits."""
        x = np.asarray(x)
        if self.is_leaf:
            return self 
        feature_value = x[self.split_feature_idx]

        if self.split_set is not None:
            # --- Categorical branch ---
            if feature_value in self.split_set:
                return self.left.get_leaf_node(x) if self.left else None
            else:
                return self.right.get_leaf_node(x) if self.right else None
        elif self.split_value is not None:
            # --- Numerical branch ---
            if feature_value < self.split_value:
                return self.left.get_leaf_node(x) if self.left else None
            else:
                return self.right.get_leaf_node(x) if self.right else None
        else:
            # Safety check
            print("Warning: Internal node encountered without split information.")
            return None
        
    def reset_tree(self):
        """Resets the tree structure to an empty state."""
        self.is_leaf = False
        self.split_feature_idx = None
        self.split_value = None
        self.split_set = None
        self.left = None
        self.right = None
        self.prediction = None
        self.std = None
        self._node_comparisons = None
        self.leaf_id = None

    
    def __str__(self, depth=0):
        """String representation for printing the tree."""
        indent = "  " * depth
        if self.is_leaf:
            N = 0
            if hasattr(self, '_node_comparisons') and self._node_comparisons is not None:
                N = len(self._node_comparisons)
            pred_val = f"{self.prediction:.3f}" if self.prediction is not None else "None (opt. pending)"
            leafid_val = f"{self.leaf_id}" if self.leaf_id is not None else "None"
            return indent + f"Leaf ID {leafid_val}: Predict={pred_val} (N_comp={N})\n"
        
        elif self.split_feature_idx is not None:
            feat_idx_str = f"{self.split_feature_idx}"
            
            # Check if it was a categorical split
            if self.split_set is not None:
                split_info = f"in {str(self.split_set)[:70]}" 
            # Otherwise, it must be a numerical split
            elif self.split_value is not None:
                split_info = f"at {self.split_value:.3f}"
            else:
                split_info = "ERROR: No split value or set found"
                
            s = indent + f"Node: Split on Feat {feat_idx_str} {split_info}\n"
            
            s += self.left.__str__(depth + 1) if self.left else indent + "  Left: None\n"
            s += self.right.__str__(depth + 1) if self.right else indent + "  Right: None\n"
            return s
        else:
            return indent + "Root node (not a leaf, but no split info)\n"

  


def sushi_pref_user(item_features, user_features, a_or_b, rankings, categorical_item_feature_indices, categorical_user_feature_indices, num_users=50, acquisition_strategy='eubo', user_tree_depth=5, item_min_samples_split=1, user_min_samples_split=2, verbose=True, n_initial=10, save_file=None):
    n_item_features = item_features.shape[1]
    n_user_features = user_features.shape[1]
    total_features = n_item_features + n_user_features
    epsilon = 1e-9
    item_features_numpy = item_features.to_numpy()
    # [style(0-1), oiliness(0-4), freq_eat(0-3), price(float), common(0-1), one-hot-minor-group(0-1)]
    num_minor_groups = item_features['minor_group'].nunique()
    
    item_bounds = (
        [(0, 1)] +                      # style (binary)
        [(0, 1)] +                      # major_group (binary)
        [(0, num_minor_groups - 1)] +   # minor_group_encoded (integer, 0 to N-1)
        [(0, 4)] +                      # oiliness (0-4)
        [(0, 3)] +                      # frequently_eat (0-3)
        [(0, 4.5 + epsilon)] +          # normalized_price (float)
        [(0, 1)]                        # commonness (binary)
    )
    assert len(item_bounds) == n_item_features, f"Item bounds length mismatch!"

    # Similar correction for user bounds
    user_bounds = (
        [(0, 1)] +                      # gender (0,1)
        [(0, 5)] +                      # age group (0,5)
        # [(0, 1500 + epsilon)] +         # questionnaire_time (float)
        [(0, 1)] * (n_user_features - 3) # All other user features are one-hot (0,1)
    )
    bounds = item_bounds + user_bounds

    if a_or_b == 'a':
        all_item_indices = translate_indices(np.arange(10), 'a')
    elif a_or_b == 'b':
        all_item_indices = np.arange(100)
    all_possible_pairs = list(itertools.combinations(all_item_indices, 2))
    regret_by_order_per_user = []
    regret_by_best_per_user = []
    regret_rho_per_user = []
    kandalls_tau_per_user = []
    # base_tree = BayesianPairwiseTree(bounds=bounds, categorical_feature_indices=all_categorical_indices, min_samples_split=1, min_split_score=0, max_depth=20)
    user_tree = UserTree(BayesianPairwiseTree, 
                        leaf_model_kwargs={'min_samples_split': item_min_samples_split, 
                                        'min_split_score': 0,
                                        'max_depth': user_tree_depth,
                                        'categorical_feature_indices': categorical_item_feature_indices}, 
                    min_samples_split=user_min_samples_split,
                    categorical_user_feature_indices=categorical_user_feature_indices, 
                    item_features=item_features_numpy,
                    )
    
    user_comparisons = defaultdict(dict)

    # tree_with_af = AcquisitionFunctionWrapper(tree=base_tree)
    for i, argsort in enumerate(rankings[:num_users, :]):
        user_id = i 
        # user_feature_vector = user_features.to_numpy()[user_id, :]

            

        user_vector = user_features.iloc[user_id, :].values
        translated_argsort = translate_indices(argsort, a_or_b)
        pairwise_comparisons = convert_rankings_to_pairwise(translated_argsort)
        # np.random.shuffle(pairwise_comparisons)
        

        # Initialize lists to store regret for the current user.
        regret_by_order_list = []
        regret_by_best_list = []
        regret_rho_list = []
        kandalls_tau_list = []
        
        
        leaf = user_tree.get_leaf_node(np.concatenate((user_vector, np.zeros(item_features.shape[1]))))
        item_tree = BayesianPairwiseTree(bounds=bounds, categorical_feature_indices=categorical_item_feature_indices, min_samples_split=1, min_split_score=0, max_depth=user_tree_depth)
        tree_with_af = OptimizationLoopWrapper(tree=item_tree, utility_func=None, noise_level=None, n_comparisons_initial=None)
        if leaf is None:
            initial_comparisons = []
            initial_indices = pairwise_comparisons[:n_initial]
            for pair in initial_indices:
                feature1 = item_features_numpy[pair[0]]
                feature2 = item_features_numpy[pair[1]]
                initial_comparisons.append(np.array([feature1, feature2]))
            tree_with_af.add_comparison(np.array(initial_comparisons))
            compared_indices_set = {tuple(sorted(p)) for p in initial_indices}
            n_initial_current = n_initial
            use_prior = False
            mu_leafs = []
            covariance = []
        else:
            tree_with_af.fit(leaf._user_to_item_comparisons(leaf._node_comparisons))
            mu_leafs = tree_with_af.mu_leafs
            # covariance = tree_with_af.cov_non_conditioned
            # use very uncertain diagonal instead
            covariance = np.eye(len(mu_leafs)) * tree_with_af.prior_std**2
            compared_indices_set = set()
            n_initial_current = 0
            use_prior = True
        

        # Loop to acquire new data points until regret is zero or all pairs are compared.
        num_comparisons_to_run = len(pairwise_comparisons) - n_initial_current
        regret_by_order_list, regret_by_best_list, kandalls_tau_list, regret_rho_list = sushi_user_loop(num_comparisons_to_run, tree_with_af, translated_argsort, pairwise_comparisons, compared_indices_set, all_possible_pairs, item_features_numpy, acquisition_strategy, 'within', use_prior, mu_leafs, covariance, verbose=False)
        
        user_comparisons[user_id]['comparisons'] = pairwise_comparisons
        user_comparisons[user_id]['features'] = user_vector
        if i % 50 == 0:
            # user_tree.reset_tree()
            user_tree.fit_structure(user_comparisons)

        regret_by_order_per_user.append(regret_by_order_list)
        regret_by_best_per_user.append(regret_by_best_list)
        kandalls_tau_per_user.append(kandalls_tau_list)
        regret_rho_per_user.append(regret_rho_list)
        if save_file is not None:
            pd.DataFrame(np.array(regret_rho_per_user[1:])).to_csv(save_file, header=False, index=False)

    return regret_rho_per_user

if __name__ == "__main__":
    np.random.seed(42)
    a_or_b = 'a'  # or 'b' depending on the dataset
    print('Using sushi dataset:', a_or_b)
    item_features_file = 'sushi_application/sushi3.idata'
    order_file = f'sushi_application/sushi3{a_or_b}.5000.10.order'
    item_features = read_item_features(item_features_file)
    rankings = np.genfromtxt(order_file, delimiter=' ', skip_header=1, dtype=int)
    rankings = np.delete(rankings, [0, 1], axis=1)
    user_features = read_user_features('sushi_application/sushi3.udata')
    categorical_item_indices = [2]

    user_cat_cols = ['prefecture_id_youth', 'region_id_youth', 
                    'prefecture_id_current', 'region_id_current']
    # Find their indices in the final user dataframe and shift by n_item_features
    categorical_user_indices = [user_features.columns.get_loc(c) for c in user_cat_cols]
    regret_rho_per_user = sushi_pref_user(item_features, user_features, a_or_b, rankings, categorical_item_indices, categorical_user_indices, num_users=900, user_tree_depth=10, user_min_samples_split=4, item_min_samples_split=0, save_file=f'sushi_application/results/sushi_pref_user_{a_or_b}.csv')

    a_or_b = 'b' 
    print('Using sushi dataset:', a_or_b)
    order_file = f'sushi_application/sushi3{a_or_b}.5000.10.order'
    regret_rho_per_user = sushi_pref_user(item_features, user_features, a_or_b, rankings, categorical_item_indices, categorical_user_indices, num_users=900, user_tree_depth=10, user_min_samples_split=4, item_min_samples_split=0, save_file=f'sushi_application/results/sushi_pref_user_{a_or_b}.csv')
