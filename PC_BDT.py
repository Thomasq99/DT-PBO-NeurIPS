import numpy as np
from scipy import stats, optimize, special
from scipy.linalg import qr, inv, eigvalsh
import time
import itertools


class BayesianPairwiseTree:
    def __init__(self, noise_prior_ratio=.1, min_samples_split=1, max_depth=50,
                 min_split_score=1, bounds=None, partition_on_winner=False, categorical_feature_indices=None,
                 max_categories_for_split=12, allow_uneven_splits=True, likelihood='probit'):
        # we use std instead of variance but ratio is defined on variance so
        self.noise_prior_ratio = noise_prior_ratio
        self.sigma = 1 # when likelihood is probit, this is the standard deviation of the noise in the latent utility space. When likelihood is logistic, this is the scale parameter of the logistic distribution.
        self.prior_std = 1 / np.sqrt(noise_prior_ratio)  # Prior standard deviation for leaf optimization
        self.min_samples_split = min_samples_split  # Min comparisons needed *in the node* to consider splitting
        self.max_depth = max_depth
        self.min_split_score = min_split_score  # Minimum score for a split to be considered valid
        self.bounds = bounds
        self.partition_on_winner = partition_on_winner
        self.allow_uneven_splits = allow_uneven_splits
        self.max_categories_for_split = max_categories_for_split
        self.likelihood = likelihood
        self.split_feature_idx = None
        self.split_value = None
        self.split_set = None
        self.n_item_features = None  # will be set during fit
        self.covariance_matrix = None  # Covariance matrix of leaf predictions after optimization
        self.categorical_feature_indices = categorical_feature_indices if categorical_feature_indices else []
        self.left = None
        self.right = None
        self.prediction = None  # This will hold the mean of the optimized utility value for the leaf
        self.std = None  # This will hold the standard deviation of the optimized utility value
        self.is_leaf = True
        self._node_comparisons = None  # Store (winner_x, loser_x) pairs reaching this node
        self.leaf_id = None  # Unique ID assigned before optimization
        self.n_features = None  # will be set during fit
        self.leaf_nodes = []

    def _get_unique_feature_values_in_node(self, comparisons, feature_idx):
        """Gets unique values for a specific feature involved in comparisons at this node."""
        if comparisons is None or comparisons.shape[0] == 0:
            return np.array([])
        # comparisons shape: (N_comp, 2, N_features)
        # Extract feature values from both winner (:, 0, :) and loser (:, 1, :)
        feature_values = comparisons[:, :, feature_idx].flatten()
        return np.unique(feature_values)

    def _find_best_item_feature_score(self, comparisons_subset):
        """
        Helper function to find the best possible score within a subset of
        data, looking ONLY at item features (both numerical and categorical).
        """
        if comparisons_subset is None or len(comparisons_subset) == 0:
            return 0

        best_score_in_subset = 0
        # Loop over ITEM features only
        for item_feature_idx in range(self.n_item_features):
            unique_vals = self._get_unique_feature_values_in_node(comparisons_subset, item_feature_idx)
            if len(unique_vals) < 2:
                continue

            # Check if this item feature is categorical
            if item_feature_idx in self.categorical_feature_indices:
                if len(unique_vals) > self.max_categories_for_split:
                    continue  # Skip if too many categories for performance

                for left_set in self._get_categorical_partitions(unique_vals):
                    score = self._calculate_consistency_score_categorical(comparisons_subset, item_feature_idx,
                                                                          left_set)
                    if score > best_score_in_subset:
                        best_score_in_subset = score
            else:
                # Numerical item feature
                sorted_unique_vals = np.sort(unique_vals)
                potential_splits = (sorted_unique_vals[:-1] + sorted_unique_vals[1:]) / 2.0

                for split_val in potential_splits:
                    score = self._calculate_consistency_score(comparisons_subset, item_feature_idx, split_val)
                    if score > best_score_in_subset:
                        best_score_in_subset = score

        return best_score_in_subset

    def _find_best_categorical_split_heuristic(self, comparisons, feature_idx):
        """
        Finds the best categorical split using a fast heuristic for high-cardinality features.
        It orders categories by a proxy utility and checks splits along that order.
        Returns the best set and its score.
        """
        unique_values = self._get_unique_feature_values_in_node(comparisons, feature_idx)

        # 1. Calculate a proxy utility score for each category
        scores = {val: 0 for val in unique_values}
        for winner, loser in comparisons:
            winner_cat = winner[feature_idx]
            loser_cat = loser[feature_idx]
            scores[winner_cat] += 1
            scores[loser_cat] -= 1

        # 2. Sort the categories based on their scores
        sorted_categories = sorted(unique_values, key=lambda val: scores[val])

        best_score = -1
        best_left_set = None

        # 3. Iterate through the N-1 possible splits along the sorted order
        for i in range(1, len(sorted_categories)):
            # Create a potential split by taking the first i categories
            left_set = set(sorted_categories[:i])

            # Calculate the score for this single partition
            current_score = self._calculate_consistency_score_categorical(comparisons, feature_idx, left_set)

            if current_score > best_score:
                best_score = current_score
                best_left_set = left_set

        return best_left_set, best_score

    @staticmethod
    def _get_categorical_partitions(categories):
        """Generator for all unique binary partitions of a set of categories."""
        n = len(categories)
        # Iterate through all possible subset sizes, from 1 to n/2
        for i in range(1, n // 2 + 1):
            # Yield all combinations of that size
            for subset in itertools.combinations(categories, i):
                yield set(subset)

    @staticmethod
    def _calculate_consistency_score(comparisons, feature_idx, split_value):
        """
        Calculates the consistency score for a potential split along a given feature.
        Score = |(#pairs consistent right) - (#pairs consistent left)|
        """
        if comparisons is None or comparisons.shape[0] == 0:
            return 0

        # Extract feature values for winners and losers
        winner_vals = comparisons[:, 0, feature_idx]  # Shape (N_comp,)
        loser_vals = comparisons[:, 1, feature_idx]  # Shape (N_comp,)

        # Count comparisons consistent with "right is better" across the split
        # Winner feature >= split AND Loser feature < split
        consistent_right = np.sum((winner_vals >= split_value) & (loser_vals < split_value))

        # Count comparisons consistent with "left is better" across the split
        # Winner feature < split AND Loser feature >= split
        consistent_left = np.sum((winner_vals < split_value) & (loser_vals >= split_value))

        # Score is the absolute difference, measuring net decisiveness
        score = abs(consistent_right - consistent_left)
        return score

    @staticmethod
    def _calculate_consistency_score_categorical(comparisons, feature_idx, left_set):
        """
        Calculates consistency score for a categorical split.
        Score = |(#pairs consistent with left) - (#pairs consistent with right)|
        """
        if comparisons is None or comparisons.shape[0] == 0:
            return 0

        winner_vals = comparisons[:, 0, feature_idx]
        loser_vals = comparisons[:, 1, feature_idx]

        # Check membership in the 'left' partition set
        winner_in_left_set = np.isin(winner_vals, list(left_set))
        loser_in_left_set = np.isin(loser_vals, list(left_set))

        # A comparison is consistent with "left is better" if winner is in the left
        # set and the loser is not.
        consistent_left = np.sum(winner_in_left_set & ~loser_in_left_set)

        # A comparison is consistent with "right is better" if the winner is NOT
        # in the left set and the loser is.
        consistent_right = np.sum(~winner_in_left_set & loser_in_left_set)

        return abs(consistent_left - consistent_right)

    def fit_structure(self, comparisons, depth=0, verbose=True):
        self._node_comparisons = comparisons

        if depth == 0:
            if comparisons is None or comparisons.ndim != 3 or comparisons.shape[1] != 2:
                raise ValueError("Input 'comparisons' must have shape (N, 2, D)")
            self.n_features = comparisons.shape[2]

        n_comparisons = 0 if comparisons is None else comparisons.shape[0]

        if depth >= self.max_depth or n_comparisons < self.min_samples_split:
            reason = []
            if depth >= self.max_depth: reason.append("Max depth")
            if n_comparisons < self.min_samples_split: reason.append(
                f"N_comp < min_split ({n_comparisons}<{self.min_samples_split})")
            self._set_leaf(comparisons)
            if verbose: print(f"{'  ' * depth} -> Leaf ({', '.join(reason)}) (Depth={depth}, N_comp={n_comparisons})")
            return
        if verbose: print(f"{'  ' * depth}Node (Depth={depth}, N_comp={n_comparisons})")
        best_gain = -1.0
        best_split = None
        best_feature_idx = None
        for feature_idx in range(self.n_features):
            unique_values = self._get_unique_feature_values_in_node(comparisons, feature_idx)
            if len(unique_values) < 2: continue
            is_categorical = feature_idx in self.categorical_feature_indices
            potential_splits = []
            if is_categorical:
                if len(unique_values) > self.max_categories_for_split:
                    split_set, _ = self._find_best_categorical_split_heuristic(comparisons, feature_idx)
                    if split_set: potential_splits.append(split_set)
                else:
                    potential_splits = self._get_categorical_partitions(unique_values)
            else:
                sorted_unique_values = np.sort(unique_values)
                potential_splits = (sorted_unique_values[:-1] + sorted_unique_values[1:]) / 2.0
            for split in potential_splits:
                current_gain = -1.0
                if is_categorical:
                    current_gain = self._calculate_consistency_score_categorical(comparisons, feature_idx, split)
                else:
                    current_gain = self._calculate_consistency_score(comparisons, feature_idx, split)
                if current_gain > best_gain:
                    best_gain = current_gain
                    best_split = split
                    best_feature_idx = feature_idx

        if best_feature_idx is not None and best_gain >= self.min_split_score:
            self.split_feature_idx = best_feature_idx
            self.is_leaf = False
            is_categorical_split = self.split_feature_idx in self.categorical_feature_indices
            if is_categorical_split:
                self.split_set = best_split
                split_info = f"in {str(self.split_set)[:50]}"
                left_mask = np.isin(comparisons[:, 0, self.split_feature_idx], list(self.split_set)) & np.isin(
                    comparisons[:, 1, self.split_feature_idx], list(self.split_set))
                right_mask = ~np.isin(comparisons[:, 0, self.split_feature_idx], list(self.split_set)) & ~np.isin(
                    comparisons[:, 1, self.split_feature_idx], list(self.split_set))
            else:
                self.split_value = best_split
                split_info = f"at {self.split_value:.3f}"
                left_mask = (comparisons[:, 0, self.split_feature_idx] < self.split_value) & (
                            comparisons[:, 1, self.split_feature_idx] < self.split_value)
                right_mask = (comparisons[:, 0, self.split_feature_idx] >= self.split_value) & (
                            comparisons[:, 1, self.split_feature_idx] >= self.split_value)

            left_comparisons = comparisons[left_mask]
            right_comparisons = comparisons[right_mask]

            if verbose:
                print(
                    f"{'  ' * depth}Split on Feat {best_feature_idx} {split_info} (Gain={best_gain:.2f}) -> L:{len(left_comparisons)}, R:{len(right_comparisons)}")

            common_params = {
                'noise_prior_ratio': self.noise_prior_ratio, 'min_samples_split': self.min_samples_split,
                'max_depth': self.max_depth, 'min_split_score': self.min_split_score, 'bounds': self.bounds,
                'categorical_feature_indices': self.categorical_feature_indices,
                'max_categories_for_split': self.max_categories_for_split,
                'allow_uneven_splits': self.allow_uneven_splits  # Pass the flag down
            }

            if self.allow_uneven_splits:
                # Handle left child
                self.left = BayesianPairwiseTree(**common_params)
                self.left.n_features = self.n_features
                self.left.n_item_features = self.n_item_features
                if len(left_comparisons) < self.min_samples_split:
                    self.left._set_leaf(left_comparisons)
                    if verbose: print(
                        f"{'  ' * (depth + 1)} -> Left child becomes Leaf (N_comp={len(left_comparisons)} < min_split)")
                else:
                    self.left.fit_structure(left_comparisons, depth + 1, verbose=verbose)

                # Handle right child
                self.right = BayesianPairwiseTree(**common_params)
                self.right.n_features = self.n_features
                self.right.n_item_features = self.n_item_features
                if len(right_comparisons) < self.min_samples_split:
                    self.right._set_leaf(right_comparisons)
                    if verbose: print(
                        f"{'  ' * (depth + 1)} -> Right child becomes Leaf (N_comp={len(right_comparisons)} < min_split)")
                else:
                    self.right.fit_structure(right_comparisons, depth + 1, verbose=verbose)
            else:
                if len(left_comparisons) < self.min_samples_split or len(right_comparisons) < self.min_samples_split:
                    # If either child is invalid, reject the split and make the current node a leaf
                    self._set_leaf(comparisons)
                    if verbose: print(
                        f"{'  ' * depth} -> Leaf (Split rejected, creates child with <{self.min_samples_split} samples)")
                    return  # Stop recursion
                else:
                    # Both children are valid, so recurse on both
                    self.left = BayesianPairwiseTree(**common_params)
                    self.left.n_features = self.n_features
                    self.left.n_item_features = self.n_item_features
                    self.left.fit_structure(left_comparisons, depth + 1, verbose=verbose)

                    self.right = BayesianPairwiseTree(**common_params)
                    self.right.n_features = self.n_features
                    self.right.n_item_features = self.n_item_features
                    self.right.fit_structure(right_comparisons, depth + 1, verbose=verbose)

        else:
            reason = f"Best gain {best_gain:.2f} < min_score {self.min_split_score}" if best_feature_idx is not None else "No valid split found"
            if best_feature_idx is None and n_comparisons >= self.min_samples_split:
                reason += " (maybe only 1 unique value per feature?)"
            self._set_leaf(comparisons)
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
        self.is_leaf = True
        self.split_feature_idx = None
        self.split_value = None
        self.split_set = None
        self.left = None
        self.right = None
        self.prediction = None
        self.std = None
        self._node_comparisons = None
        self.leaf_id = None

    @staticmethod
    def _prepare_leaf_pair_indices(all_comparisons, root_node):
        """Precompute valid winner/loser leaf-id pairs used in posterior terms."""
        winner_ids = []
        loser_ids = []

        for winner_x, loser_x in all_comparisons:
            winner_leaf = root_node.get_leaf_node(winner_x)
            loser_leaf = root_node.get_leaf_node(loser_x)
            if (winner_leaf is None or loser_leaf is None or
                    winner_leaf.leaf_id is None or loser_leaf.leaf_id is None or
                    winner_leaf.leaf_id == loser_leaf.leaf_id):
                continue
            winner_id = winner_leaf.leaf_id
            loser_id = loser_leaf.leaf_id

            winner_ids.append(winner_id)
            loser_ids.append(loser_id)

        return np.asarray(winner_ids, dtype=int), np.asarray(loser_ids, dtype=int)

    @staticmethod
    def log_posterior_probit(leaf_mus, all_comparisons, leaves, root_node, sigma, leaf_std_prior=1.0, prior=None,
                      leaf_pair_indices=None):
        """Calculates log posterior = -log_likelihood + log_prior for leaf optimization to find the MAP estimate.
        Only takes terms dependent on f into account. """
        epsilon = 1e-9  # For numerical stability
        if leaf_pair_indices is None:
            winner_ids, loser_ids = BayesianPairwiseTree._prepare_leaf_pair_indices(all_comparisons, root_node)
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size == 0:
            # If no comparisons link the leaves (e.g., due to splits), return large value
            print("Warning: 0 comparisons used in objective function!")
            return np.inf

        # Vectorized negative log-likelihood over all valid comparisons.
        z = (leaf_mus[winner_ids] - leaf_mus[loser_ids]) / sigma
        log_probs = stats.norm.logcdf(z)
        log_probs = np.where(np.isfinite(log_probs), log_probs, np.log(epsilon))
        neg_log_likelihood = -np.sum(log_probs)

        # find log prior assuming a normal distribution in the leafs with mean 0
        if prior == None:
            log_prior = 0.5 * 1 / leaf_std_prior ** 2 * np.sum(leaf_mus ** 2)
        else:
            mu_prior = prior['mu']
            cov_prior = prior['cov']
            log_prior = 0.5 * (leaf_mus - mu_prior).T @ np.linalg.inv(cov_prior) @ (leaf_mus - mu_prior)

        return neg_log_likelihood + log_prior

    @staticmethod
    def grad_log_posterior_probit(mu, all_comparisons, leaves, root_node, sigma, leaf_std_prior=1.0, prior=None,
                           leaf_pair_indices=None):
        grad = np.zeros_like(mu)
        epsilon = 1e-9
        if leaf_pair_indices is None:
            winner_ids, loser_ids = BayesianPairwiseTree._prepare_leaf_pair_indices(all_comparisons, root_node)
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size > 0:
            z = (mu[winner_ids] - mu[loser_ids]) / sigma
            phi = stats.norm.pdf(z)
            Phi = stats.norm.cdf(z)
            lambda_ij = phi / (Phi + epsilon)
            updates = lambda_ij / sigma

            # Aggregate repeated leaf contributions without Python loops.
            grad -= np.bincount(winner_ids, weights=updates, minlength=mu.shape[0])
            grad += np.bincount(loser_ids, weights=updates, minlength=mu.shape[0])

        if prior == None:
            grad += mu / (leaf_std_prior ** 2)
        else:
            mu_prior = prior['mu']
            cov_prior = prior['cov']
            grad += np.linalg.inv(cov_prior) @ (mu - mu_prior)
        return grad

    @staticmethod
    def hess_log_posterior_probit(mu, all_comparisons, leaves, root_node, sigma, leaf_std_prior=1.0, prior=None,
                           leaf_pair_indices=None):
        n = len(mu)
        H = np.zeros((n, n))
        epsilon = 1e-9
        if leaf_pair_indices is None:
            winner_ids, loser_ids = BayesianPairwiseTree._prepare_leaf_pair_indices(all_comparisons, root_node)
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size > 0:
            z = (mu[winner_ids] - mu[loser_ids]) / sigma
            phi = stats.norm.pdf(z)
            Phi = stats.norm.cdf(z) + epsilon
            lambda_ij = phi / Phi
            lambda_prime = -z * lambda_ij - lambda_ij ** 2
            hess_ij = -lambda_prime / sigma ** 2

            # Diagonal accumulation.
            H[np.arange(n), np.arange(n)] += np.bincount(winner_ids, weights=hess_ij, minlength=n)
            H[np.arange(n), np.arange(n)] += np.bincount(loser_ids, weights=hess_ij, minlength=n)
            # Off-diagonal symmetric accumulation.
            np.add.at(H, (winner_ids, loser_ids), -hess_ij)
            np.add.at(H, (loser_ids, winner_ids), -hess_ij)

        # Add prior term (diagonal)
        if prior == None:
            H += np.eye(n) / (leaf_std_prior ** 2)
        else:
            cov_prior = prior['cov']
            H += np.linalg.inv(cov_prior)
        return H


    @staticmethod
    def log_posterior_logistic(
        leaf_mus,
        all_comparisons,
        leaves,
        root_node,
        tau,
        leaf_std_prior=1.0,
        prior=None,
        leaf_pair_indices=None,
    ):
        """
        Calculates the negative log-posterior for a Bradley-Terry
        (logistic) pairwise likelihood:

            P(winner > loser)
                = sigmoid((mu_winner - mu_loser) / sigma)

        The returned objective is

            negative log-likelihood + negative log-prior,

        retaining only terms that depend on the leaf utilities.
        """
        if tau <= 0:
            raise ValueError("tau must be strictly positive.")

        if leaf_pair_indices is None:
            winner_ids, loser_ids = (
                BayesianPairwiseTree._prepare_leaf_pair_indices(
                    all_comparisons,
                    root_node,
                )
            )
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size == 0:
            # No comparisons connect distinct leaves.
            print("Warning: 0 comparisons used in objective function!")
            return np.inf

        # z_i = (mu_winner - mu_loser) / tau
        z = (
            leaf_mus[winner_ids] - leaf_mus[loser_ids]
        ) / tau

        # For an observed winner:
        #
        #   -log(sigmoid(z))
        #       = log(1 + exp(-z))
        #       = logaddexp(0, -z)
        #
        # np.logaddexp is stable for very large positive or negative z.
        neg_log_likelihood = np.sum(
            np.logaddexp(0.0, -z)
        )

        # Gaussian prior.
        if prior is None:
            neg_log_prior = (
                0.5
                * np.sum(leaf_mus ** 2)
                / leaf_std_prior ** 2
            )
        else:
            mu_prior = prior["mu"]
            cov_prior = prior["cov"]
            delta = leaf_mus - mu_prior

            # Equivalent to:
            # 0.5 * delta.T @ inv(cov_prior) @ delta
            #
            # Solving the linear system is more stable than explicitly
            # constructing the inverse.
            precision_times_delta = np.linalg.solve(
                cov_prior,
                delta,
            )
            neg_log_prior = (
                0.5
                * delta.T
                @ precision_times_delta
            )

        return neg_log_likelihood + neg_log_prior

    @staticmethod
    def grad_log_posterior_logistic(
        mu,
        all_comparisons,
        leaves,
        root_node,
        tau,
        leaf_std_prior=1.0,
        prior=None,
        leaf_pair_indices=None,
    ):
        """
        Gradient of the negative log-posterior under the
        Bradley-Terry/logistic likelihood.
        """
        if tau <= 0:
            raise ValueError("tau must be strictly positive.")

        grad = np.zeros_like(mu, dtype=float)

        if leaf_pair_indices is None:
            winner_ids, loser_ids = (
                BayesianPairwiseTree._prepare_leaf_pair_indices(
                    all_comparisons,
                    root_node,
                )
            )
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size > 0:
            z = (
                mu[winner_ids] - mu[loser_ids]
            ) / tau

            # p_i = sigmoid(z_i)
            probabilities = special.expit(z)

            # For l_i = -log(sigmoid(z_i)):
            #
            #   dl_i / dz_i = p_i - 1 = -(1 - p_i)
            #
            # Since z_i = (mu_w - mu_l) / tau:
            #
            #   dl_i / dmu_w = -(1 - p_i) / tau
            #   dl_i / dmu_l = +(1 - p_i) / tau
            updates = (1.0 - probabilities) / tau

            # Aggregate repeated leaf indices without Python loops.
            grad -= np.bincount(
                winner_ids,
                weights=updates,
                minlength=mu.shape[0],
            )
            grad += np.bincount(
                loser_ids,
                weights=updates,
                minlength=mu.shape[0],
            )

        # Gaussian-prior contribution.
        if prior is None:
            grad += mu / leaf_std_prior ** 2
        else:
            mu_prior = prior["mu"]
            cov_prior = prior["cov"]

            grad += np.linalg.solve(
                cov_prior,
                mu - mu_prior,
            )

        return grad

    @staticmethod
    def hess_log_posterior_logistic(
        mu,
        all_comparisons,
        leaves,
        root_node,
        tau,
        leaf_std_prior=1.0,
        prior=None,
        leaf_pair_indices=None,
    ):
        """
        Hessian of the negative log-posterior under the
        Bradley-Terry/logistic likelihood.
        """
        if tau <= 0:
            raise ValueError("tau must be strictly positive.")

        n = len(mu)
        H = np.zeros((n, n), dtype=float)

        if leaf_pair_indices is None:
            winner_ids, loser_ids = (
                BayesianPairwiseTree._prepare_leaf_pair_indices(
                    all_comparisons,
                    root_node,
                )
            )
        else:
            winner_ids, loser_ids = leaf_pair_indices

        if winner_ids.size > 0:
            z = (
                mu[winner_ids] - mu[loser_ids]
            ) / tau

            probabilities = special.expit(z)

            # For one comparison:
            #
            #   d²[-log sigmoid(z)] / dz² = p(1-p)
            #
            # Accounting for z = (mu_w - mu_l) / tau:
            #
            #   h_i = p_i(1-p_i) / tau**2
            hess_ij = (
                probabilities
                * (1.0 - probabilities)
                / tau ** 2
            )

            diagonal = np.arange(n)

            # Each comparison contributes
            #
            # h_i * [[ 1, -1],
            #        [-1,  1]]
            #
            # to the winner-loser block.

            H[diagonal, diagonal] += np.bincount(
                winner_ids,
                weights=hess_ij,
                minlength=n,
            )
            H[diagonal, diagonal] += np.bincount(
                loser_ids,
                weights=hess_ij,
                minlength=n,
            )

            np.add.at(
                H,
                (winner_ids, loser_ids),
                -hess_ij,
            )
            np.add.at(
                H,
                (loser_ids, winner_ids),
                -hess_ij,
            )

        # Gaussian-prior precision.
        if prior is None:
            H += np.eye(n) / leaf_std_prior ** 2
        else:
            cov_prior = prior["cov"]

            # The Hessian contribution is the prior precision matrix.
            # This inversion is unavoidable if the optimizer explicitly
            # requires the full dense Hessian, although it can be cached.
            H += np.linalg.inv(cov_prior)

        return H

    def compute_map_estimates(self, all_comparisons, collected_leaves, root_node_ref, sigma, prior_std, prior=None,
                              verbose=True):
        """Computes the maximum a-posteriori estimate for each leaf"""
        solver_options = {
            'maxiter': 100
        }
        scipy_verbose_flag = (verbose == 'full')
        if verbose: print("Starting MAP estimate optimization...")
        leaf_pair_indices = self._prepare_leaf_pair_indices(all_comparisons, root_node_ref)
        n_total = len(collected_leaves)

        # Optimization
        if self.likelihood == 'probit':
            result = optimize.minimize(
                fun=lambda leaf_mus: self.log_posterior_probit(leaf_mus, all_comparisons, collected_leaves, root_node_ref,
                                                        sigma, prior_std, prior=prior,
                                                        leaf_pair_indices=leaf_pair_indices),
                x0=np.zeros(n_total),
                jac=lambda leaf_mus: self.grad_log_posterior_probit(leaf_mus, all_comparisons, collected_leaves, root_node_ref,
                                                            sigma, prior_std, prior=prior,
                                                            leaf_pair_indices=leaf_pair_indices),
                hess=lambda leaf_mus: self.hess_log_posterior_probit(leaf_mus, all_comparisons, collected_leaves,
                                                            root_node_ref, sigma, prior_std, prior=prior,
                                                            leaf_pair_indices=leaf_pair_indices),
                method='trust-exact',
                options=solver_options,
            )

        elif self.likelihood == 'logistic':
            result = optimize.minimize(
                fun=lambda leaf_mus: self.log_posterior_logistic(leaf_mus, all_comparisons, collected_leaves,
                                                            root_node_ref, sigma, prior_std, prior=prior,
                                                            leaf_pair_indices=leaf_pair_indices),
                x0=np.zeros(n_total),
                jac=lambda leaf_mus: self.grad_log_posterior_logistic(leaf_mus, all_comparisons, collected_leaves,
                                                            root_node_ref, sigma, prior_std, prior=prior,
                                                            leaf_pair_indices=leaf_pair_indices),
                hess=lambda leaf_mus: self.hess_log_posterior_logistic(leaf_mus, all_comparisons, collected_leaves,
                                                            root_node_ref, sigma, prior_std, prior=prior,
                                                            leaf_pair_indices=leaf_pair_indices),
                method='trust-exact',
                options=solver_options,
            )

        else:
            raise ValueError(f"Unsupported likelihood: {self.likelihood}")

        # set MAP estimates
        if result.success:
            optimized_mus = result.x
            if verbose: print(f"Optimization successful. Final objective value: {result.fun:.4f}, estimates: "
                              f"{optimized_mus}.")
        else:
            if verbose: print(
                f"Warning: Leaf value optimization failed! Reason: {result.message}. Using initial guess.")
            optimized_mus = np.zeros(n_total)  # Use initial guess if optimization failed
        return optimized_mus, result.fun, leaf_pair_indices

    def fit_leafs(self, comparisons, collected_leaves, sigma, prior_std, verbose=True, prior=None):
        if not collected_leaves:
            if verbose: print("Warning: No leaves found in the tree for optimization.")
            return

        # Assign unique IDs and initial guesses
        initial_predictions = []
        for i, leaf in enumerate(collected_leaves):
            leaf.leaf_id = i
            initial_guess_val = 0.0  # Simpler: Start all leaves at 0
            initial_predictions.append(initial_guess_val)
            leaf.prediction = initial_guess_val  # Set initial value

        n_leaves = len(collected_leaves)

        if n_leaves <= 1:
            raise ValueError("Only 1 leaf found")
        if verbose: print(f"Found {n_leaves} leaves. Optimizing utilities...")

        initial_guess_array = np.zeros(n_leaves)
        if verbose: print(f"Initial guess for optimization: {initial_guess_array}")

        root_node_ref = self

        # La place approximation around MAP estimates

        f_MAP, final_objective_value, leaf_pair_indices = self.compute_map_estimates(
            comparisons,
            collected_leaves,
            root_node_ref,
            sigma,
            prior_std,
            verbose=False,
            prior=prior,
        )

        if self.likelihood == 'probit':
            H = self.hess_log_posterior_probit(
                f_MAP,
                comparisons,
                collected_leaves,
                root_node_ref,
                sigma,
                prior_std,
                prior=prior,
                leaf_pair_indices=leaf_pair_indices,
            )
        elif self.likelihood == 'logistic':
            H = self.hess_log_posterior_logistic(
                f_MAP,
                comparisons,
                collected_leaves,
                root_node_ref,
                sigma,
                prior_std,
                prior=prior,
                leaf_pair_indices=leaf_pair_indices,
            )
        else:
            raise ValueError(f"Unsupported likelihood: {self.likelihood}")
            
        covariance = inv(H)
        mu_conditonal, cov_conditional = self.conditional_multivariate_normal_sum_zero(f_MAP, covariance)
        self.mu_leafs = mu_conditonal
        self.covariance_matrix = cov_conditional  # Store the covariance matrix
        for i, leaf in enumerate(collected_leaves):
            leaf.prediction = mu_conditonal[i]  # Set the optimized utility value
            leaf.std = self.covariance_matrix[i, i] ** 0.5

    def conditional_multivariate_normal_sum_zero(self, mu, Sigma_post):
        """
        Returns the conditional mean and covariance of a multivariate normal vector X
        given that sum(X) = 0. See appendix of paper.
        """
        m = Sigma_post.shape[0]
        ones = np.ones((m, 1))

        correction = (self.prior_std ** 2 / m) * (ones @ ones.T)
        Sigma_c = Sigma_post - correction
        return mu, Sigma_c

    def predict_utility(self, x):
        """Predicts the utility for a single value or an array of values."""
        x = np.asarray(x)
        if x.ndim == 1:  # single point provided
            x = x.reshape(1, -1)  # reshape to (1, N_features)
            was_scalar = True
        else:
            was_scalar = False

        if x.shape[1] != self.n_features:
            raise ValueError(
                f"Input X has {x.shape[1]} features, but tree was trained with {self.n_features} features.")

        predictions = np.full(x.shape[0], np.nan)
        stds = np.full(x.shape[0], np.nan)

        for i, x_single in enumerate(x):
            leaf = self.get_leaf_node(x_single)
            if leaf and leaf.is_leaf and leaf.prediction is not None:
                predictions[i] = leaf.prediction
                stds[i] = leaf.std
            # else: prediction remains NaN

        if was_scalar:
            return predictions[0], stds[0]
        else:
            return predictions, stds

    def get_leaf_index_for_point(self, x):
        leaf_node = self.get_leaf_node(x)

        if leaf_node and leaf_node.leaf_id is not None:
            return leaf_node.leaf_id
        else:
            return None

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
        else:
            feat_idx_str = f"{self.split_feature_idx}"

            # Check if it was a categorical split (split_set is not None)
            if self.split_set is not None:
                # Display the set, truncating if it's too long
                split_info = f"in {str(self.split_set)[:70]}"
                # Otherwise, it must be a numerical split
            elif self.split_value is not None:
                split_info = f"at {self.split_value:.3f}"
            # Fallback in case something went wrong
            else:
                split_info = "ERROR: No split value or set found"

            s = indent + f"Node: Split on Feat {feat_idx_str} {split_info}\n"

            s += self.left.__str__(depth + 1) if self.left else indent + "  Left: None\n"
            s += self.right.__str__(depth + 1) if self.right else indent + "  Right: None\n"
            return s

    def fit(self, comparisons, verbose=True, prior=None):
        self.reset_tree()
        comparisons = np.asarray(comparisons, dtype=float)
        if comparisons is None or comparisons.ndim != 3 or comparisons.shape[1] != 2:
            raise ValueError("Input 'comparisons' must have shape (N, 2, D)")
        if np.isnan(comparisons).any():
            raise ValueError(
                "Input comparisons must not contain NaN values. "
                "Skip opt-out rows before fitting BayesianPairwiseTree."
            )
        self.n_item_features = comparisons.shape[2]

        start_fit_tree = time.time()
        if verbose: print("--- 1. Fitting tree structure ---")
        self.fit_structure(comparisons, verbose=verbose)
        if verbose:
            print("\n--- Tree Structure Before Optimization ---")
            print(self)
            print("-" * 40)
        if verbose: print("\n--- 2. Optimizing leaf utility values ---")
        collected_leaves = []
        self._collect_leaves_recursive(collected_leaves)

        self.fit_leafs(comparisons, collected_leaves, self.sigma, self.prior_std, verbose=verbose, prior=prior)

        self.leaf_nodes = collected_leaves

        if verbose:
            print("\n--- Final Tree Structure (Optimized Predictions) ---")
            print(self)
            print("-" * 40)
            print(f"Fitting tree succesful in {time.time() - start_fit_tree:.2f} seconds")

    def _get_leaf_bounds_recursive(self, current_bounds, leaf_bounds_map):
        """
        Recursive helper to compute and store leaf bounds for mixed feature types.
        current_bounds is a list where each element is either a (min, max) tuple
        for numerical features or a set of allowed values for categorical features.
        """
        if self.is_leaf:
            if self.leaf_id is not None:
                leaf_bounds_map[self.leaf_id] = list(current_bounds)
            return

        # This node is a split.
        # Check if it's a categorical split first.
        if self.split_set is not None:
            # --- Categorical Split Handling ---
            if self.left:
                bounds_for_left = [b.copy() if isinstance(b, set) else b for b in current_bounds]
                # The left path contains items *within* the split_set.
                # We intersect the current allowed set with the split set.
                current_set = bounds_for_left[self.split_feature_idx]
                bounds_for_left[self.split_feature_idx] = current_set.intersection(self.split_set)
                self.left._get_leaf_bounds_recursive(bounds_for_left, leaf_bounds_map)

            if self.right:
                bounds_for_right = [b.copy() if isinstance(b, set) else b for b in current_bounds]
                # The right path contains items *not in* the split_set.
                # We remove the split_set from the current allowed set.
                current_set = bounds_for_right[self.split_feature_idx]
                bounds_for_right[self.split_feature_idx] = current_set.difference(self.split_set)
                self.right._get_leaf_bounds_recursive(bounds_for_right, leaf_bounds_map)

        elif self.split_value is not None:
            # --- Numerical Split Handling ---
            if self.left:
                bounds_for_left = list(current_bounds)
                feature_min, feature_max = bounds_for_left[self.split_feature_idx]
                bounds_for_left[self.split_feature_idx] = (feature_min, min(feature_max, self.split_value))
                self.left._get_leaf_bounds_recursive(bounds_for_left, leaf_bounds_map)

            if self.right:
                bounds_for_right = list(current_bounds)
                feature_min, feature_max = bounds_for_right[self.split_feature_idx]
                bounds_for_right[self.split_feature_idx] = (max(feature_min, self.split_value), feature_max)
                self.right._get_leaf_bounds_recursive(bounds_for_right, leaf_bounds_map)

    def get_all_leaf_bounds(self):
        if self.n_features is None:
            raise ValueError("Tree has not been fitted yet (n_features is None).")
        if self.bounds is None:
            raise ValueError("Tree `bounds` attribute has not been set.")

        # initial_bounds now comes directly from the instance attribute
        current_bounds = [tuple(b) for b in self.bounds]

        leaf_bounds_map = {}
        self._get_leaf_bounds_recursive(current_bounds, leaf_bounds_map)
        return leaf_bounds_map

    def _collect_split_counts_recursive(self, counts_dict):
        # Base case: If this is a leaf node, there's no split information to collect.
        if self.is_leaf:
            return

        # This is a split node, so it must have a split_feature_idx.
        # Increment the count for this feature.
        feature_idx = self.split_feature_idx
        counts_dict[feature_idx] = counts_dict.get(feature_idx, 0) + 1

        # Recurse on the children if they exist.
        if self.left:
            self.left._collect_split_counts_recursive(counts_dict)
        if self.right:
            self.right._collect_split_counts_recursive(counts_dict)

    def get_feature_split_summary(self, feature_names=None):
        """
        Analyzes the trained tree and prints a summary of how many times
        each feature was used in a split.

        Args:
            feature_names (list of str, optional): A list of names corresponding
                to the feature indices. If provided, the output will be more
                readable. The length must match the total number of features.
        """
        print("\n--- Feature Split Summary ---")

        # 1. Collect the counts from all nodes in the tree.
        counts = {}
        self._collect_split_counts_recursive(counts)

        # 2. Check if any splits were made.
        if not counts:
            print("No splits were made in this tree.")
            return

        # 3. Sort the features from most to least frequent.
        sorted_splits = sorted(counts.items(), key=lambda item: item[1], reverse=True)
        total_splits = sum(counts.values())

        print(f"Total splits made: {total_splits}\n")
        print(f"{'Feature Name':<25} | {'Feature Index':<15} | {'Split Count':<15} | {'% of Total':<10}")
        print("-" * 75)

        # 4. Print the formatted summary.
        for feature_idx, count in sorted_splits:
            percentage = (count / total_splits) * 100

            # Use the feature name if provided, otherwise use a generic name.
            name = f"Feature {feature_idx}"
            if feature_names and feature_idx < len(feature_names):
                name = feature_names[feature_idx]

            print(f"{name:<25} | {feature_idx:<15} | {count:<15} | {percentage:9.2f}%")

    def _assign_node_ids(self, counter=None):
        """Recursively assigns a unique ID to every node in the tree."""
        if counter is None:
            counter = itertools.count()
        self.node_id = next(counter)
        if not self.is_leaf:
            if self.left:
                self.left._assign_node_ids(counter)
            if self.right:
                self.right._assign_node_ids(counter)

    def get_max_depth(self):
        """Recursively calculates the maximum depth of the tree."""
        if self.is_leaf:
            return 0
        left_depth = self.left.get_max_depth() if self.left else 0
        right_depth = self.right.get_max_depth() if self.right else 0
        return 1 + max(left_depth, right_depth)

    def count_nodes(self):
        """Counts the total number of nodes in the tree."""
        if self.is_leaf:
            return 1
        left_count = self.left.count_nodes() if self.left else 0
        right_count = self.right.count_nodes() if self.right else 0
        return 1 + left_count + right_count

    def plot(self, feature_names=None, binary_feature_indices=None,
             category_decoders=None, value_formatters=None,
             edge_label_formatters=None, node=None,
             max_depth=None, ax=None, filename=None, figsize=None, title=None,
             show_counts=True, precision=2, node_fontsize=10, edge_fontsize=9,
             x_spacing=1.8, y_spacing=1.5, y_offset=0.4,
             cax=None, show_colorbar=False, node_wrap_width=28,
             edge_wrap_width=18):
        """Visualize the (sub)tree with matplotlib.

        Args:
            feature_names: list of names aligned with feature indices.
            binary_feature_indices: iterable of indices rendered as yes/no.
            value_formatters: optional {feature_idx: formatter} mapping used to
                render numeric split values and edge labels. Each formatter is
                called as ``formatter(value) -> str``.
            edge_label_formatters: optional {feature_idx: formatter} mapping
                used to rewrite branch labels only. Each formatter is called as
                ``formatter(label) -> str``.
            node: root of the subtree to plot (defaults to self). Pass e.g.
                `tree.left.right` to export just that branch.
            max_depth: truncate below this depth (relative to `node`); truncated
                subtrees are collapsed into a summary box.
            ax: existing matplotlib Axes; a new figure is made if None.
            filename: if given, savefig is called (pdf/png inferred from ext).
            figsize: override figure size.
            show_counts: include N_comp on leaves.
            precision: decimals for utilities and thresholds.
            y_offset: positive vertical shift that moves the plotted tree
                slightly lower to leave more room above the root node.
            cax: existing matplotlib Axes to reuse for the colorbar.
            show_colorbar: if False, skip drawing the colorbar entirely.
            node_wrap_width: max characters per node-label line after replacing
                underscores with spaces. Use None/0 to disable wrapping.
            edge_wrap_width: max characters per edge-label line after replacing
                underscores with spaces. Use None/0 to disable wrapping.

        Returns:
            (fig, ax)
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors
        import textwrap
        from matplotlib.colorbar import ColorbarBase

        root = node if node is not None else self
        binary_set = set(binary_feature_indices) if binary_feature_indices else set()
        decoders = category_decoders or {}  # {feature_idx: {numeric_code: label}}
        formatters = value_formatters or {}  # {feature_idx: callable}
        edge_formatters = edge_label_formatters or {}  # {feature_idx: callable}

        def _prettify_text(text):
            return str(text).replace("_", " ")

        def _wrap_text(text, width):
            text = _prettify_text(text)
            if not width:
                return text
            wrapped_lines = []
            for line in text.splitlines():
                wrapped = textwrap.wrap(
                    line,
                    width=width,
                    break_long_words=False,
                    break_on_hyphens=False,
                )
                wrapped_lines.extend(wrapped or [""])
            return "\n".join(wrapped_lines)

        def _wrap_node_text(text):
            return _wrap_text(text, node_wrap_width)

        def _wrap_edge_text(text):
            return _wrap_text(text, edge_wrap_width)

        def _feat_name(idx):
            if feature_names is not None and idx < len(feature_names):
                return feature_names[idx]
            return f"Feat {idx}"

        def _is_truncated(n, depth):
            return (not n.is_leaf) and max_depth is not None and depth >= max_depth

        def _max_depth_from(n, depth=0):
            if n.is_leaf or _is_truncated(n, depth):
                return depth
            d = depth
            if n.left is not None:
                d = max(d, _max_depth_from(n.left, depth + 1))
            if n.right is not None:
                d = max(d, _max_depth_from(n.right, depth + 1))
            return d

        tree_depth = _max_depth_from(root)

        # Collect all visible leaf predictions for colormap normalisation.
        def _collect_visible_leaves(n, depth=0, acc=None):
            if acc is None:
                acc = []
            if n.is_leaf or _is_truncated(n, depth):
                if n.is_leaf and n.prediction is not None:
                    acc.append(n.prediction)
                return acc
            if n.left is not None:
                _collect_visible_leaves(n.left, depth + 1, acc)
            if n.right is not None:
                _collect_visible_leaves(n.right, depth + 1, acc)
            return acc

        leaf_preds = _collect_visible_leaves(root)
        if leaf_preds:
            vmin, vmax = min(leaf_preds), max(leaf_preds)
            # Ensure range is non-zero so the colormap is well-defined.
            if vmin == vmax:
                vmin, vmax = vmin - 1.0, vmax + 1.0
        else:
            vmin, vmax = -1.0, 1.0
        cmap = cm.RdYlGn
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

        def _decode_cat(feature_idx, code):
            dec = decoders.get(feature_idx)
            if dec is None:
                return f"{code:g}" if isinstance(code, (int, float)) else str(code)
            return dec.get(code, dec.get(int(code), str(code)))

        def _format_value(feature_idx, value):
            formatter = formatters.get(feature_idx)
            if formatter is not None:
                return formatter(value)
            return f"{value:.{precision}f}"

        def _format_edge_label(feature_idx, label):
            formatter = edge_formatters.get(feature_idx)
            if formatter is not None:
                return formatter(label)
            return label

        def _binary_branch_labels(feature_idx, split_set=None):
            dec = decoders.get(feature_idx)
            if dec is None:
                return "no", "yes"

            if split_set is not None:
                try:
                    yes_vals = sorted(split_set)
                except TypeError:
                    yes_vals = list(split_set)
                no_vals = [k for k in dec if k not in split_set]
            else:
                no_vals = [0] if 0 in dec else []
                yes_vals = [1] if 1 in dec else []
                if not no_vals or not yes_vals:
                    try:
                        ordered = sorted(dec)
                    except TypeError:
                        ordered = list(dec)
                    if len(ordered) >= 2:
                        no_vals = [ordered[0]]
                        yes_vals = [ordered[-1]]

            no_label = ", ".join(_decode_cat(feature_idx, v) for v in no_vals) or "no"
            yes_label = ", ".join(_decode_cat(feature_idx, v) for v in yes_vals) or "yes"
            return no_label, yes_label

        def _split_label(n):
            idx = n.split_feature_idx
            name = _feat_name(idx)
            if n.split_set is not None:
                if idx in binary_set:
                    no_label, yes_label = _binary_branch_labels(idx, n.split_set)
                    return _wrap_node_text(f"{name}\n({no_label} / {yes_label})")
                try:
                    members = sorted(n.split_set)
                except TypeError:
                    members = list(n.split_set)
                shown = ", ".join(_decode_cat(idx, m) for m in members)
                return _wrap_node_text(f"{name}\n∈ {{{shown}}}")
            if idx in binary_set:
                no_label, yes_label = _binary_branch_labels(idx)
                return _wrap_node_text(f"{name}\n({no_label} / {yes_label})")
            if idx in decoders:
                # Numeric threshold on an encoded categorical: show decoded labels.
                dec = decoders[idx]
                left_vals = sorted(v for v in dec if v < n.split_value)
                right_vals = sorted(v for v in dec if v >= n.split_value)
                left_str = ", ".join(dec[v] for v in left_vals)
                right_str = ", ".join(dec[v] for v in right_vals)
                return _wrap_node_text(
                    f"{name}\n< {_format_value(idx, n.split_value)}\n"
                    f"({left_str} | {right_str})"
                )
            return _wrap_node_text(f"{name} < {_format_value(idx, n.split_value)}")

        def _edge_labels(n):
            if n.split_set is not None and n.split_feature_idx in binary_set:
                left_label, right_label = _binary_branch_labels(
                    n.split_feature_idx, n.split_set
                )
                return (
                    _wrap_edge_text(_format_edge_label(n.split_feature_idx, left_label)),
                    _wrap_edge_text(_format_edge_label(n.split_feature_idx, right_label)),
                )
            if n.split_set is not None:
                return _wrap_edge_text("in"), _wrap_edge_text("not in")
            if n.split_feature_idx in binary_set:
                left_label, right_label = _binary_branch_labels(n.split_feature_idx)
                return (
                    _wrap_edge_text(_format_edge_label(n.split_feature_idx, left_label)),
                    _wrap_edge_text(_format_edge_label(n.split_feature_idx, right_label)),
                )
            split_value = _format_value(n.split_feature_idx, n.split_value)
            return _wrap_edge_text(f"< {split_value}"), _wrap_edge_text(f"≥ {split_value}")

        def _leaf_text(n):
            if n.prediction is None:
                return "u = –"
            pred = f"u = {n.prediction:+.{precision}f}"
            if n.std is not None:
                pred += f"\n±{n.std:.{precision}f}"
            return pred

        def _truncated_text(n):
            sub_leaves = []
            n._collect_leaves_recursive(sub_leaves)
            return f"subtree\n({len(sub_leaves)} leaves)"

        split_style = dict(boxstyle="round,pad=0.4",
                           facecolor="#fef3c7", edgecolor="#92400e", linewidth=1.2)
        trunc_style = dict(boxstyle="round,pad=0.4",
                           facecolor="#e5e7eb", edgecolor="#374151",
                           linewidth=1.0, linestyle="--")
        edge_style = dict(boxstyle="round,pad=0.15",
                          facecolor="white", edgecolor="none", alpha=0.85)

        def _visible_node_text(n, depth):
            if n.is_leaf:
                return _leaf_text(n)
            if _is_truncated(n, depth):
                return _truncated_text(n)
            return _split_label(n)

        def _count_visible_leaves(n, depth=0):
            if n.is_leaf or _is_truncated(n, depth):
                return 1
            total = 0
            if n.left is not None:
                total += _count_visible_leaves(n.left, depth + 1)
            if n.right is not None:
                total += _count_visible_leaves(n.right, depth + 1)
            return max(total, 1)

        n_leaves = max(_count_visible_leaves(root), 1)
        base_y_span = max(tree_depth + y_offset, y_offset)

        if ax is None:
            fig, ax = plt.subplots(
                figsize=figsize or (max(6.0, n_leaves * x_spacing),
                                    max(3.0, (base_y_span + 1) * y_spacing)),
            )
            owns_fig_size = figsize is None
        else:
            fig = ax.figure
            owns_fig_size = False

        ax.set_xlim(-0.8, n_leaves - 0.2)
        ax.set_ylim(-base_y_span - 0.3, 0.08)

        visible_nodes = []
        visible_edges_by_depth = {}

        def _collect_visible_items(n, depth=0):
            visible_nodes.append((n, depth, _visible_node_text(n, depth)))
            if n.is_leaf or _is_truncated(n, depth):
                return
            left_lbl, right_lbl = _edge_labels(n)
            if n.left is not None:
                visible_edges_by_depth.setdefault(depth, []).append((n, n.left, left_lbl))
                _collect_visible_items(n.left, depth + 1)
            if n.right is not None:
                visible_edges_by_depth.setdefault(depth, []).append((n, n.right, right_lbl))
                _collect_visible_items(n.right, depth + 1)

        _collect_visible_items(root)

        def _measure_text_heights(items):
            artists = []
            for key, text, fontsize, bbox_style in items:
                artist = ax.text(0, 0, text, ha="center", va="center",
                                 fontsize=fontsize, bbox=bbox_style)
                artists.append((key, artist))
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            heights = {}
            for key, artist in artists:
                patch = artist.get_bbox_patch()
                bbox = patch.get_window_extent(renderer) if patch else artist.get_window_extent(renderer)
                heights[key] = bbox.height
                artist.remove()
            return heights

        leaf_measure_style = dict(boxstyle="round,pad=0.4",
                                  facecolor="white", edgecolor="#1e3a8a", linewidth=1.2)
        node_measure_items = []
        for n, depth, text in visible_nodes:
            if n.is_leaf:
                style = leaf_measure_style
            elif _is_truncated(n, depth):
                style = trunc_style
            else:
                style = split_style
            node_measure_items.append((id(n), text, node_fontsize, style))

        edge_measure_items = []
        for edges in visible_edges_by_depth.values():
            for parent, child, label in edges:
                edge_measure_items.append(((id(parent), id(child)), label, edge_fontsize, edge_style))

        node_height_px = _measure_text_heights(node_measure_items)
        edge_height_px = _measure_text_heights(edge_measure_items)

        def _compute_depth_y(axis_height_px, starting_y_span):
            tree_y_span = starting_y_span
            for _ in range(4):
                ylim_span = tree_y_span + 0.38

                def px_to_data(px):
                    return px * ylim_span / max(axis_height_px, 1.0)

                clearance = px_to_data(4.0)
                depth_gaps = {depth: 0.75 for depth in range(tree_depth)}
                for depth, edges in visible_edges_by_depth.items():
                    for parent, child, _ in edges:
                        parent_h = px_to_data(node_height_px[id(parent)])
                        child_h = px_to_data(node_height_px[id(child)])
                        edge_h = px_to_data(edge_height_px[(id(parent), id(child))])
                        needed_gap = max(
                            parent_h + edge_h + 2 * clearance,
                            child_h + edge_h + 2 * clearance,
                            0.5 * (parent_h + child_h) + 2 * clearance,
                        )
                        depth_gaps[depth] = max(depth_gaps.get(depth, 0.75), needed_gap)

                next_depth_y = {0: y_offset}
                for depth in range(tree_depth):
                    next_depth_y[depth + 1] = next_depth_y[depth] + depth_gaps.get(depth, 0.75)
                next_y_span = next_depth_y.get(tree_depth, y_offset)
                if abs(next_y_span - tree_y_span) < 0.02:
                    return next_depth_y, next_y_span
                tree_y_span = next_y_span
            return next_depth_y, next_y_span

        depth_y, tree_y_span = _compute_depth_y(ax.bbox.height, base_y_span)
        if owns_fig_size:
            fig.set_size_inches(max(6.0, n_leaves * x_spacing),
                                max(3.0, (tree_y_span + 1) * y_spacing),
                                forward=True)
            fig.canvas.draw()
            depth_y, tree_y_span = _compute_depth_y(ax.bbox.height, tree_y_span)

        # Layout: leaves get consecutive x positions, internal nodes sit above
        # the midpoint of their children. y is negative depth with measured
        # spacing for the visible node and edge-label boxes.
        positions = {}
        leaf_counter = [0]

        def _layout(n, depth):
            if n.is_leaf or _is_truncated(n, depth):
                x = leaf_counter[0]
                leaf_counter[0] += 1
                positions[id(n)] = (x, -depth_y[depth])
                return x
            xs = []
            if n.left is not None:
                xs.append(_layout(n.left, depth + 1))
            if n.right is not None:
                xs.append(_layout(n.right, depth + 1))
            x = sum(xs) / len(xs) if xs else leaf_counter[0]
            positions[id(n)] = (x, -depth_y[depth])
            return x

        _layout(root, 0)

        def _draw(n, depth):
            x, y = positions[id(n)]
            if n.is_leaf:
                if n.prediction is not None:
                    rgba = cmap(norm(n.prediction))
                    # Use dark text on light colours, light text on dark.
                    lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                    text_color = "black" if lum > 0.45 else "white"
                else:
                    rgba = (0.9, 0.9, 0.9, 1.0)
                    text_color = "black"
                leaf_style = dict(boxstyle="round,pad=0.4",
                                  facecolor=rgba, edgecolor="#1e3a8a", linewidth=1.2)
                ax.text(x, y, _leaf_text(n), ha="center", va="center",
                        fontsize=node_fontsize, color=text_color, bbox=leaf_style)
                return
            if _is_truncated(n, depth):
                ax.text(x, y, _truncated_text(n), ha="center", va="center",
                        fontsize=node_fontsize, bbox=trunc_style, style="italic")
                return

            ax.text(x, y, _split_label(n), ha="center", va="center",
                    fontsize=node_fontsize, bbox=split_style)

            left_lbl, right_lbl = _edge_labels(n)
            for child, lbl in ((n.left, left_lbl), (n.right, right_lbl)):
                if child is None:
                    continue
                cx, cy = positions[id(child)]
                ax.plot([x, cx], [y, cy], color="black", linewidth=1.0, zorder=0)
                mx, my = (x + cx) / 2, (y + cy) / 2
                ax.text(mx, my, lbl, ha="center", va="center",
                        fontsize=edge_fontsize, bbox=edge_style)
                _draw(child, depth + 1)

        _draw(root, 0)

        ax.set_xlim(-0.8, n_leaves - 0.2)
        ax.set_ylim(-tree_y_span - 0.3, 0.08)
        ax.axis("off")
        if title:
            ax.set_title(title)

        # Colorbar legend for leaf utility values.
        if show_colorbar:
            if cax is None:
                cax = fig.add_axes([0.92, 0.13, 0.02, 0.73])
            else:
                cax.clear()
            ColorbarBase(cax, cmap=cmap, norm=norm, orientation="vertical",
                         label="Utility (u)")

        if filename is not None:
            fig.savefig(filename, bbox_inches="tight")

        return fig, ax
