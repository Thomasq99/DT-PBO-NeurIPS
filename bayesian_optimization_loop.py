from scipy import stats
from scipy.stats import qmc
import time
from itertools import combinations
import random
import numpy as np
from utils import BayesianTreeWrapper
from tree_AFs import calculate_EUBO_score, calculate_EUBO_scores_mc, pairwise_expected_improvement, pairwise_thompson_sampling, pairwise_mpes

OPT_OUT = "opt_out"


class OptimizationLoopWrapper(BayesianTreeWrapper):
    """
    Wraps a tree to handle the core Bayesian Optimization loop logic.
    This wrapper is "headless" and performs no plotting or logging.
    """
    def __init__(self, tree, utility_func, noise_level, n_comparisons_initial, acquisition_function='EUBO', seed=45, initial_pairs=None,
                 opt_out_func=None):
        super().__init__(tree)
        self.utility_func = utility_func
        self.noise_level = noise_level
        self.n_comparisons_initial = n_comparisons_initial
        self.initial_pairs = initial_pairs
        self.acquisition_function = acquisition_function
        self.seed = seed
        self.opt_out_func = opt_out_func
        self.comparison_history = np.array([])
        if initial_pairs is not None and len(initial_pairs) > 0:
            self.comparison_history = np.asarray(initial_pairs)

    def _generate_initial_comparisons(self):
        n_dims = len(self.bounds)
        sampler = qmc.LatinHypercube(d=n_dims, seed=self.seed)
        samples = sampler.random(n=2 * self.n_comparisons_initial)
        lower_bounds, upper_bounds = zip(*self.bounds)
        scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
        np.random.shuffle(scaled_samples)
        return scaled_samples.reshape(self.n_comparisons_initial, 2, n_dims)

    def _get_comparison_outcome(self, pair):
        """Queries the utility function with noise to get a preference.

        Returns either a ``(winner, loser)`` tuple, or the string ``OPT_OUT``
        when ``opt_out_func`` signals that the oracle rejected both options.
        """
        pA, pB = np.asarray(pair[0]), np.asarray(pair[1])
        if self.opt_out_func is not None and self.opt_out_func(pA, pB):
            return OPT_OUT
        uA_noisy = self.utility_func(pA) + np.random.normal(0, self.noise_level)
        uB_noisy = self.utility_func(pB) + np.random.normal(0, self.noise_level)
        return (pA, pB) if uA_noisy > uB_noisy else (pB, pA)

    def _get_best_of_q_outcome(self, points):
        """Queries the utility function with noise on a best-of-q query.

        The winner is the point with the highest noisy utility; the answer is
        returned as its ``q - 1`` implied ``(winner, loser)`` rows.
        """
        points = [np.asarray(p) for p in points]
        noisy = [self.utility_func(p) + np.random.normal(0, self.noise_level) for p in points]
        winner_idx = int(np.argmax(noisy))
        return [(points[winner_idx], p) for i, p in enumerate(points) if i != winner_idx]

    def _virtual_row(self, n_dims):
        return np.full(n_dims, np.nan)

    def _expand_outcome(self, pair, outcome):
        """Turn an oracle result into one or more (winner, loser) rows."""
        if outcome == OPT_OUT:
            pA, pB = np.asarray(pair[0]), np.asarray(pair[1])
            virtual = self._virtual_row(pA.shape[0])
            return [(virtual, pA), (virtual, pB)]
        return [outcome]

    def initialize(self, verbose=False, prior=None):
        """Performs initial random sampling and fits the model once."""
        if verbose: print("--- Initializing with random comparisons ---")
        if self.initial_pairs is None:
            initial_pairs = self._generate_initial_comparisons()
            self.initial_pairs = initial_pairs
        else:
            initial_pairs = self.initial_pairs
        history = []
        for p in initial_pairs:
            outcome = self._get_comparison_outcome(p)
            history.extend(self._expand_outcome(p, outcome))
        self.comparison_history = history
        if verbose: print(f"Generated {len(self.comparison_history)} initial comparisons.")

        # Initial fit
        self.fit(np.array(self.comparison_history), verbose=verbose, prior=prior)

    def add_comparison(self, new_comparison):
        """
        Adds a new comparison to the internal history.
        """
        if self.comparison_history.size == 0:
            self.comparison_history = new_comparison
        else:
            self.comparison_history = np.vstack((self.comparison_history, new_comparison))

    def leaf_level_suggest(self, candidate_pairs=None, prioritize='none', q=2, mc_samples=512):
        best_leaf_pair = None
        means = self.tree.mu_leafs
        covariance = self.tree.covariance_matrix
        # Restrict acquisition to physical leaves. When the virtual baseline is
        # active, mu_leafs has shape (m+1,) but only indices 0..m-1 correspond to
        # leaves in the search space — the virtual slot must never be queried.
        m = getattr(self.tree, 'n_physical_leaves', None) or len(means)
        indices = range(m)
        best_physical = int(np.argmax(means[:m]))
        best_f = float(np.max(means[:m]))  # incumbent utility
        'pairwise_expected_improvement', 'pairwise_thompson_sampling', 'MPES', 'random'
        top_physical = np.flatnonzero(np.isclose(means[:m], means[best_physical], atol=1e-12, rtol=0.0))
        regular_pairs = list(combinations(indices, q)) + [(best_physical,) * q]

        if prioritize == 'none':
            pairs = regular_pairs
        elif prioritize == 'within':
            pairs = [(i,) * q for i in top_physical]
        elif prioritize == 'between':
            # all between leaf comparisons (exploration); falls back to the full
            # pool when the tree has fewer than q leaves
            pairs = list(combinations(indices, q)) or regular_pairs
        else:
            raise NotImplementedError('No such prioritization method is implemented')
        
        if q == 2:
            if self.acquisition_function == 'EUBO':
                score = lambda pair: calculate_EUBO_score(pair, means, covariance)
            elif self.acquisition_function == 'pairwise_expected_improvement':
                score = lambda pair: pairwise_expected_improvement(pair, means, covariance, best_f)
            elif self.acquisition_function == 'MPES':
                score = lambda pair: pairwise_mpes(means, covariance, pair[0], pair[1], seed=self.seed)
            elif self.acquisition_function == 'pairwise_thompson_sampling':
                # Thompson sampling is a stochastic acquisition function, so we don't need to score all pairs. Instead, we can just sample one pair directly.
                if candidate_pairs is not None or prioritize != 'none':
                    raise ValueError("pairwise_thompson_sampling currently does not support candidate_pairs or prioritization.")
                best_leaf_pair = pairwise_thompson_sampling(means, covariance, seed=self.seed, allow_same_leaf=False)
            elif self.acquisition_function == 'random':
                # Random acquisition is random sample, so we don't need to score all pairs. Instead, we can just sample one pair directly.
                if candidate_pairs is not None or prioritize != 'none':
                    raise ValueError("random acquisition currently does not support candidate_pairs or prioritization.")
                best_leaf_pair = random.choice(regular_pairs)
            else:
                raise ValueError(f"Unknown acquisition function: {self.acquisition_function}")

        else:
            assert self.acquisition_function == 'EUBO', "Only EUBO is implemented for q > 2"
            pool = list(dict.fromkeys(pairs + regular_pairs))
            score = dict(zip(pool, calculate_EUBO_scores_mc(pool, means, covariance, mc_samples))).__getitem__

        if best_leaf_pair is None:
            ranked_pairs = sorted(pairs, key=score, reverse=True)
            if prioritize == 'within':
                ranked_pairs += sorted((pair for pair in regular_pairs if pair not in pairs),
                                    key=score, reverse=True)
            best_leaf_pair = ranked_pairs[0]

        if candidate_pairs is None:
            leaf_bounds = self.tree.get_all_leaf_bounds()
            suggested_point = tuple(self._generate_random_point_in_bounds(leaf_bounds[leaf_idx])
                                    for leaf_idx in best_leaf_pair)
        else:
            # Map each candidate to its leaf tuple, then pick from the
            # highest-EUBO leaf tuple that has at least one candidate.
            comparison_pairs = [tuple(self.get_leaf_index_for_point(x) for x in pair) for pair in candidate_pairs]
            matching = []
            for leaf_pair in ranked_pairs:
                matching = [
                    cand_pair
                    for comp_pair, cand_pair in zip(comparison_pairs, candidate_pairs)
                    if comp_pair == leaf_pair
                ]
                if matching:
                    break
            if not matching:
                # No candidate maps to any scored leaf pair; pick randomly.
                idx = np.random.randint(len(candidate_pairs))
                suggested_point = candidate_pairs[idx]
            else:
                idx = np.random.randint(len(matching))
                suggested_point = matching[idx]
        return suggested_point


    def _generate_random_point_in_bounds(self, bounds):
        """Generates a random point from bounds that can be mixed-type."""
        point = []
        for bound in bounds:
            if isinstance(bound, set):
                if not bound:  # Handle empty set case
                    point.append(None)
                else:
                    point.append(random.choice(list(bound)))
            else:
                low, high = bound
                point.append(np.random.uniform(low, high))
        return tuple(p for p in point if p is not None)

    def step(self, acquisition_params, verbose=False, prior=None):
        """Performs a single step, passing params to the acquisition function."""
        if verbose: print(f"\n--- Performing optimization step ---")

        q = int(acquisition_params.get('q', 2))
        if q > 2 and self.opt_out_func is not None:
            raise NotImplementedError('opt-out oracles are only defined for pairwise queries (q=2)')
        next_pair = self.leaf_level_suggest(prioritize=acquisition_params.get('prioritize', 'none'),
                                            q=q, mc_samples=acquisition_params.get('mc_samples', 512))
        if next_pair is None:
            if verbose: print("Acquisition function returned None. Stopping.")
            return False

        if q == 2:
            outcome = self._get_comparison_outcome(next_pair)
            expanded = self._expand_outcome(next_pair, outcome)
            if verbose:
                if outcome == OPT_OUT:
                    print(f"Oracle opted out on {next_pair[0]} vs {next_pair[1]} -> 2 virtual pairs appended")
                else:
                    print(f"Comparing {outcome[0]} with {outcome[1]}")
        else:
            expanded = self._get_best_of_q_outcome(next_pair)
            if verbose:
                print(f"Best-of-{q} query, winner {expanded[0][0]} -> {q - 1} comparisons appended")
        for row in expanded:
            self.comparison_history.append(row)

        self.fit(np.array(self.comparison_history), verbose=False, prior=prior)
        return True

    def run_optimization(self, n_iterations, acquisition_params, verbose=False, prior=None):
        """
        Main loop that now accepts a dictionary of parameters for the
        acquisition function.
        """
        time_lst = []
        start_time = time.time()
        self.initialize(verbose=verbose, prior=prior)
        time_lst.append(time.time() - start_time)
        for i in range(n_iterations):
            if verbose: print(f"\nIteration {i+1}/{n_iterations}")
            it_time = time.time()
            continue_running = self.step(acquisition_params, verbose=verbose, prior=prior)
            time_lst.append(time.time() - it_time)
            if not continue_running:
                self.time_history = np.cumsum(time_lst)
                break

        self.time_history = np.cumsum(time_lst)
        if verbose: print("\n--- Headless Optimization Finished ---")
