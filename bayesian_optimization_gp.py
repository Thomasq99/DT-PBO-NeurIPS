# optimizer.py

import time
import warnings
import gpytorch
import torch
import numpy as np
from typing import Callable, Optional
from scipy.stats import qmc
from botorch.fit import fit_gpytorch_mll
from botorch.models.pairwise_gp import PairwiseGP, PairwiseLaplaceMarginalLogLikelihood
from botorch.models.transforms.input import Normalize
from botorch.optim import optimize_acqf
from utils import (
    generate_comparisons,
    generate_data_nD,
    AnalyticExpectedUtilityOfBestOption
)

warnings.filterwarnings("ignore")


class PreferenceBOOptimizer:
    """
    A flexible class for preference-based Bayesian Optimization.
    """
    
    def __init__(
        self,
        utility_func: Callable,
        dim: int,
        noise: float,
        q: int,
        n_comp_initial: int,
        bounds: torch.Tensor,
        algos: list[str],
        conditional: bool = False,
        initial_pairs: Optional[np.ndarray] = None,
        kernel = 'RBF',
        seed: int = 42
    ):
        self.utility_func = utility_func
        self.dim = dim
        self.noise = noise
        self.q = q
        self.n_comp_initial = n_comp_initial
        self.bounds = bounds
        self.algos = algos
        self.initial_pairs = initial_pairs
        self.results = {algo: [] for algo in self.algos}
        self.conditional = conditional
        self.kernel = kernel
        self.seed = seed

    def _generate_initial_comparisons(self):
        n_dims = len(self.bounds.T)
        sampler = qmc.LatinHypercube(d=n_dims, seed=self.seed)
        samples = sampler.random(n=2 * self.n_comp_initial)
        lower_bounds, upper_bounds = zip(*self.bounds.T)
        scaled_samples = qmc.scale(samples, lower_bounds, upper_bounds)
        np.random.shuffle(scaled_samples)
        return scaled_samples.reshape(self.n_comp_initial, 2, n_dims)

    def _process_initial_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Converts a NumPy array of point pairs from shape (n_comps, 2, dim)
        into the BoTorch format of unique points (X) and their comparison indices.
        """
        if self.initial_pairs is None:
            self.initial_pairs = self._generate_initial_comparisons()

        all_points_np = self.initial_pairs.reshape(-1, self.dim)
        unique_points_np, inverse_indices = np.unique(
            all_points_np, axis=0, return_inverse=True
        )
        comparison_indices_np = inverse_indices.reshape(-1, 2)

        X = torch.from_numpy(unique_points_np).to(self.bounds)
        comps = torch.from_numpy(comparison_indices_np).long().to(self.bounds.device)
        return X, comps
    
    def _generate_comparisons_as_tensors(
        self, y: torch.Tensor, n_comp: int, noise: float
    ) -> torch.Tensor:
        """
        Adapter to call the NumPy-based generate_comparisons function and
        ensure the output is a PyTorch tensor for internal use.
        """
        # 1. Convert input tensor to NumPy array
        y_np = y.detach().cpu().numpy().squeeze()

        # 2. Call the external NumPy-based function
        comps_np = generate_comparisons(
            y_values=y_np,
            n_comparisons=n_comp,
            noise=noise,
            replace=True, # Assuming we want to sample with replacement
        )

        # 3. Convert the resulting NumPy array back to a PyTorch tensor
        # BoTorch expects comparison indices as `torch.long`
        return torch.from_numpy(comps_np).long().to(y.device)

    def _init_and_fit_model(self, X: torch.Tensor, comp: torch.Tensor) -> tuple:
        model = PairwiseGP(X, comp, input_transform=Normalize(d=X.shape[-1], bounds=self.bounds))
        if self.kernel == 'RBF':
            pass # default
        elif self.kernel.startswith('Matern'):
            nu = self.kernel[-3:-1]
            model.covar_module.base_kernel = gpytorch.kernels.MaternKernel(nu=int(nu[0])/int(nu[1]), ard_num_dims=X.shape[-1])
        else:
            raise NotImplementedError(f"Unknown kernel: {self.kernel}")

        mll = PairwiseLaplaceMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return mll, model

    def _make_new_data(self, X: torch.Tensor, next_X: torch.Tensor, comps: torch.Tensor) -> tuple:
        next_X = next_X.to(X)
        next_y = self.utility_func(next_X)
        # Use the adapter method to get new comparisons as a tensor
        next_comps = self._generate_comparisons_as_tensors(next_y, 1, self.noise)
        updated_comps = torch.cat([comps, next_comps + X.shape[-2]])
        updated_X = torch.cat([X, next_X])
        return updated_X, updated_comps

    def _get_next_candidate(self, model: PairwiseGP, algo: str) -> torch.Tensor:
        if algo == "EUBO":
            # num_restarts and raw samples not used because of analytical derivation but still needed for the function signature
            next_X, _ = optimize_acqf(
                acq_function=AnalyticExpectedUtilityOfBestOption(pref_model=model, bounds=self.bounds, conditional=self.conditional),
                bounds=self.bounds,
                q=self.q, num_restarts=1, raw_samples=128)
        elif algo == "rand":
            def numpy_utility_wrapper(X_np: np.ndarray) -> np.ndarray:
                X_torch = torch.from_numpy(X_np).to(self.bounds)
                return self.utility_func(X_torch).cpu().numpy()
            next_X_np, _ = generate_data_nD(
                self.q, self.dim, self.bounds.T.tolist(), numpy_utility_wrapper
            )
            next_X = torch.from_numpy(next_X_np).to(self.bounds)
        else:
            raise ValueError(f"Unknown algorithm: {algo}")
        return next_X

    def run_optimization(self, num_batches: int):
        # print(f"Running {num_trials} trials with {num_batches} batches each...")
        init_X, comparisons_indices = self._process_initial_pairs()
        init_y = self.utility_func(init_X)
        y_A = init_y[comparisons_indices[:, 0]]
        y_B = init_y[comparisons_indices[:, 1]]

        noise_A = torch.randn_like(y_A) * self.noise
        noise_B = torch.randn_like(y_B) * self.noise
        is_A_winner = (y_A + noise_A) > (y_B + noise_B)

        winner_indices = torch.where(is_A_winner, comparisons_indices[:, 0], comparisons_indices[:, 1])
        loser_indices = torch.where(is_A_winner, comparisons_indices[:, 1], comparisons_indices[:, 0])

        comparisons = torch.stack([winner_indices, loser_indices], dim=-1)

        # The rest of the loop proceeds identically, regardless of how initial data was created
        trial_data = {algo: (init_X.clone(), comparisons.clone()) for algo in self.algos}
        trial_models = {}

        time_lst = []
        start_time = time.time()
        for algo in self.algos:
            self.results[algo].append([])
            _, trial_models[algo] = self._init_and_fit_model(init_X, comparisons)
            self.results[algo][-1].append(init_y.max().item())
        time_lst.append(time.time() - start_time)

        for j in range(num_batches):
            start_time = time.time()
            for algo in self.algos:
                X, comps = trial_data[algo]
                next_X = self._get_next_candidate(trial_models[algo], algo)
                X, comps = self._make_new_data(X, next_X, comps)
                trial_data[algo] = (X, comps)
                try:
                    _, trial_models[algo] = self._init_and_fit_model(X, comps)
                    self.results[algo][-1].append(self.utility_func(X).max().item())

                except:
                    print(f"Error fitting model for {algo} at batch {j+1}. Skipping this batch.")
                    self.results[algo][-1].append(np.nan)
                    continue
            time_lst.append(time.time() - start_time)
            if (j + 1) % 25 == 0:
                print(f"  query {j+1}/{num_batches} completed.")
    # print("\nOptimization finished.")
        self.time_history = np.cumsum(time_lst)
        # Final (X, comparison-index) pairs per algorithm, winner first; kept
        # chronological so round-t states can be reconstructed from prefixes.
        self.final_data = trial_data
        return self.results, self.time_history
