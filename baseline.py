"""Baseline optimizers for GRAPE experiments.

Includes:
  - Local BO baselines (MPD, GIBO, TuRBO, VanillaBO, MinUCB, RandomSearch)
  - Zeroth-order black-box attack baselines (GLD, RGF, PRGF, ZORD, TuRBOAttack)
"""
import math
import time
import warnings

import botorch
import gpytorch
import numpy as np
import torch
from botorch.acquisition.analytic import ExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.utils.gpytorch_modules import get_matern_kernel_with_gamma_prior
from botorch.optim import optimize_acqf
from gpytorch.constraints import Interval
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.utils.cholesky import psd_safe_cholesky
from torch.distributions import Normal
from torch.quasirandom import SobolEngine
from tqdm.auto import tqdm
from dataclasses import dataclass, field
from typing import List

from matern_grad import matern52_grad_and_prior_var

warnings.filterwarnings("ignore")


# =============================================================================
# Attack optimizer base (shared by ZO attack baselines)
# =============================================================================
@dataclass
class AttackResult:
    method: str
    success: bool
    queries_used: int
    query_budget: int
    final_loss: float
    best_loss: float
    loss_history: List[float] = field(default_factory=list)


class BaseAttackOptimizer:
    """Common interface for black-box attack optimizers.

    Subclasses implement `run`, driving an `AttackObjective` with points in
    optimizer-space mapped via a `DomainRescaler`, until success or budget.
    """

    name = "base"

    def run(self, objective, rescaler, query_budget, seed=None) -> AttackResult:
        raise NotImplementedError

    def _result(self, objective, query_budget):
        return AttackResult(
            method=self.name,
            success=objective.success,
            queries_used=objective.first_success_query or objective.num_queries,
            query_budget=query_budget,
            final_loss=objective.loss_history[-1] if objective.loss_history else float("inf"),
            best_loss=objective.best_loss,
            loss_history=list(objective.loss_history),
        )


# =============================================================================
# MPD
# =============================================================================
class MPD:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        n_samples: int = 5,
        max_samples_per_iter: int = 1,
        delta: float = 0.1,
        threshold: float = 0.65,
        step_size: float = 0.01,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize mpd optimizer.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            n_samples: number of samples to evaluate per iteration
            max_samples_per_iter: maximum number of samples to add per iteration
            delta: neighborhood range for local exploration
            threshold: probability threshold for uphill direction (p* in the paper)
            step_size: step size for gradient ascent
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device)  # ensure bounds are on the correct device
        self.n_init = n_init
        self.batch_size = batch_size
        self.n_samples = n_samples
        self.max_samples_per_iter = max_samples_per_iter
        self.delta = delta
        self.threshold = threshold
        self.step_size = step_size
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.model = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
        # cache for gradient computations
        self._cache = {
            'X': None,
            'K_XX': None,
            'K_XX_inv': None,
            'residuals': None,
            'lengthscale': None,
            'outputscale': None,
            'noise': None,
            'eye_dim': None,
            'eye_n': None
        }
        
    def _initialize_random(self):
        """initialize with random points."""
        # create a single tensor for all points at once
        if self.random_state is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.random_state)
            x = torch.rand(self.n_init, self.dim, device=self.device, generator=generator)
        else:
            x = torch.rand(self.n_init, self.dim, device=self.device)
            
        # apply bounds transformation in a single operation
        bounds_diff = self.bounds[1] - self.bounds[0]
        bounds_min = self.bounds[0]
        x = x * bounds_diff + bounds_min
        
        # batch evaluate objective when possible
        # note: this assumes the objective can handle batched inputs
        # if not, it will fall back to the loop implementation
        try:
            y = self.objective(x)
            if not torch.is_tensor(y):
                y = torch.tensor(y, device=self.device)
            if y.dim() == 1:
                y = y.unsqueeze(-1)
        except:
            # fallback to loop if batched evaluation fails
            y = torch.tensor([self.objective(xi) for xi in x], device=self.device).unsqueeze(-1)
        
        self.train_x = x
        self.train_y = y
        
        best_idx = torch.argmax(y)
        self.best_value = y[best_idx].item()
        self.best_point = x[best_idx]
        self.init_value = self.best_value  # store initial best value for gap calculation
        
    def _update_model(self):
        """update and fit gp model."""
        covar_module = get_matern_kernel_with_gamma_prior(ard_num_dims=self.train_x.shape[-1])
        self.model = SingleTaskGP(self.train_x, self.train_y, covar_module=covar_module)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        
        # use higher maxiter to ensure convergence and prevent second backward pass
        fit_gpytorch_mll(mll, options={"maxiter": 1000, "disp": False})
        
        # clear cache after model update
        for key in self._cache:
            self._cache[key] = None
        
    def _compute_gradient_posterior(self, x):
        """compute posterior mean and covariance of the gradient at x."""
        x = x.unsqueeze(0) if x.dim() == 1 else x
        self.model.eval()
        
        # clone inputs to ensure we don't modify the original tensors
        x = x.clone().detach().to(dtype=torch.float64)
        
        # get kernel parameters and detach to prevent backward through these tensors
        with torch.no_grad():
            # ensure model has prediction strategy
            if self.model.prediction_strategy is None:
                self.model.posterior(x)
            
            # create or retrieve cached data
            X = self.train_x.detach()
            n_train = X.shape[0]
            
            # check if we need to update the cache (training data changed)
            update_cache = (self._cache['X'] is None or 
                           not torch.equal(X, self._cache['X']))
            
            if update_cache:
                # cache training data
                self._cache['X'] = X
                
                # cache kernel parameters
                self._cache['lengthscale'] = self.model.covar_module.base_kernel.lengthscale.detach().to(dtype=torch.float64)
                self._cache['outputscale'] = self.model.covar_module.outputscale.detach().to(dtype=torch.float64)
                self._cache['noise'] = self.model.likelihood.noise.detach().to(dtype=torch.float64)
                
                # cache common matrices
                self._cache['eye_dim'] = torch.eye(self.dim, device=self.device, dtype=torch.float64)
                self._cache['eye_n'] = torch.eye(n_train, device=self.device, dtype=torch.float64)
                
                # compute and cache kernel matrix
                X_f64 = X.to(dtype=torch.float64)
                self._cache['K_XX'] = self.model.covar_module(X_f64, X_f64).evaluate()
                
                # compute and cache Cholesky decomposition and inverse
                K_XX_noise = self._cache['K_XX'] + self._cache['eye_n'] * self._cache['noise']
                K_XX_chol = torch.linalg.cholesky(K_XX_noise)
                self._cache['K_XX_inv'] = torch.cholesky_inverse(K_XX_chol)
                
                # compute and cache residuals
                train_y = self.train_y.detach().to(dtype=torch.float64)
                mean_x = self.model.mean_module(X_f64).detach().to(dtype=torch.float64).unsqueeze(-1)
                self._cache['residuals'] = train_y - mean_x
            
            # use cached values
            X = self._cache['X'].to(dtype=torch.float64)
            lengthscale = self._cache['lengthscale']
            outputscale = self._cache['outputscale']
            K_XX_inv = self._cache['K_XX_inv']
            residuals = self._cache['residuals']
            eye_dim = self._cache['eye_dim']
            
            # compute Matern-5/2 gradient of kernel between x and X, matching the fitted kernel
            K_xX_dx, K_xx_dx2 = matern52_grad_and_prior_var(x, X, lengthscale, outputscale)

            # compute mean gradient
            mean_d = K_xX_dx @ K_XX_inv @ residuals
            mean_d = mean_d.view(-1)
            
            # compute covariance
            variance_d = K_xx_dx2 - K_xX_dx @ K_XX_inv @ K_xX_dx.t()
            variance_d = variance_d.clamp_min(1e-9)
        
        return mean_d, variance_d
    
    def _most_likely_uphill_direction(self, x):
        """find the most likely uphill direction and its probability."""
        grad_mean, grad_cov = self._compute_gradient_posterior(x)
        
        # compute cholesky decomposition
        L = psd_safe_cholesky(grad_cov).unsqueeze(0)
        
        # compute the maximum probability direction
        best_direction = torch.cholesky_solve(grad_mean.unsqueeze(-1), L).squeeze(-1).squeeze(0)
        best_direction = torch.nn.functional.normalize(best_direction, dim=0)
        
        # compute the probability that this direction is uphill
        uphill_probability = Normal(0, 1).cdf(
            torch.dot(best_direction, grad_mean)
        )
        
        return best_direction, uphill_probability
    
    def _sample_acquisition_points(self, x_current):
        """sample points to evaluate based on downhill quadratic acquisition function."""
        # find local bounds around current point
        local_bounds = torch.stack([
            torch.max(self.bounds[0], x_current - self.delta),
            torch.min(self.bounds[1], x_current + self.delta)
        ])
        
        # create candidates using quasi-random sampling
        if self.random_state is not None:
            iter_seed = hash(str(self.train_x.shape[0])) % 10000 + self.random_state
            generator = torch.Generator(device=self.device).manual_seed(iter_seed)
            samples = torch.rand(self.n_samples, self.dim, device=self.device, generator=generator)
        else:
            samples = torch.rand(self.n_samples, self.dim, device=self.device)
            
        samples = samples * (local_bounds[1] - local_bounds[0]) + local_bounds[0]
        
        # select candidates with maximum determinant of gradient covariance
        candidate_values = []
        
        with torch.no_grad():
            # vectorize computation of gradient posterior covariance determinants
            # this avoids the for loop which repeatedly calls _compute_gradient_posterior
            
            # ensure model has prediction strategy before batch computation
            if self.model.prediction_strategy is None:
                self.model.posterior(samples[0].unsqueeze(0))
            
            # pre-compute common factors from cache if available
            X = self._cache['X'].to(dtype=torch.float64) if self._cache['X'] is not None else self.train_x.detach().to(dtype=torch.float64)
            n_train = X.shape[0]
            
            lengthscale = self._cache['lengthscale'] if self._cache['lengthscale'] is not None else self.model.covar_module.base_kernel.lengthscale.detach().to(dtype=torch.float64)
            outputscale = self._cache['outputscale'] if self._cache['outputscale'] is not None else self.model.covar_module.outputscale.detach().to(dtype=torch.float64)
            K_XX_inv = self._cache['K_XX_inv'] if self._cache['K_XX_inv'] is not None else None
            eye_dim = self._cache['eye_dim'] if self._cache['eye_dim'] is not None else torch.eye(self.dim, device=self.device, dtype=torch.float64)
            
            # if K_XX_inv not in cache, compute it now (but don't store in cache)
            if K_XX_inv is None:
                noise = self.model.likelihood.noise.detach().to(dtype=torch.float64)
                K_XX = self.model.covar_module(X, X).evaluate()
                K_XX_noise = K_XX + torch.eye(n_train, device=self.device, dtype=torch.float64) * noise
                K_XX_chol = torch.linalg.cholesky(K_XX_noise)
                K_XX_inv = torch.cholesky_inverse(K_XX_chol)
            
            # process samples in batches to avoid memory issues
            batch_size = min(10, self.n_samples)  # adjust based on memory constraints
            num_batches = (self.n_samples + batch_size - 1) // batch_size
            
            all_values = []
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, self.n_samples)
                batch_samples = samples[start_idx:end_idx]

                # compute variance for each sample
                for sample in batch_samples:
                    x_sample = sample.unsqueeze(0)

                    # Matern-5/2 gradient of kernel, matching the fitted kernel
                    K_xX_dx, K_xx_dx2 = matern52_grad_and_prior_var(x_sample, X, lengthscale, outputscale)

                    # gradient covariance
                    variance_d = K_xx_dx2 - K_xX_dx @ K_XX_inv @ K_xX_dx.t()
                    variance_d = variance_d.clamp_min(1e-9)

                    # compute log determinant
                    candidate_value = torch.logdet(variance_d + 1e-6 * eye_dim)
                    all_values.append(candidate_value)
            
            candidate_values = torch.tensor(all_values, device=self.device)
            
        # select best candidate
        best_indices = torch.argsort(candidate_values, descending=True)[:self.max_samples_per_iter]
        best_candidates = samples[best_indices]
        
        return best_candidates
    
    def _evaluate_point(self, x, pbar=None):
        """evaluate objective at point x with validation and error handling."""
        try:
            y_val = self.objective(x)
            if torch.isnan(y_val) or torch.isinf(y_val):
                if pbar: pbar.write(f"invalid objective value at point, skipping")
                return None
        except Exception as e:
            if pbar: pbar.write(f"objective evaluation failed, skipping")
            return None
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)
        
    def _update_dataset(self, x, y, pbar=None):
        """update dataset with new point and update best if needed."""
        if torch.isnan(x).any() or torch.isnan(y).any():
            if pbar: pbar.write("nan in data, skipping update")
            return False
            
        # expand dimensions if needed (ensure consistent shape)
        if x.dim() == 1:
            x = x.unsqueeze(0)
        if y.dim() == 1:
            y = y.unsqueeze(-1)
            
        self.train_x = torch.cat([self.train_x, x])
        self.train_y = torch.cat([self.train_y, y])
        
        # update best value if needed
        if y.max() > self.best_value:
            max_idx = y.argmax()
            self.best_value = y[max_idx].item()
            self.best_point = x[max_idx].clone()
        
        try:    
            self._update_model()
            return True
        except RuntimeError as e:
            if pbar: pbar.write(f"model update failed: {str(e)}")
            # remove the point(s) we just added to prevent corrupting the model
            n_points = x.shape[0]
            self.train_x = self.train_x[:-n_points]
            self.train_y = self.train_y[:-n_points]
            return False
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None:
            # calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
    
    def optimize(self, n_iterations=50):
        """run the mpd optimization process."""
        # initialize
        if self.train_x is None:
            self._initialize_random()
        
        self._update_model()
        
        # track gap and regret values at each iteration
        gap_values = []
        regret_values = []
        
        # calculate initial gap and regret if optimal value is available
        if self.optimal_value is not None:
            initial_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
            initial_regret = self.optimal_value - self.best_value
            gap_values.append(initial_gap)
            regret_values.append(initial_regret)
        
        # main optimization loop with progress bar
        with tqdm(total=n_iterations, desc="progress") as pbar:
            for i in range(n_iterations):
                iter_start = time.time()
                current_x = self.best_point.clone()
                
                # stage 1: sample and evaluate acquisition points
                sample_start = time.time()
                sample_points = 0
                
                try:
                    # get candidate points using acquisition function
                    candidates = self._sample_acquisition_points(current_x)
                    
                    # batch evaluate candidates when possible
                    try:
                        batch_y = self.objective(candidates)
                        if not torch.is_tensor(batch_y):
                            batch_y = torch.tensor(batch_y, device=self.device)
                        if batch_y.dim() == 1:
                            batch_y = batch_y.unsqueeze(-1)
                            
                        # update dataset with all valid points
                        valid_mask = ~torch.isnan(batch_y).any(dim=1)
                        if valid_mask.any():
                            valid_candidates = candidates[valid_mask]
                            valid_y = batch_y[valid_mask]
                            
                            if self._update_dataset(valid_candidates, valid_y, pbar):
                                sample_points += valid_mask.sum().item()
                            
                        # update progress display
                        postfix = self._calculate_metrics(self.best_value, sample_start)
                        postfix['samples'] = sample_points
                        pbar.set_postfix(postfix)
                        
                    except:
                        # fallback to sequential evaluation if batching fails
                        for candidate in candidates:
                            # evaluate candidate
                            y = self._evaluate_point(candidate, pbar)
                            if y is None:
                                continue
                                
                            # update dataset with new observation
                            if self._update_dataset(candidate, y, pbar):
                                sample_points += 1
                            
                            # update progress display
                            postfix = self._calculate_metrics(self.best_value, sample_start)
                            postfix['samples'] = sample_points
                            pbar.set_postfix(postfix)
                except RuntimeError as e:
                    pbar.write(f"error in sampling stage: {str(e)}")
                
                # stage 2: move in most probable uphill direction
                move_start = time.time()
                move_steps = 0
                max_move_steps = 10000  # prevent infinite loops
                
                # start at current best point
                current_x = self.best_point.clone()
                grad_mean = None
                grad_cov = None
                
                try:
                    # keep moving until probability falls below threshold or max steps reached
                    while move_steps < max_move_steps:
                        # compute most likely uphill direction, reusing gradient computation result if available
                        if grad_mean is None or grad_cov is None:
                            direction, probability = self._most_likely_uphill_direction(current_x)
                        else:
                            # directly compute direction from cached gradient mean/cov
                            L = psd_safe_cholesky(grad_cov).unsqueeze(0)
                            direction = torch.cholesky_solve(grad_mean.unsqueeze(-1), L).squeeze(-1).squeeze(0)
                            direction = torch.nn.functional.normalize(direction, dim=0)
                            probability = Normal(0, 1).cdf(torch.dot(direction, grad_mean))
                        
                        # stop if probability is below threshold
                        if probability < self.threshold:
                            break
                        
                        # move in direction
                        current_x = current_x + self.step_size * direction
                        
                        # ensure we stay within bounds
                        current_x = torch.max(torch.min(current_x, self.bounds[1]), self.bounds[0])
                        
                        # evaluate new point
                        y = self._evaluate_point(current_x, pbar)
                        if y is None:
                            break
                        
                        # update dataset
                        if self._update_dataset(current_x, y, pbar):
                            move_steps += 1
                            # compute new gradient posterior for next iteration
                            grad_mean, grad_cov = self._compute_gradient_posterior(current_x)
                        else:
                            # if update failed, clear cache to force recomputation
                            grad_mean, grad_cov = None, None
                        
                        # update progress display
                        postfix = self._calculate_metrics(self.best_value, move_start)
                        postfix['steps'] = move_steps
                        pbar.set_postfix(postfix)
                except RuntimeError as e:
                    pbar.write(f"error in movement stage: {str(e)}")
                
                # final update for iteration
                postfix = self._calculate_metrics(self.best_value, iter_start)
                postfix['total_points'] = sample_points + move_steps
                pbar.set_postfix(postfix)
                pbar.update(1)
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
                
        return self.best_point, self.best_value, gap_values, regret_values


# =============================================================================
# GIBO
# =============================================================================
class GIBO:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        n_samples: int = 5,
        max_samples_per_iter: int = 1,
        delta: float = 0.1,
        lr: float = 0.1,
        normalize_gradient: bool = True,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize gibo optimizer.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            n_samples: number of samples to evaluate per iteration
            max_samples_per_iter: maximum number of samples to add per iteration
            delta: neighborhood range for local exploration
            lr: learning rate for gradient ascent
            normalize_gradient: whether to normalize gradient for update step
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device)  # ensure bounds are on the correct device
        self.n_init = n_init
        self.batch_size = batch_size
        self.n_samples = n_samples
        self.max_samples_per_iter = max_samples_per_iter
        self.delta = delta
        self.lr = lr
        self.normalize_gradient = normalize_gradient
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.model = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
    def _initialize_random(self):
        """initialize with random points."""
        # set random seed for reproducibility if provided
        if self.random_state is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.random_state)
            x = torch.rand(self.n_init, self.dim, device=self.device, generator=generator)
        else:
            x = torch.rand(self.n_init, self.dim, device=self.device)
            
        x = x * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        y = torch.tensor([self.objective(xi) for xi in x], device=self.device).unsqueeze(-1)
        
        self.train_x = x
        self.train_y = y
        
        best_idx = torch.argmax(y)
        self.best_value = y[best_idx].item()
        self.best_point = x[best_idx]
        self.init_value = self.best_value  # store initial best value for gap calculation
        
    def _update_model(self):
        """update and fit gp model."""
        # explicit ScaleKernel(MaternKernel) covar_module: the base_kernel
        # access in _compute_gradient_posterior below relies on this structure,
        # which newer botorch versions no longer default SingleTaskGP to.
        covar_module = get_matern_kernel_with_gamma_prior(ard_num_dims=self.train_x.shape[-1])
        self.model = SingleTaskGP(self.train_x, self.train_y, covar_module=covar_module)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        
        # use higher maxiter to ensure convergence and prevent second backward pass
        fit_gpytorch_mll(mll, options={"maxiter": 1000, "disp": False})
        
    def _compute_gradient_posterior(self, x):
        """compute posterior mean and covariance of the gradient at x."""
        x = x.unsqueeze(0) if x.dim() == 1 else x
        self.model.eval()
        
        # clone inputs to ensure we don't modify the original tensors
        x = x.clone().detach().to(device=self.device, dtype=torch.float64)
        
        # get kernel parameters and detach to prevent backward through these tensors
        with torch.no_grad():
            # ensure model has prediction strategy
            if self.model.prediction_strategy is None:
                self.model.posterior(x)
                
            # get kernel parameters and ensure float64 dtype
            lengthscale = self.model.covar_module.base_kernel.lengthscale.detach().to(device=self.device, dtype=torch.float64)
            outputscale = self.model.covar_module.outputscale.detach().to(device=self.device, dtype=torch.float64)
            
            # compute Matern-5/2 gradient of kernel between x and X, matching the fitted kernel
            X = self.train_x.detach().to(device=self.device, dtype=torch.float64)
            K_xX_dx, K_xx_dx2 = matern52_grad_and_prior_var(x, X, lengthscale, outputscale)

            # get inverse of k_xx + noise using cholesky decomposition
            noise = self.model.likelihood.noise.detach().to(device=self.device, dtype=torch.float64)
            K_XX = self.model.covar_module(X, X).evaluate()
            K_XX_noise = K_XX + torch.eye(len(X), device=self.device, dtype=torch.float64) * noise
            K_XX_chol = torch.linalg.cholesky(K_XX_noise)
            K_XX_inv = torch.cholesky_inverse(K_XX_chol)
            
            # compute posterior mean and covariance
            train_y = self.train_y.detach().to(device=self.device, dtype=torch.float64)
            mean_x = self.model.mean_module(X).detach().to(device=self.device, dtype=torch.float64).unsqueeze(-1)
            residuals = train_y - mean_x
            
            # compute mean gradient
            mean_d = K_xX_dx @ K_XX_inv @ residuals
            mean_d = mean_d.view(-1)
            
            # compute covariance
            variance_d = K_xx_dx2 - K_xX_dx @ K_XX_inv @ K_xX_dx.t()
            variance_d = variance_d.clamp_min(1e-9)
        
        return mean_d, variance_d
    
    def _sample_acquisition_points(self, x_current):
        """sample points to evaluate based on the GI acquisition (Muller et al.,
        2021, https://github.com/sarmueller/gibo): the closed-form one-step
        reduction in Tr(Sigma_D(x)) at the current iterate x from
        hypothetically adding a candidate z,

            alpha_GI(z) = ||grad_x k_D(x, z)||^2 / (k_D(z, z) + sigma^2),

        evaluated at x_current for every candidate z (not the gradient
        covariance at z itself). This is the closed-form (Woodbury rank-one)
        version of the original GradientInformation.forward, which computes
        the same quantity via a one-step Cholesky update of the augmented
        K_XX_inv; both select the same argmax candidate since they differ
        only by a z-independent additive constant."""
        # find local bounds around current point
        local_bounds = torch.stack([
            torch.max(self.bounds[0], x_current - self.delta),
            torch.min(self.bounds[1], x_current + self.delta)
        ]).to(device=self.device)

        # create candidates using quasi-random sampling
        if self.random_state is not None:
            iter_seed = hash(str(self.train_x.shape[0])) % 10000 + self.random_state
            generator = torch.Generator(device=self.device).manual_seed(iter_seed)
            samples = torch.rand(self.n_samples, self.dim, device=self.device, generator=generator)
        else:
            samples = torch.rand(self.n_samples, self.dim, device=self.device)

        samples = samples * (local_bounds[1] - local_bounds[0]) + local_bounds[0]

        candidate_values = []

        with torch.no_grad():
            x = x_current.detach().to(device=self.device, dtype=torch.float64).unsqueeze(0)
            X = self.train_x.detach().to(device=self.device, dtype=torch.float64)

            lengthscale = self.model.covar_module.base_kernel.lengthscale.detach().to(device=self.device, dtype=torch.float64)
            outputscale = self.model.covar_module.outputscale.detach().to(device=self.device, dtype=torch.float64)
            noise = self.model.likelihood.noise.detach().to(device=self.device, dtype=torch.float64)

            K_XX = self.model.covar_module(X, X).evaluate()
            K_XX_noise = K_XX + torch.eye(len(X), device=self.device, dtype=torch.float64) * noise
            K_XX_chol = torch.linalg.cholesky(K_XX_noise)
            K_XX_inv = torch.cholesky_inverse(K_XX_chol)

            # grad_x k(x, X), the raw kernel gradient at the current iterate
            grad_xX, _ = matern52_grad_and_prior_var(x, X, lengthscale, outputscale)

            for sample in samples:
                z = sample.detach().to(device=self.device, dtype=torch.float64).unsqueeze(0)

                K_Xz = self.model.covar_module(X, z).evaluate()  # (N, 1)
                K_zX = K_Xz.t()  # (1, N)

                grad_xz, _ = matern52_grad_and_prior_var(x, z, lengthscale, outputscale)  # (D, 1)
                cross_grad = grad_xz - grad_xX @ K_XX_inv @ K_Xz  # (D, 1)
                k_D_zz = outputscale - K_zX @ K_XX_inv @ K_Xz  # (1, 1)

                candidate_value = (cross_grad.t() @ cross_grad) / (k_D_zz + noise)
                candidate_values.append(candidate_value.squeeze())

        # select best candidate
        best_indices = torch.argsort(torch.tensor(candidate_values, device=self.device), descending=True)[:self.max_samples_per_iter]
        best_candidates = samples[best_indices]
        
        return best_candidates
    
    def _evaluate_point(self, x, pbar=None):
        """evaluate objective at point x with validation and error handling."""
        try:
            y_val = self.objective(x)
            if torch.isnan(y_val) or torch.isinf(y_val):
                if pbar: pbar.write(f"invalid objective value at point, skipping")
                return None
        except Exception as e:
            if pbar: pbar.write(f"objective evaluation failed, skipping")
            return None
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)
        
    def _update_dataset(self, x, y, pbar=None):
        """update dataset with new point and update best if needed."""
        if torch.isnan(x).any() or torch.isnan(y).any():
            if pbar: pbar.write("nan in data, skipping update")
            return False
            
        self.train_x = torch.cat([self.train_x, x.unsqueeze(0) if x.dim() == 1 else x])
        self.train_y = torch.cat([self.train_y, y])
        
        if y > self.best_value:
            self.best_value = y.item()
            self.best_point = x.clone()
        
        try:    
            self._update_model()
            return True
        except RuntimeError as e:
            if pbar: pbar.write(f"model update failed: {str(e)}")
            # remove the point we just added to prevent corrupting the model
            self.train_x = self.train_x[:-1]
            self.train_y = self.train_y[:-1]
            return False
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None:
            # calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
    
    def optimize(self, n_iterations=50):
        """run the gibo optimization process."""
        # initialize
        if self.train_x is None:
            self._initialize_random()
        
        self._update_model()
        
        # track gap and regret values at each iteration
        gap_values = []
        regret_values = []
        
        # calculate initial gap and regret if optimal value is available
        if self.optimal_value is not None:
            initial_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
            initial_regret = self.optimal_value - self.best_value
            gap_values.append(initial_gap)
            regret_values.append(initial_regret)
        
        # main optimization loop with progress bar
        with tqdm(total=n_iterations, desc="progress") as pbar:
            for i in range(n_iterations):
                iter_start = time.time()
                current_x = self.best_point.clone()
                
                # stage 1: sample and evaluate acquisition points
                sample_start = time.time()
                sample_points = 0
                
                try:
                    # get candidate points using acquisition function
                    candidates = self._sample_acquisition_points(current_x)
                    
                    for candidate in candidates:
                        # evaluate candidate
                        y = self._evaluate_point(candidate, pbar)
                        if y is None:
                            continue
                            
                        # update dataset with new observation
                        if self._update_dataset(candidate, y, pbar):
                            sample_points += 1
                        
                        # update progress display
                        postfix = self._calculate_metrics(self.best_value, sample_start)
                        postfix['samples'] = sample_points
                        pbar.set_postfix(postfix)
                except RuntimeError as e:
                    pbar.write(f"error in sampling stage: {str(e)}")
                
                # stage 2: perform gradient-based optimization
                grad_start = time.time()
                
                try:
                    # start from current best point
                    current_x = self.best_point.clone()
                    
                    # compute gradient mean
                    grad_mean, _ = self._compute_gradient_posterior(current_x)
                    
                    # normalize gradient if requested
                    if self.normalize_gradient:
                        grad_norm = torch.norm(grad_mean)
                        if grad_norm > 0:
                            grad_mean = grad_mean / grad_norm
                    
                    # move in gradient direction
                    new_x = current_x + self.lr * grad_mean
                    
                    # project back to bounds
                    new_x = torch.max(torch.min(new_x, self.bounds[1]), self.bounds[0])
                    
                    # evaluate new point
                    y = self._evaluate_point(new_x, pbar)
                    if y is not None:
                        self._update_dataset(new_x, y, pbar)
                    
                    # update progress display
                    postfix = self._calculate_metrics(self.best_value, grad_start)
                    pbar.set_postfix(postfix)
                except RuntimeError as e:
                    pbar.write(f"error in gradient step: {str(e)}")
                
                # final update for iteration
                postfix = self._calculate_metrics(self.best_value, iter_start)
                postfix['total_points'] = sample_points + 1  # +1 for gradient step
                pbar.set_postfix(postfix)
                pbar.update(1)
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
                
        return self.best_point, self.best_value, gap_values, regret_values


# =============================================================================
# TuRBO
# =============================================================================
class TuRBO:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        n_trust_regions: int = 5,
        n_cand: int = 100,
        max_cholesky_size: int = 2000,
        n_training_steps: int = 50,
        use_ard: bool = True,
        length_min: float = 0.5**7,
        length_max: float = 1.6,
        length_init: float = 0.8,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.float64,
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize turbo-m optimizer.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points per trust region
            batch_size: number of points to query in parallel
            n_trust_regions: number of trust regions to use
            n_cand: number of candidate points to generate per trust region
            max_cholesky_size: maximum size of cholesky decomposition for gp
            n_training_steps: number of training steps for gp hyperparameters
            use_ard: use automatic relevance determination in gp kernel
            length_min: minimum trust region length
            length_max: maximum trust region length
            length_init: initial trust region length
            device: torch device (cpu or cuda)
            dtype: torch data type to use (default: torch.float64)
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device=device, dtype=dtype)  # Ensure bounds are in correct dtype
        self.n_init = n_init
        self.batch_size = batch_size
        self.n_trust_regions = n_trust_regions
        self.n_cand = n_cand
        self.max_cholesky_size = max_cholesky_size 
        self.n_training_steps = n_training_steps
        self.use_ard = use_ard
        self.length_min = length_min
        self.length_max = length_max
        self.length_init = length_init
        self.device = device
        self.dtype = dtype  # Store dtype
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.tr_idx = None  # track which trust region each point belongs to
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
        # tolerances and counters
        self.succtol = 3
        self.failtol = max(5, self.dim)
        self.n_evals = 0
        
        # hypers for each trust region
        self.hypers = [{} for _ in range(self.n_trust_regions)]
        
        # initialize parameters
        self._restart()
        
    def _restart(self):
        """restart optimization by resetting counters and trust regions."""
        if self.train_x is None:
            # initialize empty datasets
            self.train_x = torch.zeros((0, self.dim), device=self.device, dtype=self.dtype)
            self.train_y = torch.zeros((0, 1), device=self.device, dtype=self.dtype)
            self.tr_idx = torch.zeros((0, 1), dtype=torch.long, device=self.device)
            self.best_value = float("-inf")
            self.best_point = None
            self.init_value = None
        
        # trust region parameters - reset failcount and succcount for each trust region
        self.failcount = torch.zeros(self.n_trust_regions, device=self.device)
        self.succcount = torch.zeros(self.n_trust_regions, device=self.device)
        self.length = self.length_init * torch.ones(self.n_trust_regions, device=self.device)
    
    def _adjust_length(self, fX_next, tr_idx):
        """adjust trust region size based on success or failure."""
        # get maximum value for this trust region
        tr_indices = (self.tr_idx.squeeze() == tr_idx).nonzero(as_tuple=True)[0]
        fX_max = self.train_y[tr_indices].max()
        
        # check for sufficient improvement
        if fX_next.max() > fX_max + 1e-3 * abs(fX_max):
            self.succcount[tr_idx] += 1
            self.failcount[tr_idx] = 0
        else:
            self.succcount[tr_idx] = 0
            self.failcount[tr_idx] += len(fX_next)
        
        # expand trust region if enough successes
        if self.succcount[tr_idx] == self.succtol:
            self.length[tr_idx] = min(2.0 * self.length[tr_idx], self.length_max)
            self.succcount[tr_idx] = 0
        # shrink trust region if enough failures
        elif self.failcount[tr_idx] >= self.failtol:
            self.length[tr_idx] /= 2.0
            self.failcount[tr_idx] = 0
    
    def _to_unit_cube(self, x):
        """transform from original space to [0, 1]^d unit cube."""
        x_norm = (x - self.bounds[0]) / (self.bounds[1] - self.bounds[0])
        return x_norm.to(dtype=self.dtype)
    
    def _from_unit_cube(self, x):
        """transform from [0, 1]^d unit cube to original space."""
        x_orig = x * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        return x_orig.to(dtype=self.dtype)
    
    def _latin_hypercube(self, n_pts):
        """generate latin hypercube samples in [0, 1]^d."""
        if self.random_state is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.random_state)
        else:
            generator = None
            
        # basic latin hypercube implementation with center perturbation
        x = torch.zeros((n_pts, self.dim), device=self.device, dtype=self.dtype)
        centers = (1.0 + 2.0 * torch.arange(n_pts, device=self.device, dtype=self.dtype)) / float(2 * n_pts)
        
        for i in range(self.dim):
            # shuffle the center locations for each dimension
            if generator is not None:
                perm = torch.randperm(n_pts, device=self.device, generator=generator)
            else:
                perm = torch.randperm(n_pts, device=self.device)
            x[:, i] = centers[perm]
        
        # add perturbations within each box
        if generator is not None:
            pert = (torch.rand(n_pts, self.dim, device=self.device, generator=generator, dtype=self.dtype) - 0.5) / float(n_pts)
        else:
            pert = (torch.rand(n_pts, self.dim, device=self.device, dtype=self.dtype) - 0.5) / float(n_pts)
        x += pert
        
        return x
    
    def _update_model(self, X, y, tr_idx, hypers=None):
        """train gp model for a specific trust region."""
        # ensure consistent dtypes
        X = X.to(dtype=self.dtype)
        y = y.to(dtype=self.dtype)
        
        # standardize function values
        mu, sigma = y.median(), y.std()
        sigma = 1.0 if sigma < 1e-6 else sigma
        y_norm = (y - mu) / sigma
        
        # ensure y_norm has the correct shape (2D tensor)
        if y_norm.dim() == 1:
            y_norm = y_norm.unsqueeze(-1)
        
        # create hyper parameter bounds
        noise_constraint = Interval(5e-4, 0.2)
        if self.use_ard:
            lengthscale_constraint = Interval(0.005, 2.0)
        else:
            lengthscale_constraint = Interval(0.005, math.sqrt(X.shape[1]))
        outputscale_constraint = Interval(0.05, 20.0)
        
        # create likelihood and model
        likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=noise_constraint)
        covar_module = ScaleKernel(
            MaternKernel(
                nu=2.5,
                ard_num_dims=X.shape[1] if self.use_ard else None,
                lengthscale_constraint=lengthscale_constraint,
            ),
            outputscale_constraint=outputscale_constraint,
        )

        # explicitly set model to the right dtype
        model = SingleTaskGP(X, y_norm, covar_module=covar_module, likelihood=likelihood)
        
        # initialize hypers if available
        if hypers:
            model.load_state_dict(hypers)
        
        # fit model
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        
        # skip training if we have saved hypers
        if not hypers:
            with gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
                fit_gpytorch_mll(mll, options={"maxiter": self.n_training_steps, "disp": False})
        
        return model, mu, sigma
    
    def _create_candidates(self, tr_idx):
        """generate candidate points for a specific trust region."""
        # get data for this trust region
        tr_indices = (self.tr_idx.squeeze() == tr_idx).nonzero(as_tuple=True)[0]
        
        # if no points in this trust region, initialize it
        if len(tr_indices) == 0:
            self._initialize_tr(tr_idx)
            tr_indices = (self.tr_idx.squeeze() == tr_idx).nonzero(as_tuple=True)[0]
        
        X = self.train_x[tr_indices]
        y = self.train_y[tr_indices]
        
        # normalize to unit cube
        X_norm = self._to_unit_cube(X)
        
        # fit gp model
        n_training = 0 if self.hypers[tr_idx] else self.n_training_steps
        model, mu, sigma = self._update_model(X_norm, y, tr_idx, hypers=self.hypers[tr_idx])
        
        # save state dict if we did training
        if n_training > 0:
            self.hypers[tr_idx] = model.state_dict()
        
        # pick the best point as center
        center_idx = torch.argmax(y.view(-1))
        x_center = X_norm[center_idx].unsqueeze(0)
        
        # get lengthscales for creating the trust region
        lengthscales = model.covar_module.base_kernel.lengthscale.detach().to(dtype=self.dtype)
        if self.use_ard:
            lengthscales = lengthscales.squeeze()
        else:
            lengthscales = torch.ones(self.dim, device=self.device, dtype=self.dtype) * lengthscales.item()
        
        # normalize lengthscales
        ls_sum = lengthscales.sum()
        lengthscales = lengthscales / lengthscales.mean()
        lengthscales = lengthscales / torch.pow(torch.prod(lengthscales), 1.0 / self.dim)
        
        # create trust region boundaries
        lb = torch.clamp(x_center - 0.5 * self.length[tr_idx] * lengthscales, 0.0, 1.0)
        ub = torch.clamp(x_center + 0.5 * self.length[tr_idx] * lengthscales, 0.0, 1.0)
        
        # draw sobol samples in trust region
        sobol = SobolEngine(self.dim, scramble=True, seed=int(torch.rand(1).item() * 1000))
        pert = sobol.draw(self.n_cand).to(device=self.device, dtype=self.dtype)
        pert = lb + (ub - lb) * pert
        
        # create perturbation mask
        prob_perturb = min(20.0 / self.dim, 1.0)
        mask = torch.rand(self.n_cand, self.dim, device=self.device) <= prob_perturb
        ind_unperturbed = (mask.sum(dim=1) == 0).nonzero(as_tuple=True)[0]
        
        # ensure at least one dimension is perturbed
        if len(ind_unperturbed) > 0:
            random_dims = torch.randint(0, self.dim, (len(ind_unperturbed),), device=self.device)
            mask[ind_unperturbed, random_dims] = 1
        
        # create candidate points
        X_cand = x_center.repeat(self.n_cand, 1)
        X_cand[mask] = pert[mask]
        
        # sample from posterior
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(self.max_cholesky_size):
            posterior = model.posterior(X_cand)
            samples = posterior.sample(torch.Size([self.batch_size]))
        
        # Ensure dimensions are (batch_size, n_cand)
        samples = samples.reshape(self.batch_size, self.n_cand)
        
        # denormalize samples
        samples = mu + sigma * samples
        
        return X_cand, samples
    
    def _select_candidates(self, X_cand, y_cand, tr_indices):
        """select best candidates from all trust regions."""
        X_next = torch.zeros((self.batch_size, self.dim), device=self.device, dtype=self.dtype)
        tr_next = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        
        # Reshape to (n_trust_regions, n_cand, batch_size) to match original
        y_cand = y_cand.reshape(len(tr_indices), self.n_cand, self.batch_size)
        
        for i in range(self.batch_size):
            # find best point across all trust regions
            values = y_cand[:, :, i].view(-1)  # flatten all values
            best_idx = torch.argmax(values)
            
            # convert to trust region and point indices
            tr_idx = best_idx // self.n_cand
            point_idx = best_idx % self.n_cand
            
            # select point
            X_next[i] = X_cand[tr_idx, point_idx]
            tr_next[i] = tr_indices[tr_idx]
            
            # make sure we don't pick this point again
            y_cand[tr_idx, point_idx, i] = float('-inf')
        
        return X_next, tr_next
    
    def _evaluate_batch(self, X_batch):
        """evaluate objective function on a batch of points."""
        # Explicitly convert to correct dtype before evaluation
        X_batch = X_batch.to(dtype=self.dtype)
        y_batch = torch.zeros((len(X_batch), 1), device=self.device, dtype=self.dtype)
        
        for i, x in enumerate(X_batch):
            try:
                # Call objective with properly typed input
                y_val = self.objective(x)
                
                # ensure y_val is a tensor and has the right shape and dtype
                if not isinstance(y_val, torch.Tensor):
                    y_val = torch.tensor(y_val, device=self.device, dtype=self.dtype)
                else:
                    y_val = y_val.to(device=self.device, dtype=self.dtype)
                
                # ensure it's a scalar value
                if y_val.dim() > 0:
                    y_val = y_val.squeeze()
                
                if torch.isnan(y_val) or torch.isinf(y_val):
                    y_val = torch.tensor(float('-inf'), device=self.device, dtype=self.dtype)
            except Exception as e:
                y_val = torch.tensor(float('-inf'), device=self.device, dtype=self.dtype)
                
            y_batch[i, 0] = y_val
            
            # update best point if needed
            if y_val > self.best_value:
                self.best_value = y_val.item()
                self.best_point = x.clone()
                
        return y_batch
    
    def _initialize_tr(self, tr_idx):
        """initialize a trust region with random points."""
        # generate latin hypercube samples in [0, 1]^d
        X_init = self._latin_hypercube(self.n_init)
        
        # transform to original space
        X_init = self._from_unit_cube(X_init)
        
        # evaluate points
        y_init = self._evaluate_batch(X_init)
        
        # add to dataset with proper shapes
        if self.train_x is None:
            self.train_x = X_init
            self.train_y = y_init
            self.tr_idx = tr_idx * torch.ones(self.n_init, 1, dtype=torch.long, device=self.device)
        else:
            self.train_x = torch.cat([self.train_x, X_init])
            self.train_y = torch.cat([self.train_y, y_init])
            tr_indices = tr_idx * torch.ones(self.n_init, 1, dtype=torch.long, device=self.device)
            self.tr_idx = torch.cat([self.tr_idx, tr_indices])
        
        # update best point
        best_idx = torch.argmax(y_init.view(-1))
        best_value = y_init[best_idx].item()
        
        if best_value > self.best_value:
            self.best_value = best_value
            self.best_point = X_init[best_idx].clone()
        
        # set initial value if this is the first trust region
        if self.init_value is None:
            self.init_value = self.best_value
        
        self.n_evals += self.n_init
        
        return y_init.max().item()
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None and self.init_value is not None:
            # calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
    
    def optimize(self, n_iterations=50):
        """run the turbo-m optimization process."""
        # initialize
        if self.train_x is None:
            self._restart()
            # initialize all trust regions
            for tr_idx in range(self.n_trust_regions):
                min_value = self._initialize_tr(tr_idx)
        
        # track gap and regret values at each iteration
        gap_values = []
        regret_values = []
        
        # calculate initial gap and regret if optimal value is available
        if self.optimal_value is not None and self.init_value is not None:
            initial_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
            initial_regret = self.optimal_value - self.best_value
            gap_values.append(initial_gap)
            regret_values.append(initial_regret)
        
        # main optimization loop with progress bar
        with tqdm(total=n_iterations, desc="turbo-m") as pbar:
            for i in range(n_iterations):
                iter_start = time.time()
                
                # keep track of active trust regions
                active_trs = []
                for tr_idx in range(self.n_trust_regions):
                    # check if this trust region is still active (length > length_min)
                    if self.length[tr_idx] >= self.length_min:
                        active_trs.append(tr_idx)
                
                if len(active_trs) == 0:
                    pbar.write("all trust regions converged, restarting")
                    self._restart()
                    # reinitialize trust regions
                    for tr_idx in range(self.n_trust_regions):
                        self._initialize_tr(tr_idx)
                    active_trs = list(range(self.n_trust_regions))
                
                # generate candidates for each active trust region
                X_cand_list = []
                y_cand_list = []
                
                for tr_idx in active_trs:
                    try:
                        X_cand, y_cand = self._create_candidates(tr_idx)
                        X_cand_list.append(X_cand)
                        y_cand_list.append(y_cand)
                    except Exception as e:
                        pbar.write(f"error creating candidates for TR-{tr_idx}: {str(e)}")
                
                if len(X_cand_list) == 0:
                    pbar.write("failed to create candidates, skipping iteration")
                    continue
                
                # stack candidates
                X_cand_all = torch.stack(X_cand_list)
                y_cand_all = torch.stack(y_cand_list)
                
                # select best candidates
                active_tr_tensor = torch.tensor(active_trs, device=self.device, dtype=torch.long)
                X_next, tr_next = self._select_candidates(X_cand_all, y_cand_all, active_tr_tensor)
                
                # transform to original space
                X_next = self._from_unit_cube(X_next)
                
                # evaluate batch
                y_next = self._evaluate_batch(X_next)
                
                # update dataset
                self.train_x = torch.cat([self.train_x, X_next])
                self.train_y = torch.cat([self.train_y, y_next])
                self.tr_idx = torch.cat([self.tr_idx, tr_next.unsqueeze(1)])
                
                # update trust regions
                for tr_idx in range(self.n_trust_regions):
                    # find points from this batch that belong to this trust region
                    batch_tr_indices = (tr_next == tr_idx).nonzero(as_tuple=True)[0]
                    if len(batch_tr_indices) > 0:
                        # adjust trust region
                        self._adjust_length(y_next[batch_tr_indices], tr_idx)
                        # clear hypers if new points were added
                        self.hypers[tr_idx] = {}
                        
                # check for converged trust regions and restart them
                for tr_idx in range(self.n_trust_regions):
                    if self.length[tr_idx] < self.length_min:
                        pbar.write(f"TR-{tr_idx} converged, restarting")
                        
                        # reset trust region
                        self.length[tr_idx] = self.length_init
                        self.succcount[tr_idx] = 0
                        self.failcount[tr_idx] = 0
                        self.hypers[tr_idx] = {}
                        
                        # mark existing points as inactive (-1)
                        tr_indices = (self.tr_idx.squeeze() == tr_idx).nonzero(as_tuple=True)[0]
                        self.tr_idx[tr_indices] = -1
                        
                        # initialize new points for this trust region
                        self._initialize_tr(tr_idx)
                
                # update progress
                self.n_evals += self.batch_size
                postfix = self._calculate_metrics(self.best_value, iter_start)
                postfix['n_evals'] = self.n_evals
                pbar.set_postfix(postfix)
                pbar.update(1)
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
        
        # ensure we have n_iterations + 1 values (including initial)
        if len(gap_values) < n_iterations + 1:
            # pad with the last value if needed
            last_gap = gap_values[-1] if gap_values else 0.0
            last_regret = regret_values[-1] if regret_values else 0.0
            while len(gap_values) < n_iterations + 1:
                gap_values.append(last_gap)
                regret_values.append(last_regret)
        
        return self.best_point, self.best_value, gap_values, regret_values


# =============================================================================
# VanillaBO
# =============================================================================
class VanillaBO:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        acq_func_type: str = "ei",
        num_restarts: int = 10,
        raw_samples: int = 512,
        optimize_hypers: bool = True,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize vanilla bayesian optimization.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            acq_func_type: acquisition function type ('ei' for expected improvement)
            num_restarts: number of restarts for acquisition function optimization
            raw_samples: number of samples for acquisition function optimization
            optimize_hypers: whether to optimize hyperparameters
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device)  # ensure bounds are on the correct device
        self.n_init = n_init
        self.batch_size = batch_size
        self.acq_func_type = acq_func_type
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.optimize_hypers = optimize_hypers
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.model = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
    def _initialize_random(self):
        """initialize with random points."""
        # set random seed for reproducibility if provided
        if self.random_state is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.random_state)
            x = torch.rand(self.n_init, self.dim, device=self.device, generator=generator)
        else:
            x = torch.rand(self.n_init, self.dim, device=self.device)
            
        x = x * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        y = torch.tensor([self.objective(xi) for xi in x], device=self.device).unsqueeze(-1)
        
        self.train_x = x
        self.train_y = y
        
        best_idx = torch.argmax(y)
        self.best_value = y[best_idx].item()
        self.best_point = x[best_idx]
        self.init_value = self.best_value  # store initial best value for gap calculation
        
    def _update_model(self):
        """update and fit gp model."""
        self.model = SingleTaskGP(self.train_x, self.train_y)
        self.model = self.model.to(self.device)  # ensure model is on the correct device
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        
        # use higher maxiter to ensure convergence
        fit_gpytorch_mll(mll, options={"maxiter": 1000, "disp": False})
        
    def _optimize_acquisition_function(self):
        """optimize the acquisition function and return the next point to evaluate."""
        # ensure model is in evaluation mode
        self.model.eval()
        
        # create acquisition function (expected improvement by default)
        if self.acq_func_type == "ei":
            acq_func = ExpectedImprovement(
                model=self.model,
                best_f=self.train_y.max().item(),
                maximize=True
            )
        else:
            raise NotImplementedError(f"Acquisition function {self.acq_func_type} not implemented")
        
        # optimize acquisition function
        candidates, _ = optimize_acqf(
            acq_function=acq_func,
            bounds=self.bounds,
            q=self.batch_size,
            num_restarts=self.num_restarts,
            raw_samples=self.raw_samples,
            options={"batch_limit": 5, "maxiter": 200},
        )
        
        # get the best candidate
        new_x = candidates[0]  # take first candidate if batch_size > 1
        return new_x
    
    def _evaluate_point(self, x, pbar=None):
        """evaluate objective at point x with validation and error handling."""
        try:
            y_val = self.objective(x)
            if torch.isnan(y_val) or torch.isinf(y_val):
                if pbar: pbar.write(f"invalid objective value at point, skipping")
                return None
        except Exception as e:
            if pbar: pbar.write(f"objective evaluation failed, skipping")
            return None
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)
        
    def _update_dataset(self, x, y, pbar=None):
        """update dataset with new point and update best if needed."""
        if torch.isnan(x).any() or torch.isnan(y).any():
            if pbar: pbar.write("nan in data, skipping update")
            return False
            
        self.train_x = torch.cat([self.train_x, x.unsqueeze(0) if x.dim() == 1 else x])
        self.train_y = torch.cat([self.train_y, y])
        
        if y > self.best_value:
            self.best_value = y.item()
            self.best_point = x.clone()
        
        try:    
            self._update_model()
            return True
        except RuntimeError as e:
            if pbar: pbar.write(f"model update failed: {str(e)}")
            # remove the point we just added to prevent corrupting the model
            self.train_x = self.train_x[:-1]
            self.train_y = self.train_y[:-1]
            return False
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None:
            # calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
    
    def optimize(self, n_iterations=50):
        """run the vanilla bo optimization process."""
        # initialize if needed
        if self.train_x is None:
            self._initialize_random()
            
        self._update_model()
        
        # track gap and regret values at each iteration
        gap_values = []
        regret_values = []
        
        # calculate initial gap and regret if optimal value is available
        if self.optimal_value is not None:
            initial_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
            initial_regret = self.optimal_value - self.best_value
            gap_values.append(initial_gap)
            regret_values.append(initial_regret)
        
        # main optimization loop with progress bar
        with tqdm(total=n_iterations, desc="progress") as pbar:
            for i in range(n_iterations):
                iter_start = time.time()
                
                try:
                    # optimize acquisition function to get next point to evaluate
                    next_x = self._optimize_acquisition_function()
                    
                    # evaluate objective at the new point
                    y = self._evaluate_point(next_x, pbar)
                    if y is None:
                        continue
                        
                    # update dataset with new observation
                    self._update_dataset(next_x, y, pbar)
                    
                    # update progress display
                    postfix = self._calculate_metrics(self.best_value, iter_start)
                    pbar.set_postfix(postfix)
                    
                except RuntimeError as e:
                    pbar.write(f"error in optimization step: {str(e)}")
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
                
                # update progress
                pbar.update(1)
                
        return self.best_point, self.best_value, gap_values, regret_values

# =============================================================================
# MinUCB
# =============================================================================
class Local_acquisition(botorch.acquisition.AnalyticAcquisitionFunction):
    """single-outcome ucb acquisition function.

    uses the posterior mean plus beta times the posterior standard deviation.
    """
    
    def __init__(self, model, beta=3.0, **kwargs):
        """initialize.
        
        args:
            model: the model
            beta: the beta parameter for trading off exploration and exploitation
        """
        super().__init__(model=model, **kwargs)
        self.beta = beta
    
    @botorch.utils.transforms.t_batch_mode_transform(expected_q=1)
    def forward(self, x):
        """evaluate the maximizing ucb on the candidate set x.
        
        args:
            x: a `(b) x 1 x d`-dim tensor of `(b)` t-batches of `d`-dim design points
        
        returns:
            a `(b)`-dim tensor of ucb values at the given design points `x`.
        """
        posterior = self.model.posterior(x)
        return posterior.mean.view(x.shape[:-2]) + self.beta * posterior.variance.sqrt().view(x.shape[:-2])

class MinUCB:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        delta: float = 0.1,
        explore_interval: int = 5,
        num_restarts: int = 10,
        raw_samples: int = 512,
        beta: float = 3.0,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize minucb optimizer.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            delta: neighborhood range for local exploration
            explore_interval: frequency of global exploration steps
            num_restarts: number of restarts for acquisition optimization
            raw_samples: number of samples for acquisition optimization
            beta: exploration coefficient for ucb
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device)
        self.n_init = n_init
        self.batch_size = batch_size
        self.delta = delta
        self.explore_interval = explore_interval
        self.num_restarts = num_restarts
        self.raw_samples = raw_samples
        self.beta = beta
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.model = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        self.iteration = 0
        
    def _initialize_random(self):
        """initialize with random points."""
        # set random seed for reproducibility if provided
        if self.random_state is not None:
            generator = torch.Generator(device=self.device).manual_seed(self.random_state)
            x = torch.rand(self.n_init, self.dim, device=self.device, generator=generator)
        else:
            x = torch.rand(self.n_init, self.dim, device=self.device)
            
        # scale to bounds
        bounds_diff = (self.bounds[1] - self.bounds[0]).to(self.device)
        bounds_min = self.bounds[0].to(self.device)
        x = x * bounds_diff + bounds_min
        
        y = torch.tensor([self.objective(xi) for xi in x], device=self.device).unsqueeze(-1)
        
        self.train_x = x
        self.train_y = y
        
        best_idx = torch.argmax(y)
        self.best_value = y[best_idx].item()
        self.best_point = x[best_idx]
        self.init_value = self.best_value  # store initial best value for gap calculation
        
    def _update_model(self):
        """update and fit gp model."""
        covar_module = get_matern_kernel_with_gamma_prior(ard_num_dims=self.train_x.shape[-1])
        self.model = SingleTaskGP(self.train_x, self.train_y, covar_module=covar_module)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        
        # use higher maxiter to ensure convergence
        fit_gpytorch_mll(mll, options={"maxiter": 1000, "disp": False})
        
    def _evaluate_point(self, x, pbar=None):
        """evaluate objective at point x with validation and error handling."""
        try:
            y_val = self.objective(x)
            if torch.isnan(y_val) or torch.isinf(y_val):
                if pbar: pbar.write(f"invalid objective value at point, skipping")
                return None
        except Exception as e:
            if pbar: pbar.write(f"objective evaluation failed, skipping")
            return None
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)
        
    def _update_dataset(self, x, y, pbar=None):
        """update dataset with new point and update best if needed."""
        if torch.isnan(x).any() or torch.isnan(y).any():
            if pbar: pbar.write("nan in data, skipping update")
            return False
            
        self.train_x = torch.cat([self.train_x, x.unsqueeze(0) if x.dim() == 1 else x])
        self.train_y = torch.cat([self.train_y, y])
        
        if y > self.best_value:
            self.best_value = y.item()
            self.best_point = x.clone()
        
        try:    
            self._update_model()
            return True
        except RuntimeError as e:
            if pbar: pbar.write(f"model update failed: {str(e)}")
            # remove the point we just added to prevent corrupting the model
            self.train_x = self.train_x[:-1]
            self.train_y = self.train_y[:-1]
            return False
    
    def _optimize_acquisition(self, local_bounds=None):
        """optimize the acquisition function and return the candidate point."""
        if local_bounds is None:
            # use global bounds
            acq_bounds = self.bounds
        else:
            # use local bounds
            acq_bounds = local_bounds
        
        # create acquisition function
        acq_function = Local_acquisition(model=self.model, beta=self.beta)
        
        # optimize acquisition function
        try:
            candidate, _ = optimize_acqf(
                acq_function=acq_function,
                bounds=acq_bounds,
                q=self.batch_size,
                num_restarts=self.num_restarts,
                raw_samples=self.raw_samples,
                options={"batch_limit": 5},
            )
            return candidate
        except RuntimeError as e:
            # fallback to random sampling within bounds if optimization fails
            rand_x = torch.rand(self.batch_size, self.dim, device=self.device)
            rand_x = rand_x * (acq_bounds[1] - acq_bounds[0]) + acq_bounds[0]
            return rand_x
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None:
            # calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
    
    def optimize(self, n_iterations=50):
        """run the minucb optimization process."""
        # initialize
        if self.train_x is None:
            self._initialize_random()
        
        self._update_model()
        
        # track gap and regret values at each iteration
        gap_values = []
        regret_values = []
        
        # calculate initial gap and regret if optimal value is available
        if self.optimal_value is not None:
            initial_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
            initial_regret = self.optimal_value - self.best_value
            gap_values.append(initial_gap)
            regret_values.append(initial_regret)
        
        # main optimization loop with progress bar
        with tqdm(total=n_iterations, desc="progress") as pbar:
            for i in range(n_iterations):
                iter_start = time.time()
                current_x = self.best_point.clone()
                
                # determine if this is a global or local exploration step
                is_global_step = (self.iteration % self.explore_interval == 0)
                
                if is_global_step:
                    # global exploration step - use full bounds
                    candidates = self._optimize_acquisition()
                else:
                    # local exploration step - use local bounds
                    local_bounds = torch.stack([
                        torch.max(self.bounds[0], current_x - self.delta),
                        torch.min(self.bounds[1], current_x + self.delta)
                    ])
                    candidates = self._optimize_acquisition(local_bounds)
                
                # evaluate candidates and update
                for j in range(candidates.shape[0]):
                    candidate = candidates[j]
                    y = self._evaluate_point(candidate, pbar)
                    if y is not None:
                        self._update_dataset(candidate, y, pbar)
                
                # update iteration counter
                self.iteration += 1
                
                # update progress display
                postfix = self._calculate_metrics(self.best_value, iter_start)
                pbar.set_postfix(postfix)
                pbar.update(1)
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
                
        return self.best_point, self.best_value, gap_values, regret_values


# =============================================================================
# RandomSearch
# =============================================================================
class RandomSearch:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None
    ):
        """
        initialize random search optimizer.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            device: device to run computations on
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
        """
        self.objective = objective
        self.bounds = bounds.to(device)  # ensure bounds are on the correct device
        self.n_init = n_init
        self.batch_size = batch_size
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        
        # set random seeds for reproducibility
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)
            self.generator = torch.Generator(device=self.device).manual_seed(self.random_state)
        else:
            self.generator = None
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
    def _initialize_random(self):
        """initialize with random points."""
        # use the seeded generator if available
        if self.generator is not None:
            x = torch.rand(self.n_init, self.dim, device=self.device, generator=self.generator)
        else:
            x = torch.rand(self.n_init, self.dim, device=self.device)
            
        x = x * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        y = torch.tensor([self.objective(xi) for xi in x], device=self.device).unsqueeze(-1)
        
        self.train_x = x
        self.train_y = y
        
        best_idx = torch.argmax(y)
        self.best_value = y[best_idx].item()
        self.best_point = x[best_idx]
        self.init_value = self.best_value  # store initial best value for gap calculation
        
    def _sample_random_points(self, n_points):
        """sample random points within bounds."""
        # use the seeded generator if available
        if self.generator is not None:
            x = torch.rand(n_points, self.dim, device=self.device, generator=self.generator)
        else:
            x = torch.rand(n_points, self.dim, device=self.device)
            
        return x * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
    
    def _evaluate_point(self, x, pbar=None):
        """evaluate objective at point x with validation and error handling."""
        try:
            y_val = self.objective(x)
            if torch.isnan(y_val) or torch.isinf(y_val):
                if pbar: pbar.write(f"invalid objective value at point, skipping")
                return None
        except Exception as e:
            if pbar: pbar.write(f"objective evaluation failed, skipping")
            return None
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)
        
    def _update_dataset(self, x, y, pbar=None):
        """update dataset with new point and update best if needed."""
        if torch.isnan(x).any() or torch.isnan(y).any():
            if pbar: pbar.write("nan in data, skipping update")
            return False
            
        self.train_x = torch.cat([self.train_x, x.unsqueeze(0) if x.dim() == 1 else x])
        self.train_y = torch.cat([self.train_y, y])
        
        if y > self.best_value:
            self.best_value = y.item()
            self.best_point = x.clone()
            
        return True
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        # calculate gap if optimal value is provided
        gap = None
        if self.optimal_value is not None:
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            
        # calculate regret
        regret = None
        if self.optimal_value is not None:
            regret = self.optimal_value - best_value
            
        # calculate time elapsed
        time_elapsed = time.time() - start_time
        
        return gap, regret, time_elapsed
        
    def optimize(self, n_iterations=50):
        """
        run random search optimization.
        
        args:
            n_iterations: number of iterations to run
            
        returns:
            best_point: best point found
            best_value: best value found
            gaps: list of gap values over iterations
            regrets: list of regret values over iterations
        """
        # initialize with random points
        self._initialize_random()
        
        # initialize progress bar
        pbar = tqdm(total=n_iterations, desc="optimizing")
        
        # initialize metrics
        gaps = []
        regrets = []
        start_time = time.time()
        
        # calculate initial metrics
        gap, regret, _ = self._calculate_metrics(self.best_value, start_time)
        if gap is not None:
            gaps.append(gap)
        if regret is not None:
            regrets.append(regret)
        
        # run optimization
        for i in range(n_iterations):
            # sample random points
            x = self._sample_random_points(self.batch_size)
            
            # evaluate points
            y = self._evaluate_point(x, pbar)
            if y is not None:
                self._update_dataset(x, y, pbar)
                
            # calculate metrics
            gap, regret, _ = self._calculate_metrics(self.best_value, start_time)
            if gap is not None:
                gaps.append(gap)
            if regret is not None:
                regrets.append(regret)
                
            # update progress bar
            pbar.update(1)
            pbar.set_postfix({
                "best": f"{self.best_value:.4f}",
                "gap": f"{gap:.4f}" if gap is not None else "n/a",
                "regret": f"{regret:.4f}" if regret is not None else "n/a"
            })
            
        pbar.close()
        
        return self.best_point, self.best_value, gaps, regrets


# =============================================================================
# DerivedGP (used by ZORD)
# =============================================================================
class DerivedGP:
    def __init__(self, lengthscale=1.0, outputscale=1.0, noise_var=1e-4, max_points=150):
        self.ell = lengthscale
        self.sf2 = outputscale
        self.noise_var = noise_var
        self.max_points = max_points
        self.a = (5.0 ** 0.5) / lengthscale
        self.c0 = 5.0 * outputscale / (3.0 * lengthscale ** 2)
        self.X = None
        self.alpha = None
        self.K_inv = None

    def _kernel(self, r):
        a = self.a
        return self.sf2 * (1 + a * r + (a ** 2 / 3.0) * r ** 2) * torch.exp(-a * r)

    def _kernel_deriv_over_r(self, r):
        """k'(r) / r; finite (and correctly -> 0) as r -> 0."""
        a = self.a
        return -self.sf2 * (a ** 2 / 3.0) * (1 + a * r) * torch.exp(-a * r)

    def fit(self, X, y, center):
        """X: (t, d) trajectory inputs, y: (t,) observed values, `center`:
        (d,) point around which to keep the nearest `max_points` points."""
        if X.shape[0] > self.max_points:
            dists = (X - center.unsqueeze(0)).norm(dim=1)
            idx = torch.topk(-dists, self.max_points).indices
            X, y = X[idx], y[idx]
        self.X = X
        diffs = X.unsqueeze(0) - X.unsqueeze(1)
        R = diffs.norm(dim=-1)
        K = self._kernel(R) + self.noise_var * torch.eye(X.shape[0], device=X.device, dtype=X.dtype)
        L = torch.linalg.cholesky(K)
        self.alpha = torch.cholesky_solve(y.unsqueeze(1), L).squeeze(1)
        self.K_inv = torch.cholesky_inverse(L)
        return self

    def grad_mean(self, x):
        diffs = x.unsqueeze(0) - self.X  # (t, d)
        r = diffs.norm(dim=1)
        coef = self._kernel_deriv_over_r(r) * self.alpha
        return (coef.unsqueeze(1) * diffs).sum(dim=0)

    def confidence(self, x):
        """Returns ||d_sigma2(x)||_2 (spectral norm), the uncertainty measure
        gating dynamic virtual updates (Sec. 3.2)."""
        t, d = self.X.shape
        diffs = x.unsqueeze(0) - self.X
        r = diffs.norm(dim=1)
        coef = self._kernel_deriv_over_r(r)
        J = coef.unsqueeze(1) * diffs  # (t, d)
        if d > t:
            # an orthogonal complement to span(J) always exists in R^d, where
            # d_sigma2 acts as c0 * I; this dominates the spectral norm.
            return torch.tensor(self.c0, device=x.device, dtype=x.dtype)
        JJt = J @ J.t()
        evals, evecs = torch.linalg.eigh(self.K_inv)
        evals = evals.clamp_min(0.0)
        A_half = evecs @ torch.diag(evals.sqrt()) @ evecs.t()
        M = A_half @ JJt @ A_half
        lam_min_M = torch.linalg.eigvalsh(M).min().clamp(min=0.0, max=self.c0)
        return self.c0 - lam_min_M


# =============================================================================
# GLD
# =============================================================================
class GLD(BaseAttackOptimizer):
    name = "GLD"

    def __init__(self, max_radius=None, min_radius=None, n_scales=None,
                 n_samples_per_scale=1):
        self.max_radius = max_radius
        self.min_radius = min_radius
        self.n_scales = n_scales
        self.k = n_samples_per_scale

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        d = rescaler.d
        R = self.max_radius or rescaler.scale
        r_min = self.min_radius or (R / (2 ** 10))
        n_scales = self.n_scales or max(1, int(torch.log2(torch.tensor(R / r_min)).item()))

        u = rescaler.center().to(device)
        f_best = objective(rescaler.to_attack_space(u))

        while objective.num_queries < query_budget and not objective.success:
            best_cand, best_f = None, f_best
            for k in range(n_scales):
                radius = R * (2.0 ** (-k))
                for _ in range(self.k):
                    if objective.num_queries >= query_budget or objective.success:
                        break
                    direction = torch.randn(d, device=device, generator=gen)
                    direction = direction / direction.norm()
                    cand = (u + radius * direction).clamp(0.0, rescaler.scale)
                    f_cand = objective(rescaler.to_attack_space(cand))
                    if f_cand < best_f:
                        best_f, best_cand = f_cand, cand
                if objective.success or objective.num_queries >= query_budget:
                    break
            if best_cand is not None:
                u, f_best = best_cand, best_f
            else:
                # no improving direction found at any scale; keep exploring
                continue

        return self._result(objective, query_budget)


# =============================================================================
# RGF
# =============================================================================
def sample_orthogonal_directions(n, d, device, generator=None):
    g = torch.randn(d, n, device=device, generator=generator)
    q, _ = torch.linalg.qr(g)
    return q.t()  # (n, d), orthonormal columns of g -> orthonormal rows here

class RGF(BaseAttackOptimizer):
    name = "RGF"

    def __init__(self, n_directions=10, fd_lambda=0.01, lr=0.5,
                 betas=(0.9, 0.999), eps_adam=1e-8):
        self.n = n_directions
        self.lam = fd_lambda
        self.lr = lr
        self.betas = betas
        self.eps_adam = eps_adam

    def estimate_gradient(self, objective, rescaler, u, directions):
        x0 = rescaler.to_attack_space(u)
        f0 = objective(x0)
        g = torch.zeros_like(u)
        for i in range(directions.shape[0]):
            if objective.success:
                break
            ui = directions[i]
            fi = objective(rescaler.to_attack_space(u + self.lam * ui))
            g += ((fi - f0) / self.lam) * ui
        g /= directions.shape[0]
        return g

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        d = rescaler.d
        u = rescaler.center().to(device)
        m = torch.zeros(d, device=device)
        v = torch.zeros(d, device=device)
        t = 0

        while objective.num_queries < query_budget and not objective.success:
            directions = sample_orthogonal_directions(self.n, d, device, gen)
            g = self.estimate_gradient(objective, rescaler, u, directions)
            if objective.success or objective.num_queries >= query_budget:
                break

            t += 1
            b1, b2 = self.betas
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mhat = m / (1 - b1 ** t)
            vhat = v / (1 - b2 ** t)
            u = (u - self.lr * mhat / (vhat.sqrt() + self.eps_adam)).clamp(0.0, rescaler.scale)
            objective(rescaler.to_attack_space(u))  # necessary query

        return self._result(objective, query_budget)


# =============================================================================
# PRGF
# =============================================================================
class PRGF(BaseAttackOptimizer):
    name = "PRGF"

    def __init__(self, n_directions=10, fd_lambda=0.01, lr=0.5,
                 betas=(0.9, 0.999), eps_adam=1e-8, prior_weight=0.5):
        self.n = n_directions
        self.lam = fd_lambda
        self.lr = lr
        self.betas = betas
        self.eps_adam = eps_adam
        self.alpha = prior_weight

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        d = rescaler.d
        u = rescaler.center().to(device)
        m = torch.zeros(d, device=device)
        v = torch.zeros(d, device=device)
        prior = None
        t = 0

        while objective.num_queries < query_budget and not objective.success:
            x0 = rescaler.to_attack_space(u)
            f0 = objective(x0)
            if objective.success or objective.num_queries >= query_budget:
                break

            if prior is not None and prior.norm() > 0:
                prior_dir = prior / prior.norm()
                n_random = max(self.n - 1, 1)
            else:
                prior_dir = None
                n_random = self.n

            rand_dirs = sample_orthogonal_directions(n_random, d, device, gen)
            if prior_dir is not None:
                rand_dirs = rand_dirs - (rand_dirs @ prior_dir).unsqueeze(1) * prior_dir
                norms = rand_dirs.norm(dim=1, keepdim=True).clamp_min(1e-12)
                rand_dirs = rand_dirs / norms

            g_random = torch.zeros(d, device=device)
            n_used = 0
            for i in range(rand_dirs.shape[0]):
                if objective.success or objective.num_queries >= query_budget:
                    break
                ui = rand_dirs[i]
                fi = objective(rescaler.to_attack_space(u + self.lam * ui))
                g_random += ((fi - f0) / self.lam) * ui
                n_used += 1
            if n_used > 0:
                g_random /= n_used

            if objective.success or objective.num_queries >= query_budget:
                break

            if prior_dir is not None:
                fp = objective(rescaler.to_attack_space(u + self.lam * prior_dir))
                g_prior = ((fp - f0) / self.lam) * prior_dir
                g = self.alpha * g_prior + (1 - self.alpha) * g_random
            else:
                g = g_random

            if objective.success or objective.num_queries >= query_budget:
                break

            t += 1
            b1, b2 = self.betas
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mhat = m / (1 - b1 ** t)
            vhat = v / (1 - b2 ** t)
            u = (u - self.lr * mhat / (vhat.sqrt() + self.eps_adam)).clamp(0.0, rescaler.scale)
            prior = g
            objective(rescaler.to_attack_space(u))  # necessary query

        return self._result(objective, query_budget)


# =============================================================================
# ZORD
# =============================================================================
class ZORD(BaseAttackOptimizer):
    name = "ZORD"

    def __init__(self, lr=0.5, betas=(0.9, 0.999), eps_adam=1e-8,
                 confidence_threshold=0.35, v_max=10,
                 lengthscale=1.0, outputscale=1.0, noise_var=1e-4, max_points=150,
                 n_init=10, init_radius=0.5):
        self.lr = lr
        self.betas = betas
        self.eps_adam = eps_adam
        self.c = confidence_threshold
        self.v_max = v_max
        self.gp_kwargs = dict(lengthscale=lengthscale, outputscale=outputscale,
                               noise_var=noise_var, max_points=max_points)
        # A single trajectory point gives an identically-zero derived-GP
        # gradient at that same point (the posterior mean's self-gradient is
        # zero by symmetry), so a handful of small random probes are used to
        # bootstrap a non-degenerate trajectory before the GP-based loop
        # starts. This mirrors the `n_init` warm-start convention used by the
        # BO baselines in this repo (TuRBO/GIBO/MPD/GRAPE) and is not itself a
        # part of Algorithm 2, but is necessary to make it runnable in
        # practice from a single starting point.
        self.n_init = n_init
        self.init_radius = init_radius

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)
        d = rescaler.d
        u = rescaler.center().to(device)
        m = torch.zeros(d, device=device)
        v = torch.zeros(d, device=device)
        t = 0

        f0 = objective(rescaler.to_attack_space(u))
        X_traj = [u.clone()]
        y_traj = [float(f0)]

        n_init = min(self.n_init, max(query_budget - 1, 0))
        for _ in range(n_init):
            if objective.success or objective.num_queries >= query_budget:
                break
            probe = (u + self.init_radius * torch.randn(d, device=device, generator=gen)).clamp(0.0, rescaler.scale)
            fp = objective(rescaler.to_attack_space(probe))
            X_traj.append(probe.clone())
            y_traj.append(float(fp))
            if fp < f0:
                u, f0 = probe, fp

        while objective.num_queries < query_budget and not objective.success:
            X = torch.stack(X_traj)
            y = torch.tensor(y_traj, device=device, dtype=X.dtype)
            gp = DerivedGP(**self.gp_kwargs).fit(X, y, center=u)

            u_tau = u.clone()
            for _ in range(self.v_max):
                g = gp.grad_mean(u_tau)
                t += 1
                b1, b2 = self.betas
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g * g
                mhat = m / (1 - b1 ** t)
                vhat = v / (1 - b2 ** t)
                u_tau = (u_tau - self.lr * mhat / (vhat.sqrt() + self.eps_adam)).clamp(0.0, rescaler.scale)
                if gp.confidence(u_tau).item() > self.c:
                    break

            u = u_tau
            fu = objective(rescaler.to_attack_space(u))  # only the final virtual iterate is queried
            X_traj.append(u.clone())
            y_traj.append(float(fu))

        return self._result(objective, query_budget)


# =============================================================================
# TuRBOAttack
# =============================================================================
class TuRBOAttack(BaseAttackOptimizer):
    def __init__(self, n_trust_regions=1, n_init=10, batch_size=1, **turbo_kwargs):
        self.n_trust_regions = n_trust_regions
        self.n_init = n_init
        self.batch_size = batch_size
        self.turbo_kwargs = turbo_kwargs
        self.name = f"TuRBO-{n_trust_regions}"

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        d = rescaler.d
        bounds = torch.stack([
            torch.full((d,), -objective.eps, dtype=torch.float64),
            torch.full((d,), objective.eps, dtype=torch.float64),
        ]).to(device)

        def obj_fn(x):
            # TuRBO maximizes; the attack loss is minimized, so negate it.
            return -objective(x.to(torch.float32)).to(torch.float64)

        n_init = max(min(self.n_init, query_budget // (self.n_trust_regions + 1)), 1)

        opt = TuRBO(
            objective=obj_fn,
            bounds=bounds,
            n_init=n_init,
            batch_size=self.batch_size,
            n_trust_regions=self.n_trust_regions,
            device=device,
            dtype=torch.float64,
            random_state=seed,
            **self.turbo_kwargs,
        )

        step = max(self.n_trust_regions * self.batch_size, 1)
        max_iterations = max((query_budget * 2) // step, 1)  # generous safety cap
        for _ in range(max_iterations):
            if objective.success or objective.num_queries >= query_budget:
                break
            opt.optimize(1)

        return self._result(objective, query_budget)
