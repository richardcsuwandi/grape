"""
GRAPE: Gradient Refinement and Progress-Aware Exploitation.

Two-stage local BO: (1) gradient refinement via closed-form uncertainty
reduction; (2) progress-aware exploitation maximizing expected decrease
conditional on descent. Install and run via setup.sh.
"""
import torch
import gpytorch
import botorch
from botorch.models import SingleTaskGP
from botorch.models.utils.gpytorch_modules import get_matern_kernel_with_gamma_prior
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
import numpy as np
from tqdm.auto import tqdm
import time
import math

import warnings
warnings.filterwarnings("ignore")

class GRAPE:
    def __init__(
        self,
        objective,
        bounds,
        n_init: int = 5,
        batch_size: int = 1,
        n_exploration: int = 5,
        max_exploit_steps: int = 30,
        progress_threshold: float = 0.005,
        step_size: float = 0.1,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        optimal_value: float = None,
        random_state: int = None,
        adaptive_params: bool = True
    ):
        """
        initialize two-stage local bo.
        
        args:
            objective: the objective function to maximize
            bounds: tensor of bounds for each dimension (2 x d)
            n_init: number of initial random points
            batch_size: number of points to query in parallel
            n_exploration: refinement budget per outer iteration (τ_explore in the paper)
            progress_threshold: early-stop threshold on the progress-aware score (τ_thresh in the paper)
            step_size: step size for gradient ascent (η in the paper)
            optimal_value: optional ground truth optimal value for gap calculations
            random_state: random seed for reproducibility
            adaptive_params: whether to use adaptive parameter setting
        """
        self.objective = objective
        self.bounds = bounds.to(device)
        self.n_init = n_init
        self.batch_size = batch_size
        self.n_exploration = n_exploration
        self.max_exploit_steps = max_exploit_steps
        self.progress_threshold = progress_threshold
        self.step_size = step_size
        self.device = device
        self.optimal_value = optimal_value
        self.random_state = random_state
        self.adaptive_params = adaptive_params
        
        self.dim = bounds.shape[1]
        self.train_x = None
        self.train_y = None
        self.model = None
        self.best_value = float("-inf")
        self.best_point = None
        self.init_value = None
        
        # convergence tracking
        self.improvement_history = []
        self.function_values = []
        self.lengthscales = []
        
        # Add to existing initialization
        self.previous_best_direction = None
        
    def _compute_adaptive_exploration_budget(self):
        """compute adaptive exploration budget based on problem dimensionality and data."""
        if not self.adaptive_params:
            return self.n_exploration
            
        # base number scales with log of dimensionality (theoretical basis)
        n_explore = max(3, int(self.dim * math.log(self.dim + 1) / math.log(10)))
        
        # adjust based on training data size - reduce exploration as we collect more data
        if self.train_x is not None and len(self.train_x) > self.n_init:
            n_points = len(self.train_x)
            # logarithmic reduction with more data points
            reduction_factor = max(0.5, 1.0 - math.log(n_points - self.n_init + 1) / math.log(100))
            n_explore = max(2, int(n_explore * reduction_factor))
            
        # add more exploration for high-dimensional problems
        if self.dim > 10:
            high_dim_factor = min(3.0, 1.0 + (self.dim - 10) / 20)
            n_explore = int(n_explore * high_dim_factor)
            
        return n_explore
        
    def _compute_adaptive_progress_threshold(self):
        """compute adaptive progress threshold (τ_thresh) based on model uncertainty and dimensionality."""
        if not self.adaptive_params:
            return self.progress_threshold
            
        if self.model is None:
            return self.progress_threshold
        
        # get model uncertainty via average posterior variance and lengthscale
        with torch.no_grad():
            try:
                # use lengthscale as indicator of function smoothness
                lengthscale = self.model.covar_module.base_kernel.lengthscale.detach().mean().item()
                
                # adjust threshold based on lengthscale - smaller lengthscale -> higher threshold
                # theoretical basis: more complex functions need more stringent stopping criteria
                adaptive_threshold = max(0.001, min(0.05, self.progress_threshold * (1.0 / lengthscale)))
                
                # scale with dimensionality - higher dimensions need higher threshold
                dim_factor = max(1.0, math.sqrt(self.dim) / 3)
                adaptive_threshold *= dim_factor
                
                # scale with data collection - more data -> we can be more stringent
                if self.train_x is not None and len(self.train_x) > self.n_init:
                    data_factor = min(2.0, math.log(len(self.train_x)) / math.log(self.n_init))
                    adaptive_threshold /= data_factor
                
                return adaptive_threshold
                
            except (AttributeError, RuntimeError):
                # fallback if model parameters aren't accessible
                return self.progress_threshold
    
    def _compute_adaptive_exploit_steps(self):
        """compute adaptive maximum exploitation steps based on problem properties."""
        if not self.adaptive_params:
            return self.max_exploit_steps
            
        # base max steps scales with dimensionality
        max_steps = min(100, max(10, self.dim * 3))
        
        # if we're making consistent improvements, allow more steps
        if len(self.improvement_history) >= 3:
            recent_improvements = self.improvement_history[-3:]
            if all(imp > 0 for imp in recent_improvements):
                improvement_factor = min(3.0, 1.0 + sum(recent_improvements) * 10)
                max_steps = int(max_steps * improvement_factor)
        
        return max_steps
        
    def _initialize_random(self):
        """initialize with random points."""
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
        self.init_value = self.best_value
        
    def _update_model(self):
        """update and fit gp model."""
        covar_module = get_matern_kernel_with_gamma_prior(ard_num_dims=self.train_x.shape[-1])
        self.model = SingleTaskGP(self.train_x, self.train_y, covar_module=covar_module).to(self.device)
        mll = ExactMarginalLogLikelihood(self.model.likelihood, self.model)
        fit_gpytorch_mll(mll)
        
        # store lengthscale for analysis
        try:
            self.lengthscales.append(
                self.model.covar_module.base_kernel.lengthscale.detach().mean().item()
            )
        except (AttributeError, RuntimeError):
            pass
        
    def _compute_gradient_posterior(self, x):
        """compute posterior mean and covariance of the gradient at x."""
        x = x.unsqueeze(0) if x.dim() == 1 else x
        self.model.eval()
        
        # ensure model has prediction strategy
        if self.model.prediction_strategy is None:
            self.model.posterior(x)
            
        # get kernel parameters
        lengthscale = self.model.covar_module.base_kernel.lengthscale.detach().to(dtype=torch.float64)
        outputscale = self.model.covar_module.outputscale.detach().to(dtype=torch.float64)
        
        # compute K_xX_dx analytically
        X = self.train_x.to(dtype=torch.float64)
        x = x.to(dtype=torch.float64)
        n = x.shape[0]
        K_xX = self.model.covar_module(x, X).evaluate()
        
        # reshape for proper matrix multiplication
        diff = (x.view(n, 1, self.dim) - X.view(1, -1, self.dim))
        scaled_diff = diff * K_xX.view(n, -1, 1)
        
        # compute gradient of kernel
        eye_matrix = torch.eye(self.dim, device=self.device, dtype=torch.float64)  # Ensure eye matrix is on correct device
        K_xX_dx = -eye_matrix / lengthscale**2 @ scaled_diff.squeeze(0).t()
        
        # compute K_xx_dx2 (second derivative) analytically
        K_xx_dx2 = eye_matrix / lengthscale**2 * outputscale
        
        # get inverse of K_XX + noise using Cholesky decomposition
        noise = self.model.likelihood.noise.detach().to(dtype=torch.float64)
        K_XX = self.model.covar_module(X, X).evaluate()
        K_XX_noise = K_XX + torch.eye(len(X), device=self.device, dtype=torch.float64) * noise  # Ensure eye matrix is on correct device
        K_XX_chol = torch.linalg.cholesky(K_XX_noise)
        K_XX_inv = torch.cholesky_inverse(K_XX_chol)
        
        # compute posterior mean and covariance
        train_y = self.train_y.to(dtype=torch.float64)
        mean_x = self.model.mean_module(X).to(dtype=torch.float64).unsqueeze(-1)
        residuals = train_y - mean_x
        
        # compute mean gradient
        mean_d = K_xX_dx @ K_XX_inv @ residuals
        mean_d = mean_d.view(-1)
        
        # compute covariance
        variance_d = K_xx_dx2 - K_xX_dx @ K_XX_inv @ K_xX_dx.t()
        variance_d = variance_d.clamp_min(1e-9)
        
        return mean_d, variance_d
    
    def _compute_progress(self, x, v):
        """compute expected conditional ascent for direction v at point x."""
        grad_mean, grad_cov = self._compute_gradient_posterior(x)
        
        v = v.to(dtype=torch.float64)
        if v.dim() > 1:
            v = v.view(-1)
            
        if grad_mean.dim() > 1:
            grad_mean = grad_mean.view(-1)
        
        mu_v = torch.dot(v, grad_mean)
        sigma_v = torch.sqrt(v @ grad_cov @ v)
        gamma_v = mu_v / sigma_v
        
        phi_gamma = torch.exp(-0.5 * gamma_v**2) / torch.sqrt(2 * torch.tensor(torch.pi, dtype=torch.float64, device=self.device))  # Ensure pi tensor is on correct device
        Phi_gamma = 0.5 * (1 + torch.erf(gamma_v / torch.sqrt(torch.tensor(2.0, dtype=torch.float64, device=self.device))))  # Ensure 2.0 tensor is on correct device
        R_gamma = phi_gamma / Phi_gamma
        
        progress = sigma_v * (gamma_v + R_gamma)
        
        return progress
    
    def _optimize_progress(self, x, n_restarts=5):
        """find the optimal ascent direction with warm start."""
        best_progress = float("-inf")
        best_v = None
        
        # Use previous best direction as first initialization if available
        if self.previous_best_direction is not None:
            v = self.previous_best_direction.clone()
            v = v / torch.norm(v)  # Ensure unit norm
            
            # Optimize from warm start
            for _ in range(50):
                v.requires_grad_(True)
                progress = self._compute_progress(x, v)
                grad_v = torch.autograd.grad(progress, v)[0]
                
                with torch.no_grad():
                    v = v + self.step_size * grad_v
                    v = v / torch.norm(v)
                
                if progress > best_progress:
                    best_progress = progress
                    best_v = v.clone()
        
        # Continue with random restarts (using n_restarts-1 if warm start was used)
        remaining_restarts = n_restarts - (1 if self.previous_best_direction is not None else 0)
        
        for i in range(remaining_restarts):
            if self.random_state is not None:
                # Create a deterministic seed based on iteration
                restart_seed = hash(str(self.train_x.shape[0])) % 10000 + self.random_state + i
                generator = torch.Generator(device=self.device).manual_seed(restart_seed)
                v = torch.randn(self.dim, device=self.device, dtype=torch.float64, generator=generator)
            else:
                v = torch.randn(self.dim, device=self.device, dtype=torch.float64)
                
            v = v / torch.norm(v)
            
            for _ in range(50):
                v.requires_grad_(True)
                progress = self._compute_progress(x, v)
                grad_v = torch.autograd.grad(progress, v)[0]
                
                with torch.no_grad():
                    v = v + self.step_size * grad_v
                    v = v / torch.norm(v)
                
                if progress > best_progress:
                    best_progress = progress
                    best_v = v.clone()
        
        # Store best direction for next iteration
        if best_v is not None:
            self.previous_best_direction = best_v.clone().detach()
        
        return best_v, best_progress
    
    def _compute_egvr(self, z, x):
        """compute expected gradient variance reduction at z for gradient at x."""
        # Get gradient posterior at x
        grad_mean, grad_cov = self._compute_gradient_posterior(x)
        prior_var = torch.trace(grad_cov)
        
        # Ensure proper dtype and dimensions
        z = z.unsqueeze(0) if z.dim() == 1 else z
        z = z.to(dtype=torch.float64)
        X = self.train_x.to(dtype=torch.float64)
        
        # Get kernel parameters
        lengthscale = self.model.covar_module.base_kernel.lengthscale.detach().to(dtype=torch.float64)
        
        # Compute K_zX_dx analytically (gradient of kernel between z and training points)
        K_zX = self.model.covar_module(z, X).evaluate()
        
        # Reshape for proper matrix multiplication
        diff = (z.view(1, 1, self.dim) - X.view(1, -1, self.dim))  # shape: (1, N, D)
        scaled_diff = diff * K_zX.view(1, -1, 1)  # shape: (1, N, D)
        
        # Compute gradient of kernel
        K_zX_dx = -torch.eye(self.dim, device=self.device, dtype=torch.float64) / lengthscale**2 @ scaled_diff.squeeze(0).t()  # shape: (D, N)
        
        # Compute K_XX_inv
        noise = self.model.likelihood.noise.detach().to(dtype=torch.float64)
        K_XX = self.model.covar_module(X, X).evaluate()
        K_XX_noise = K_XX + torch.eye(len(X), device=self.device, dtype=torch.float64) * noise  # Ensure eye matrix is on correct device
        K_XX_inv = torch.linalg.inv(K_XX_noise)  # shape: (N, N)
        
        # Compute variance reduction (ensuring matrix shapes are correct)
        # K_zX_dx: (D, N), K_XX_inv: (N, N), K_zX_dx.t(): (N, D)
        variance_reduction = K_zX_dx @ K_XX_inv @ K_zX_dx.t()  # shape: (D, D)
        post_var = prior_var - torch.trace(variance_reduction)
        
        return prior_var - post_var
    
    def _optimize_egvr(self, x):
        """find the optimal point for exploration by maximizing egvr."""
        best_z = None
        best_egvr = float("-inf")
        
        # random search with validation
        if self.random_state is not None:
            # create a deterministic generator based on current state + some iteration info
            iter_seed = hash(str(self.train_x.shape[0])) % 10000 + self.random_state
            generator = torch.Generator(device=self.device).manual_seed(iter_seed)
            candidates = torch.rand(100, self.dim, device=self.device, generator=generator)
        else:
            candidates = torch.rand(100, self.dim, device=self.device)
            
        candidates = candidates * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
        
        for z in candidates:
            # ensure candidate is within bounds
            z = torch.clamp(z, self.bounds[0], self.bounds[1])
            
            try:
                egvr = self._compute_egvr(z, x)
                if torch.isnan(egvr) or torch.isinf(egvr):
                    continue
            except Exception:
                continue
                
            if egvr > best_egvr:
                best_egvr = egvr
                best_z = z
                
        if best_z is None:  # Fallback mechanism
            if self.random_state is not None:
                # Use same iteration seed for fallback
                generator = torch.Generator(device=self.device).manual_seed(iter_seed + 1)
                best_z = torch.rand(self.dim, device=self.device, generator=generator)
            else:
                best_z = torch.rand(self.dim, device=self.device)
                
            best_z = best_z * (self.bounds[1] - self.bounds[0]) + self.bounds[0]
            
        return best_z
    
    def _calculate_metrics(self, best_value, start_time):
        """calculate optimization metrics including gap and regret."""
        postfix = {'time': f'{time.time()-start_time:.1f}s'}
        
        if self.optimal_value is not None:
            # Calculate gap and regret for maximization
            gap = (best_value - self.init_value) / (self.optimal_value - self.init_value)
            regret = self.optimal_value - best_value
            postfix.update({
                'gap': f'{gap:.4f}',
                'regret': f'{regret:.4f}'
            })
        else:
            postfix['best'] = f'{best_value:.6f}'
            
        return postfix
        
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
            
        return torch.tensor([y_val], device=self.device).unsqueeze(-1)  # Ensure tensor is on correct device
        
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
            
        self._update_model()
        return True
    
    def _adaptive_exploitation(self, current_x, pbar=None):
        """perform adaptive exploitation with convergence-based stopping."""
        exploitation_steps = 0
        max_steps = self._compute_adaptive_exploit_steps()
        
        # convergence detection parameters
        consecutive_no_improve = 0
        min_improvement = 1e-4 * (math.sqrt(self.dim) if self.dim > 2 else 1.0)
        patience = 3
        
        exploit_start = time.time()
        prev_best = self.best_value
        
        while exploitation_steps < max_steps:
            try:
                v, progress = self._optimize_progress(current_x)
                adaptive_threshold = self._compute_adaptive_progress_threshold()
                
                # stop if progress is below threshold
                if torch.isnan(progress) or progress < adaptive_threshold:
                    if pbar: 
                        pbar.write(f"progress below threshold ({progress:.6f} < {adaptive_threshold:.6f}), stopping")
                    break
                    
            except Exception as e:
                if pbar: pbar.write(f"progress optimization failed: {str(e)}")
                break

            if torch.isnan(v).any() or torch.isinf(v).any():
                if pbar: pbar.write("invalid direction vector, stopping exploitation")
                break
                
            # move and clamp position (gradient ascent)
            current_x = current_x + self.step_size * v
            current_x = torch.clamp(current_x, self.bounds[0], self.bounds[1])
            
            if torch.isnan(current_x).any():
                if pbar: pbar.write("nan in current position, stopping exploitation")
                break
                
            y = self._evaluate_point(current_x, pbar)
            if y is None:
                break
                
            old_best = self.best_value
            if self._update_dataset(current_x, y, pbar):
                exploitation_steps += 1
                
                # check for improvement
                improvement = self.best_value - old_best
                self.improvement_history.append(improvement)
                
                # check for convergence
                if improvement < min_improvement:
                    consecutive_no_improve += 1
                else:
                    consecutive_no_improve = 0
                    
                if consecutive_no_improve >= patience:
                    # if pbar: 
                        # pbar.write(f"exploitation converged after {exploitation_steps} steps")
                    break
            
            # update progress display
            postfix = self._calculate_metrics(self.best_value, exploit_start)
            postfix['steps'] = exploitation_steps
            if self.adaptive_params:
                postfix['threshold'] = f'{adaptive_threshold:.6f}'
            pbar.set_postfix(postfix)
        
        # record overall improvement for this exploitation phase
        total_improvement = self.best_value - prev_best
        
        return exploitation_steps, current_x, total_improvement
        
    def optimize(self, n_iterations=50):
        """run the two-stage optimization process with adaptive parameters."""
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
                
                # determine adaptive exploration budget
                n_exploration = self._compute_adaptive_exploration_budget()
                # if self.adaptive_params:
                    # pbar.write(f"iteration {i+1}: using {n_exploration} exploration points")
                
                # stage 1: local exploration
                explore_start = time.time()
                exploration_points = 0
                
                for j in range(n_exploration):
                    z = self._optimize_egvr(current_x)
                    z = torch.clamp(z, self.bounds[0], self.bounds[1])
                    
                    if torch.isnan(z).any():
                        pbar.write("invalid exploration point detected, skipping")
                        continue
                        
                    y = self._evaluate_point(z, pbar)
                    if y is None:
                        continue
                        
                    if self._update_dataset(z, y, pbar):
                        exploration_points += 1
                    
                    # update progress display
                    postfix = self._calculate_metrics(self.best_value, explore_start)
                    postfix['points'] = exploration_points
                    pbar.set_postfix(postfix)
                
                # stage 2: local exploitation with adaptive parameters
                # pbar.write(f"starting exploitation from point with value {self.best_value:.6f}")
                exploit_steps, final_x, improvement = self._adaptive_exploitation(
                    current_x=self.best_point.clone(), 
                    pbar=pbar
                )
                
                # final update for iteration
                postfix = self._calculate_metrics(self.best_value, iter_start)
                postfix['explore'] = exploration_points
                postfix['exploit'] = exploit_steps
                postfix['improve'] = f'{improvement:.6f}'
                pbar.set_postfix(postfix)
                pbar.update(1)
                
                # record gap and regret values at the end of each iteration
                if self.optimal_value is not None:
                    current_gap = (self.best_value - self.init_value) / (self.optimal_value - self.init_value)
                    current_regret = self.optimal_value - self.best_value
                    gap_values.append(current_gap)
                    regret_values.append(current_regret)
                
        return self.best_point, self.best_value, gap_values, regret_values 