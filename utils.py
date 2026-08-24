"""Shared helpers, attack adapters, and optimizer registry.

OPTIMIZERS holds paper-aligned defaults (n_exploration=5, max_exploit_steps=30,
progress_threshold=5e-3, step_size=0.1, n_init=10 attacks / 5 prompt-opt).
See setup.sh for install and experiment commands.
"""
import numpy as np
import torch

from grape import GRAPE
from baseline import (
    AttackResult,
    BaseAttackOptimizer,
    MPD,
    GIBO,
    TuRBO,
    VanillaBO,
    MinUCB,
    RandomSearch,
    GLD,
    RGF,
    PRGF,
    ZORD,
    TuRBOAttack,
)

# Re-export for convenience
__all__ = [
    "get_device",
    "DEVICE",
    "RANDOM_STATE",
    "AttackResult",
    "BaseAttackOptimizer",
    "LocalBOAttack",
    "make_grape",
    "make_gibo",
    "make_mpd",
    "OPTIMIZERS",
    "ATTACK_OPTIMIZER_CONFIGS",
    "build_attack_optimizer",
    "calculate_statistics",
]

RANDOM_STATE = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# =============================================================================
# Local BO attack adapter
# =============================================================================
class LocalBOAttack(BaseAttackOptimizer):
    """Adapter wrapping GRAPE / MPD / GIBO / etc. for the attack objective."""

    def __init__(self, opt_class, name, n_init=10, batch_size=1, **opt_kwargs):
        self.opt_class = opt_class
        self.name = name
        self.n_init = n_init
        self.batch_size = batch_size
        self.opt_kwargs = opt_kwargs

    def run(self, objective, rescaler, query_budget, seed=None):
        device = objective.device
        d = rescaler.d
        bounds = torch.stack([
            torch.full((d,), -objective.eps, dtype=torch.float64),
            torch.full((d,), objective.eps, dtype=torch.float64),
        ]).to(device)

        def obj_fn(x):
            # Optimizers maximize; the attack loss is minimized.
            if objective.success or objective.num_queries >= query_budget:
                return torch.tensor(
                    -objective.best_loss,
                    device=device,
                    dtype=torch.float64,
                )
            return -objective(x.to(torch.float32)).to(torch.float64)

        n_init = max(min(self.n_init, query_budget // 2), 1)

        opt = self.opt_class(
            objective=obj_fn,
            bounds=bounds,
            n_init=n_init,
            batch_size=self.batch_size,
            device=device,
            random_state=seed,
            **self.opt_kwargs,
        )

        step = max(self.batch_size, 1)
        max_iterations = max((query_budget * 2) // step, 1)
        for _ in range(max_iterations):
            if objective.success or objective.num_queries >= query_budget:
                break
            opt.optimize(1)

        return self._result(objective, query_budget)


def make_gibo(n_init=10, batch_size=1, n_samples=5, max_samples_per_iter=1,
              delta=0.1, lr=0.1, normalize_gradient=True):
    return LocalBOAttack(
        GIBO, "GIBO", n_init=n_init, batch_size=batch_size,
        n_samples=n_samples, max_samples_per_iter=max_samples_per_iter,
        delta=delta, lr=lr, normalize_gradient=normalize_gradient,
    )


def make_mpd(n_init=10, batch_size=1, n_samples=5, max_samples_per_iter=1,
             delta=0.1, threshold=0.65, step_size=0.01):
    return LocalBOAttack(
        MPD, "MPD", n_init=n_init, batch_size=batch_size,
        n_samples=n_samples, max_samples_per_iter=max_samples_per_iter,
        delta=delta, threshold=threshold, step_size=step_size,
    )


def make_grape(n_init=10, batch_size=1, n_exploration=5, max_exploit_steps=30,
               progress_threshold=0.005, step_size=0.1, adaptive_params=True):
    return LocalBOAttack(
        GRAPE, "GRAPE", n_init=n_init, batch_size=batch_size,
        n_exploration=n_exploration, max_exploit_steps=max_exploit_steps,
        progress_threshold=progress_threshold, step_size=step_size,
        adaptive_params=adaptive_params,
    )


# =============================================================================
# Prompt-opt / shared local BO registry (paper-aligned hyperparameters)
# =============================================================================
OPTIMIZERS = {
    "grape": {
        "class": GRAPE,
        "params": {
            "max_exploit_steps": 30,
            "n_exploration": 5,
            "progress_threshold": 0.005,
            "step_size": 0.1,
            "adaptive_params": False,
        },
    },
    "mpd": {
        "class": MPD,
        "params": {
            "n_samples": 5,
            "max_samples_per_iter": 1,
            "delta": 0.1,
            "threshold": 0.65,
            "step_size": 0.01,
        },
    },
    "gibo": {
        "class": GIBO,
        "params": {
            "n_samples": 5,
            "max_samples_per_iter": 1,
            "delta": 0.1,
            "lr": 0.1,
            "normalize_gradient": True,
        },
    },
    "turbo": {
        "class": TuRBO,
        "params": {
            "n_trust_regions": 5,
            "n_cand": 100,
            "batch_size": 1,
            "use_ard": True,
            "length_min": 0.5**7,
            "length_max": 1.6,
            "length_init": 0.8,
        },
    },
    "vbo": {
        "class": VanillaBO,
        "params": {
            "acq_func_type": "ei",
            "num_restarts": 10,
            "raw_samples": 512,
            "optimize_hypers": True,
            "batch_size": 1,
        },
    },
    "random": {
        "class": RandomSearch,
        "params": {
            "batch_size": 1,
        },
    },
    "minucb": {
        "class": MinUCB,
        "params": {
            "batch_size": 1,
            "delta": 0.1,
            "explore_interval": 5,
            "num_restarts": 10,
            "raw_samples": 512,
            "beta": 3.0,
        },
    },
}


# =============================================================================
# Attack-specific optimizer configs / factory
# =============================================================================
ATTACK_OPTIMIZER_CONFIGS = {
    "GLD": {},
    "RGF": {
        "n_directions": 10, "fd_lambda": 0.01, "lr": 0.5, "betas": (0.9, 0.999),
    },
    "PRGF": {
        "n_directions": 10, "fd_lambda": 0.01, "lr": 0.5, "betas": (0.9, 0.999),
        "prior_weight": 0.5,
    },
    "TuRBO-1": {"n_trust_regions": 1, "n_init": 10, "batch_size": 1},
    "TuRBO-10": {"n_trust_regions": 10, "n_init": 10, "batch_size": 1},
    "ZORD": {
        "lr": 0.5, "betas": (0.9, 0.999), "confidence_threshold": 0.35,
        "v_max": 10, "lengthscale": 1.0, "outputscale": 1.0,
        "noise_var": 1e-4, "max_points": 150, "n_init": 10, "init_radius": 0.5,
    },
    "GIBO": {"n_init": 10, "batch_size": 1, "n_samples": 5,
             "max_samples_per_iter": 1, "delta": 0.1, "lr": 0.1},
    "MPD": {"n_init": 10, "batch_size": 1, "n_samples": 5,
            "max_samples_per_iter": 1, "delta": 0.1, "threshold": 0.65,
            "step_size": 0.01},
    "GRAPE": {"n_init": 10, "batch_size": 1, "n_exploration": 5,
              "max_exploit_steps": 30, "progress_threshold": 0.005, "step_size": 0.1},
}

DEFAULT_ATTACK_METHODS = [
    "GLD", "RGF", "PRGF", "TuRBO-1", "TuRBO-10", "GIBO", "MPD", "GRAPE", "ZORD",
]


def build_attack_optimizer(name):
    """Instantiate an attack optimizer by name using ATTACK_OPTIMIZER_CONFIGS."""
    cfg = ATTACK_OPTIMIZER_CONFIGS.get(name, {})
    if name == "GLD":
        return GLD(**cfg)
    if name == "RGF":
        return RGF(**cfg)
    if name == "PRGF":
        return PRGF(**cfg)
    if name == "ZORD":
        return ZORD(**cfg)
    if name == "TuRBO-1":
        c = dict(cfg)
        c.pop("n_trust_regions", None)
        return TuRBOAttack(n_trust_regions=1, **c)
    if name == "TuRBO-10":
        c = dict(cfg)
        c.pop("n_trust_regions", None)
        return TuRBOAttack(n_trust_regions=10, **c)
    if name == "GIBO":
        return make_gibo(**cfg)
    if name == "MPD":
        return make_mpd(**cfg)
    if name == "GRAPE":
        return make_grape(**cfg)
    raise ValueError(f"unknown attack optimizer: {name}")


def calculate_statistics(values):
    """Mean and std for an array, ignoring NaNs."""
    valid_values = [v for v in values if not np.isnan(v)]
    if not valid_values:
        return float("nan"), float("nan")
    return float(np.mean(valid_values)), float(np.std(valid_values))
