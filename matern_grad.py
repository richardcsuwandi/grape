"""Analytic gradients of the ARD Matern-5/2 kernel.

grape.py and baseline.py (MPD, GIBO) all fit their GP via
get_matern_kernel_with_gamma_prior, i.e. an ARD Matern-5/2 kernel

    k(x, x') = s^2 (1 + sqrt(5) r + (5/3) r^2) exp(-sqrt(5) r),
    r = || (x - x') / l ||_2  (per-dimension lengthscales l_i)

so the derivative-GP formulas used for gradient inference must match this
kernel rather than the squared-exponential one. Differentiating k(r) gives

    dk/dr = -(5/3) s^2 r (1 + sqrt(5) r) exp(-sqrt(5) r)

and, via dr/dx_i = (x_i - x_i') / (l_i^2 r), the r cancels to leave

    dk/dx_i = -(5/3) s^2 (1 + sqrt(5) r) exp(-sqrt(5) r) (x_i - x_i') / l_i^2.

The prior variance of the gradient (the coincident-point second derivative)
is 5 s^2 / (3 l_i^2) per dimension.
"""
import math

import torch

_SQRT5 = math.sqrt(5.0)


def matern52_grad_and_prior_var(x, X, lengthscale, outputscale):
    """Gradient of k(x, X) w.r.t. x, and the prior gradient covariance at x.

    Args:
        x: (1, d) query point.
        X: (m, d) reference points (e.g. training inputs, or a single
            candidate treated as m=1).
        lengthscale: (d,) ARD lengthscales.
        outputscale: scalar kernel output variance s^2.

    Returns:
        K_xX_dx: (d, m) tensor with entry [i, j] = d/dx_i k(x, X_j).
        prior_grad_var: (d, d) diagonal matrix with 5 s^2 / (3 l_i^2) on the
            diagonal, the prior covariance of the gradient at a point.
    """
    lengthscale = lengthscale.view(-1)
    d = x.shape[-1]

    diff = (x.view(1, 1, d) - X.view(1, -1, d)).squeeze(0)  # (m, d)
    scaled_diff = diff / lengthscale  # (m, d)
    r = torch.linalg.norm(scaled_diff, dim=-1).clamp_min(1e-12)  # (m,)

    A = outputscale * (1.0 + _SQRT5 * r) * torch.exp(-_SQRT5 * r)  # (m,)
    K_xX_dx = (-(5.0 / 3.0) * (diff / lengthscale**2) * A.unsqueeze(-1)).t()  # (d, m)

    prior_grad_var = torch.diag((5.0 * outputscale / 3.0) / lengthscale**2)  # (d, d)

    return K_xX_dx, prior_grad_var
