"""Non-negative exponential-sum fits of decay-power curves.

f(t) ~ sum_j alpha_j exp(-lambda_j t) with alpha_j >= 0 and lambda_j on a fixed log-spaced grid, by non-negative
least squares (Lawson-Hanson, scipy.optimize.nnls) in the relative norm:

    min_{alpha >= 0}  sum_i ( (sum_j alpha_j exp(-lambda_j t_i) - f_i) / f_i )^2 .

A fixed grid keeps the problem linear and convex (unique optimum, no starting guess); NNLS selects a sparse active set.
Several components (beta, gamma, ...) fitted on the same grid can be added group by group, so the total has the same
lambda_j and alpha_j = sum of the component alphas (still >= 0).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import nnls


def lambda_grid(lmin: float, lmax: float, per_decade: int) -> np.ndarray:
    n = int(round(per_decade * math.log10(lmax / lmin)))
    return lmin * 10.0 ** (np.arange(n + 1) / per_decade)


def fit_nnls(t: np.ndarray, f: np.ndarray, lam: np.ndarray) -> np.ndarray:
    M = np.exp(-np.outer(t, lam)) / f[:, None]
    scale = np.linalg.norm(M, axis=0)
    scale[scale == 0] = 1.0
    x, _ = nnls(M / scale, np.ones_like(t), maxiter=50 * len(lam))
    return x / scale


def evaluate(t: np.ndarray, alpha: np.ndarray, lam: np.ndarray) -> np.ndarray:
    return np.exp(-np.outer(t, lam)) @ alpha


def error_by_decade(t: np.ndarray, f: np.ndarray, g: np.ndarray) -> list[tuple[float, float, float, float]]:
    """(decade start, decade end, max |rel err|, rms rel err) for each decade of t."""
    rel = (g - f) / f
    out = []
    d0 = math.floor(math.log10(t[0]) + 1e-12)
    d1 = math.ceil(math.log10(t[-1]) - 1e-12)
    for d in range(d0, d1):
        sel = (t >= 10.0 ** d * (1 - 1e-12)) & (t <= 10.0 ** (d + 1) * (1 + 1e-12))
        if sel.any():
            out.append((10.0 ** d, 10.0 ** (d + 1), float(np.abs(rel[sel]).max()), float(np.sqrt(np.mean(rel[sel] ** 2)))))
    return out
