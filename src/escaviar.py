"""Bayesian ES-CAViaR competitors: ASL (RES-CAViaR, Eq. 27) and TASL (RES-Threshold-CAViaR, Eq. 28).

Joint (VaR, ES) asymmetric-Laplace likelihood of Taylor (2019):
    log f(r_t) = log((tau-1)/ES_t) + (r_t - Q_t)(tau - I(r_t <= Q_t)) / (tau ES_t),   ES_t < 0.
ES_t = Q_t - w_t with  w_t = gamma_1 + gamma_2 (Q_{t-1} - r_{t-1}) + gamma_3 w_{t-1}  if r_{t-1} <= Q_{t-1},
w_t = w_{t-1} otherwise.

ASL parameters  : (beta_0, beta_1, beta_2, beta_3, gamma_1, gamma_2, gamma_3)
TASL parameters : (beta_1, beta_2, beta_3, beta_4, beta_5, beta_6, gamma_1, gamma_2, gamma_3)
"""

import math
from itertools import product

import numba as nb
import numpy as np

from src import config

ASL_NAMES = ["beta_0", "beta_1", "beta_2", "beta_3", "gamma_1", "gamma_2", "gamma_3"]
TASL_NAMES = ["beta_1", "beta_2", "beta_3", "beta_4", "beta_5", "beta_6", "gamma_1", "gamma_2", "gamma_3"]


@nb.njit(cache=True)
def _escaviar_filter(r, R, p, tau, k, threshold_model):
    """Return (loglik, Q_{n+1}, ES_{n+1}); loglik = -inf if ES_t >= 0 or w_t <= 0 anywhere."""
    n = r.shape[0]
    if threshold_model:
        g1, g2, g3 = p[6], p[7], p[8]
        q = p[0] / (1.0 - p[1])
    else:
        g1, g2, g3 = p[4], p[5], p[6]
        q = p[0] / (1.0 - p[1])
    w = g1 / (1.0 - g3)
    ll = 0.0
    for t in range(n):
        if w <= 0.0 or q - w >= 0.0:
            return -np.inf, q, q - w
        es = q - w
        if t > 0:
            ind = 1.0 if r[t] <= q else 0.0
            ll += math.log((tau - 1.0) / es) + (r[t] - q) * (tau - ind) / (tau * es)
        if r[t] <= q:
            w = g1 + g2 * (q - r[t]) + g3 * w
        if threshold_model:
            if r[t] <= k:
                q = p[0] + p[1] * q + p[2] * abs(R[t])
            else:
                q = p[3] + p[4] * q + p[5] * abs(R[t])
        else:
            neg = -r[t] if r[t] < 0.0 else 0.0
            q = p[0] + p[1] * q + p[2] * R[t] + p[3] * neg
    if w <= 0.0 or q - w >= 0.0:
        return -np.inf, q, q - w
    return ll, q, q - w


def escaviar_in_support(theta: np.ndarray, threshold_model: bool) -> bool:
    """Parameter restrictions: |beta_1| < 1 (ASL), |beta_2|,|beta_5| < 1 (TASL), |gamma_3| < 1, gamma_1 > 0, gamma_2 >= 0."""
    if threshold_model:
        return bool(abs(theta[1]) < 1 and abs(theta[4]) < 1 and abs(theta[8]) < 1 and theta[6] > 0 and theta[7] >= 0)
    return bool(abs(theta[1]) < 1 and abs(theta[6]) < 1 and theta[4] > 0 and theta[5] >= 0)


def escaviar_logpost(theta: np.ndarray, r: np.ndarray, R: np.ndarray, tau: float, threshold_model: bool) -> float:
    """Log posterior: AL likelihood x N(0, PRIOR_VAR_CAVIAR) priors truncated to the restrictions."""
    if not escaviar_in_support(theta, threshold_model):
        return -np.inf
    ll = _escaviar_filter(r, R, theta, tau, config.TASL_THRESHOLD, threshold_model)[0]
    if not np.isfinite(ll):
        return -np.inf
    return float(ll - 0.5 * np.sum(theta**2) / config.PRIOR_VAR_CAVIAR)


def escaviar_forecast(draws: np.ndarray, r: np.ndarray, R: np.ndarray, tau: float,
                      threshold_model: bool) -> tuple[float, float]:
    """Posterior means of Q_{n+1} (VaR) and ES_{n+1} = Q_{n+1} - w_{n+1} over the posterior draws."""
    qs, es = np.empty(len(draws)), np.empty(len(draws))
    for i, th in enumerate(draws):
        _, qs[i], es[i] = _escaviar_filter(r, R, th, tau, config.TASL_THRESHOLD, threshold_model)
    return float(qs.mean()), float(es.mean())


def escaviar_start(r: np.ndarray, R: np.ndarray, tau: float, threshold_model: bool) -> np.ndarray:
    """Starting value for a cold start: best of a small grid of persistent, range-driven parameter vectors."""
    best, best_lp = None, -np.inf
    for b1, b2, g1, g2 in product([0.5, 0.8], [-0.1, -0.3], [0.3, 1.0], [0.1, 0.3]):
        if threshold_model:
            th = np.array([-0.2, b1, b2, -0.2, b1, b2, g1, g2, 0.5])
        else:
            th = np.array([-0.2, b1, b2, -0.02, g1, g2, 0.5])
        lp = escaviar_logpost(th, r, R, tau, threshold_model)
        if lp > best_lp:
            best, best_lp = th, lp
    if best is None:
        raise ValueError("no admissible starting value for the ES-CAViaR model")
    return best
