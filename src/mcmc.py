"""Blocked adaptive random-walk Metropolis sampler used by every Bayesian model.

The proposal covariance of each block is adapted during burn-in only (Haario-type scaling
2.38^2/d times the running sample covariance); retained draws come from a fixed kernel.
"""

from typing import Callable, Sequence

import numpy as np


def adaptive_rwm(logpost: Callable[[np.ndarray], float], theta0: np.ndarray,
                 blocks: Sequence[Sequence[int]], n_iter: int, n_burn: int, thin: int,
                 rng: np.random.Generator, init_cov: np.ndarray | None = None,
                 adapt_every: int = 200) -> tuple[np.ndarray, dict]:
    """Sample from exp(logpost) by block-wise random-walk Metropolis.

    Args:
        logpost: log posterior (-inf outside the support).
        theta0: starting value, must have finite log posterior.
        blocks: index sets updated jointly, one Metropolis step per block per iteration.
        n_iter: total iterations; the first n_burn are discarded.
        thin: keep every thin-th post-burn-in draw.
        init_cov: optional initial proposal covariance (full dimension); default diagonal 0.1^2*max(|theta0|,0.1)^2.
    Returns:
        draws of shape ((n_iter - n_burn) // thin, dim) and a dict with per-block acceptance rates and the
        final proposal covariance of the whole vector.
    """
    assert n_iter > n_burn >= 0 and thin >= 1
    theta = np.array(theta0, float)
    dim = theta.size
    lp = logpost(theta)
    if not np.isfinite(lp):
        raise ValueError("starting value has non-finite log posterior")
    if init_cov is None:
        init_cov = np.diag((0.1 * np.maximum(np.abs(theta), 0.1)) ** 2)
    chol, cov_b, scale = [], [], []
    for b in blocks:
        c = init_cov[np.ix_(b, b)].copy()
        cov_b.append(c)
        chol.append(np.linalg.cholesky(c + 1e-12 * np.eye(len(b))))
        scale.append(2.38 / np.sqrt(len(b)))
    mean_b = [theta[list(b)].copy() for b in blocks]
    second_b = [np.outer(m, m) + c for m, c in zip(mean_b, cov_b)]
    count_b = [50.0 for _ in blocks]  # prior weight of the initial covariance
    acc = np.zeros(len(blocks))
    tries = np.zeros(len(blocks))
    window_acc = np.zeros(len(blocks))
    window_tries = np.zeros(len(blocks))
    n_keep = (n_iter - n_burn) // thin
    out = np.empty((n_keep, dim))
    k = 0
    for it in range(n_iter):
        for bi, b in enumerate(blocks):
            idx = list(b)
            prop = theta.copy()
            prop[idx] += scale[bi] * (chol[bi] @ rng.standard_normal(len(idx)))
            lp_prop = logpost(prop)
            window_tries[bi] += 1
            if np.log(rng.uniform()) < lp_prop - lp:
                theta, lp = prop, lp_prop
                window_acc[bi] += 1
            if it < n_burn:
                x = theta[idx]
                count_b[bi] += 1.0
                delta = x - mean_b[bi]
                mean_b[bi] = mean_b[bi] + delta / count_b[bi]
                second_b[bi] = second_b[bi] + (np.outer(x, x) - second_b[bi]) / count_b[bi]
        if it < n_burn and (it + 1) % adapt_every == 0:
            for bi, b in enumerate(blocks):
                rate = window_acc[bi] / window_tries[bi]
                scale[bi] *= np.exp(np.clip(rate - 0.25, -0.2, 0.2))
                cov = second_b[bi] - np.outer(mean_b[bi], mean_b[bi])
                cov = 0.5 * (cov + cov.T) + 1e-10 * np.eye(len(b))
                try:
                    chol[bi] = np.linalg.cholesky(cov)
                except np.linalg.LinAlgError:
                    pass
            acc += window_acc
            tries += window_tries
            window_acc[:] = 0
            window_tries[:] = 0
        if it >= n_burn:
            if (it - n_burn + 1) % thin == 0 and k < n_keep:
                out[k] = theta
                k += 1
    final_cov = np.zeros((dim, dim))
    for bi, b in enumerate(blocks):
        idx = list(b)
        final_cov[np.ix_(idx, idx)] = (chol[bi] @ chol[bi].T)
    info = {"block_scale": np.array(scale), "proposal_cov": final_cov,
            "accept_rate": (acc + window_acc) / np.maximum(tries + window_tries, 1)}
    return out, info


def effective_sample_size(x: np.ndarray, max_lag: int = 200) -> float:
    """Effective sample size of a 1-D chain from the initial positive autocorrelation sequence."""
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    var = np.dot(x, x) / n
    if var == 0:
        return float(n)
    f = np.fft.rfft(x, 2 * n)
    acov = np.fft.irfft(f * np.conj(f))[:max_lag + 1] / n / var
    s = 0.0
    for k in range(1, len(acov) - 1, 2):
        pair = acov[k] + acov[k + 1]
        if pair < 0:
            break
        s += pair
    return float(n / (1.0 + 2.0 * s))
