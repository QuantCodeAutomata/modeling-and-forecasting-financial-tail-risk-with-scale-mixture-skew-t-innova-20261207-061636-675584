"""Rolling-window one-step-ahead forecasting (Section 5.1): window length fixed at the in-sample size,
shifted by one observation per forecast origin, each window re-estimated by MCMC."""

import os

import numpy as np
from joblib import Parallel, delayed

from src import config
from src.models import MODEL_NAMES, fit, forecast, log_posterior, start_value


def _run_chunk(model: str, tau: float, r: np.ndarray, R: np.ndarray, first: int, last: int, seed: int,
               cache_path: str) -> np.ndarray:
    """Forecast origins first..last-1 sequentially; returns an array (origins, 2) of (VaR, ES).

    The first window starts cold with a longer burn-in; later windows start from the previous window's last
    draw and adapted proposal covariance.
    """
    if os.path.exists(cache_path):
        return np.load(cache_path)
    rng = np.random.default_rng(seed)
    w = config.N_IN_SAMPLE
    out = np.empty((last - first, 2))
    theta0, cov = None, None
    for k, i in enumerate(range(first, last)):
        rw, Rw = r[i:i + w], R[i:i + w]
        # the ES-CAViaR constraints (ES_t < 0, w_t > 0) can make the previous window's last draw infeasible
        if theta0 is not None and not np.isfinite(log_posterior(model, theta0, rw, Rw, tau)):
            theta0, cov = None, None
        if theta0 is None:
            theta0 = start_value(model, tau, rw, Rw)
            n_burn = config.ROLL_FIRST_BURN_RUN
            n_iter = n_burn + config.ROLL_ITER_RUN - config.ROLL_BURN_RUN
        else:
            n_iter, n_burn = config.ROLL_ITER_RUN, config.ROLL_BURN_RUN
        draws, info = fit(model, tau, rw, Rw, theta0, rng, n_iter, n_burn, config.ROLL_THIN_RUN, init_cov=cov)
        theta0, cov = draws[-1].copy(), info["proposal_cov"]
        out[k] = forecast(model, draws, rw, Rw, tau, rng, config.ROLL_FORECAST_SIMS)
    np.save(cache_path, out)
    return out


def rolling_forecasts(model: str, tau: float, r: np.ndarray, R: np.ndarray, n_origins: int,
                      n_jobs: int = 4) -> np.ndarray:
    """Predictive (VaR, ES) for the n_origins days following the in-sample period, shape (n_origins, 2).

    r, R hold the in-sample and out-of-sample series back to back; origin i uses r[i:i+N_IN_SAMPLE] and
    forecasts day i + N_IN_SAMPLE. Origins are split into n_jobs contiguous chunks run in parallel.
    """
    assert model in MODEL_NAMES and len(r) >= config.N_IN_SAMPLE + n_origins
    os.makedirs(config.ROLL_CACHE_DIR, exist_ok=True)
    edges = np.linspace(0, n_origins, n_jobs + 1).astype(int)
    tag = f"{model}_{tau}_{n_origins}_{config.ROLL_ITER_RUN}_{config.ROLL_BURN_RUN}_{config.ROLL_THIN_RUN}"
    jobs = [delayed(_run_chunk)(model, tau, r, R, int(a), int(b), config.MCMC_SEED + 17 * k + int(1e4 * tau),
                                os.path.join(config.ROLL_CACHE_DIR, f"{tag}_{a}_{b}.npy"))
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    return np.vstack(Parallel(n_jobs=n_jobs)(jobs))


def all_forecasts(r: np.ndarray, R: np.ndarray, n_origins: int, n_jobs: int = 4) -> dict[tuple[str, float], np.ndarray]:
    """Rolling (VaR, ES) forecasts for every model and every tau in TAU_LEVELS, keyed by (model, tau)."""
    return {(m, tau): rolling_forecasts(m, tau, r, R, n_origins, n_jobs)
            for tau in config.TAU_LEVELS for m in MODEL_NAMES}
