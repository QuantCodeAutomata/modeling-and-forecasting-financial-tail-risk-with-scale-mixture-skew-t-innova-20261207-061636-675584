"""Common interface to the five Bayesian models: fit by MCMC and forecast one-step-ahead VaR and ES."""

import numpy as np

from src.escaviar import escaviar_forecast, escaviar_logpost, escaviar_start
from src.garch import garch_forecast, garch_logpost, garch_start
from src.mcmc import adaptive_rwm
from src.skt import skt_forecast, skt_logpost

MODEL_NAMES = ["AR-GARCH-t", "AR-GARCH-st", "ASL", "TASL", "SKt"]
SKT_START = np.array([-1.0, 0.5, -0.01, -0.01, 0.5, 0.3, 0.05, -0.1, 1 / 7, 0.5])  # (phi, beta, gamma, nu*, alpha)
SKT_BLOCKS = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]  # beta, gamma, (nu*, alpha) blocks of Section 3


def blocks_of(model: str) -> list[list[int]]:
    """Parameter blocks updated jointly by the random-walk Metropolis sampler."""
    if model == "SKt":
        return SKT_BLOCKS
    if model == "ASL":
        return [[0, 1, 2, 3], [4, 5, 6]]
    if model == "TASL":
        return [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    return [list(range(6 if model == "AR-GARCH-t" else 7))]


def start_value(model: str, tau: float, r: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Cold-start parameter vector for the sampler."""
    if model == "SKt":
        return SKT_START.copy()
    if model in ("ASL", "TASL"):
        return escaviar_start(r, R, tau, model == "TASL")
    return garch_start(r, model == "AR-GARCH-st")


def log_posterior(model: str, theta: np.ndarray, r: np.ndarray, R: np.ndarray, tau: float) -> float:
    """Log posterior of the model for the window (r, R)."""
    if model == "SKt":
        return skt_logpost(theta, r, R, tau)
    if model in ("ASL", "TASL"):
        return escaviar_logpost(theta, r, R, tau, model == "TASL")
    return garch_logpost(theta, r, model == "AR-GARCH-st")


def fit(model: str, tau: float, r: np.ndarray, R: np.ndarray, theta0: np.ndarray, rng: np.random.Generator,
        n_iter: int, n_burn: int, thin: int, init_cov: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """MCMC draws (retained after burn-in and thinning) and sampler info for one estimation window."""
    return adaptive_rwm(lambda th: log_posterior(model, th, r, R, tau), theta0, blocks_of(model),
                        n_iter, n_burn, thin, rng, init_cov=init_cov)


def forecast(model: str, draws: np.ndarray, r: np.ndarray, R: np.ndarray, tau: float,
             rng: np.random.Generator, n_sim: int = 1) -> tuple[float, float]:
    """Predictive (VaR, ES) for the day after the window: Eqs. 16-17 for SKt, posterior means otherwise."""
    if model == "SKt":
        return skt_forecast(draws, r, R, tau, rng, n_sim)
    if model in ("ASL", "TASL"):
        return escaviar_forecast(draws, r, R, tau, model == "TASL")
    return garch_forecast(draws, r, tau, model == "AR-GARCH-st")
