"""Synthetic data for the Monte Carlo study (Section 4): SKt-EGARCH series with a simulated range covariate."""

import math

import numpy as np

from src import config
from src.skt import skt_ppf, skt_rvs


def simulate_range_covariate(n: int, rng: np.random.Generator) -> np.ndarray:
    """Persistent positive range series R_t = exp(x_t), x_t an AR(1) around config.SIM_R_LOG_MEAN.

    The paper does not specify the range process in the simulation; the level is calibrated to Table 3.
    """
    x = np.empty(n)
    x[0] = config.SIM_R_LOG_MEAN + rng.standard_normal() * config.SIM_R_SD / math.sqrt(1 - config.SIM_R_AR**2)
    eps = rng.standard_normal(n) * config.SIM_R_SD
    for t in range(1, n):
        x[t] = config.SIM_R_LOG_MEAN + config.SIM_R_AR * (x[t - 1] - config.SIM_R_LOG_MEAN) + eps[t]
    return np.exp(x)


def simulate_skt(params: tuple, n: int, tau: float, rng: np.random.Generator) -> dict:
    """Simulate r_1..r_n from the SKt model (Section 4 data generation) and the true one-step-ahead state.

    params = (phi_0, phi_1, beta_1, beta_2, omega, gamma_1, gamma_2, gamma_3, nu, alpha).
    r_t = Q_t - sigma_t q_tau + sigma_t Z_t with Z_t = +/- sqrt(lambda_t)|N|/(2(1-alpha)) or /(2 alpha),
    Q_1 = phi_0/(1-phi_1), sigma_1^2 = exp(omega/(1-gamma_1)).
    Returns r, R (length n), and q_next, sigma_next (Q_{n+1}, sigma_{n+1}), q_tau.
    """
    phi0, phi1, b1, b2, omega, g1, g2, g3, nu, alpha = params
    R = simulate_range_covariate(n, rng)
    q_tau = float(skt_ppf(tau, nu, alpha))
    z_innov = skt_rvs(n, nu, alpha, rng)
    r = np.empty(n)
    q, ls2 = phi0 / (1 - phi1), omega / (1 - g1)
    for t in range(n):
        sigma = math.exp(0.5 * ls2)
        r[t] = q - sigma * q_tau + sigma * z_innov[t]
        z = (r[t] - q) / sigma
        ind = 1.0 if r[t] <= q else 0.0
        q_new = phi0 + phi1 * q + b1 * R[t] + b2 * (-r[t] if r[t] < 0 else 0.0)
        ls2 = omega + g1 * ls2 + g2 * abs(z) + g3 * z * ind
        q = q_new
    return {"r": r, "R": R, "q_next": q, "sigma_next": math.exp(0.5 * ls2), "q_tau": q_tau}
