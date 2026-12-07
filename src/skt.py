"""Scale-mixture skew-t (SKt) distribution and the SKt-EGARCH quantile model.

Parameter vector used throughout (paper Section 3):
    theta = (phi_0, phi_1, beta_1, beta_2, omega, gamma_1, gamma_2, gamma_3, nu_star, alpha)
with nu = 1 / nu_star (Section 3 prior: nu_star ~ U(0.02, 0.25)).
"""

import math

import numba as nb
import numpy as np
from scipy import special

from src import config

PARAM_NAMES = ["phi_0", "phi_1", "beta_1", "beta_2", "omega",
               "gamma_1", "gamma_2", "gamma_3", "nu", "alpha"]
LOG_SIGMA2_BOUND = 30.0  # |log sigma^2| beyond this is treated as numerical blow-up


def skt_ppf(p: np.ndarray | float, nu: np.ndarray | float, alpha: np.ndarray | float) -> np.ndarray:
    """Quantile function of the standardized SKt variate Z (Eq. 7 with Q_t - sigma_t q_tau = 0).

    Z has density 2*alpha*t_nu(z; scale 1/(2(1-alpha))) for z <= 0 and
    2*(1-alpha)*t_nu(z; scale 1/(2 alpha)) for z > 0, so P(Z <= 0) = alpha.
    Closed-form inverse of the two-piece Student-t CDF.
    """
    p, nu, alpha = np.broadcast_arrays(np.asarray(p, float), np.asarray(nu, float), np.asarray(alpha, float))
    left = p <= alpha
    arg = np.where(left, p / (2.0 * alpha), 0.5 * (1.0 + (p - alpha) / (1.0 - alpha)))
    t_q = special.stdtrit(nu, np.clip(arg, 1e-300, 1.0 - 1e-16))
    scale = np.where(left, 1.0 / (2.0 * (1.0 - alpha)), 1.0 / (2.0 * alpha))
    return scale * t_q


def skt_cdf(z: np.ndarray | float, nu: float, alpha: float) -> np.ndarray:
    """CDF of the standardized SKt variate Z."""
    z = np.asarray(z, float)
    s_left, s_right = 1.0 / (2.0 * (1.0 - alpha)), 1.0 / (2.0 * alpha)
    return np.where(z <= 0, 2.0 * alpha * special.stdtr(nu, z / s_left),
                    alpha + (1.0 - alpha) * (2.0 * special.stdtr(nu, z / s_right) - 1.0))


def skt_pdf(z: np.ndarray | float, nu: float, alpha: float) -> np.ndarray:
    """Density of the standardized SKt variate Z (Eq. 7 evaluated at Q_t - sigma_t q_tau = 0, sigma_t = 1)."""
    z = np.asarray(z, float)
    c_nu = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi)
    w = alpha - (z <= 0)
    return 4.0 * alpha * (1.0 - alpha) * c_nu * (1.0 + 4.0 * z**2 * w**2 / nu) ** (-(nu + 1) / 2)


def skt_rvs(size: int | tuple, nu: np.ndarray | float, alpha: np.ndarray | float,
            rng: np.random.Generator) -> np.ndarray:
    """Draw Z ~ SKt(0, 1, nu, alpha) by the hierarchical two-piece construction (Section 2).

    lambda ~ IG(nu/2, nu/2); with probability alpha Z = -sqrt(lambda)|N|/(2(1-alpha)),
    otherwise Z = +sqrt(lambda)|N|/(2 alpha).
    """
    lam = nu / rng.chisquare(nu, size=size)
    half_normal = np.abs(rng.standard_normal(size))
    left = rng.uniform(size=size) <= alpha
    return np.where(left, -np.sqrt(lam) * half_normal / (2.0 * (1.0 - alpha)),
                    np.sqrt(lam) * half_normal / (2.0 * alpha))


def skt_es_standard(tau: float, nu: float, alpha: float) -> float:
    """e_SKt(nu, alpha, tau) = E{xi | xi <= 0} for xi = Z - q_tau, Z ~ SKt(0,1,nu,alpha).

    Closed-form truncated Student-t mean on the left piece (valid when tau <= alpha, i.e. the
    tau-quantile lies on the left piece); otherwise the quantile function is integrated.
    """
    assert nu > 1.0
    q_tau = float(skt_ppf(tau, nu, alpha))
    if tau <= alpha:
        s_left = 1.0 / (2.0 * (1.0 - alpha))
        c = q_tau / s_left
        f_nu = c_nu_of(nu) * (1.0 + c * c / nu) ** (-(nu + 1) / 2)
        es_z = 2.0 * alpha * s_left * (-(nu + c * c) / (nu - 1.0) * f_nu) / tau
    else:
        es_z = quantile_integral(lambda p: skt_ppf(p, nu, alpha), tau) / tau
    return es_z - q_tau


def quantile_integral(ppf, tau: float, n_nodes: int = 96, power: float = 8.0) -> float:
    """int_0^tau ppf(p) dp by Gauss-Legendre after the substitution p = tau * u**power (tames the tail)."""
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    u, wu = 0.5 * (x + 1.0), 0.5 * w
    p = tau * u**power
    return float(np.sum(wu * ppf(p) * tau * power * u ** (power - 1.0)))


@nb.njit(cache=True)
def skt_filter(r, rng_cov, phi0, phi1, b1, b2, omega, g1, g2, g3, nu, alpha, q_tau, c_nu):
    """Run the Eq. 8-9 recursions and return (log-likelihood of r_2..r_n | r_1, Q_{n+1}, log sigma^2_{n+1}).

    Q_1 = phi_0/(1-phi_1), sigma_1^2 = exp(omega/(1-gamma_1)); likelihood is Eq. 7, conditional on r_1.
    The returned log-likelihood is -inf when the recursion leaves a numerically admissible range.
    """
    n = r.shape[0]
    q = phi0 / (1.0 - phi1)
    ls2 = omega / (1.0 - g1)
    const = math.log(4.0 * alpha * (1.0 - alpha) * c_nu)
    ll = 0.0
    for t in range(n):
        if ls2 > 30.0 or ls2 < -30.0:
            return -np.inf, q, ls2
        sig = math.exp(0.5 * ls2)
        d = r[t] - q
        if t > 0:
            x = d + sig * q_tau
            w = alpha - (1.0 if x <= 0.0 else 0.0)
            ll += const - 0.5 * ls2 - 0.5 * (nu + 1.0) * math.log1p(4.0 * x * x * w * w / (nu * sig * sig))
        z = d / sig
        ind = 1.0 if d <= 0.0 else 0.0
        neg = -r[t] if r[t] < 0.0 else 0.0
        q = phi0 + phi1 * q + b1 * rng_cov[t] + b2 * neg
        ls2 = omega + g1 * ls2 + g2 * abs(z) + g3 * z * ind
    return ll, q, ls2


def c_nu_of(nu: float) -> float:
    """C_nu = Gamma((nu+1)/2) / (sqrt(nu*pi) Gamma(nu/2)) of Eq. 7."""
    return math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi)


def skt_in_support(theta: np.ndarray) -> bool:
    """Prior support: A_1, A_2 of Section 3 and nu_star in (0.02, 0.25), alpha in (0, 1)."""
    phi0, phi1, b1, b2, _, g1, g2, _, ns, al = theta
    return bool(phi0 < 0 and -1 < phi1 < 1 and b1 <= 0 and b2 <= 0 and abs(g1) < 1 and g2 > 0
                and config.NU_STAR_MIN <= ns <= config.NU_STAR_MAX and 0 < al < 1)


def skt_loglik(theta: np.ndarray, r: np.ndarray, R_lag: np.ndarray, tau: float) -> tuple[float, float, float]:
    """Log-likelihood (Eq. 13 via the closed form Eq. 7) plus the one-step-ahead state (Q_{n+1}, log sigma^2_{n+1}).

    r is the series r_1..r_n and R_lag the matching range covariate R_1..R_n (R_t enters Q_{t+1}).
    """
    nu = 1.0 / theta[8]
    q_tau = float(skt_ppf(tau, nu, theta[9]))
    return skt_filter(r, R_lag, theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6],
                      theta[7], nu, theta[9], q_tau, c_nu_of(nu))


def skt_logpost(theta: np.ndarray, r: np.ndarray, R_lag: np.ndarray, tau: float) -> float:
    """Log posterior: Eq. 13 likelihood x truncated-normal priors for beta, gamma x U(0,1) for alpha x U for nu_star."""
    if not skt_in_support(theta):
        return -np.inf
    ll = skt_loglik(theta, r, R_lag, tau)[0]
    if not np.isfinite(ll):
        return -np.inf
    log_prior = -0.5 * (np.sum(theta[:4] ** 2) / config.PRIOR_VAR_BETA
                        + np.sum(theta[4:8] ** 2) / config.PRIOR_VAR_GAMMA)
    return float(ll + log_prior)


def skt_forecast(draws: np.ndarray, r: np.ndarray, R_lag: np.ndarray, tau: float,
                 rng: np.random.Generator, n_sim: int = 1) -> tuple[float, float]:
    """One-step-ahead predictive VaR and ES (Eqs. 16-17).

    draws: (J, 10) posterior draws in the layout (..., nu_star, alpha).
    VaR = posterior mean of Q_{n+1}^{[j]}; ES = mean of simulated returns
    r_{n+1} = Q_{n+1} + sigma_{n+1}(Z - q_tau) (n_sim per draw) that fall below the VaR forecast.
    """
    j = draws.shape[0]
    q_next = np.empty(j)
    sig_next = np.empty(j)
    for i in range(j):
        _, q_next[i], ls2 = skt_loglik(draws[i], r, R_lag, tau)
        sig_next[i] = math.exp(0.5 * ls2)
    nu, alpha = 1.0 / draws[:, 8], draws[:, 9]
    q_tau = skt_ppf(tau, nu, alpha)
    var = float(q_next.mean())
    z = skt_rvs((n_sim, j), nu[None, :], alpha[None, :], rng)
    sim = q_next[None, :] + sig_next[None, :] * (z - q_tau[None, :])
    tail = sim[sim < var]
    es = float(tail.mean()) if tail.size else var
    return var, es
