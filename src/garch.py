"""Bayesian AR(1)-GARCH(1,1) benchmarks with Student-t and Hansen skewed-t innovations.

r_t = c + phi r_{t-1} + eps_t,  eps_t = sigma_t z_t,  sigma_t^2 = omega + a eps_{t-1}^2 + b sigma_{t-1}^2,
z_t unit-variance Student-t(nu) or Hansen (1994) skewed-t(nu, lambda) (the arch library's SkewStudent).
Likelihood conditional on r_1; sigma_2^2 is initialised at the sample variance of the window.
Parameters: (c, phi, omega, a, b, nu[, lambda]).
"""

import math

import numba as nb
import numpy as np
from scipy import special

from src import config

NAMES_T = ["c", "phi", "omega", "alpha", "beta", "nu"]
NAMES_ST = NAMES_T + ["lambda"]


def skewt_constants(nu: float, lam: float) -> tuple[float, float, float]:
    """Hansen (1994) constants (a, b, c) of the skewed-t density."""
    c = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(math.pi * (nu - 2))
    a = 4 * lam * c * (nu - 2) / (nu - 1)
    b = math.sqrt(1 + 3 * lam**2 - a**2)
    return a, b, c


def standard_ppf(p: np.ndarray | float, nu: float, lam: float, skewed: bool) -> np.ndarray:
    """Quantile function of the unit-variance Student-t (lam ignored) or Hansen skewed-t innovation."""
    p = np.asarray(p, float)
    if not skewed:
        return special.stdtrit(nu, p) * math.sqrt((nu - 2) / nu)
    a, b, _ = skewt_constants(nu, lam)
    left = p < (1 - lam) / 2
    arg = np.where(left, p / (1 - lam), 0.5 + (p - (1 - lam) / 2) / (1 + lam))
    t_q = special.stdtrit(nu, np.clip(arg, 1e-300, 1 - 1e-16)) * math.sqrt((nu - 2) / nu)
    return np.where(left, ((1 - lam) * t_q - a) / b, ((1 + lam) * t_q - a) / b)


def standard_es(tau: float, nu: float, lam: float, skewed: bool) -> float:
    """E[z | z <= F^{-1}(tau)] for the unit-variance innovation, in closed form.

    The Hansen skewed-t left piece is an affine map of a truncated unit-variance Student-t, so the
    conditional mean follows from the Student-t partial moment (valid while tau < (1 - lam) / 2).
    """
    tau_t = tau / (1 - lam) if skewed else tau
    assert tau_t < 0.5, "tail level must lie in the left piece of the innovation distribution"
    s = math.sqrt((nu - 2) / nu)
    x = float(special.stdtrit(nu, tau_t))
    dens = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi) \
        * (1 + x * x / nu) ** (-(nu + 1) / 2)
    es_t = -s * (nu + x * x) / (nu - 1) * dens / tau_t
    if not skewed:
        return es_t
    a, b, _ = skewt_constants(nu, lam)
    return ((1 - lam) * es_t - a) / b


@nb.njit(cache=True)
def _garch_filter(r, c, phi, omega, a, b, nu, lam, skewed, s2_init):
    """Return (loglik of r_2..r_n | r_1, mean_{n+1}, sigma^2_{n+1})."""
    n = r.shape[0]
    s2 = s2_init
    ll = 0.0
    lg = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)
    cc = math.exp(lg) / math.sqrt(math.pi * (nu - 2))
    aa = 4 * lam * cc * (nu - 2) / (nu - 1)
    bb2 = 1 + 3 * lam * lam - aa * aa
    if skewed and bb2 <= 0.0:
        return -np.inf, 0.0, 1.0
    bb = math.sqrt(bb2) if skewed else 1.0
    for t in range(1, n):
        eps = r[t] - c - phi * r[t - 1]
        z = eps / math.sqrt(s2)
        if skewed:
            lam_s = -1.0 if bb * z + aa < 0.0 else 1.0
            u = (bb * z + aa) / (1.0 + lam_s * lam)
            ll += math.log(bb) + math.log(cc) - (nu + 1) / 2 * math.log1p(u * u / (nu - 2)) - 0.5 * math.log(s2)
        else:
            ll += lg - 0.5 * math.log(math.pi * (nu - 2)) - (nu + 1) / 2 * math.log1p(z * z / (nu - 2)) - 0.5 * math.log(s2)
        s2 = omega + a * eps * eps + b * s2
    return ll, c + phi * r[n - 1], s2


def garch_in_support(theta: np.ndarray, skewed: bool) -> bool:
    """Stationarity and positivity restrictions; nu within the configured bounds, lambda in (-1, 1)."""
    c, phi, omega, a, b, nu = theta[:6]
    ok = abs(phi) < 1 and omega > 0 and a > 0 and b > 0 and a + b < 1 \
        and config.GARCH_NU_MIN < nu < config.GARCH_NU_MAX
    if skewed:
        ok = ok and -1 < theta[6] < 1
    return bool(ok)


def garch_loglik(theta: np.ndarray, r: np.ndarray, skewed: bool) -> tuple[float, float, float]:
    """Log-likelihood and one-step-ahead (mean, variance)."""
    lam = theta[6] if skewed else 0.0
    return _garch_filter(r, theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], lam, skewed,
                         float(np.var(r)))


def garch_logpost(theta: np.ndarray, r: np.ndarray, skewed: bool) -> float:
    """Log posterior: flat priors on the restricted support, N(0, 100) on the constant."""
    if not garch_in_support(theta, skewed):
        return -np.inf
    ll = garch_loglik(theta, r, skewed)[0]
    if not np.isfinite(ll):
        return -np.inf
    return float(ll - 0.5 * theta[0] ** 2 / 100.0)


def garch_forecast(draws: np.ndarray, r: np.ndarray, tau: float, skewed: bool) -> tuple[float, float]:
    """Posterior means of VaR_{n+1} = mu + sigma F^{-1}(tau) and ES_{n+1} = mu + sigma E[z | z <= F^{-1}(tau)]."""
    var, es = np.empty(len(draws)), np.empty(len(draws))
    for i, th in enumerate(draws):
        lam = th[6] if skewed else 0.0
        _, mu, s2 = garch_loglik(th, r, skewed)
        sig = math.sqrt(s2)
        var[i] = mu + sig * float(standard_ppf(tau, th[5], lam, skewed))
        es[i] = mu + sig * standard_es(tau, th[5], lam, skewed)
    return float(var.mean()), float(es.mean())


def garch_start(r: np.ndarray, skewed: bool) -> np.ndarray:
    """Maximum-likelihood starting value from the arch library (AR(1)-GARCH(1,1), t or skewt)."""
    from arch import arch_model

    res = arch_model(r, mean="AR", lags=config.AR_LAGS, vol="GARCH", p=1, q=1,
                     dist="skewt" if skewed else "t").fit(disp="off")
    p = res.params.values
    theta = np.array(p, float)
    theta[3] = max(min(theta[3], 0.5), 1e-3)
    theta[4] = min(theta[4], 0.98 - theta[3])
    theta[5] = min(max(theta[5], config.GARCH_NU_MIN + 0.5), config.GARCH_NU_MAX - 1.0)
    return theta
