"""Forecast evaluation (Section 3.1): violations, VaR backtests, joint VaR-ES scores, quantile scores,
the ES evaluation measure, identification functions and Diebold-Mariano comparisons.

VaR (Q) and ES forecasts are percentage returns and must be negative (ES < 0).
"""

import numpy as np
import statsmodels.api as sm
from scipy import stats

from src import config


def _check(r: np.ndarray, q: np.ndarray, es: np.ndarray | None = None) -> None:
    assert r.shape == q.shape and r.ndim == 1 and len(r) > 0
    if es is not None:
        assert es.shape == r.shape and np.all(es < 0), "ES forecasts must be negative"


def violations(r: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Violation indicator I(r_t < Q_t(tau)) as a 0/1 float array."""
    _check(r, q)
    return (r < q).astype(float)


def kupiec_uc(hits: np.ndarray, tau: float) -> float:
    """Kupiec unconditional coverage LR test p-value (chi-square, 1 df)."""
    m, x = len(hits), hits.sum()
    p_hat = x / m
    ll0 = (m - x) * np.log(1 - tau) + x * np.log(tau)
    ll1 = 0.0 if x in (0, m) else (m - x) * np.log(1 - p_hat) + x * np.log(p_hat)
    return float(stats.chi2.sf(max(2 * (ll1 - ll0), 0.0), 1))


def christoffersen_cc(hits: np.ndarray, tau: float) -> float:
    """Christoffersen conditional coverage LR test p-value (coverage + first-order independence, 2 df)."""
    h = hits.astype(int)
    n = np.array([[np.sum((h[:-1] == i) & (h[1:] == j)) for j in (0, 1)] for i in (0, 1)], float)
    m, x = len(h) - 1, h[1:].sum()  # transitions are conditional on the first observation
    ll0 = (m - x) * np.log(1 - tau) + x * np.log(tau)

    def xlogy(a: float, b: float) -> float:
        return 0.0 if a == 0 else a * np.log(b)

    pi01 = n[0, 1] / max(n[0].sum(), 1)
    pi11 = n[1, 1] / max(n[1].sum(), 1)
    ll_ind = xlogy(n[0, 0], 1 - pi01) + xlogy(n[0, 1], pi01) + xlogy(n[1, 0], 1 - pi11) + xlogy(n[1, 1], pi11)
    lr_cc = 2 * (ll_ind - ll0)
    return float(stats.chi2.sf(max(lr_cc, 0.0), 2))


def dq_test(hits: np.ndarray, q: np.ndarray, tau: float, n_lags: int = config.DQ_LAGS) -> float:
    """Engle-Manganelli dynamic quantile test p-value.

    Regressors: constant, n_lags lagged hits and the current VaR forecast; statistic
    Hit' X (X'X)^{-1} X' Hit / (tau (1 - tau)) ~ chi-square(n_lags + 2).
    """
    hit = hits - tau
    cols = [np.ones(len(hit) - n_lags)]
    cols += [hit[n_lags - k - 1:len(hit) - k - 1] for k in range(n_lags)]
    cols.append(q[n_lags:])
    x = np.column_stack(cols)
    y = hit[n_lags:]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    stat = float(beta @ (x.T @ x) @ beta / (tau * (1 - tau)))
    return float(stats.chi2.sf(stat, x.shape[1]))


def al_score(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> np.ndarray:
    """AL log score, Eq. 24 (Taylor 2019): -log((tau-1)/ES) - (tau - I)(r - Q)/(tau ES) per observation."""
    _check(r, q, es)
    ind = (r < q).astype(float)
    return -np.log((tau - 1.0) / es) - (tau - ind) * (r - q) / (tau * es)


def fz_score(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> np.ndarray:
    """FZ score, Eq. 25: I (r - Q)/(tau ES) + Q/ES + log(-ES) - 1."""
    _check(r, q, es)
    ind = (r < q).astype(float)
    return ind * (r - q) / (tau * es) + q / es + np.log(-es) - 1.0


def nz_score(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> np.ndarray:
    """NZ score, Eq. 26: 0.5 (-ES)^{-1/2} [ES - Q + I (Q - r)/tau] + (-ES)^{1/2}."""
    _check(r, q, es)
    ind = (r < q).astype(float)
    return 0.5 * (-es) ** -0.5 * (es - q + ind * (q - r) / tau) + (-es) ** 0.5


def quantile_score(r: np.ndarray, q: np.ndarray, tau: float) -> float:
    """Quantile score QS = sum_t (tau - I(r_t < Q_t))(r_t - Q_t), Eq. 18."""
    _check(r, q)
    return float(np.sum((tau - (r < q)) * (r - q)))


def penalized_quantile_score(r: np.ndarray, q: np.ndarray, tau: float, lam: float) -> float:
    """PQS_lambda = QS + lambda m |p_hat - tau|, Eqs. 19-20."""
    m = len(r)
    p_hat = float(np.mean(r < q))
    return quantile_score(r, q, tau) + lam * m * abs(p_hat - tau)


def es_evaluation(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> float:
    """ES evaluation measure in the spirit of Embrechts et al. (2005).

    With delta_t = r_t - ES_t, the average of (i) the mean |delta_t| over VaR-violation days and
    (ii) the mean |delta_t| over days whose delta_t lies in its lower tau-tail. The paper describes the
    measure only verbally, so this form is an interpretation.
    """
    _check(r, q, es)
    delta = r - es
    viol = r < q
    term1 = np.mean(np.abs(delta[viol])) if viol.any() else 0.0
    tail = delta <= np.quantile(delta, tau)
    term2 = np.mean(np.abs(delta[tail]))
    return float(0.5 * (term1 + term2))


def backtest_table(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> dict:
    """All Table 4-5 measures for one model and risk level (AL/FZ/NZ are sample means times 100)."""
    hits = violations(r, q)
    p_uc, p_cc, p_dq = kupiec_uc(hits, tau), christoffersen_cc(hits, tau), dq_test(hits, q, tau)
    return {
        "violations": int(hits.sum()), "p_hat_pct": 100.0 * float(hits.mean()),
        "AL": 100.0 * float(al_score(r, q, es, tau).mean()),
        "FZ": 100.0 * float(fz_score(r, q, es, tau).mean()),
        "NZ": 100.0 * float(nz_score(r, q, es, tau).mean()),
        "ES_eval": es_evaluation(r, q, es, tau),
        "UC": p_uc, "CC": p_cc, "DQ": p_dq,
        "rejections": int(sum(p < config.TEST_LEVEL for p in (p_uc, p_cc, p_dq))),
    }


def identification_means(r: np.ndarray, q: np.ndarray, es: np.ndarray, tau: float) -> dict:
    """Sample means of V_I and V_II (Eqs. 21-22) and distances D_I, D_II (Eq. 23); indicator I(r <= Q)."""
    _check(r, q, es)
    ind = (r <= q).astype(float)
    v1 = np.mean(ind - tau)
    v_i2 = np.mean(es - r * ind / tau)
    v_ii2 = np.mean(es - q + (q - r) * ind / tau)
    return {"V_I_1": float(v1), "V_I_2": float(v_i2), "D_I": float(np.hypot(v1, v_i2)),
            "V_II_1": float(v1), "V_II_2": float(v_ii2), "D_II": float(np.hypot(v1, v_ii2))}


def diebold_mariano(d: np.ndarray, lags: int | None = config.DM_NW_LAGS) -> tuple[float, float]:
    """DM statistics of a loss differential d_t: (ordinary, Newey-West HAC with the given lag).

    lags=None uses the rule of thumb floor(4 (m/100)^(2/9)).
    """
    if lags is None:
        lags = int(np.floor(4 * (len(d) / 100) ** (2 / 9)))
    assert d.ndim == 1 and len(d) > lags + 1
    x = np.ones(len(d))
    plain = sm.OLS(d, x).fit()
    hac = sm.OLS(d, x).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False})
    return float(plain.tvalues[0]), float(hac.tvalues[0])
