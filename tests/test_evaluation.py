import numpy as np
import pytest

from src import config
from src.evaluation import (backtest_table, christoffersen_cc, diebold_mariano, dq_test, fz_score, al_score,
                            identification_means, kupiec_uc, nz_score, penalized_quantile_score, quantile_score)


def test_kupiec_accepts_nominal_and_rejects_excess_violations():
    ok = np.zeros(1000)
    ok[::100] = 1
    assert kupiec_uc(ok, 0.01) == pytest.approx(1.0)
    bad = np.zeros(1000)
    bad[:40] = 1
    assert kupiec_uc(bad, 0.01) < 1e-6


def test_christoffersen_rejects_clustering():
    clustered = np.zeros(1000)
    clustered[500:510] = 1
    spread = np.zeros(1000)
    spread[::100] = 1
    assert christoffersen_cc(clustered, 0.01) < 0.01 < christoffersen_cc(spread, 0.01)


def test_dq_test_pvalue_in_unit_interval():
    rng = np.random.default_rng(0)
    q = -2 + 0.1 * rng.standard_normal(1000)
    r = rng.standard_normal(1000) * 1.0
    p = dq_test((r < q).astype(float), q, 0.01)
    assert 0.0 <= p <= 1.0


def test_pqs_equals_qs_when_violation_rate_is_nominal_and_grows_with_lambda():
    r = np.linspace(-3, 3, 1000)
    q = np.full(1000, np.quantile(r, 0.025))
    qs = quantile_score(r, q, 0.025)
    assert penalized_quantile_score(r, q, 0.025, 2.0) == pytest.approx(qs, abs=1e-9) or np.mean(r < q) != 0.025
    q2 = np.full(1000, np.quantile(r, 0.05))
    vals = [penalized_quantile_score(r, q2, 0.025, lam) for lam in config.PQS_LAMBDAS]
    assert np.all(np.diff(vals) > 0)
    # m |p_hat - tau| lambda: 1000 * 0.025 * 0.5 = 12.5 per half unit of lambda
    assert vals[1] - vals[0] == pytest.approx(0.5 * 1000 * abs(np.mean(r < q2) - 0.025))


def test_fz_nz_minimised_at_true_var_es_of_normal_sample():
    from scipy import stats
    rng = np.random.default_rng(2)
    tau = 0.05
    r = rng.standard_normal(200000) - 5.0
    q_true = -5.0 + stats.norm.ppf(tau)
    es_true = -5.0 - stats.norm.pdf(stats.norm.ppf(tau)) / tau
    n = len(r)
    for score in (fz_score, nz_score):
        best = score(r, np.full(n, q_true), np.full(n, es_true), tau).mean()
        worse = score(r, np.full(n, q_true * 0.9), np.full(n, es_true * 0.8), tau).mean()
        assert best < worse


def test_identification_functions_vanish_at_truth():
    from scipy import stats
    rng = np.random.default_rng(3)
    tau = 0.05
    r = rng.standard_normal(400000)
    q = np.full(len(r), stats.norm.ppf(tau))
    es = np.full(len(r), -stats.norm.pdf(stats.norm.ppf(tau)) / tau)
    out = identification_means(r, q, es, tau)
    assert out["D_I"] < 0.02 and out["D_II"] < 0.02


def test_diebold_mariano_sign_and_nw_larger_variance_under_autocorrelation():
    rng = np.random.default_rng(4)
    e = rng.standard_normal(1000)
    d = -0.3 + np.convolve(e, np.ones(5) / 5, mode="same") * 2
    dm, nw = diebold_mariano(d, 9)
    assert dm < 0 and nw < 0 and abs(nw) < abs(dm)


def test_backtest_table_keys_and_rejection_count():
    rng = np.random.default_rng(5)
    r = rng.standard_normal(1000)
    q = np.full(1000, -2.326)
    es = np.full(1000, -2.665)
    out = backtest_table(r, q, es, 0.01)
    assert out["violations"] == int((r < q).sum()) and 0 <= out["rejections"] <= 3


def test_al_score_matches_closed_form_and_is_finite():
    r, q, es, tau = np.array([-3.0, 1.0]), np.array([-2.0, -2.0]), np.array([-3.0, -3.0]), 0.05
    expect = -np.log((tau - 1) / es) - (tau - (r < q)) * (r - q) / (tau * es)
    assert np.allclose(al_score(r, q, es, tau), expect) and np.all(np.isfinite(expect))
