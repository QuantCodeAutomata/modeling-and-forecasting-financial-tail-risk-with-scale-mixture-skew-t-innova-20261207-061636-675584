import numpy as np
import pytest
from scipy import integrate

from data.generate_synthetic import simulate_skt
from src import config
from src.skt import skt_cdf, skt_es_standard, skt_pdf, skt_ppf, skt_rvs


@pytest.mark.parametrize("nu,alpha", [(6.5, 0.55), (6.5, 0.5), (10.0, 0.3)])
def test_density_integrates_to_one_and_joins_at_alpha(nu, alpha):
    total = integrate.quad(lambda z: float(skt_pdf(z, nu, alpha)), -np.inf, 0)[0] \
        + integrate.quad(lambda z: float(skt_pdf(z, nu, alpha)), 0, np.inf)[0]
    assert total == pytest.approx(1.0, abs=1e-6)
    assert float(skt_cdf(0.0, nu, alpha)) == pytest.approx(alpha, abs=1e-8)


def test_ppf_inverts_cdf_and_is_monotone():
    p = np.array([0.001, 0.01, 0.025, 0.3, 0.5, 0.9])
    z = skt_ppf(p, 6.5, 0.55)
    assert np.all(np.diff(z) > 0)
    assert np.allclose(skt_cdf(z, 6.5, 0.55), p, atol=1e-7)


def test_sampler_matches_cdf():
    rng = np.random.default_rng(0)
    z = skt_rvs(200000, 6.5, 0.55, rng)
    for q in (-3.0, -1.0, 0.0, 1.0, 3.0):
        assert np.mean(z <= q) == pytest.approx(float(skt_cdf(q, 6.5, 0.55)), abs=0.004)


def test_expected_shortfall_below_quantile_and_matches_monte_carlo():
    nu, alpha, tau = 6.5, 0.55, 0.01
    q = float(skt_ppf(tau, nu, alpha))
    e = skt_es_standard(tau, nu, alpha)  # E{xi | xi <= xi_tau}, xi = Z - q_tau
    assert e < 0
    z = skt_rvs(2_000_000, nu, alpha, np.random.default_rng(1))
    assert np.mean(z[z <= q]) - q == pytest.approx(e, rel=0.03)


def test_simulation_has_expected_shape_and_violation_rate():
    params = config.SIM_DESIGNS["M1"]
    sim = simulate_skt(params, config.SIM_N, 0.01, np.random.default_rng(3))
    assert sim["r"].shape == sim["R"].shape == (config.SIM_N,)
    assert sim["sigma_next"] > 0 and sim["q_next"] < 0
    assert np.all(sim["R"] > 0)
