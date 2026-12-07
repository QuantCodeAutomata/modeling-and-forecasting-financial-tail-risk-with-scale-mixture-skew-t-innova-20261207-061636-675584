"""Experiment 1: Monte Carlo study of the SKt model (Section 4, Tables 1-2): parameter recovery, the long-run
quantile mu = phi_0/(1-phi_1), one-step-ahead VaR/ES accuracy, and trace/ACF diagnostics."""

import argparse
import os

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data.generate_synthetic import simulate_skt
from src import config
from src.models import fit, forecast, start_value
from src.skt import PARAM_NAMES, skt_es_standard


def to_param_draws(draws: np.ndarray) -> np.ndarray:
    """Sampler layout (..., nu*, alpha) to the reported layout (..., nu, alpha)."""
    out = draws.copy()
    out[:, 8] = 1.0 / draws[:, 8]
    return out


def one_replication(design: str, rep: int, n_iter: int, n_burn: int, thin: int, keep_draws: bool = False) -> dict:
    """Simulate one series, estimate the SKt model by MCMC, and forecast one step ahead."""
    params = config.SIM_DESIGNS[design]
    seed = config.MCMC_SEED + 1000 * (design == "M2") + rep
    rng = np.random.default_rng(seed)
    sim = simulate_skt(params, config.SIM_N, config.SIM_TAU, rng)
    r, R = sim["r"], sim["R"]
    draws, _ = fit("SKt", config.SIM_TAU, r, R, start_value("SKt", config.SIM_TAU, r, R), rng, n_iter, n_burn, thin)
    pd_ = to_param_draws(draws)
    summ = {}
    for j, name in enumerate(PARAM_NAMES):
        x = pd_[:, j]
        summ[name] = (x.mean(), np.median(x), x.std(ddof=1), *np.quantile(x, [0.025, 0.975]))
    mu = pd_[:, 0] / (1.0 - pd_[:, 1])
    summ["mu"] = (mu.mean(), np.median(mu), mu.std(ddof=1), *np.quantile(mu, [0.025, 0.975]))
    var_hat, es_hat = forecast("SKt", draws, r, R, config.SIM_TAU, rng, config.SIM_FORECAST_SIMS)
    # true one-step-ahead values: Q_{n+1} and Q_{n+1} + sigma_{n+1} e_SKt(nu, alpha, tau) with xi = Z - q_tau
    nu, alpha = params[8], params[9]
    e_skt = skt_es_standard(config.SIM_TAU, nu, alpha)
    var_true = sim["q_next"]
    es_true = var_true + sim["sigma_next"] * e_skt
    out = {"summary": summ, "var_hat": var_hat, "es_hat": es_hat, "var_true": var_true, "es_true": es_true}
    if keep_draws:
        out["draws"] = pd_
    return out


def recovery_table(results: list[dict], design: str) -> pd.DataFrame:
    """Posterior summaries averaged over replications next to the true values."""
    truth = dict(zip(PARAM_NAMES, config.SIM_DESIGNS[design]))
    truth["mu"] = truth["phi_0"] / (1 - truth["phi_1"])
    rows = {}
    for name in PARAM_NAMES + ["mu"]:
        arr = np.array([res["summary"][name] for res in results])
        rows[name] = dict(zip(["true", "mean", "median", "std", "q2.5", "q97.5"], [truth[name], *arr.mean(axis=0)]))
    return pd.DataFrame(rows).T


def accuracy_table(results: list[dict]) -> pd.DataFrame:
    """MSE (squared error) and MAPE (|error|/|true| in percent) per replication, summarised by mean and median."""
    rows = {}
    for key in ("var", "es"):
        hat = np.array([x[f"{key}_hat"] for x in results])
        true = np.array([x[f"{key}_true"] for x in results])
        mse, mape = (hat - true) ** 2, 100.0 * np.abs(hat - true) / np.abs(true)
        rows[key.upper()] = {"MSE_mean": mse.mean(), "MSE_median": np.median(mse),
                             "MAPE_mean": mape.mean(), "MAPE_median": np.median(mape)}
    return pd.DataFrame(rows).T


def pilot_diagnostics(design: str, n_iter: int, n_burn: int, thin: int) -> None:
    """Trace and ACF plots of the retained draws of a pilot replication."""
    res = one_replication(design, 0, n_iter, n_burn, thin, keep_draws=True)
    idata = az.from_dict(posterior={n: res["draws"][None, :, j] for j, n in enumerate(PARAM_NAMES)})
    az.plot_trace(idata, compact=False)
    plt.savefig(os.path.join(config.RESULTS_DIR, f"exp1_trace_{design}.png"), dpi=80)
    plt.close("all")
    az.plot_autocorr(idata, max_lag=40, combined=True)
    plt.savefig(os.path.join(config.RESULTS_DIR, f"exp1_acf_{design}.png"), dpi=80)
    plt.close("all")


def main(full: bool, n_jobs: int) -> None:
    reps = config.SIM_REPS_PAPER if full else config.SIM_REPS_RUN
    n_iter, n_burn, thin = ((config.SIM_ITER_PAPER, config.SIM_BURN_PAPER, config.SIM_THIN_PAPER) if full
                            else (config.SIM_ITER_RUN, config.SIM_BURN_RUN, config.SIM_THIN_RUN))
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    for design in config.SIM_DESIGNS:
        pilot_diagnostics(design, n_iter, n_burn, thin)
        results = Parallel(n_jobs=n_jobs)(delayed(one_replication)(design, k, n_iter, n_burn, thin)
                                          for k in range(reps))
        rec, acc = recovery_table(results, design), accuracy_table(results)
        rec.to_csv(os.path.join(config.RESULTS_DIR, f"exp1_recovery_{design}.csv"), float_format="%.4f")
        acc.to_csv(os.path.join(config.RESULTS_DIR, f"exp1_forecast_accuracy_{design}.csv"), float_format="%.4f")
        print(f"{design} ({reps} replications)\n{rec.round(4).to_string()}\n{acc.round(4).to_string()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper configuration")
    ap.add_argument("--n-jobs", type=int, default=4)
    args = ap.parse_args()
    main(args.full, args.n_jobs)
