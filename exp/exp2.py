"""Experiment 2: Bayesian posterior estimation of the SKt model on Brent futures (Table 8, Figure 6), Table 3
descriptive statistics, and the full-sample re-estimation."""

import argparse
import os

import arviz as az
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from data.data_loader import load_brent_series
from exp.exp1 import to_param_draws
from exp.exp3 import TAG
from src import config
from src.models import fit, start_value
from src.skt import PARAM_NAMES


def descriptive_table(x: pd.DataFrame) -> pd.DataFrame:
    """Table 3: summary statistics of r_t and R_t in the in-sample and out-of-sample periods."""
    n_in = config.N_IN_SAMPLE
    parts = {"in-sample": x.iloc[:n_in], "out-of-sample": x.iloc[n_in:n_in + config.N_OUT_SAMPLE]}
    rows = {}
    for label, part in parts.items():
        for col in ("r", "R"):
            v = part[col].values
            rows[f"{col} {label}"] = {"n": len(v), "min": v.min(), "max": v.max(), "mean": v.mean(),
                                      "median": np.median(v), "std": v.std(ddof=1), "skewness": stats.skew(v),
                                      "excess_kurtosis": stats.kurtosis(v)}
    return pd.DataFrame(rows).T


def fifth_origin(x: pd.DataFrame) -> int:
    """Index n of the estimation window end (window = x[n-N_IN:n]) whose next-day return is r_{n+1} = -4.234."""
    oos_r = x["r"].values[config.N_IN_SAMPLE:config.N_IN_SAMPLE + 10]
    hits = np.where(np.abs(oos_r + 4.234) < 6e-4)[0]
    assert len(hits) >= 1, "no forecast origin with r_{n+1} = -4.234 among the first ten out-of-sample days"
    return config.N_IN_SAMPLE + int(hits[0])


def summarize(draws: np.ndarray) -> pd.DataFrame:
    """Posterior mean, median, s.d., 2.5% and 97.5% quantiles of the ten parameters and mu = phi_0/(1-phi_1)."""
    p = to_param_draws(draws)
    cols = {n: p[:, j] for j, n in enumerate(PARAM_NAMES)}
    cols["mu"] = p[:, 0] / (1.0 - p[:, 1])
    rows = {n: {"mean": v.mean(), "median": np.median(v), "std": v.std(ddof=1),
                "q2.5": np.quantile(v, 0.025), "q97.5": np.quantile(v, 0.975)} for n, v in cols.items()}
    return pd.DataFrame(rows).T


def estimate(r: np.ndarray, R: np.ndarray, tau: float, seed: int) -> np.ndarray:
    """SKt posterior draws for one estimation window."""
    rng = np.random.default_rng(seed)
    d, _ = fit("SKt", tau, r, R, start_value("SKt", tau, r, R), rng, config.EMP_ITER_RUN, config.EMP_BURN_RUN,
               config.EMP_THIN_RUN)
    return d


def diagnostics_plots(draws: np.ndarray, tag: str) -> None:
    """Figure 6: trace and ACF plots of the retained draws."""
    p = to_param_draws(draws)
    idata = az.from_dict(posterior={n: p[None, :, j] for j, n in enumerate(PARAM_NAMES)})
    az.plot_trace(idata, compact=False)
    plt.savefig(os.path.join(config.RESULTS_DIR, f"exp2_fig6_trace_{tag}.png"), dpi=80)
    plt.close("all")
    az.plot_autocorr(idata, max_lag=40, combined=True)
    plt.savefig(os.path.join(config.RESULTS_DIR, f"exp2_fig6_acf_{tag}.png"), dpi=80)
    plt.close("all")


def main() -> None:
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    x = load_brent_series(config.DATA_START, config.DATA_END)
    desc = descriptive_table(x)
    desc.index.name = "series"
    desc.to_csv(os.path.join(config.RESULTS_DIR, "exp2_table3_descriptive.csv"), float_format="%.3f")
    print(desc.round(3).to_string())
    n = fifth_origin(x)
    w = config.N_IN_SAMPLE
    window = x.iloc[n - w:n]
    full = x.iloc[:config.N_IN_SAMPLE + config.N_OUT_SAMPLE]
    print(f"fifth origin: window {window.index[0].date()}..{window.index[-1].date()}, next-day r = {x['r'].iloc[n]:.3f}")
    for tau in config.TAU_LEVELS:
        seed = config.MCMC_SEED + int(1e4 * tau)
        d = estimate(window["r"].values, window["R"].values, tau, seed)
        tab = summarize(d)
        tab.index.name = "parameter"
        tab.to_csv(os.path.join(config.RESULTS_DIR, f"exp2_table8_{TAG[tau]}.csv"), float_format="%.4f")
        print(f"tau={tau} rolling-window estimate\n{tab.round(4).to_string()}")
        if tau == 0.01:
            diagnostics_plots(d, TAG[tau])
        d_full = estimate(full["r"].values, full["R"].values, tau, seed + 1)
        tab_full = summarize(d_full)
        tab_full.index.name = "parameter"
        tab_full.to_csv(os.path.join(config.RESULTS_DIR, f"exp2_fullsample_{TAG[tau]}.csv"), float_format="%.4f")
        print(f"tau={tau} full sample ({len(full)} obs)\n{tab_full.round(4).to_string()}")


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    main()
