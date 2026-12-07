"""Experiment 3: out-of-sample comparison of joint VaR-ES forecasts (Tables 4-5, Figures 2-3)."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_brent_series
from src import config
from src.evaluation import backtest_table
from src.models import MODEL_NAMES
from src.rolling import all_forecasts

TAG = {0.01: "1pct", 0.025: "2_5pct"}


def oos_inputs(n_origins: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Full series, out-of-sample returns and dates for the n_origins forecast days."""
    x = load_brent_series(config.DATA_START, config.DATA_END)
    assert len(x) >= config.N_IN_SAMPLE + n_origins
    oos = x.iloc[config.N_IN_SAMPLE:config.N_IN_SAMPLE + n_origins]
    return x, oos["r"].values, oos.index.values


def path_plot(r: np.ndarray, dates: np.ndarray, fc: dict, models: list[str], tau: float, path: str,
              show_es_gap: str | None = None) -> None:
    """VaR/ES paths with violation markers; optional extra panel with |VaR - ES| of one model (Figure 2)."""
    nrow = len(models) + (1 if show_es_gap else 0)
    fig, axes = plt.subplots(nrow, 1, figsize=(11, 2.8 * nrow), sharex=True, squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        q, es = fc[(m, tau)][:, 0], fc[(m, tau)][:, 1]
        ax.plot(dates, r, color="0.6", lw=0.5, label="return")
        ax.plot(dates, q, color="C0", lw=0.8, label="VaR")
        ax.plot(dates, es, color="C3", lw=0.8, label="ES")
        hit = r < q
        ax.scatter(dates[hit], r[hit], color="k", s=10, zorder=3, label="violation")
        ax.set_title(f"{m}, tau = {tau}")
        ax.set_ylabel("percent")
        ax.legend(loc="lower left", ncol=4, fontsize=7)
    if show_es_gap:
        ax = axes[-1, 0]
        v = fc[(show_es_gap, tau)]
        ax.plot(dates, np.abs(v[:, 0] - v[:, 1]), color="C2", lw=0.8)
        ax.set_title(f"{show_es_gap}: |VaR - ES|, tau = {tau}")
        ax.set_ylabel("percent")
    axes[-1, 0].set_xlabel("date")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(full: bool) -> None:
    n = config.ROLL_N_ORIGINS_PAPER if full else config.ROLL_N_ORIGINS_RUN
    x, r_oos, dates = oos_inputs(n)
    print(f"series {len(x)} obs {x.index[0].date()}..{x.index[-1].date()}, forecasts {n} "
          f"{pd.Timestamp(dates[0]).date()}..{pd.Timestamp(dates[-1]).date()}")
    fc = all_forecasts(x["r"].values, x["R"].values, n)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    for tau in config.TAU_LEVELS:
        rows = {m: backtest_table(r_oos, fc[(m, tau)][:, 0], fc[(m, tau)][:, 1], tau) for m in MODEL_NAMES}
        table = pd.DataFrame(rows).T
        table.index.name = "model"
        table.to_csv(os.path.join(config.RESULTS_DIR, f"exp3_table_{TAG[tau]}.csv"), float_format="%.4f")
        print(f"tau={tau}\n{table.round(4).to_string()}")
        path_plot(r_oos, dates, fc, ["SKt"], tau, os.path.join(config.RESULTS_DIR, f"exp3_fig2_skt_{TAG[tau]}.png"),
                  show_es_gap="SKt")
        path_plot(r_oos, dates, fc, [m for m in MODEL_NAMES if m != "SKt"], tau,
                  os.path.join(config.RESULTS_DIR, f"exp3_fig3_competitors_{TAG[tau]}.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper configuration")
    main(ap.parse_args().full)
