"""Experiment 4: penalized quantile score of VaR forecasts across penalty weights (Table 6, Figure 4)."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from exp.exp3 import TAG, oos_inputs
from src import config
from src.evaluation import penalized_quantile_score, quantile_score
from src.models import MODEL_NAMES
from src.rolling import all_forecasts


def main(full: bool) -> None:
    n = config.ROLL_N_ORIGINS_PAPER if full else config.ROLL_N_ORIGINS_RUN
    x, r_oos, _ = oos_inputs(n)
    fc = all_forecasts(x["r"].values, x["R"].values, n)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, tau in zip(axes, config.TAU_LEVELS):
        rows = {}
        for m in MODEL_NAMES:
            q = fc[(m, tau)][:, 0]
            row = {"p_hat_pct": 100.0 * float((r_oos < q).mean()), "QS": quantile_score(r_oos, q, tau)}
            for lam in config.PQS_LAMBDAS:
                row[f"PQS_lambda_{lam}"] = penalized_quantile_score(r_oos, q, tau, lam)
            rows[m] = row
            ax.plot(config.PQS_LAMBDAS, [row[f"PQS_lambda_{lam}"] for lam in config.PQS_LAMBDAS], marker="o", label=m)
        table = pd.DataFrame(rows).T
        table.index.name = "model"
        table.to_csv(os.path.join(config.RESULTS_DIR, f"exp4_table_{TAG[tau]}.csv"), float_format="%.4f")
        print(f"tau={tau}\n{table.round(4).to_string()}")
        ax.set_title(f"tau = {tau}")
        ax.set_xlabel("penalty weight lambda")
        ax.set_ylabel("PQS")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "exp4_fig4_pqs.png"), dpi=110)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper configuration")
    main(ap.parse_args().full)
