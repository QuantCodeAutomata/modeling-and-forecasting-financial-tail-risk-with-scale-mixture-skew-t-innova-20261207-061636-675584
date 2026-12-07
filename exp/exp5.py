"""Experiment 5: identification-based adequacy (Table 7, Figure 5) and pairwise Diebold-Mariano tests (Table 9)."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from exp.exp3 import TAG, oos_inputs
from src import config
from src.evaluation import diebold_mariano, fz_score, identification_means
from src.models import MODEL_NAMES
from src.rolling import all_forecasts


def dm_tables(r: np.ndarray, fc: dict, tau: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pairwise DM and DM_NW statistics on FZ differentials d_t = S^(row) - S^(col); negative favours the row model."""
    fz = {m: fz_score(r, fc[(m, tau)][:, 0], fc[(m, tau)][:, 1], tau) for m in MODEL_NAMES}
    dm = pd.DataFrame(np.nan, index=MODEL_NAMES, columns=MODEL_NAMES)
    nw = dm.copy()
    for a in MODEL_NAMES:
        for b in MODEL_NAMES:
            if a != b:
                dm.loc[a, b], nw.loc[a, b] = diebold_mariano(fz[a] - fz[b])
    return dm, nw


def main(full: bool) -> None:
    n = config.ROLL_N_ORIGINS_PAPER if full else config.ROLL_N_ORIGINS_RUN
    x, r_oos, _ = oos_inputs(n)
    fc = all_forecasts(x["r"].values, x["R"].values, n)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, tau in zip(axes, config.TAU_LEVELS):
        ident = pd.DataFrame({m: identification_means(r_oos, fc[(m, tau)][:, 0], fc[(m, tau)][:, 1], tau)
                              for m in MODEL_NAMES}).T
        ident.index.name = "model"
        ident.to_csv(os.path.join(config.RESULTS_DIR, f"exp5_table7_{TAG[tau]}.csv"), float_format="%.4f")
        print(f"tau={tau}\n{ident.round(4).to_string()}")
        pos = np.arange(len(MODEL_NAMES))
        ax.bar(pos - 0.2, ident["D_I"], 0.4, label="D_I")
        ax.bar(pos + 0.2, ident["D_II"], 0.4, label="D_II")
        ax.set_xticks(pos, MODEL_NAMES, rotation=20)
        ax.set_title(f"tau = {tau}")
        ax.set_ylabel("distance")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(config.RESULTS_DIR, "exp5_fig5_identification.png"), dpi=110)
    dm, nw = dm_tables(r_oos, fc, config.DM_TAU)
    dm.to_csv(os.path.join(config.RESULTS_DIR, "exp5_table9_dm.csv"), float_format="%.3f")
    nw.to_csv(os.path.join(config.RESULTS_DIR, "exp5_table9_dm_nw.csv"), float_format="%.3f")
    print(f"DM\n{dm.round(3).to_string()}\nDM_NW\n{nw.round(3).to_string()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="use the paper configuration")
    main(ap.parse_args().full)
