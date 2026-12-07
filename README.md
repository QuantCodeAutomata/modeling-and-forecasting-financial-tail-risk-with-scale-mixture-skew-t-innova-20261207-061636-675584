# Modeling and Forecasting Financial Tail Risk with Scale-Mixture Skew-t Innovations

Paper: Cathy W. S. Chen, Edward M. H. Lin, Yasuhiro Omori, *Modeling and Forecasting Financial Tail Risk with Scale-Mixture Skew-t Innovations* (arXiv 2612.02999v2).

This repository replicates the paper's Bayesian skew Student-t (SKt) quantile/EGARCH model, its simulation study (Section 4) and its Brent crude oil futures application (Section 5): posterior estimation, rolling one-step-ahead VaR/ES forecasts for SKt, ASL, TASL, AR-GARCH-t and AR-GARCH-st at tau = 1% and 2.5%, backtests, joint scores, the penalized quantile score and identification-based/Diebold-Mariano comparisons.

Findings, paper comparison, deviations and unreproduced items are in `results/RESULTS.md`. In short: the data check, the long-run quantile, alpha, nu and gamma_2 recovery, and the AR-GARCH/ASL/TASL benchmarks are close to the paper; the dynamic SKt parameters and the SKt forecasting superiority are not reproduced.

## Setup

```
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

OHLCV bars for Brent futures (`BZ=F`) are loaded only through `data/data_loader.py` (QuantX Dataloader). Experiment 1 uses synthetic data from `data/generate_synthetic.py`.

## Layout

- `src/` — `config.py` (all parameters), `skt.py` (SKt density, CDF, quantile, expected tail value), `models.py` and `mcmc.py` (SKt-EGARCH likelihood and Metropolis-within-Gibbs), `escaviar.py` (ASL/TASL), `garch.py` (AR-GARCH-t/st), `rolling.py` (rolling forecasts), `evaluation.py` (backtests, scores, identification functions, DM tests).
- `exp/` — `exp1` simulation study, `exp2` posterior estimation and diagnostics, `exp3` joint VaR-ES comparison, `exp4` penalized quantile score, `exp5` identification functions and DM tests.
- `tests/` — pytest suite; tests marked `market_data` load a reduced Brent slice and are skipped without `DATALOADER_API_KEY`.
- `results/` — aggregate tables, static figures and `RESULTS.md`.

## Commands

```
python -m pytest -m "not market_data"     # unit tests
python -m pytest                          # all tests (needs API keys)
python -m exp.exp1                        # Tables 1-2, trace/ACF plots (about 35 min on 4 CPUs)
python -m exp.exp2                        # Tables 3 and 8, Figure 6, full-sample robustness
python -m exp.exp3                        # Tables 4-5, Figures 2-3 (rolling forecasts, several hours cold)
python -m exp.exp4                        # Table 6, Figure 4
python -m exp.exp5                        # Tables 7 and 9, Figure 5
bash reproduce.sh                         # tests and all experiments
```

Rolling forecasts are cached under `/tmp/tailrisk_rolling` and shared by experiments 3-5. `--full` on exp1/exp3-5 selects the paper values in `src/config.py`; for the rolling experiments the paper gives no per-window MCMC settings, so the executed configuration (10,000 iterations, 4,000 burn-in, thinning 2 per window, 1,000 origins) is the same as the `--full` one.

## Configuration executed

Experiment 1: paper configuration (n = 2000, 200 replications per design, 30,000/10,000/4). Experiment 2: 160,000 iterations, 40,000 burn-in, thinning 20. Experiments 3-5: 1,004-observation fixed rolling window, 1,000 forecast origins, 10,000 iterations per window.
