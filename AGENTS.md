# Guide for coding agents

Implements the replication of Chen, Lin and Omori, *Modeling and Forecasting Financial Tail Risk with Scale-Mixture Skew-t Innovations* (arXiv 2612.02999v2): Bayesian SKt-EGARCH quantile model, Monte Carlo study (Section 4) and Brent crude oil application (Section 5).

## Layout
- `src/` flat library modules; all parameters are module-level variables in `src/config.py` (paper values and executed values side by side).
- `data/data_loader.py` loads Brent bars via the QuantX Dataloader; `data/generate_synthetic.py` simulates the SKt DGP for experiment 1. Nothing else loads or generates data.
- `exp/exp1.py` ... `exp/exp5.py` experiment scripts; `tests/` pytest files; `results/` aggregate tables, static plots and `RESULTS.md`.

## Commands
- Setup: `pip install -r requirements.txt`; put `DATALOADER_API_KEY` and `MASSIVE_API_KEY` in an uncommitted `.env` (template: `.env.example`).
- Tests: `python -m pytest -m "not market_data"` (no network); `python -m pytest` also runs the market-data tests (skipped without keys).
- Experiments (from the repository root): `python -m exp.exp1` ... `python -m exp.exp5`; `--full` selects the paper configuration; `bash reproduce.sh` runs everything. Rolling forecasts are cached in `/tmp/tailrisk_rolling`.

## Conventions
- Parameters only in `src/config.py`; data only through `data/`; no time series, caches or `.html` files in the repository; caches live under `/tmp` or `data/cache/` (ignored).
- Experiment commands overwrite the files in `results/`; after a rerun, check the numbers and verdicts in `results/RESULTS.md` against the new files and update them by hand.
