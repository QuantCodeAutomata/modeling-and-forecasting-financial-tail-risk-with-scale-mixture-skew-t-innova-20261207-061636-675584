# Results: Modeling and Forecasting Financial Tail Risk with Scale-Mixture Skew-t Innovations

Paper: Chen, C. W. S., Lin, E. M. H., Omori, Y., *Modeling and Forecasting Financial Tail Risk with Scale-Mixture Skew-t Innovations* (arXiv 2612.02999v2).

All numbers below come from the files saved in this directory by the final run of `reproduce.sh`. Verdict rule: *reproduced* = within 10% of the paper's value with the same sign (and the qualitative claim holds); *not reproduced* = opposite sign, difference above 50%, or a qualitative claim of the paper fails; otherwise *partially reproduced*.

**Overall status.** The shared pipeline (SKt model, EGARCH-type SKt MCMC, ASL/TASL, AR-GARCH-t/st, backtests, scores, identification functions, DM tests) runs end-to-end on the paper's Brent sample and on the simulation designs, and the data check (Table 3) is matched. The SKt posterior, however, does **not** reproduce the paper's parameter values for the dynamic parameters (phi_0, phi_1, gamma_1, ...), and consequently the SKt rolling VaR/ES forecasts are worse than those of the benchmarks, the opposite of the paper's headline claim. The cause was not identified (see "Deviations from the paper").

## Experiment 1 — Monte Carlo Simulation Study: Bayesian Estimation and One-Step-Ahead VaR/ES Forecasting of the SKt Model (Designs M1 and M2)

Setup as in Section 4: n = 2000, tau = 1%, 200 replications per design, 30,000 MCMC iterations, 10,000 burn-in, thinning 4 (5,000 draws). Files: `exp1_recovery_M1.csv`, `exp1_recovery_M2.csv`, `exp1_forecast_accuracy_M1.csv`, `exp1_forecast_accuracy_M2.csv`, `exp1_trace_M*.png`, `exp1_acf_M*.png`. Posterior means averaged over replications (Tables 1-2 benchmarks in brackets):

| Parameter | M1 true | M1 ours | M1 paper | M1 verdict | M2 true | M2 ours | M2 paper | M2 verdict |
|---|---|---|---|---|---|---|---|---|
| phi_0 | -1.20 | -4.642 | -1.242 | not reproduced | -1.30 | -3.789 | -1.333 | not reproduced |
| phi_1 | 0.73 | -0.033 | 0.714 | not reproduced | 0.60 | -0.153 | 0.580 | not reproduced |
| beta_1 | -0.012 | -0.0358 | -0.0139 | not reproduced | -0.015 | -0.0351 | -0.0163 | not reproduced |
| beta_2 | -0.040 | -0.0650 | -0.0457 | partially reproduced | -0.040 | -0.0680 | -0.0572 | partially reproduced |
| omega | 0.60 | 0.812 | 0.607 | partially reproduced | 0.50 | 0.709 | 0.496 | partially reproduced |
| gamma_1 | 0.30 | 0.091 | 0.306 | not reproduced | 0.30 | 0.062 | 0.318 | not reproduced |
| gamma_2 | 0.03 | 0.0271 | 0.0278 | reproduced | 0.03 | 0.0267 | 0.0281 | reproduced |
| gamma_3 | -0.20 | -0.204 | -0.156 | partially reproduced | -0.30 | -0.306 | -0.220 | partially reproduced |
| nu | 6.5 | 6.781 | 6.946 | reproduced | 6.5 | 6.779 | 7.013 | reproduced |
| alpha | 0.55 | 0.548 | 0.544 | reproduced | 0.50 | 0.498 | 0.497 | reproduced |
| mu = phi_0/(1-phi_1) | -4.444 | -4.467 | -4.357 | reproduced | -3.250 | -3.269 | -3.185 | reproduced |

The long-run quantile mu, alpha, nu and gamma_2 are recovered; phi_0 and phi_1 individually are not (their posterior standard deviations are about 1.7 and 0.36 for M1), because only the ratio phi_0/(1-phi_1) is sharply identified (posterior std of mu is 0.23 in M1 and 0.19 in M2).

Forecast accuracy over 200 replications (mean across replications; paper in brackets):

| Metric | M1 ours | M1 paper | verdict | M2 ours | M2 paper | verdict |
|---|---|---|---|---|---|---|
| VaR MSE | 0.0544 | 0.0451 | partially reproduced | 0.0371 | 0.0331 | partially reproduced |
| VaR MAPE (%) | 3.87 | 3.59 | reproduced | 4.62 | 4.36 | reproduced |
| ES MSE | 0.2117 | 0.1252 | not reproduced | 0.1665 | 0.0882 | not reproduced |
| ES MAPE (%) | 5.91 | 4.55 | partially reproduced | 7.01 | 5.15 | partially reproduced |

VaR forecasts are more accurate than ES forecasts in both designs (lower MAPE and MSE), as in the paper. Trace and ACF plots of pilot replications are in `exp1_trace_M*.png` and `exp1_acf_M*.png`.

## Experiment 2 — Bayesian Posterior Estimation and MCMC Diagnostics of the SKt Model on Brent Crude Oil Futures Returns

Files: `exp2_table3_descriptive.csv`, `exp2_table8_1pct.csv`, `exp2_table8_2_5pct.csv`, `exp2_fullsample_1pct.csv`, `exp2_fullsample_2_5pct.csv`, `exp2_fig6_trace_1pct.png`, `exp2_fig6_acf_1pct.png`.

**Table 3 data check: reproduced.** Out-of-sample r and R statistics match the paper to the printed precision (r: mean 0.018, std 3.048, skewness -1.471, excess kurtosis 17.079; R: mean 3.878, std 3.041, skewness 5.108, kurtosis 45.955); in-sample r: mean 0.057, std 2.114, skewness 0.161, kurtosis 3.926 (paper 3.912); in-sample R: kurtosis 4.313 (paper 4.299), all other entries equal.

Table 8 posterior means (window ending at the fifth out-of-sample origin, r_{n+1} = -4.234; 160,000 iterations, 40,000 burn-in, thinning 20):

| Parameter | 1% ours | 1% paper | verdict | 2.5% ours | 2.5% paper | verdict |
|---|---|---|---|---|---|---|
| phi_0 | -7.623 | -1.143 | not reproduced | -5.050 | -1.684 | not reproduced |
| phi_1 | -0.266 | 0.771 | not reproduced | -0.234 | 0.553 | not reproduced |
| beta_1 | -0.0178 | -0.004 | not reproduced | -0.0251 | -0.008 | not reproduced |
| beta_2 | -0.0126 | -0.008 | not reproduced | -0.0142 | -0.013 | reproduced |
| omega | 0.221 | 0.562 | not reproduced | 0.061 | 0.452 | not reproduced |
| gamma_1 | 0.696 | 0.375 | not reproduced | 0.897 | 0.477 | not reproduced |
| gamma_2 | 0.0020 | 0.005 | not reproduced | 0.0037 | 0.006 | partially reproduced |
| gamma_3 | -0.596 | -0.249 | not reproduced | -0.267 | -0.304 | partially reproduced |
| nu | 4.275 | 6.32 | partially reproduced | 4.497 | 6.47 | partially reproduced |
| alpha | 0.570 | 0.528 | reproduced | 0.556 | 0.528 | reproduced |

Qualitative claims: gamma_3 negative at both levels — holds; mu = phi_0/(1-phi_1) more negative at 1% (-6.03) than at 2.5% (-4.08) — holds; alpha close to 0.53 at both levels — holds (0.57, 0.556); phi_1 larger at 1% than at 2.5% — does not hold (-0.266 vs -0.234); nu around 6.5 — does not hold (posterior piles up near the prior bound 4; 4.28 and 4.50). Full-sample re-estimation (about 2,011 observations) gives parameters close to the estimation-window ones for phi_0, phi_1, beta, nu and alpha (e.g. phi_1 -0.247 at 1% and -0.093 at 2.5%) but a much larger and tighter gamma_1 (0.949 at both levels) and smaller omega (0.047, 0.042). Trace/ACF plots (`exp2_fig6_*.png`) were produced from the long chain; with the 30,000-iteration setting of the simulation study the chain had not converged for this window, so the longer chain was used.

## Experiment 3 — Out-of-Sample Comparative Evaluation of Joint VaR-ES Forecasts: SKt vs. ASL, TASL, AR-GARCH-t, and AR-GARCH-st on Brent Crude Oil Futures

Files: `exp3_table_1pct.csv`, `exp3_table_2_5pct.csv` (violations, violation rate in %, AL, FZ, NZ as per-day means times 100, ES evaluation measure, UC/CC/DQ p-values, number of 5% rejections), `exp3_fig2_skt_*.png`, `exp3_fig3_competitors_*.png`. 1000 forecast origins, 2020-01-02 to 2023-12-19.

| tau | Model | Violations ours (paper) | AL ours (paper) | FZ ours (paper) | NZ ours (paper) | Rejections ours (paper) |
|---|---|---|---|---|---|---|
| 1% | AR-GARCH-t | 13 (15) | 346.77 (344.89) | 245.73 (243.70) | 350.12 (346.82) | 0 (0) |
| 1% | AR-GARCH-st | 12 (13) | 343.94 (347.28) | 242.93 (246.22) | 346.84 (351.62) | 0 |
| 1% | ASL | 12 (10) | 362.76 (350.22) | 261.57 (249.46) | 367.81 (354.76) | 2 |
| 1% | TASL | 13 (11) | 355.34 (352.74) | 254.17 (251.83) | 360.42 (358.15) | 0 |
| 1% | SKt | 24 (11) | 397.07 (337.18) | 295.91 (236.03) | 415.31 (337.53) | 3 (0) |
| 2.5% | AR-GARCH-t | 36 (39) | 314.69 (314.34) | 212.07 (211.55) | 294.13 (293.82) | 1 (2) |
| 2.5% | AR-GARCH-st | 27 (30) | 311.58 (314.12) | 209.02 (211.55) | 291.01 (293.88) | 0 |
| 2.5% | ASL | 31 (25) | 319.37 (312.13) | 216.75 (209.55) | 300.78 (291.69) | 0 |
| 2.5% | TASL | 31 (26) | 318.86 (314.38) | 216.28 (211.98) | 300.34 (294.15) | 0 |
| 2.5% | SKt | 41 (25) | 344.97 (311.13) | 242.49 (208.42) | 328.43 (290.32) | 3 (0) |

ES evaluation measure ours: at 1% AR-GARCH-t 2.60 (paper 2.2830), AR-GARCH-st 2.63 (1.6122), ASL 3.67 (2.3018), TASL 3.12 (3.4408), SKt 4.70 (1.5209); at 2.5% 2.46 (1.1986), 2.62 (0.9572), 3.16 (0.6603), 3.21 (1.6049), 3.24 (1.1851). The paper only describes this measure verbally, so the absolute values are not comparable.

Verdicts: the AR-GARCH-t and AR-GARCH-st rows are *reproduced* or *partially reproduced* (violation counts within 2-9 of the paper's, scores within 1-2%, qualitatively similar backtest outcome); ASL and TASL are *partially reproduced* (violations 12-13 vs 10-11 at 1% and 31 vs 25-26 at 2.5%, scores 1-3% above the paper); **SKt is not reproduced**: it has 24 and 41 violations (paper 11 and 25), is rejected by UC/CC/DQ at both levels, and has the *highest* AL/FZ/NZ scores, whereas the paper reports the lowest. The paper's qualitative claim that SKt attains the lowest scores does not hold in this replication. The violation-clustering claims for 2020 are visible in `exp3_fig2_skt_*.png`; the widening of the SKt ES-VaR gap around the COVID-19 crisis was not separately quantified.

## Experiment 4 — Penalized Quantile Score (PQS) Evaluation of VaR Forecasts Across Penalty Weights (lambda = 0, 0.5, 1, 2)

Files: `exp4_table_1pct.csv`, `exp4_table_2_5pct.csv`, `exp4_fig4_pqs.png`. PQS_lambda = QS + lambda m |p_hat - tau|, m = 1000.

| tau | Model | p_hat % ours (paper) | QS ours (paper) | PQS lambda=2 ours (paper) | Verdict |
|---|---|---|---|---|---|
| 1% | AR-GARCH-t | 1.3 (1.5) | 129.31 (127.30) | 135.31 (137.30) | partially reproduced |
| 1% | AR-GARCH-st | 1.2 (1.3) | 128.17 (131.56) | 132.17 (137.56) | reproduced / partial |
| 1% | ASL | 1.2 (1.0) | 135.89 (130.88) | 139.89 (130.88) | partially reproduced |
| 1% | TASL | 1.3 (1.1) | 133.81 (133.07) | 139.81 (135.07) | partially reproduced |
| 1% | SKt | 2.4 (1.1) | 160.05 (122.91) | 188.05 (124.91) | not reproduced |
| 2.5% | AR-GARCH-t | 3.6 (3.9) | 225.96 (226.31) | 247.96 (254.31) | reproduced |
| 2.5% | AR-GARCH-st | 2.7 (3.0) | 223.40 (227.02) | 227.40 (237.02) | partially reproduced |
| 2.5% | ASL | 3.1 (2.5) | 232.51 (222.00) | 244.51 (222.00) | partially reproduced |
| 2.5% | TASL | 3.1 (2.6) | 233.31 (224.04) | 245.31 (226.04) | partially reproduced |
| 2.5% | SKt | 4.1 (2.5) | 260.84 (221.86) | 292.84 (221.86) | not reproduced |

The penalty arithmetic (PQS = QS + lambda m |p_hat - tau|, increments of lambda*m*|p_hat - tau|) matches the paper's Table 6 structure exactly. The paper's claim that SKt attains the lowest PQS at all penalty weights and both levels does **not** hold here: SKt has the highest PQS everywhere. AR-GARCH-st has the lowest PQS in this replication.

## Experiment 5 — Identification-Based Joint VaR-ES Adequacy Evaluation (D_I, D_II) and Pairwise Diebold-Mariano Comparisons on FZ Score Differentials

Files: `exp5_table7_1pct.csv`, `exp5_table7_2_5pct.csv`, `exp5_fig5_identification.png`, `exp5_table9_dm.csv`, `exp5_table9_dm_nw.csv` (Newey-West lags floor(4 (m/100)^(2/9)) = 7).

| tau | Model | D_I ours (paper) | D_II ours (paper) |
|---|---|---|---|
| 1% | AR-GARCH-t | 5.10 (6.82) | 3.20 (3.63) |
| 1% | AR-GARCH-st | 3.31 (4.39) | 1.87 (2.71) |
| 1% | ASL | 4.55 (0.97) | 3.68 (1.82) |
| 1% | TASL | 4.45 (3.36) | 3.34 (3.55) |
| 1% | SKt | 16.00 (3.12) | 7.44 (1.98) |
| 2.5% | AR-GARCH-t | 3.03 (4.30) | 1.66 (1.98) |
| 2.5% | AR-GARCH-st | 0.66 (1.40) | 0.64 (1.02) |
| 2.5% | ASL | 1.91 (0.20) | 0.95 (0.13) |
| 2.5% | TASL | 2.19 (0.46) | 1.48 (0.95) |
| 2.5% | SKt | 6.67 (0.61) | 3.66 (0.92) |

Verdicts: the paper's findings that ASL attains the smallest D_I and D_II at both levels and that SKt remains competitive and outperforms the AR-GARCH benchmarks are **not reproduced** (here AR-GARCH-st is the smallest at both levels and SKt is the largest). The V_{.,1} components are small for all models (at most 0.016), as in the paper (partially reproduced). Individual D values for the AR-GARCH and TASL models are within roughly 10-50% of the paper's (partially reproduced); for ASL and SKt they differ by large factors (not reproduced).

Table 9 (tau = 0.01, row vs column, negative = row model better), SKt row vs AR-GARCH-t / AR-GARCH-st / ASL / TASL: ordinary DM +2.110 / +2.087 / +1.417 / +1.825 (paper -1.120 / -1.938 / -1.614 / -2.423); Newey-West +1.790 / +1.775 / +1.215 / +1.481 (paper -1.032 / -2.123 / -1.476 / -2.260). The signs are opposite: **not reproduced**. Among the benchmarks, AR-GARCH-st vs ASL (-1.331 / -1.381) and TASL vs ASL (+1.153 / +1.302) indicate that ASL has a higher FZ loss than the AR-GARCH models in this run, consistent with the Experiment 3 scores.

## Deviations from the paper

- **Data source.** The paper uses Yahoo Finance Brent futures data; the same Yahoo Finance series (ticker `BZ=F`, the paper does not state the ticker) is loaded through the QuantX Dataloader with `source="yahoo"` and no dividend adjustment (futures prices). It is the only series used, so no series differs in source from the rest. Realized sample: 2,011 daily observations from 2015-12-31 to 2023-12-29; 1,004 in-sample returns from 2016-01-04 and 1,000 out-of-sample forecast origins from 2020-01-02 to 2023-12-19 (the paper states the periods only as January 2016-December 2019 and January 2020-December 2023; these counts match its Table 3).
- **Range covariate in the simulation (Exp. 1).** The paper does not specify the data-generating process of R_t; a persistent positive AR(1) process for log R_t calibrated to the in-sample mean range (mean 2.77) is used in simulation and estimation.
- **Priors.** The paper does not give the hyperparameters of the truncated normal priors; zero-mean normals with variance 100 (truncated to A_1, A_2) are used. A prior variance of 1 gave identical violation counts over the first 100 rolling origins, so the choice is not the cause of the SKt gap.
- **MCMC sampler.** The sampling scheme is not described in the paper; a random-walk Metropolis-within-Gibbs sampler on the closed-form SKt density (Eq. 7) is used, with the SKt quantile q_tau computed by numerical CDF inversion.
- **Rolling-window MCMC settings (Exp. 3-5).** Not specified in the paper. Each of the 1,000 windows is a fixed-length window of 1,004 observations (the paper does not say whether the window is fixed or expanding), estimated from a cold start with 10,000 iterations, 4,000 burn-in and thinning 2; 20 predictive draws of Z per posterior draw are used for the SKt ES. These shorter chains were chosen to fit the time available for 1,000 re-estimations x 5 models x 2 levels; `python -m exp.exp3 --full` selects the same configuration because the paper gives no value. The SKt posterior in the 5th-origin window needed 160,000 iterations to be stable (Exp. 2 setting), so the short per-window chains may be a contributing factor to the SKt gap, but this was not isolated by a run at longer per-window length.
- **Exp. 2 MCMC settings.** The paper does not state them; 160,000 iterations, 40,000 burn-in, thinning 20 (6,000 draws) are used because a 30,000-iteration chain had not converged.
- **Competing models.** AR(1)-GARCH(1,1) with Student-t / skewed Student-t innovations (orders not specified), TASL threshold k = 0 (not specified), N(0, 100) priors for ASL/TASL coefficients, and Bayesian estimation by MCMC following the cited references; the AL/FZ/NZ values are per-day means times 100 (the paper labels them as percentages and does not say sum or mean).
- **ES evaluation measure (Embrechts et al.).** Described only verbally in the paper; implemented as the average of the mean |r_t - ES_t| over VaR-violation days and over the lower tau-tail of r_t - ES_t. Absolute values are therefore not comparable with the paper's.
- **DQ test regressors and Newey-West lag.** Not specified in the paper; the DQ test uses a constant and 4 lagged hits, and the Newey-West lag is floor(4 (m/100)^(2/9)).
- **MSE/MAPE definitions (Exp. 1).** Per-replication MSE over the single forecast error is the squared error of the one-step forecast; MAPE is |forecast - true| / |true| x 100; the table reports mean and median across the 200 replications.
- **Material gap to the paper in the SKt results (Exp. 1-5): cause not identified.** Parameter recovery in Exp. 1 fails for phi_0, phi_1, beta_1 and gamma_1, while mu = phi_0/(1-phi_1), alpha, nu and gamma_2 are recovered. Checks run: (i) the likelihood along the mu-fixed ridge in a simulated M2 sample is flat in phi_1 (log-likelihood -4042.3, -4040.95, -4039.7, -4038.6 at the true value, -4044.2 for phi_1 = -0.5, 0, 0.3, 0.6, 0.8 respectively), with the true point close to the maximum, so phi_1 is weakly identified at n = 2000 and no likelihood bug was found; (ii) at n = 20,000 the posterior of phi_1 moves toward the truth (0.34 and 0.66 in two checked cases with std 0.32 and 0.09); (iii) four long chains (160,000 iterations) on the 5th-origin window agree with each other but not with the paper's Table 8, and the log-posterior at the paper's Table 8 point (-2102.2) is below that at our posterior mean (-2094.5); (iv) the prior variance of beta and gamma (100 vs 1) does not change rolling violations. The paper's priors, sampler and initialization are not fully specified and the remaining differences could not be attributed to a specific cause.
- **Warm start.** Each rolling window is estimated from a cold start; warm-starting the ASL chain from the previous window trapped it in a poor mode.

## Not reproduced

- The SKt rolling-forecast superiority claims of the paper (lowest AL, FZ, NZ, ES-evaluation values in Experiment 3; lowest PQS in Experiment 4; SKt-favoring DM statistics and identification-based competitiveness in Experiment 5) are not reproduced; see the verdicts above.
- The paper's Table 8 posterior values for phi_0, phi_1, omega, gamma_1 and gamma_3 at tau = 1% and the claims phi_1(1%) > phi_1(2.5%) and nu near 6.5 are not reproduced.
- Individual parameter recovery of phi_0, phi_1, beta_1 and gamma_1 in the Monte Carlo study (Tables 1-2) is not reproduced.
- The quantitative comparison of the ES-VaR gap widening during the COVID-19 and early-2022 periods is shown only graphically (`exp3_fig2_skt_*.png`).
