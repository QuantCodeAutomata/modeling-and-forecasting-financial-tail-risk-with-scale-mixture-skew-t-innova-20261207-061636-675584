"""All experiment parameters (paper values and executed values)."""

# ---------------------------------------------------------------- shared model settings
TAU_LEVELS = [0.01, 0.025]  # tail probabilities tau = 1% and 2.5% (Section 5.1)
NU_STAR_MIN = 0.02  # lower bound of the uniform prior on nu* = 1/nu (Section 3)
NU_STAR_MAX = 0.25  # upper bound of the uniform prior on nu* = 1/nu (Section 3)
PRIOR_VAR_BETA = 100.0  # prior variance of each beta component, zero-mean truncated normal; not specified in the paper
PRIOR_VAR_GAMMA = 100.0  # prior variance of each gamma component, zero-mean truncated normal; not specified in the paper
PRIOR_VAR_CAVIAR = 100.0  # prior variance of ASL/TASL coefficients, zero-mean normal; not specified in the paper
GARCH_NU_MIN = 2.05  # lower bound of the Student-t degrees of freedom in AR-GARCH models; not specified in the paper
GARCH_NU_MAX = 100.0  # upper bound of the Student-t degrees of freedom in AR-GARCH models; not specified in the paper
TASL_THRESHOLD = 0.0  # threshold k of the TASL model in percent returns; not specified in the paper
AR_LAGS = 1  # AR order of the AR-GARCH mean; not specified in the paper
MCMC_SEED = 20240101  # base random seed; not in the paper

# ---------------------------------------------------------------- Experiment 1 (Section 4)
SIM_N = 2000  # series length n (Section 4)
SIM_TAU = 0.01  # tail level of the simulation study (Section 4)
SIM_REPS_PAPER = 200  # replications per design (Section 4)
SIM_REPS_RUN = 200  # executed replications per design
SIM_ITER_PAPER = 30000  # MCMC iterations (Section 4)
SIM_BURN_PAPER = 10000  # burn-in iterations (Section 4)
SIM_THIN_PAPER = 4  # thinning interval (Section 4)
SIM_ITER_RUN = 30000  # executed MCMC iterations
SIM_BURN_RUN = 10000  # executed burn-in
SIM_THIN_RUN = 4  # executed thinning
SIM_FORECAST_SIMS = 1  # predictive draws of Z per posterior draw for ES (Eq. 17); not specified in the paper
SIM_DESIGNS = {  # true parameters (phi_0, phi_1, beta_1, beta_2, omega, gamma_1, gamma_2, gamma_3, nu, alpha) (Section 4)
    "M1": (-1.20, 0.73, -0.012, -0.040, 0.60, 0.30, 0.03, -0.20, 6.5, 0.55),
    "M2": (-1.30, 0.60, -0.015, -0.040, 0.50, 0.30, 0.03, -0.30, 6.5, 0.50),
}
SIM_R_LOG_MEAN = 0.85  # mean of log R_t in the simulated range covariate; calibrated to Table 3 in-sample range (mean 2.77)
SIM_R_AR = 0.80  # AR(1) coefficient of log R_t; not specified in the paper
SIM_R_SD = 0.35  # innovation s.d. of log R_t; not specified in the paper
SIM_PILOT_REPS = 2  # pilot replications for trace/ACF diagnostics

# ---------------------------------------------------------------- Empirical data (Section 5.1)
DATA_TICKER = "BZ=F"  # Yahoo Finance Brent front-month futures; ticker not stated in the paper
DATA_START = "2015-12-31"  # first close needed for the first in-sample return of January 2016
DATA_END = "2023-12-31"  # end of the sample (Section 5.1)
N_IN_SAMPLE = 1004  # in-sample observations (Table 3)
N_OUT_SAMPLE = 1000  # out-of-sample observations m (Table 3)

# ---------------------------------------------------------------- Rolling forecasts (Experiments 3-5)
ROLL_N_ORIGINS_PAPER = 1000  # forecast origins (Section 5.1)
ROLL_N_ORIGINS_RUN = 1000  # executed forecast origins
ROLL_ITER_PAPER = None  # per-window MCMC settings are not specified in the paper
ROLL_ITER_RUN = 10000  # executed MCMC iterations per window (warm-started)
ROLL_BURN_RUN = 4000  # executed burn-in per window
ROLL_THIN_RUN = 2  # executed thinning per window
ROLL_FIRST_BURN_RUN = 10000  # burn-in of the first window (cold start)
ROLL_FORECAST_SIMS = 20  # predictive draws of Z per posterior draw for the SKt ES; not specified in the paper
ROLL_CACHE_DIR = "/tmp/tailrisk_rolling"  # forecast cache outside the repository

# ---------------------------------------------------------------- Experiment 2 (Section 5.4)
EMP_FIFTH_ORIGIN_RETURN = -4.234  # realized r_{n+1} identifying the fifth out-of-sample forecast origin (Table 8)
EMP_ITER_RUN = 160000  # MCMC iterations for Table 8; not specified in the paper
EMP_BURN_RUN = 40000  # burn-in for Table 8; not specified in the paper
EMP_THIN_RUN = 20  # thinning for Table 8 (6,000 retained draws); not specified in the paper

# ---------------------------------------------------------------- Experiment 4 (Eq. 20)
PQS_LAMBDAS = [0.0, 0.5, 1.0, 2.0]  # penalty weights lambda

# ---------------------------------------------------------------- Experiment 5 (Eqs. 21-23, Table 9)
DM_TAU = 0.01  # risk level of Table 9
DM_NW_LAGS = None  # Newey-West lag; not specified in the paper (None = floor(4*(m/100)^(2/9)))

# ---------------------------------------------------------------- Evaluation (Sections 3.1, 5.2-5.4)
TEST_LEVEL = 0.05  # significance level for counting backtest rejections (Table 4 notes)
DQ_LAGS = 4  # lagged hits in the dynamic quantile test; not specified in the paper
RESULTS_DIR = "results"  # output directory for tables and figures
