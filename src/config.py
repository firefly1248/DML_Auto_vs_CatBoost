"""Central configuration for all experiments.

Import this module everywhere seeds, paths, or experiment settings are needed.
This is the single source of truth — changing a value here affects the entire pipeline.
"""
from __future__ import annotations

from pathlib import Path

# ── Reproducibility ───────────────────────────────────────────────────────────
GLOBAL_SEED: int = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR     = Path(__file__).parents[1]
DATA_DIR     = ROOT_DIR / "data"
RESULTS_DIR  = ROOT_DIR / "results"
RAW_DIR      = RESULTS_DIR / "raw"
FIGURES_DIR  = RESULTS_DIR / "figures"
TABLES_DIR   = RESULTS_DIR / "tables"

for _d in (RAW_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Model defaults ────────────────────────────────────────────────────────────
DML_N_ESTIMATORS: int = 500    # CausalForestDML trees (4000 causes OOM on 24GB with n_jobs=4)
CB_ITERATIONS:    int = 500    # CatBoost first-stage iterations (untuned)
CB_TUNE_TRIALS:   int = 50     # Optuna trials per first-stage model (TunedCatBoostDML)
CB_THREAD_COUNT:  int = 2      # CatBoost internal threads in TunedCatBoostDML; limits
                               # per-worker CPU usage when n_jobs > 1 in the outer runner.
CB_TUNE_MIN_N:    int = 600   # Minimum training-set size for TunedCatBoostDML.
                               # Datasets with n_train < CB_TUNE_MIN_N are excluded from
                               # tuned model evaluation: experiments showed that 50-trial
                               # Optuna tuning on small n is unreliable — R-loss estimates
                               # are too noisy for the TPE surrogate to converge, and
                               # CausalForestDML itself becomes unstable (catastrophic R²
                               # on ACIC 2019, n≈320). See PLAN.md §"Small-n exclusion".

# ── Experiment defaults ───────────────────────────────────────────────────────
DEFAULT_TEST_FRACTION: float = 0.20
DEFAULT_N_JOBS:        int   = -1    # -1 = all cores

# ── Numeric constants ──────────────────────────────────────────────────────────
EPSILON_DIVISION: float = 1e-10   # Guard against division by near-zero ATE
EPSILON_STD:      float = 1e-8    # Guard against division by near-zero std dev
RNG_MAX_SEED:     int   = 1_000_000  # Upper bound for derived per-rep seeds
N_CONFOUNDERS_TWINS: int = 5      # Covariates used in Twins propensity model

# ── Dataset replication counts ────────────────────────────────────────────────
N_REPS: dict[str, int] = {
    "ihdp_B":                100,
    "ihdp_econml_A":         100,
    "ihdp_econml_B":         100,
    "twins":                 1,
    # "jobs" excluded: tau_true=None (observational, no counterfactuals) → all metrics NaN
    "nie_wager_A":           100,
    "nie_wager_B":           100,
    "nie_wager_C":           100,
    "nie_wager_D":           100,
    "econml_partial_linear": 100,

    "dowhy_linear":          100,
    "dowhy_nonlinear":       100,
    "packt_data11":          1,
    "packt_earnings":        1,
    # "news" excluded: 3477 sparse TF-IDF features — too domain-specific for this benchmark
    "acic2019":              8,   # datasets 9–10 absent from Dropbox archive
}

# ── Model labels for plots ────────────────────────────────────────────────────
MODEL_LABELS: dict[str, str] = {
    "auto_dml":           "DML-Auto",
    "catboost_dml":       "DML-CatBoost",
    "tuned_catboost_dml": "DML-CatBoost-Tuned",
}

MODEL_COLORS: dict[str, str] = {
    "DML-Auto":            "#2196F3",
    "DML-CatBoost":        "#FF5722",
    "DML-CatBoost-Tuned":  "#4CAF50",
}
