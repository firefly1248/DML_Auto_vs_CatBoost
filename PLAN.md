# Implementation Plan: DML Auto vs CatBoost

## Status: COMPLETE ✓ — all datasets benchmarked

## Architecture

```
CausalDataset (dataclass)
    ↓
Dataset Loaders (src/datasets/)
    ├── ihdp.py            — 100 reps, fredjo.com NPZ (semi-synthetic)
    ├── twins.py           — ~9100 train samples, fredjo.com CSVs (semi-synthetic)
    ├── jobs.py            — LaLonde/CFRNet (excluded: no per-unit ITE)
    ├── nie_wager.py       — Setups A–D via causalml (synthetic, ITE known)
    ├── econml_synthetic.py— IHDP surfaces A/B + partially-linear
    ├── dowhy_synthetic.py — Linear & nonlinear custom SCM (ITE/ATE known)
    ├── packt.py           — data_11 + earnings datasets (ITE known)
    └── acic2019.py        — 8 test datasets from ACIC 2019 challenge (ITE known)
    ↓
Model Wrappers (src/models/dml_models.py)
    ├── AutoDML          — CausalForestDML(model_y='auto', model_t='auto')
    ├── CatBoostDML      — CausalForestDML(model_y=CatBoostRegressor, model_t=...)
    └── TunedCatBoostDML — same + Optuna tuning on R-loss, 50 trials/rep
    ↓
Evaluation (src/evaluation/metrics.py)
    ├── PEHE        — sqrt(mean((tau_pred - tau_true)^2))
    ├── CATE R²     — R² of predicted vs true ITE
    ├── Policy risk — fraction of wrong treatment decisions
    ├── ATE bias    — |mean(tau_pred) - ATE_true|
    └── ATE rel. bias
    ↓
Runner (src/run_comparison.py)
    — streams replications, fits all 3 models, writes CSV to results/raw/
    ↓
Analysis (notebooks/analysis.ipynb)
    — aggregates CSVs, prints table, saves figures to results/figures/
```

## Dataset Registry (active in benchmark)

| Key                   | n/rep  | reps | Ground truth | Source              |
|-----------------------|--------|------|--------------|---------------------|
| ihdp_B                | 598    | 100  | ITE + ATE    | fredjo.com NPZ      |
| ihdp_econml_A         | 598    | 100  | ITE + ATE    | EconML built-in     |
| ihdp_econml_B         | 598    | 100  | ITE + ATE    | EconML built-in     |
| twins                 | ~9100  | 1    | ITE + ATE    | fredjo.com CSVs     |
| nie_wager_A/B/C/D     | 5000   | 100  | ITE + ATE    | causalml            |
| econml_partial_linear | 2000   | 100  | ITE          | EconML built-in     |
| dowhy_linear          | 5000   | 100  | ATE only     | custom SCM          |
| dowhy_nonlinear       | 5000   | 100  | ITE + ATE    | custom SCM          |
| packt_data11          | 5000   | 1    | ITE + ATE    | Packt GitHub        |
| packt_earnings        | ~900   | 1    | ITE + ATE    | Packt GitHub        |
| acic2019              | ~400   | 8    | ITE + ATE    | ACIC 2019 Dropbox   |

Excluded:
- **jobs** — no per-unit ITE (observational, counterfactuals unavailable) → all metrics NaN
- **news** — 3477 sparse TF-IDF features too domain-specific for this benchmark

## Small-n exclusion: TunedCatBoostDML not evaluated on datasets with n_train < 600

**Decision:** `tuned_catboost_dml` is skipped for any dataset whose training split has
fewer than `CB_TUNE_MIN_N = 600` samples (IHDP variants: n≈478; ACIC 2019: n≈320).

**Motivation (empirical):** We tried three tuning regimes on these datasets and all failed:

1. **Single val split** (original): for n≈320 (ACIC 2019) the val set (~80 samples)
   is too small for a stable R-loss estimate. Two of 8 ACIC reps produced
   R² = −2.5 × 10¹² and −4.6 × 10¹², making the mean meaningless.

2. **CMA-ES, 8D search space** (first attempt): catastrophic R² = −773 billion average
   on ACIC 2019. CMA-ES cannot converge in 8D with only 50 trials on a noisy objective.

3. **TPE + many-fold CV (15 folds for IHDP)**: switching to LOO-like CV stabilised
   the R-loss estimate but did not improve PEHE — early ihdp_econml_A results
   (32 reps) gave mean PEHE ≈ 0.308 vs 0.289 with single split, while being
   10× slower (~1000 s/rep vs ~90 s/rep). The many folds reduce the inner
   training set per fold, causing CatBoost to stop earlier and fit weaker models.

**Root causes:** (a) CausalForestDML with n_estimators=500 is itself unstable on n≈320
(honest splitting + subsampling leaves too few samples per leaf); (b) 50 Optuna trials
cannot explore even a 4D space reliably when the objective variance exceeds the signal.

**Conclusion:** Automated hyperparameter tuning requires a minimum sample size to be
meaningful. For n < 600, the two untuned models (AutoDML and CatBoostDML) are the
appropriate comparison; AutoDML (LassoCV) is consistently better in this regime.
The filter is enforced in `run_comparison.py` and documented in `config.py`.

## Known Issues / Design Notes

- **AutoDML float32 → float64 cast** (dml_models.py): sklearn Lasso precomputed Gram matrices
  fail validation on float32 inputs (~1e-6 rounding errors). Fixed by casting X/T/Y to float64
  before `CausalForestDML.fit()`.
- **ACIC 2019 column naming inconsistency**: datasets 4 and 8 use `EY1`/`EY0` instead of
  `EY1_i`/`EY0_i` in the CF files. Handled by falling back to the short form.
- **ACIC 2019 datasets 9-10 missing** from the Dropbox archive — N_REPS capped at 8.
- **dowhy_linear PEHE = NaN** — this dataset has only ATE-level ground truth (no per-unit tau_true);
  expected behavior, not a bug.
- **econml_partial_linear R² = negative** — PEHE is very large in scale (continuous treatment with
  wide variance); ATE comparison is not meaningful here.
- **Twins fit time** — 144s for AutoDML due to CausalForestDML using n_estimators=500 on ~9100 samples.

## Running the Comparison

```bash
# Run tests first
uv run pytest

# Quick smoke test (3 reps, no download needed)
uv run python src/run_comparison.py --dataset nie_wager_B --n_reps 3

# Single dataset
uv run python src/run_comparison.py --dataset acic2019
uv run python src/run_comparison.py --dataset ihdp_B --n_reps 100

# All datasets (skips already-completed)
uv run python src/run_comparison.py --dataset all --n_jobs -1 --resume

# Analysis (after results are generated)
uv run jupyter lab notebooks/analysis.ipynb
```

## Test Suite (97 tests)

```bash
uv run pytest                         # all 97 tests
uv run pytest tests/test_metrics.py   # metrics unit tests
uv run pytest tests/test_models.py    # model wrapper tests
uv run pytest tests/test_integration.py  # end-to-end pipeline
```

## Completed Milestones

- [x] Phase 1: Dataset loaders (all 14 datasets)
- [x] Phase 2: Model wrappers (AutoDML, CatBoostDML, TunedCatBoostDML)
- [x] Phase 3: Evaluation metrics (PEHE, CATE R², ATE bias, policy risk)
- [x] Phase 4: Parallel runner with resume support
- [x] Phase 5: Full benchmark run (13 active datasets, 3 models)
- [x] Phase 6: ACIC 2019 integration and benchmark

## Remaining Stretch Goals

- [ ] Significance testing table (Wilcoxon + Bonferroni per dataset)
- [ ] Jupyter notebook figures: boxplots, heatmaps, bar charts
- [ ] LaTeX table export for paper
- [ ] Add ACIC 2016/2022 loader
- [ ] Confidence intervals via jackknife or bootstrap
