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

## Test Suite (81 tests)

```bash
uv run pytest                         # all 81 tests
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
