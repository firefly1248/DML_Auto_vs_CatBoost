# Implementation Plan: DML Auto vs CatBoost

## Status: Phases 1–5 COMPLETE ✓ (81/81 tests passing)

## Architecture

```
CausalDataset (dataclass)
    ↓
Dataset Loaders (src/datasets/)
    ├── ihdp.py            — 1000 reps, fredjo.com NPZ (semi-synthetic)
    ├── twins.py           — ~11k samples, fredjo.com CSVs (semi-synthetic)
    ├── jobs.py            — LaLonde/CFRNet, 10 splits (semi-synthetic, ATE only)
    ├── nie_wager.py       — Setups A–D via causalml (synthetic, ITE known)
    ├── econml_synthetic.py— IHDP surfaces A/B + partially-linear + heterogeneous
    ├── dowhy_synthetic.py — Linear & nonlinear custom SCM (ITE/ATE known)
    └── packt.py           — data_11 + earnings datasets (ITE known)
    ↓
Model Wrappers (src/models/dml_models.py)
    ├── AutoDML     — CausalForestDML(model_y='auto', model_t='auto')
    └── CatBoostDML — CausalForestDML(model_y=CatBoostRegressor, model_t=CatBoostRegressor)
    ↓
Evaluation (src/evaluation/metrics.py)
    ├── PEHE        — sqrt(mean((tau_pred - tau_true)^2))
    ├── CATE R²     — R² of predicted vs true ITE
    ├── Policy risk — fraction of wrong treatment decisions
    ├── ATE bias    — |mean(tau_pred) - ATE_true|
    └── ATE rel. bias
    ↓
Runner (src/run_comparison.py)
    — streams replications, fits both models, writes CSV to results/raw/
    ↓
Analysis (notebooks/results_analysis.py)
    — aggregates CSVs, prints table, saves figures to results/figures/
```

## Dataset Registry (16 datasets)

| Key                   | n/rep  | reps | Ground truth | Download needed |
|-----------------------|--------|------|--------------|-----------------|
| ihdp_B                | 747    | 1000 | ITE + ATE    | Yes (fredjo.com)|
| ihdp_A                | 747    | 1000 | ITE + ATE    | Yes (fredjo.com)|
| ihdp_econml_A/B       | 747    | 1000 | ITE + ATE    | No (built-in)   |
| twins                 | ~11400 | 1    | ITE + ATE    | Yes (fredjo.com)|
| jobs                  | ~3200  | 10   | ATE only     | Yes (fredjo.com)|
| nie_wager_A/B/C/D     | 5000   | 100  | ITE + ATE    | No (causalml)   |
| econml_partial_linear | 2000   | 100  | ITE (CATE)   | No (built-in)   |
| econml_heterogeneous  | 4000   | 100  | ITE + ATE    | No (built-in)   |
| dowhy_linear          | 5000   | 100  | ATE only     | No (custom SCM) |
| dowhy_nonlinear       | 5000   | 100  | ITE + ATE    | No (custom SCM) |
| packt_data11          | 5000   | 1    | ITE + ATE    | Yes (GitHub)    |
| packt_earnings        | ~1200  | 1    | ITE + ATE    | Yes (GitHub)    |

## Running the Comparison

```bash
# Run tests first
uv run pytest

# Quick smoke test (3 reps, no download needed)
uv run python src/run_comparison.py --dataset nie_wager_B --n_reps 3

# Full synthetic benchmark (100 reps each)
uv run python src/run_comparison.py --dataset nie_wager_B --n_reps 100
uv run python src/run_comparison.py --dataset econml_partial_linear --n_reps 100
uv run python src/run_comparison.py --dataset dowhy_nonlinear --n_reps 100

# IHDP benchmark (1000 reps — downloads ~50MB, takes hours)
uv run python src/run_comparison.py --dataset ihdp_B --n_reps 1000

# All datasets
uv run python src/run_comparison.py --dataset all --n_reps 100

# Analysis (after results are generated)
uv run python notebooks/results_analysis.py
```

## Test Suite (81 tests)

```bash
uv run pytest                         # all 81 tests + HTML coverage report
uv run pytest tests/test_metrics.py   # metrics unit tests (22 tests)
uv run pytest tests/test_dataset_base.py  # CausalDataset tests (16 tests)
uv run pytest tests/test_synthetic_datasets.py  # loader tests (18 tests)
uv run pytest tests/test_models.py    # model wrapper tests (18 tests)
uv run pytest tests/test_integration.py  # end-to-end pipeline (7 tests)
```

Coverage: 53% overall | 100% on base, metrics, models, __init__ modules.
Low coverage on network-dependent loaders (ihdp, twins, jobs, packt).

## Stretch Goals

- [ ] Add ACIC 2016/2017 loader (requires rpy2 or catenets)
- [ ] Parallelise replications with joblib (`--n_jobs`)
- [ ] Add confidence intervals via jackknife
- [ ] Jupyter notebook version of results_analysis.py
- [ ] LaTeX table export
- [ ] Add continuous treatment ihdp variant
