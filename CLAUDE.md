# CLAUDE.md — Project Instructions

## Project Goal
Compare Double Machine Learning (DML/EconML) against CatBoost for CATE/ATE estimation on causal inference benchmark datasets with known ground truth treatment effects.

## Package Manager
**Use `uv` exclusively** for all Python dependency management:
```bash
uv init          # initialize project
uv add <package> # install a package
uv run python    # run Python scripts
uv run jupyter   # launch Jupyter
uv sync          # sync from pyproject.toml
```
Do NOT use pip, conda, or poetry.

## Repository Structure
```
DML_Auto_vs_Catboost/
├── CLAUDE.md            # this file — agent instructions
├── PLAN.md              # implementation plan
├── Sources.md           # dataset catalogue (ground truth)
├── pyproject.toml       # uv-managed dependencies
├── data/                # raw and processed datasets
├── notebooks/           # Jupyter notebooks for exploration
├── src/                 # source code
│   ├── datasets/        # dataset loaders
│   ├── models/          # DML and CatBoost wrappers
│   └── evaluation/      # metrics, plotting, tables
└── results/             # output tables, figures
```

## Key Design Decisions
- All dataset loaders return a unified `CausalDataset` namedtuple: `(X, T, Y, tau_true, mu0_true, mu1_true, propensity)`
- Ground truth CATE/ITE stored in `tau_true`; may be `None` for purely observational datasets
- Evaluation metrics: PEHE (sqrt of mean squared error of ITE), ATE bias, R-loss
- Reproducibility: fix all random seeds via `src/utils/seed.py`

## TunedCatBoostDML — Tuning Protocol
- **Objective: Robinson's R-loss** (not RMSE) evaluated via **adaptive CV**.
  R-loss = mean((Ỹ − θ̂·T̃)²) where θ̂ = Ỹ·T̃ / T̃² is the constant CATE estimate.
  This directly optimises the criterion CausalForestDML uses in its second stage.
- **Separate hyperparameters** for `model_y` and `model_t` — 8 params total.
  Outcome model (continuous Y) and treatment model (often binary T) benefit from
  different tree depths and regularisation strengths.
- **Search space** (per model): `depth` ∈ [4,10], `learning_rate` ∈ [0.01,0.3] (log),
  `l2_leaf_reg` ∈ [0.5,10] (log), `min_data_in_leaf` ∈ [5,50].
- **Sampler: TPESampler** — builds a Parzen-estimator surrogate; robust to noisy
  objectives and handles the 8D space well with 50 trials.
- **Pruner: MedianPruner** — receives per-fold R-loss via `trial.report()` after each
  CV fold; prunes clearly inferior trials early.
- **Adaptive CV**: n ≥ 600 → 3-fold CV; n < 600 → up to 20 folds (LOO-like).
  In practice TunedCatBoostDML is only run for n ≥ `CB_TUNE_MIN_N` (see `config.py`).
- **Early stopping** (within each fold's inner hold-out): `od_type="IncToDec"`, `od_wait=50`.
  The mean `best_iteration_` across folds is used for the final unfitted models.
- **Number of trials**: `CB_TUNE_TRIALS` (see `src/config.py`, default 50).

## Important Conventions
- Python 3.11+
- All paths relative to project root
- Use `loguru` for logging
- Use `polars` or `pandas` for dataframes (prefer polars for large datasets)
- Tests in `tests/` using `pytest`

## Running the Comparison
```bash
uv run python src/run_comparison.py --dataset ihdp --n_reps 100
uv run python src/run_comparison.py --dataset twins
uv run python src/run_comparison.py --dataset acic2016
```
