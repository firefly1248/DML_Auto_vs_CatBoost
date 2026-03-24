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
