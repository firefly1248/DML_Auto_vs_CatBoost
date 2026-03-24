# DML-Auto vs DML-CatBoost: Causal Inference Benchmark

> **Research question:** Does replacing EconML's auto first-stage with CatBoost regressors
> improve CATE estimation in Double Machine Learning?

Both models are identical `CausalForestDML` instances. The only variable is the first-stage
nuisance estimator used to partial out confounding:

| Model | `model_y` | `model_t` |
|-------|-----------|-----------|
| **DML-Auto** | EconML auto-select (best linear/forest via CV) | same |
| **DML-CatBoost** | `CatBoostRegressor` (default params) | same |

All metrics are computed on a **held-out test set** — models never see evaluation data during fitting.

---

## Key Findings

*Based on 100–1000 replications × 15 datasets (11,456 total runs). Significance: paired Wilcoxon signed-rank test, α = 0.05.*

- **DML-Auto wins in 7 of 8 testable datasets** — significantly lower PEHE across all IHDP
  variants and Nie & Wager A/B/D scenarios (p < 0.0001). EconML's CV-selected first-stage
  (typically LassoCV or Ridge) outperforms CatBoost even on nonlinear DGPs.
- **CatBoost wins on nie_wager_C** — the only dataset where CatBoost is significantly
  better (PEHE 0.093 vs 0.100, p = 0.0006). This DGP has a particularly smooth propensity
  surface where gradient boosting excels.
- **Statistical tie on dowhy_nonlinear** (p = 0.926) and **econml_partially_linear** (p = 0.222)
  — neither model dominates on these synthetic DGPs.
- **CatBoost is ~30–40% faster** — first-stage fits take ~65–95 s vs ~100–130 s for Auto.
  The gap is driven by Auto's internal cross-validation for model selection.
- **ATE estimation (dowhy_linear):** CatBoost shows meaningfully lower bias (0.207 ± 0.096)
  vs Auto (0.437 ± 0.287) in the linear-outcome setting.

> Full interactive analysis: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb)

---

## Results

*Mean ± std across replications. Bold = significantly better (Wilcoxon, α = 0.05).*

### PEHE ↓ (lower is better — precision in estimating heterogeneous effects)

| Dataset | Reps | DML-Auto | DML-CatBoost | Winner |
|---------|-----:|---------:|-------------:|--------|
| ihdp_A | 1000 | **0.197 ± 0.063** | 0.309 ± 0.102 | Auto ✓ |
| ihdp_B | 1000 | **3.716 ± 5.555** | 3.788 ± 5.667 | Auto ✓ |
| ihdp_econml_A | 1000 | **0.197 ± 0.062** | 0.314 ± 0.104 | Auto ✓ |
| ihdp_econml_B | 1000 | **3.643 ± 4.867** | 3.695 ± 4.896 | Auto ✓ |
| nie_wager_A | 100 | **0.150 ± 0.020** | 0.163 ± 0.018 | Auto ✓ |
| nie_wager_B | 99 | **0.291 ± 0.030** | 0.327 ± 0.032 | Auto ✓ |
| nie_wager_C | 99 | 0.100 ± 0.016 | **0.093 ± 0.017** | CatBoost ✓ |
| nie_wager_D | 99 | **0.679 ± 0.033** | 0.712 ± 0.035 | Auto ✓ |
| dowhy_nonlinear | 100 | 0.676 ± 0.106 | 0.675 ± 0.096 | tie |
| econml_partially_linear | 100 | 35.0 ± 47.9 | 39.0 ± 47.6 | tie |
| twins (1 rep) | 1 | 0.171 | 0.171 | — |
| packt_data11 (1 rep) | 1 | **0.722** | 1.378 | Auto |
| packt_earnings (1 rep) | 1 | 545.7 | **456.8** | CatBoost |

### ATE bias ↓ (datasets with no per-unit ITE)

| Dataset | Reps | DML-Auto | DML-CatBoost |
|---------|-----:|---------:|-------------:|
| dowhy_linear | 100 | 0.437 ± 0.287 | **0.207 ± 0.096** |

---

## Datasets

| Dataset | n/rep | Reps | Ground truth | Source |
|---------|------:|-----:|--------------|--------|
| IHDP-A (Hill 2011, fredjo.com) | 672 | 1000 | ITE + ATE | [fredjo.com](https://www.fredjo.com) |
| IHDP-B (Hill 2011, fredjo.com) | 672 | 1000 | ITE + ATE | [fredjo.com](https://www.fredjo.com) |
| IHDP-A (EconML DGP) | 672 | 1000 | ITE + ATE | EconML |
| IHDP-B (EconML DGP) | 672 | 1000 | ITE + ATE | EconML |
| Twins (NBER) | ~9100 | 1 | ITE + ATE | [CEVAE repo](https://github.com/AMLab-Amsterdam/CEVAE) |
| Jobs (LaLonde/CFRNet) | 2570 | 10 | policy risk only | [fredjo.com](https://www.fredjo.com) |
| Nie & Wager A | 5000 | 100 | ITE + ATE | EconML |
| Nie & Wager B | 5000 | 100 | ITE + ATE | EconML |
| Nie & Wager C | 5000 | 100 | ITE + ATE | EconML |
| Nie & Wager D | 5000 | 100 | ITE + ATE | EconML |
| EconML partial linear | 2000 | 100 | ITE | EconML |
| EconML heterogeneous | 2000 | 100 | ITE | EconML |
| DoWhy linear SCM | 5000 | 100 | ATE only | DoWhy |
| DoWhy nonlinear SCM | 5000 | 100 | ITE + ATE | DoWhy |
| Packt data_11 | 5000 | 1 | ITE + ATE | [Packt GitHub](https://github.com/PacktPublishing/Causal-Inference-and-Discovery-in-Python) |
| Packt earnings | 900 | 1 | ITE + ATE | [Packt GitHub](https://github.com/PacktPublishing/Causal-Inference-and-Discovery-in-Python) |

---

## Quickstart

### Option 1 — uv (recommended)

```bash
git clone https://github.com/your-username/DML-Auto-vs-Catboost
cd DML-Auto-vs-Catboost
uv sync                         # install exact locked dependencies

# 30-second demo (3 reps, no download needed)
uv run python src/run_comparison.py --dataset nie_wager_B --n_reps 3

# Full benchmark (downloads ~50 MB for IHDP)
uv run python src/run_comparison.py --dataset all --n_jobs -1

# Resume interrupted run
uv run python src/run_comparison.py --dataset all --n_jobs -1 --resume

# Analyse results
uv run jupyter lab notebooks/analysis.ipynb
```

### Option 2 — Docker (zero setup)

```bash
docker build -t dml-benchmark .
docker run --rm -v $(pwd)/results:/workspace/results dml-benchmark
```

### Option 3 — VS Code Dev Container

Open the repo in VS Code → *Reopen in Container* → everything is pre-installed.

---

## Reproduce exact results

All randomness is controlled through a single seed in [`src/config.py`](src/config.py):

```python
GLOBAL_SEED: int = 42
```

Dependency versions are locked in [`uv.lock`](uv.lock). To reproduce:

```bash
uv sync --frozen                # exact locked versions
uv run python src/run_comparison.py --dataset all
```

---

## Run tests

```bash
uv run pytest                   # 88 tests, ~6 min
uv run pytest -m "not slow"     # fast subset (unit tests only)
```

Coverage report: `results/coverage/index.html`

---

## Project structure

```
├── src/
│   ├── config.py               ← all seeds, paths, hyperparameters
│   ├── datasets/               ← 15 loaders with canonical train/test splits
│   │   ├── _http.py            ← shared download utility
│   │   ├── _split.py           ← shared train/test split utility
│   │   ├── base.py             ← CausalDataset namedtuple
│   │   ├── ihdp.py             ← IHDP (fredjo.com + EconML)
│   │   ├── jobs.py             ← Jobs / LaLonde
│   │   ├── twins.py            ← Twins (NBER via CEVAE)
│   │   ├── nie_wager.py        ← Nie & Wager A–D
│   │   ├── econml_synthetic.py ← EconML DGPs
│   │   ├── dowhy_synthetic.py  ← DoWhy linear/nonlinear SCMs
│   │   └── packt.py            ← Packt book datasets
│   ├── models/
│   │   ├── base.py             ← CausalModel Protocol
│   │   ├── dml_models.py       ← AutoDML and CatBoostDML wrappers
│   │   └── __init__.py         ← MODEL_REGISTRY
│   ├── evaluation/
│   │   ├── metrics.py          ← PEHE, CATE R², policy risk, ATE bias
│   │   └── stats.py            ← Wilcoxon + Bonferroni significance tests
│   └── run_comparison.py       ← parallel CLI runner with cross-session resume
├── notebooks/
│   └── analysis.ipynb          ← full analysis with figures and LaTeX table
├── results/
│   ├── raw/                    ← per-dataset CSV results
│   ├── figures/                ← boxplots, heatmaps, bar charts
│   └── tables/                 ← comparison_table.csv + .tex
├── tests/                      ← 88 pytest tests
├── Dockerfile
└── .devcontainer/
```

---

## Design decisions

**Why CausalForestDML as the causal forest?**
It is the current state-of-the-art DML implementation: honest causal forest, local centering, cross-fitting, and confidence intervals out of the box.

**Why CatBoostRegressor for both stages (not Classifier)?**
`CausalForestDML` estimates propensity as E[T|X] via *regression* internally — it does not accept a classifier for `model_t`. This is the correct and principled choice.

**Why test-set evaluation?**
In-sample CATE is trivially better for any flexible estimator. All reported numbers use held-out data — for IHDP this is the canonical fredjo.com split; for synthetic datasets it is a fixed 80/20 split.

**Why Wilcoxon signed-rank test?**
PEHE distributions across replications are typically right-skewed and non-normal. Wilcoxon is a non-parametric paired test that compares medians without distributional assumptions, making it more robust than a paired t-test for this setting.

---

## Citation

```bibtex
@misc{dml-catboost-benchmark-2026,
  title  = {DML-Auto vs DML-CatBoost: A Causal Inference Benchmark},
  year   = {2026},
  url    = {https://github.com/your-username/DML-Auto-vs-Catboost}
}
```
