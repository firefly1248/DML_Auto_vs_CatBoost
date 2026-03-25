# Sources.md — Open Datasets for Causal Inference with Known Treatment Effects

Comprehensive catalogue of benchmark datasets for evaluating CATE/ATE/ITE estimators.
Each entry includes ground truth availability, dataset size, and Python loading instructions.

**Legend for Ground Truth column:**
- ITE = individual treatment effect (τᵢ = Y₁ᵢ − Y₀ᵢ known per unit)
- CATE = conditional ATE as a function of X
- ATE = average treatment effect known (scalar)
- PO = both potential outcomes (μ₀, μ₁) known per unit

---

## Table of Contents

1. [Semi-Synthetic Datasets (Real Covariates, Simulated Outcomes)](#1-semi-synthetic)
2. [Synthetic Benchmark Generators (Fully Simulated)](#2-synthetic-generators)
3. [Real Observational Datasets (No Individual Ground Truth)](#3-real-observational)
4. [Competition / Challenge Datasets](#4-competition-datasets)
5. [Uplift / Marketing Datasets](#5-uplift-datasets)
6. [Additional / Niche Datasets](#6-additional)

---

## Practitioner's Guide — How to Choose a Benchmark

### By what you want to test

| Goal | Recommended datasets | Why |
|------|---------------------|-----|
| **CATE heterogeneity** (PEHE) | IHDP-B, Nie & Wager A/B/D, News, ACIC 2016 | Per-unit ITE available; varied CATE shapes |
| **ATE accuracy** | DoWhy linear/nonlinear, IHDP-A, Nie & Wager C | Clean or analytically known ATE |
| **High-dimensional features** | News (3,477 sparse TF-IDF), ACIC 2016 (58 feat) | Tests feature selection / sparsity handling |
| **Nonlinear confounding** | DoWhy nonlinear, Nie & Wager B/D, IHDP-B | Complex nuisance surfaces stress-test first-stage models |
| **Large n** | Twins (~11k), ACIC 2016 (~4.8k), News (5k) | Tests scalability |
| **Many replications** | IHDP-B (100–1000), Nie & Wager (100), News (50) | Statistical power to detect small differences |
| **Binary outcome** | Twins (mortality) | Test robustness of regression-based DML |
| **Real covariates** | IHDP (infant health), Twins (birth records), ACIC 2016 (NBER survey) | External validity of results |

### Which datasets have per-unit ITE

Only datasets with **ITE ground truth** allow computing PEHE — the gold-standard CATE metric:

| Dataset | ITE available | Source |
|---------|--------------|--------|
| IHDP-B, IHDP econml A/B | ✓ μ₀, μ₁ per unit | fredjo.com / EconML |
| Twins | ✓ both twins observed | CATENets / BitBucket |
| News | ✓ μ₀, μ₁ per unit | fredjo.com |
| Nie & Wager A–D | ✓ exact τᵢ from DGP | `causalml` |
| ACIC 2016 | ✓ μ₀, μ₁ per unit | `aciccomp2016` R pkg |
| ACIC 2019 | ✓ EY0_i, EY1_i | Dropbox (see §4.6) |
| DoWhy nonlinear | ✓ τᵢ computable | `dowhy` |
| Jobs / LaLonde | ✗ ATE only | (use policy risk instead) |
| DoWhy linear | ✗ ATE only | `dowhy` |

### Pitfalls from our benchmark (DML-Auto vs CatBoost, 2025)

- **IHDP-B has extreme outlier replications** (PEHE ~25–40 in some reps vs median ~1).
  This inflates std dramatically. Median PEHE is more meaningful than mean here.
  Root cause: some IHDP replications have near-zero treated-control overlap.

- **Nie & Wager C (constant τ=1)** is too easy — all models converge to the same PEHE.
  Use it only for sanity-checking, not model selection.

- **DoWhy linear/nonlinear** only provide ATE ground truth (PEHE not computable from
  DoWhy's generator without extra bookkeeping). Good for ATE bias comparison.

- **Jobs (LaLonde)** has no per-unit ITE at all — exclude from PEHE benchmarks.
  Policy risk metric requires binary treatment but Jobs outcome is continuous earnings.

- **Twins** has a very low treatment effect (mean tau ≈ -0.005) on a binary outcome.
  All models achieve similar PEHE (~0.17). Good as a stress-test for robustness,
  not for discriminating between methods.

- **AutoDML crashes on Twins** with sklearn's default float32 Gram matrix precision.
  Fix: cast all inputs to float64 before fitting. See `src/models/dml_models.py`.

- **News (3,477 features)** is high-dimensional but sparse — CatBoost handles sparsity
  natively. AutoDML's 'auto' mode (Lasso) should have an advantage via feature selection.
  This makes News particularly interesting for the Auto vs CatBoost comparison.

### Difficulty ranking (approximately, for CATE estimation)

```
Easy (models converge):     Nie & Wager C, DoWhy linear
Medium:                     IHDP econml A/B, Nie & Wager A/B, Twins
Hard (models diverge):      IHDP-B, Nie & Wager D, DoWhy nonlinear
Very hard (high variance):  ACIC 2016 (77 DGPs), News, econml_partial_linear
```

---

---

## 1. Semi-Synthetic Datasets

### 1.1 IHDP (Infant Health and Development Program)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ITE, CATE, PO (μ₀, μ₁, yf, ycf per unit) |
| **Samples** | 747 per replication |
| **Features** | 25 (6 continuous + 19 binary) |
| **Treatment** | Binary |
| **Replications** | 100 or 1,000 |

**Description:** The gold standard benchmark for neural network-based causal estimators. Based on a randomized experiment studying home specialist visits on future cognitive scores of low-birth-weight infants. Covariates are real; outcomes are semi-synthetically simulated following Hill (2011). Non-white mothers are removed from the treatment group to create selection bias.

**Ground truth columns:** `yf` (factual outcome), `ycf` (counterfactual), `mu0`, `mu1` (noiseless PO), `t` (treatment).

**Two response surfaces (Hill 2011):**
- Surface A: constant treatment effect (τ = 4 for all units)
- Surface B: heterogeneous treatment effect (varies with X)

**Download (NPZ format — fredjo.com):**
```
Train (100 reps):  https://www.fredjo.com/files/ihdp_npci_1-100.train.npz
Test  (100 reps):  https://www.fredjo.com/files/ihdp_npci_1-100.test.npz
Train (1000 reps): https://www.fredjo.com/files/ihdp_npci_1-1000.train.npz.zip
Test  (1000 reps): https://www.fredjo.com/files/ihdp_npci_1-1000.test.npz.zip
```

**Python loading via CATENets:**
```python
# pip/uv add catenets
from catenets.datasets.dataset_ihdp import load
X_tr, W_tr, Y_tr, true_cate_tr, X_te, W_te, Y_te, true_cate_te = load(
    data_path="data/ihdp", trial=1  # trial 1..100
)
```

**Python loading via EconML:**
```python
# pip/uv add econml
from econml.data.dgps import ihdp_surface_A, ihdp_surface_B
Y, T, X, true_TE = ihdp_surface_A(random_state=42)   # constant TE=4
Y, T, X, true_TE = ihdp_surface_B(random_state=42)   # heterogeneous TE
```

**Python loading (raw NPZ):**
```python
import numpy as np
data = np.load("ihdp_npci_1-100.train.npz")
X    = data["x"][:, :, 0]   # covariates, shape (747, 25)
t    = data["t"][:, 0]       # treatment
yf   = data["yf"][:, 0]      # factual outcomes
ycf  = data["ycf"][:, 0]     # counterfactual outcomes
mu0  = data["mu0"][:, 0]     # noiseless PO control
mu1  = data["mu1"][:, 0]     # noiseless PO treated
tau  = mu1 - mu0              # true ITE
```

**Key papers:** Hill (2011), Shalit et al. (2017 — CFRNet), Louizos et al. (2017 — CEVAE)

---

### 1.2 Twins Dataset

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ITE, ATE, PO |
| **Samples** | ~11,400 (same-sex twin pairs born 1989–1991, weight < 2 kg) |
| **Features** | 39 (after one-hot encoding; 30 before) |
| **Treatment** | Binary (heavier vs. lighter twin at birth) |
| **Replications** | 1 (but treatment can be re-randomized) |

**Description:** Derived from NBER linked birth-infant death vital statistics data. Both twins' mortality outcomes are observed, making it possible to treat one twin's outcome as the counterfactual of the other. Treatment = being the heavier twin. Outcome = 1-year mortality (binary). Both potential outcomes (y₀, y₁) are observed for each unit because we have both twins.

**Ground truth:** Both `y(t=0)` and `y(t=1)` known per twin pair → exact ITE.

**Download (raw CSV):**
```
https://bitbucket.org/mvdschaar/mlforhealthlabpub/raw/0b0190bcd38a76c405c805f1ca774971fcd85233/data/twins/Twin_Data.csv.gz
```

**Python loading via CATENets:**
```python
from catenets.datasets.dataset_twins import load
X_tr, W_tr, Y_tr, true_ite_tr, X_te, W_te, Y_te, true_ite_te = load(
    data_path="data/twins", train_frac=0.8, seed=42
)
```

**Original CSV files (CEVAE repo):**
```
https://github.com/AMLab-Amsterdam/CEVAE/tree/master/datasets/TWINS
# Files: twin_pairs_X_3years_samesex.csv
#        twin_pairs_T_3years_samesex.csv
#        twin_pairs_Y_3years_samesex.csv
```

**Key paper:** Louizos et al. (2017 — CEVAE)

---

### 1.3 Jobs / LaLonde (CFRNet / Shalit version)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic (observational + RCT benchmark) |
| **Ground Truth** | ATE (policy risk, not per-unit ITE) |
| **Samples** | ~3,212 (NSW treated + PSID/CPS control) |
| **Features** | 7 (age, educ, black, hispan, married, nodegre, re74, re75) |
| **Treatment** | Binary (NSW job training program) |
| **Replications** | 10 (CFRNet splits) |

**Description:** Classic benchmark from LaLonde (1986) / Dehejia & Wahba (1999). The NSW experiment gives an experimental ATE ≈ $886 for 1978 earnings. Non-experimental comparison groups (PSID, CPS) are used to create selection bias. The `e` column in the NPZ flags which observations are from the original randomized sample.

**Ground truth:** `e` = indicator for RCT subsample; `ate` = experimental benchmark. No per-unit ITE.

**Download (fredjo.com NPZ):**
```
Train: https://www.fredjo.com/files/jobs_DW_bin.new.10.train.npz
Test:  https://www.fredjo.com/files/jobs_DW_bin.new.10.test.npz
```

**Python loading (raw NPZ):**
```python
import numpy as np
data = np.load("jobs_DW_bin.new.10.train.npz")
X    = data["x"][:, :, 0]    # (n, 7) covariates
t    = data["t"][:, 0]        # treatment
yf   = data["yf"][:, 0]       # factual outcome (re78 employment)
e    = data["e"][:, 0]         # in-RCT indicator
```

**DoWhy loading (original raw data):**
```python
from dowhy.datasets import lalonde_dataset, psid_dataset
df_nsw  = lalonde_dataset()   # NSW experimental data
df_psid = psid_dataset()      # PSID observational control group
```

**NBER source:** `https://users.nber.org/~rdehejia/nswdata2.html`

---

### 1.4 News Dataset (Swaminathan & Joachims)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ITE, PO (via logged policy counterfactual) |
| **Samples** | ~3,000 (varies by replication) |
| **Features** | ~3,477 (TF-IDF word counts from 2,858 news items) → compressed to ~50 topics |
| **Treatment** | Binary (which of 2 news sources a user reads) |
| **Replications** | 50 |

**Description:** Based on the Media Frame Corpus. Simulates a user reading news from one of two sources. Outcomes are generated from the topic distribution. Used to benchmark off-policy evaluation and CATE estimation under high-dimensional features. Originally introduced in Johansson et al. (2016 — CFRNet).

**Download (fredjo.com):**
```
https://www.fredjo.com/files/NEWS_csv.zip
```

**Python loading (manual):**
```python
import pandas as pd, zipfile, os
# After unzipping NEWS_csv.zip, folder contains:
# news_1.csv ... news_50.csv (one per replication)
df = pd.read_csv("NEWS_csv/news_1.csv", header=None)
# Columns: treatment t, outcome y, counterfactual y_cf, features x_1..x_p
```

---

### 1.5 IncomeSCM

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic (SCM over Census Adult data) |
| **Ground Truth** | CATE, ATE, potential outcomes |
| **Samples** | 50,000 |
| **Features** | 13 (age, education, workclass, occupation, marital status, capital gains, hours worked, country, race, sex, income history) |
| **Treatment** | Binary (full-time studies vs. no studies) |
| **Outcome** | Income 6 years post-intervention |

**Description:** Structural causal model simulator built on top of the UCI Adult census dataset by Fredrik Johansson. Three pickle files provide: (1) observational data, (2) counterfactual outcomes under full-time study intervention, (3) counterfactual outcomes under no-studies intervention.

**Python loading:**
```python
import pandas as pd
dobs = pd.read_pickle("samples/IncomeSCM-1.0.CATE_default.pkl")
d1   = pd.read_pickle("samples/IncomeSCM-1.0.CATE_full.pkl")
d0   = pd.read_pickle("samples/IncomeSCM-1.0.CATE_no.pkl")
tau  = d1["income"] - d0["income"]  # ITE
```

**GitHub:** `https://github.com/Healthy-AI/IncomeSCM`

---

### 1.6 RealCause (LaLonde PSID, LaLonde CPS, Twins — Generative)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic (generative model fitted to real data) |
| **Ground Truth** | Controllable ATE, CATE, potential outcomes |
| **Samples** | 100 samples per dataset (from fitted generative model) |
| **Datasets** | LaLonde PSID, LaLonde CPS, Twins |
| **Treatment** | Binary |

**Description:** RealCause fits deep generative models to real causal datasets and then samples from them with known causal structure. Allows controlling overlap, causal effect scale, and heterogeneity via parameters. Introduced in Neal et al. (2020).

**Python loading:**
```python
# Clone repo: https://github.com/bradyneal/realcause
from loading import load_realcause_dataset
df = load_realcause_dataset("lalonde_psid", sample_index=69)

# Or load generative model directly:
from loading import load_from_folder
model, args = load_from_folder("lalonde_cps1")
w, t, y = model.sample()
```

**GitHub:** `https://github.com/bradyneal/realcause`

---

## 2. Synthetic Benchmark Generators

### 2.1 CausalML — Nie & Wager (2018) Setups A–D

| Field | Value |
|-------|-------|
| **Type** | Synthetic |
| **Ground Truth** | ITE, CATE, propensity, baseline |
| **Default Samples** | 1,000 (configurable) |
| **Features** | 5+ (configurable `p`) |
| **Treatment** | Binary |

**Description:** Five simulation setups from Nie & Wager (2018) "Quasi-oracle estimation of heterogeneous treatment effects." Used in the X-learner paper and widely adopted as standard CATE benchmarks.

| Setup | Function | τ(X) description |
|-------|----------|-----------------|
| A | `simulate_nuisance_and_easy_treatment` | (X₀ + X₁) / 2 — simple linear CATE |
| B | `simulate_randomized_trial` | X₀ + log(1 + exp(X₁)) — randomized |
| C | `simulate_easy_propensity_difficult_baseline` | constant τ = 1.0 |
| D | `simulate_unrelated_treatment_control` | max(0, X₀+X₁+X₂) − max(0, X₃+X₄) |
| E | `simulate_hidden_confounder` | hidden confounder (Louizos 2018) |

**Python loading:**
```python
# uv add causalml
from causalml.dataset import (
    synthetic_data,
    simulate_nuisance_and_easy_treatment,
    simulate_randomized_trial,
    simulate_easy_propensity_difficult_baseline,
    simulate_unrelated_treatment_control,
    simulate_hidden_confounder,
)

# Generic dispatcher:
y, X, w, tau, b, e = synthetic_data(mode=1, n=1000, p=5, sigma=1.0)
# Returns: outcome, features, treatment, ITE, baseline, propensity

# Direct call (Setup A):
y, X, w, tau, b, e = simulate_nuisance_and_easy_treatment(n=1000, p=5)
```

---

### 2.2 CausalML — Uplift Classification Generators

| Field | Value |
|-------|-------|
| **Type** | Synthetic |
| **Ground Truth** | ITE per unit (true_effect columns) |
| **Default Samples** | 1,000–10,000 |
| **Features** | 10 (5 informative) |
| **Treatment** | Multi-valued (control + 3 treatments) |

**Python loading:**
```python
from causalml.dataset import make_uplift_classification, make_uplift_classification_logistic

# Multi-treatment classification
df, x_names = make_uplift_classification(
    n_samples=1000,
    treatment_name=["control", "treatment1", "treatment2", "treatment3"],
)
# Returns DataFrame with true_effect columns per treatment group

df, x_names = make_uplift_classification_logistic(n_samples=10000)
```

---

### 2.3 EconML — IHDP Surfaces A and B

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ITE (Surface A: constant; Surface B: heterogeneous CATE) |
| **Samples** | ~747 (filtered IHDP simulation file) |
| **Features** | 25 (same as IHDP) |
| **Treatment** | Binary |

**Python loading:**
```python
# uv add econml
from econml.data.dgps import ihdp_surface_A, ihdp_surface_B

Y, T, X, true_TE = ihdp_surface_A(random_state=42)
# true_TE = 4 for all units (constant)

Y, T, X, true_TE = ihdp_surface_B(random_state=42)
# true_TE = heterogeneous, varies with X
```

---

### 2.4 EconML — DML Synthetic DGP

| Field | Value |
|-------|-------|
| **Type** | Synthetic |
| **Ground Truth** | CATE function θ(X) = exp(2·X₁) |
| **Samples** | 2,000 (configurable) |
| **Features** | 31 (30 confounders W + 1 heterogeneity X) |
| **Treatment** | Continuous or binary |

**Description:** Standard DML benchmark from Chernozhukov et al. (2018). High-dimensional sparse confounders (30 dims, support 5) with 1D heterogeneity. Used in all EconML notebooks.

**Python generation (from EconML notebooks):**
```python
import numpy as np
from sklearn.linear_model import LassoCV

n, n_w, n_x = 2000, 30, 1
support_size = 5
np.random.seed(42)
X = np.random.uniform(0, 1, (n, n_x))
W = np.random.normal(0, 1, (n, n_w))
support = np.random.choice(n_w, support_size, replace=False)
coef_t = np.zeros(n_w); coef_t[support] = np.random.uniform(0, 1, support_size)
coef_y = np.zeros(n_w); coef_y[support] = np.random.uniform(0, 1, support_size)
TE     = np.exp(2 * X[:, 0])                      # true CATE
T      = W @ coef_t + np.random.uniform(-1, 1, n)
Y      = T * TE + W @ coef_y + np.random.uniform(-1, 1, n)
```

---

### 2.5 EconML — Dynamic Panel DGP

| Field | Value |
|-------|-------|
| **Type** | Synthetic (panel) |
| **Ground Truth** | `true_effect` and `true_hetero_effect` matrices |
| **Samples** | 5,000 units × T time periods |
| **Features** | Configurable (default n_x=100 state variables) |
| **Treatment** | Continuous, multi-dimensional |

**Python loading:**
```python
# uv add econml
from econml.data.dynamic_panel_dgp import DynamicPanelDGP

dgp = DynamicPanelDGP(n_periods=3, n_treatments=2, n_x=100)
dgp = dgp.create_instance(hetero_strength=0.5, random_state=42)
Y, T, X, groups = dgp.observational_data(n_units=5000)
true_effect       = dgp.true_effect          # shape (n_periods, n_treatments)
true_hetero_effect = dgp.true_hetero_effect  # heterogeneous TE
```

---

### 2.6 DoWhy — Synthetic Generators

| Field | Value |
|-------|-------|
| **Type** | Synthetic |
| **Ground Truth** | ATE (exact, via beta coefficient) |
| **Samples** | Configurable (default 1,000–10,000) |
| **Features** | Configurable |
| **Treatment** | Binary, categorical, or continuous |

**Python loading:**
```python
# uv add dowhy
import dowhy.datasets as dw

# Linear dataset
data = dw.linear_dataset(
    beta=10,                   # true ATE
    num_common_causes=5,
    num_instruments=2,
    num_samples=10000,
    treatment_is_binary=True,
)
df  = data["df"]
ate = data["ate"]              # true ATE = 10 approximately

# Partially linear (neural network nuisance)
data2 = dw.partially_linear_dataset(
    beta=5, num_common_causes=4, num_samples=5000
)

# IV dataset
data3 = dw.simple_iv_dataset(beta=8, num_samples=10000)
```

---

### 2.7 CausalML — SemiSynthDataGenerator (Synth-Validation)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic (from any user-provided dataset) |
| **Ground Truth** | Heterogeneous τᵢ, potential outcomes (y₀, y₁) |
| **Samples** | Matches input data |

**Description:** Implements the "Synth-Validation" approach from Curth & van der Schaar. Fits treatment-specific outcome models to real data and generates semi-synthetic datasets with known CATE.

**Python loading:**
```python
from causalml.dataset.semiSynthetic import SemiSynthDataGenerator
import pandas as pd

df = pd.read_csv("your_observational_data.csv")
gen = SemiSynthDataGenerator(Q=5, gamma=2.0)
gen.fit(df, treatment_col="T", outcome_col="Y", feature_cols=features)
synthetic_df = gen.generate(df)
# synthetic_df contains tau_i, y_0, y_1
```

---

## 3. Real Observational Datasets

### 3.1 LaLonde NSW (National Supported Work) + PSID

| Field | Value |
|-------|-------|
| **Type** | Real observational + experimental |
| **Ground Truth** | ATE from RCT subsample only (no ITE) |
| **Samples** | ~2,675 (NSW: 722 treated + 425 control; PSID: 2,490 control) |
| **Features** | 8–10 (age, educ, black, hisp, married, nodegre, re74, re75, re78) |
| **Treatment** | Binary (job training program participation) |
| **True ATE** | ≈ $886 increase in 1978 earnings (experimental benchmark) |

**Python loading:**
```python
from dowhy.datasets import lalonde_dataset, psid_dataset
df_nsw  = lalonde_dataset()   # 2,675 rows: NSW treated + control
df_psid = psid_dataset()      # 2,490 rows: PSID control only

# Or direct NBER download:
import pandas as pd
nsw = pd.read_csv("http://users.nber.org/~rdehejia/data/nsw_dw.txt",
                   sep=r"\s+", header=None)
```

**NBER source:** `http://users.nber.org/~rdehejia/data/nswdata2.html`

---

### 3.2 LaLonde CPS (Current Population Survey comparison group)

| Field | Value |
|-------|-------|
| **Type** | Real observational |
| **Ground Truth** | ATE from RCT (via NSW subsample) |
| **Samples** | ~15,992 (CPS control group) |
| **Features** | Same 8–10 as NSW |
| **Treatment** | Binary |

**Download:** `http://users.nber.org/~rdehejia/data/cps_controls.txt`

---

### 3.3 Project STAR (Tennessee Student/Teacher Achievement Ratio)

| Field | Value |
|-------|-------|
| **Type** | Real RCT |
| **Ground Truth** | ATE (experimental) |
| **Samples** | ~11,598 students |
| **Features** | ~15 (student demographics, school, teacher characteristics) |
| **Treatment** | Multi-valued (small class, regular class, regular + aide) |

**Python loading (via econometrics R→Python):**
```python
import pandas as pd
df = pd.read_csv("https://raw.githubusercontent.com/gsbDBI/ExperimentData/master/STAR/STAR_Students.csv")
```

---

### 3.4 Aerosol-Cloud Interactions (Overcast)

| Field | Value |
|-------|-------|
| **Type** | Real observational |
| **Ground Truth** | None (no counterfactuals) |
| **Samples** | ~130,000 satellite observations (15 years, Pacific) |
| **Features** | 7 (RH900, RH850, RH700, LTS, EIS, w500, SST) |
| **Treatment** | Continuous (aerosol optical depth) |

**Source:** `https://github.com/anndvision/overcast` — file `four_outputs_liqcf_pacific.csv`

---

## 4. Competition / Challenge Datasets

### 4.1 ACIC 2016 (Atlantic Causal Inference Conference)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ITE, potential outcomes (μ₀, μ₁) |
| **Samples** | ~4,802 (from NBER survey) |
| **Features** | 58 (categorical + continuous survey features) |
| **Treatment** | Binary |
| **Simulation Settings** | 77 parameter settings × 100 replications = 7,700 datasets |

**Description:** Covariates derived from a real NBER survey (child health data). Outcomes are fully simulated via `dgp_2016()` function with 77 different DGP configurations controlling nonlinearity, sparsity, and treatment effect heterogeneity. The competition evaluated ATE estimation accuracy.

**R access:**
```r
remotes::install_github("vdorie/aciccomp/2016")
library(aciccomp2016)
sim_data <- dgp_2016(input_2016, parameterNum=1, simulationNum=1)
```

**Python access via CATENets:**
```python
from catenets.datasets.dataset_acic2016 import load
X_tr, W_tr, Y_tr, po_tr, X_te, W_te, Y_te, po_te = load(
    data_path="data/acic2016",
    original_acic_outcomes=False,  # use simulated DGP
    seed=42,
)
# po_tr = (mu_0, mu_1) potential outcomes
```

**Python access — rpy2 bridge:**
```python
import rpy2.robjects as ro
from rpy2.robjects.packages import importr
aciccomp = importr("aciccomp2016")
df = ro.r("dgp_2016(input_2016, 1, 1)")
```

**GitHub:** `https://github.com/vdorie/aciccomp/tree/master/2016`

---

### 4.2 ACIC 2017

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ATE, ITE |
| **Samples** | Similar to 2016 (~4,802) |
| **Features** | Same NBER survey covariates |
| **Treatment** | Binary |
| **Simulation Settings** | 32 parameter settings × 250 replications = 8,000 datasets |

**R access:**
```r
remotes::install_github("vdorie/aciccomp/2017")
library(aciccomp2017)
sim_data <- dgp_2017(parameterNum=1, simulationNum=1)
```

**GitHub:** `https://github.com/vdorie/aciccomp/tree/master/2017`

---

### 4.3 ACIC 2018 — Growth Mindset (Athey & Wager)

| Field | Value |
|-------|-------|
| **Type** | Synthetic (simulated around real school study) |
| **Ground Truth** | CATE (heterogeneous by school/student covariates) |
| **Samples** | ~10,391 students in 76 schools |
| **Features** | 10 (S3, C1, C2, C3, XC, X1–X5) |
| **Treatment** | Binary (growth mindset intervention) |

**Description:** Based on the National Study of Learning Mindsets. Outcome Y is fully simulated, enabling evaluation of heterogeneous effects by school-level covariates. Licensed for method evaluation only (not analysis of non-treatment variables).

**Python loading (direct CSV):**
```python
import pandas as pd
df = pd.read_csv(
    "https://raw.githubusercontent.com/grf-labs/grf/master/experiments/acic18/synthetic_data.csv"
)
X = df[["S3","C1","C2","C3","XC","X1","X2","X3","X4","X5"]]
T = df["Z"]   # binary treatment
Y = df["Y"]   # continuous outcome (simulated)
school_id = df["schoolid"]
```

**Paper:** Athey & Wager (2019), "Estimating Treatment Effects with Causal Forests: An Application"
**GitHub:** `https://github.com/grf-labs/grf/tree/master/experiments/acic18`

---

### 4.4 IBM LBIDD (Linked Births and Infant Deaths Database)

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | Potential outcomes y⁰, y¹ per unit |
| **Samples** | Large (full dataset on Synapse; repo contains sample) |
| **Features** | Real CDC linked birth-death covariates |
| **Treatment** | Binary (simulated) |

**Description:** IBM's large-scale causal inference benchmarking framework. Covariates from CDC NCHS linked birth-death records; treatment and outcomes are simulated. Includes censoring mechanisms for survival analysis evaluation. Full dataset requires Synapse registration.

**Python loading (from IBM framework):**
```python
# uv add git+https://github.com/IBM-HRL-MLHLS/IBM-Causal-Inference-Benchmarking-Framework
from causalbenchmark.utils import combine_covariates_with_observed
from causalbenchmark.evaluate import evaluate

for observed_dataset in combine_covariates_with_observed(
    "data/LBIDD/x.csv", "data/LBIDD/factual/"
):
    results = apply_model(observed_dataset)

scores = evaluate("predictions/", "data/LBIDD/counterfactual/")
```

**Synapse (full dataset):** `https://www.synapse.org/IBMCausalityData`
**GitHub:** `https://github.com/IBM-HRL-MLHLS/IBM-Causal-Inference-Benchmarking-Framework`

---

### 4.5 ACIC 2019 Data Challenge

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | EY0_i, EY1_i per unit (noiseless PO) → PEHE computable |
| **Samples** | 500, 1,000, or 2,000 per dataset |
| **Features** | Low-dim track: ~20; High-dim track: ~200 |
| **Treatment** | Binary |
| **Outcomes** | Binary or continuous |
| **DGPs / Reps** | 32 DGPs × 100 replications = 3,200 datasets per track |

**Description:** Two parallel tracks (low-dim and high-dim). Each dataset comes with a `_cf.csv`
counterpart containing `ATE`, `EY1_i`, `EY0_i` — noiseless potential outcomes enabling exact PEHE
evaluation. No registration needed; Dropbox direct download.

**Download (no registration):**
```
Low-dim challenge:  https://www.dropbox.com/s/g0elnbfmhbf7rr3/low_dimensional_datasets.zip?dl=0
High-dim challenge: https://www.dropbox.com/s/k2k1cs42i3pzkuu/high_dimensional_datasets.zip?dl=0
```

**Python loading:**
```python
import pandas as pd

df = pd.read_csv("low_dimensional_datasets/dataset_1.csv")
# Columns: Y, A (treatment), V1..Vp (covariates)

cf = pd.read_csv("low_dimensional_datasets/dataset_1_cf.csv")
# Columns: ATE, EY1_i, EY0_i
tau = cf["EY1_i"] - cf["EY0_i"]   # true ITE (noiseless CATE)
```

**Official site:** `https://sites.google.com/view/acic2019datachallenge/data-challenge`

---

### 4.6 ACIC 2022 Data Challenge

| Field | Value |
|-------|-------|
| **Type** | Semi-synthetic |
| **Ground Truth** | ATE, CATE, ITE |
| **Treatment** | Binary |

**Description:** More recent ACIC competition. Uses real medical/survey covariates with simulated outcomes. Competition was hosted on Harvard Dataverse.

**Access:** `https://acic.unc.edu/` or search Harvard Dataverse for "ACIC 2022"

---

## 5. Uplift / Marketing Datasets

### 5.1 Criteo Uplift Prediction Dataset v2.1

| Field | Value |
|-------|-------|
| **Type** | Real (randomized) |
| **Ground Truth** | No per-unit ITE; aggregate uplift rates known |
| **Samples** | ~13,979,592 (~14 million) |
| **Features** | 11 anonymized float features (f0–f10) |
| **Treatment** | Binary (ad exposure vs. control) |
| **Outcomes** | Binary visit, binary purchase |
| **Treatment ratio** | ~85% treated |

**Description:** Large-scale incrementality experiment from Criteo advertising. Users randomly assigned to see or not see ads. Both visit and purchase conversions recorded. Features are anonymized and randomly projected. License: CC BY-NC-SA 4.0.

**Python loading:**
```python
import pandas as pd
url = "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz"
df  = pd.read_csv(url, compression="gzip")
# Columns: f0..f10, treatment, visit, conversion, exposure
T = df["treatment"]
Y_visit   = df["visit"]
Y_convert = df["conversion"]
```

**Paper:** Diemert et al. (2018), "A Large Scale Benchmark for Uplift Modeling"
**Official page:** `https://ailab.criteo.com/criteo-uplift-prediction-dataset/`

---

### 5.2 CausalML Uplift Classification Generators

See Section 2.2 above (`make_uplift_classification`, `make_uplift_classification_logistic`).

---

## 6. Additional / Niche Datasets

### 6.1 GRF Bundled RCT Datasets (attentionrct, schoolrct)

| Field | Value |
|-------|-------|
| **Type** | Real RCT |
| **Ground Truth** | ATE from randomization (no ITE) |
| **Treatment** | Binary |

**attentionrct:** Carvalho, Meier & Wang (2016) — cognitive test before/after payday (financial stress → cognitive performance).

**schoolrct:** Bruhn et al. (2016) — financial education program in Brazilian high schools; outcome = financial literacy.

**R access:**
```r
library(grf)
data(attentionrct)
data(schoolrct)
```

**Python via rpy2:**
```python
import rpy2.robjects as ro
ro.r("library(grf); data(attentionrct)")
df = ro.r("as.data.frame(attentionrct)")
```

---

### 6.2 Project STAR (also in Section 3.3)

Available via `gsbDBI/ExperimentData` repository on GitHub.

---

### 6.3 Voter Mobilization (Gerber, Green & Larimer 2008)

| Field | Value |
|-------|-------|
| **Type** | Real RCT |
| **Ground Truth** | ATE (experimental) |
| **Samples** | ~180,000 registered voters |
| **Treatment** | Multi-valued (control vs. 4 social pressure treatments) |
| **Outcome** | Binary voter turnout |

**Access:** `https://github.com/gsbDBI/ExperimentData/tree/master/Social`

---

### 6.4 Angrist & Krueger (1991) — Compulsory Schooling IV

| Field | Value |
|-------|-------|
| **Type** | Real observational with IV |
| **Ground Truth** | LATE via IV (quarter-of-birth instrument) |
| **Samples** | ~329,509 (1980 Census) |
| **Features** | ~8 (year of birth, quarter of birth, state, education, earnings) |
| **Treatment** | Continuous (years of schooling) |
| **Instrument** | Quarter of birth |

**Access:** `https://economics.mit.edu/faculty/angrist/data1/data/angkru95`

---

### 6.5 DoWhy lalonde_dataset / psid_dataset

See Section 3.1 above.

---

## Quick Reference Table

| # | Dataset | Type | Samples | Features | Treatment | Ground Truth | Python Load |
|---|---------|------|---------|----------|-----------|--------------|-------------|
| 1 | IHDP (100 reps) | Semi-synth | 747/rep | 25 | Binary | ITE, PO | `catenets` or `econml` |
| 2 | IHDP Surface A | Semi-synth | ~747 | 25 | Binary | ITE (const=4) | `econml.data.dgps` |
| 3 | IHDP Surface B | Semi-synth | ~747 | 25 | Binary | CATE hetero | `econml.data.dgps` |
| 4 | Twins | Semi-synth | ~11,400 | 39 | Binary | ITE, PO | `catenets` |
| 5 | Jobs (CFRNet) | Semi-synth | ~3,212 | 7 | Binary | ATE only (no ITE) | fredjo.com NPZ |
| 6 | News | Semi-synth | 5,000 | 3,477 sparse | Binary | ITE, PO (50 reps) | fredjo.com ZIP |
| 7 | IncomeSCM | Semi-synth | 50,000 | 13 | Binary | CATE, PO | GitHub pickle |
| 8 | RealCause (3 datasets) | Semi-synth | Varies | Varies | Binary | CATE, ATE | GitHub |
| 9 | CausalML Setups A-E | Synthetic | 1,000+ | 5+ | Binary | ITE, propensity | `causalml` |
| 10 | CausalML Uplift | Synthetic | 1,000+ | 10 | Multi | ITE per arm | `causalml` |
| 11 | EconML DML DGP | Synthetic | 2,000+ | 31 | Continuous | CATE | `econml` notebooks |
| 12 | EconML Dynamic Panel | Synthetic | 5,000×T | 100 | Continuous | CATE (time) | `econml` |
| 13 | DoWhy linear_dataset | Synthetic | Config. | Config. | Binary/cont | ATE | `dowhy` |
| 14 | DoWhy partially_linear | Synthetic | 500+ | Config. | Binary | ATE | `dowhy` |
| 15 | LaLonde NSW+PSID | Real obs. | ~3,212 | 8-10 | Binary | ATE (RCT) | `dowhy` / NBER |
| 16 | ACIC 2016 | Semi-synth | ~4,802 | 58 | Binary | ITE, PO | `catenets` / rpy2 |
| 17 | ACIC 2017 | Semi-synth | ~4,802 | 58 | Binary | ATE, ITE | rpy2 |
| 18 | ACIC 2018 (Mindsets) | Synthetic | ~10,391 | 10 | Binary | CATE | GitHub CSV |
| 19 | ACIC 2019 (low-dim) | Semi-synth | 500–2,000 | ~20 | Binary | ITE, PO (3,200 datasets) | Dropbox ZIP |
| 20 | IBM LBIDD | Semi-synth | Large | CDC covariates | Binary | PO (y⁰, y¹) | IBM framework |
| 21 | Criteo Uplift v2.1 | Real RCT | ~14M | 11 | Binary | Uplift aggregate | Direct URL |
| 21 | attentionrct (GRF) | Real RCT | ~700 | ~15 | Binary | ATE | `grf` R pkg / rpy2 |
| 22 | schoolrct (GRF) | Real RCT | ~10k+ | ~20 | Binary | ATE | `grf` R pkg / rpy2 |
| 23 | Angrist-Krueger 1991 | Real obs. + IV | ~329k | ~8 | Continuous | LATE | MIT Economics |

---

## Installation (uv)

```bash
# Core causal inference libraries
uv add econml causalml dowhy

# Supporting libraries
uv add scikit-learn catboost lightgbm xgboost
uv add numpy pandas polars matplotlib seaborn

# CATENets (provides IHDP, Twins, ACIC 2016 loaders)
uv add catenets

# For R package datasets via Python
uv add rpy2

# RealCause (clone and install manually)
git clone https://github.com/bradyneal/realcause
cd realcause && uv add -r requirements.txt
```

---

## Key Papers

| Paper | Dataset(s) | Year |
|-------|-----------|------|
| Hill (2011) "Bayesian Nonparametric Modeling for Causal Inference" | IHDP surfaces A/B | 2011 |
| LaLonde (1986) "Evaluating the Econometric Evaluations of Training Programs" | LaLonde NSW | 1986 |
| Dehejia & Wahba (1999) "Causal Effects in Nonexperimental Studies" | LaLonde + PSID/CPS | 1999 |
| Louizos et al. (2017) "Causal Effect Inference with Deep Latent-Variable Models" (CEVAE) | IHDP, Twins | 2017 |
| Shalit et al. (2017) "Estimating individual treatment effect: generalization bounds and algorithms" (CFRNet) | IHDP, Jobs, News | 2017 |
| Nie & Wager (2018) "Quasi-oracle estimation of heterogeneous treatment effects" | Setups A-D | 2018 |
| Dorie et al. (2019) "Automated versus Do-It-Yourself Methods for Causal Inference" | ACIC 2016 | 2019 |
| Athey & Wager (2019) "Estimating Treatment Effects with Causal Forests" | ACIC 2018 | 2019 |
| Diemert et al. (2018) "A Large Scale Benchmark for Uplift Modeling" | Criteo Uplift | 2018 |
| Neal et al. (2020) "RealCause: Realistic Causal Inference Benchmarking" | LaLonde, Twins | 2020 |
| Chernozhukov et al. (2018) "Double/debiased machine learning for treatment and structural parameters" | DML DGP | 2018 |
