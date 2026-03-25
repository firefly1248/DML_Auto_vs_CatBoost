"""ACIC 2019 (Atlantic Causal Inference Conference) benchmark dataset loader.

Semi-synthetic datasets with binary outcome and binary treatment.
Real-world-like covariates; outcomes generated from known DGPs.

10 test datasets are available with per-unit counterfactuals (EY0_i, EY1_i),
enabling exact PEHE evaluation. Each dataset has ~500 rows and 22-24 features.

Downloaded from the ACIC 2019 challenge Dropbox (no registration required):
  TestDatasets_lowD_Dec28.zip — 10 datasets with _cf.csv counterfactual files

File format:
  testdataset{k}.csv    : Y (binary outcome), A (treatment), V1..Vp (covariates)
  testdataset{k}_cf.csv : ATE (scalar), EY1_i, EY0_i (noiseless PO per unit)

Ground truth ITE:
  tau_i = EY1_i - EY0_i

Reference: ACIC 2019 Data Challenge
  https://sites.google.com/view/acic2019datachallenge/data-challenge
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from loguru import logger

from src.datasets._http import download_file
from src.datasets.base import CausalDataset

DATA_DIR  = Path(__file__).parents[2] / "data" / "acic2019"
ZIP_URL   = "https://www.dropbox.com/s/qaj6fjbzorzmwpp/TestDatasets_lowD_Dec28.zip?dl=1"
ZIP_PATH  = DATA_DIR / "TestDatasets_lowD_Dec28.zip"
SUB_DIR   = "TestDatasets_lowD"   # folder inside the zip

N_REPS = 8    # datasets 1-8 have CF files; 9-10 missing from archive


def _ensure_data() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_file(ZIP_URL, ZIP_PATH, timeout=60)


def _load_rep(rep_idx: int) -> CausalDataset:
    """Load one test dataset (1-indexed on disk, 0-indexed in API)."""
    k = rep_idx + 1
    with zipfile.ZipFile(ZIP_PATH) as z:
        raw_data = z.read(f"{SUB_DIR}/testdataset{k}.csv")
        raw_cf   = z.read(f"{SUB_DIR}/testdataset{k}_cf.csv")

    df = pd.read_csv(io.BytesIO(raw_data))
    cf = pd.read_csv(io.BytesIO(raw_cf))

    feat_cols = [c for c in df.columns if c.startswith("V")]
    X   = df[feat_cols].to_numpy(dtype=np.float32)
    t   = df["A"].to_numpy(dtype=np.float32)
    y   = df["Y"].to_numpy(dtype=np.float32)
    mu1_col = "EY1_i" if "EY1_i" in cf.columns else "EY1"
    mu0_col = "EY0_i" if "EY0_i" in cf.columns else "EY0"
    mu1 = cf[mu1_col].to_numpy(dtype=np.float32)
    mu0 = cf[mu0_col].to_numpy(dtype=np.float32)
    tau = (mu1 - mu0).astype(np.float32)

    # 80/20 train/test split
    rng  = np.random.default_rng(rep_idx)
    idx  = rng.permutation(len(y))
    n_tr = int(0.8 * len(y))
    tr, te = idx[:n_tr], idx[n_tr:]

    return CausalDataset(
        name="acic2019",
        X=X[tr],
        T=t[tr],
        Y=y[tr],
        tau_true=tau[tr],
        mu0_true=mu0[tr],
        mu1_true=mu1[tr],
        X_test=X[te],
        T_test=t[te],
        Y_test=y[te],
        tau_true_test=tau[te],
        binary_treatment=True,
        n_replications=N_REPS,
        replication_id=rep_idx,
    )


def load_acic2019(
    n_reps: int = N_REPS,
    rep_range: tuple[int, int] | None = None,
) -> Iterator[CausalDataset]:
    """Yield CausalDataset for each ACIC 2019 test replication.

    Parameters
    ----------
    n_reps : int
        Number of replications (max 10).
    rep_range : (start, end) or None
        Optional slice of replications (0-indexed) to load.
    """
    _ensure_data()
    start, end = rep_range if rep_range else (0, min(n_reps, N_REPS))
    for i in range(start, end):
        yield _load_rep(i)
