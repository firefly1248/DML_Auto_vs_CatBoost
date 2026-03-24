"""Jobs (LaLonde / CFRNet version) dataset loader.

Semi-synthetic: LaLonde NSW experimental data combined with PSID observational
controls. Counterfactual outcomes partially observed via policy indicator.
Source: Shalit et al. (2017) CFRNet benchmark, hosted at fredjo.com.

Note on ground truth:
  - Per-unit ITE is NOT available in this dataset.
  - The policy indicator `e` (1 = RCT unit, 0 = observational) is stored in
    metadata["policy_indicator"] — NOT in the propensity field.
  - ATE can be estimated from the RCT subsample post-hoc.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
from loguru import logger

from src.datasets._http import download_file
from src.datasets.base import CausalDataset

DATA_DIR = Path(__file__).parents[2] / "data" / "jobs"

URLS = {
    "train": "https://www.fredjo.com/files/jobs_DW_bin.new.10.train.npz",
    "test":  "https://www.fredjo.com/files/jobs_DW_bin.new.10.test.npz",
}


def load_jobs(rep_range: tuple[int, int] | None = None) -> Iterator[CausalDataset]:
    """Load the Jobs (CFRNet) dataset.

    The NPZ contains 10 train/test splits. Each split yields one CausalDataset.
    The canonical fredjo.com split is preserved: train → fit, test → evaluate.

    metadata["policy_indicator"] holds the `e` array:
        e=1: unit from the NSW RCT (treated or control from experiment)
        e=0: unit from PSID (observational control only)
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_path = DATA_DIR / "jobs_train.npz"
    test_path  = DATA_DIR / "jobs_test.npz"

    download_file(URLS["train"], train_path)
    download_file(URLS["test"],  test_path)

    tr = np.load(train_path, allow_pickle=True)
    te = np.load(test_path,  allow_pickle=True)

    # Shape: (n, p, n_reps) for multi-split NPZ, (n, p) for single-split
    if tr["x"].ndim == 3:
        n_reps = tr["x"].shape[2]
    elif "t" in tr and tr["t"].ndim == 2:
        # 2D NPZ where splits are stacked: (n, n_reps)
        n_reps = tr["t"].shape[1]
    else:
        n_reps = 1
    start, end = rep_range if rep_range else (0, n_reps)

    for i in range(start, end):
        if tr["x"].ndim == 3:
            X_tr = tr["x"][:, :, i].astype(np.float32)
            T_tr = tr["t"][:, i].flatten().astype(np.float32)
            Y_tr = tr["yf"][:, i].flatten().astype(np.float32)
            e_tr = tr["e"][:, i].flatten().astype(np.float32) if "e" in tr else None

            X_te = te["x"][:, :, i].astype(np.float32)
            T_te = te["t"][:, i].flatten().astype(np.float32)
            Y_te = te["yf"][:, i].flatten().astype(np.float32)
            e_te = te["e"][:, i].flatten().astype(np.float32) if "e" in te else None
        else:
            X_tr = tr["x"].astype(np.float32)
            T_tr = tr["t"].flatten().astype(np.float32)
            Y_tr = tr["yf"].flatten().astype(np.float32)
            e_tr = tr["e"].flatten().astype(np.float32) if "e" in tr else None
            X_te = te["x"].astype(np.float32)
            T_te = te["t"].flatten().astype(np.float32)
            Y_te = te["yf"].flatten().astype(np.float32)
            e_te = te["e"].flatten().astype(np.float32) if "e" in te else None

        # Combine policy indicators for metadata (not propensity!)
        policy_ind = None
        if e_tr is not None and e_te is not None:
            policy_ind = {
                "train": e_tr,
                "test":  e_te,
            }

        yield CausalDataset(
            name="jobs",
            X=X_tr, T=T_tr, Y=Y_tr,
            tau_true=None,       # no per-unit ITE available
            propensity=None,     # true propensity unknown
            X_test=X_te, T_test=T_te, Y_test=Y_te,
            tau_true_test=None,
            ate_true=None,
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
            metadata={"policy_indicator": policy_ind} if policy_ind else {},
        )
