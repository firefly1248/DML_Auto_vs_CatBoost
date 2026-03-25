"""News dataset loader (Johansson et al. 2016 — CFRNet benchmark).

Semi-synthetic dataset based on the Media Frame Corpus.
Real TF-IDF word counts from 2,858 news articles (sparse, k=3,477 features).
Treatment = which of two news sources a user reads (binary).
Outcomes generated from the topic distribution — mu0/mu1 (noiseless PO) provided.

50 replications, n=5,000 samples each.
Downloaded from fredjo.com as a ZIP archive.

File format (inside zip → csv/ subdirectory):
  topic_doc_mean_n5000_k3477_seed_{1..50}.csv.x   — sparse feature matrix
  topic_doc_mean_n5000_k3477_seed_{1..50}.csv.y   — outcomes

.x format (sparse, 1-indexed):
  Row 1:  n_rows, n_cols, 0      (header)
  Rows 2+: i, j, v              (row i, col j, value v)

.y format (5 columns, no header):
  treatment, y_factual, y_counterfactual, mu0, mu1

Ground truth ITE:
  tau_i = mu1_i - mu0_i         (noiseless potential outcomes)

Reference: Johansson et al. (2016) "Learning Representations for Counterfactual Inference"
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import scipy.sparse as sp
from loguru import logger
from sklearn.decomposition import TruncatedSVD

from src.datasets._http import download_file
from src.datasets.base import CausalDataset

DATA_DIR = Path(__file__).parents[2] / "data" / "news"
ZIP_URL  = "https://www.fredjo.com/files/NEWS_csv.zip"
ZIP_PATH = DATA_DIR / "NEWS_csv.zip"
CSV_DIR  = DATA_DIR / "csv"

N_REPS   = 50
_PREFIX  = "topic_doc_mean_n5000_k3477_seed_"


def _ensure_data() -> None:
    """Download and unzip the News CSV archive if not already present."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    download_file(ZIP_URL, ZIP_PATH, timeout=120)
    if not CSV_DIR.exists() or not any(CSV_DIR.glob(f"{_PREFIX}*.csv.y")):
        logger.info(f"Extracting {ZIP_PATH} -> {DATA_DIR}")
        with zipfile.ZipFile(ZIP_PATH) as z:
            z.extractall(DATA_DIR)


N_COMPONENTS = 50   # LSA topic dimensions — matches CFRNet / CEVAE paper convention


def _load_x_sparse(path: Path) -> sp.csr_matrix:
    """Parse sparse .x file into a scipy CSR matrix (keeps memory low)."""
    with open(path) as f:
        n, d, _ = map(int, f.readline().split(","))
        rows, cols, vals = [], [], []
        for line in f:
            i, j, v = line.strip().split(",")
            rows.append(int(i) - 1)   # 1-indexed → 0-indexed
            cols.append(int(j) - 1)
            vals.append(float(v))
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, d), dtype=np.float32)


def _load_rep(seed: int) -> CausalDataset:
    """Load one replication by seed (1-indexed on disk, 0-indexed in API: seed = rep_idx+1).

    Features are reduced from 3,477 TF-IDF dimensions to N_COMPONENTS=50 via
    TruncatedSVD (LSA), fitted on the training split only to avoid leakage.
    This matches the topic-model pre-processing used in CFRNet / CEVAE benchmarks.
    """
    x_path = CSV_DIR / f"{_PREFIX}{seed}.csv.x"
    y_path = CSV_DIR / f"{_PREFIX}{seed}.csv.y"

    X_sparse = _load_x_sparse(x_path)
    raw = np.loadtxt(y_path, delimiter=",")   # (n, 5)
    t   = raw[:, 0].astype(np.float32)
    y   = raw[:, 1].astype(np.float32)
    mu0 = raw[:, 3].astype(np.float32)
    mu1 = raw[:, 4].astype(np.float32)
    tau = (mu1 - mu0).astype(np.float32)

    # 80/20 train/test split
    rng  = np.random.default_rng(seed)
    idx  = rng.permutation(len(y))
    n_tr = int(0.8 * len(y))
    tr, te = idx[:n_tr], idx[n_tr:]

    # Dimensionality reduction: fit SVD on train, transform both splits
    svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=seed)
    X_tr = svd.fit_transform(X_sparse[tr]).astype(np.float32)
    X_te = svd.transform(X_sparse[te]).astype(np.float32)

    return CausalDataset(
        name="news",
        X=X_tr,
        T=t[tr],
        Y=y[tr],
        tau_true=tau[tr],
        mu0_true=mu0[tr],
        mu1_true=mu1[tr],
        X_test=X_te,
        T_test=t[te],
        Y_test=y[te],
        tau_true_test=tau[te],
        binary_treatment=True,
        n_replications=N_REPS,
        replication_id=seed - 1,
    )


def load_news(
    n_reps: int = N_REPS,
    rep_range: tuple[int, int] | None = None,
) -> Iterator[CausalDataset]:
    """Yield CausalDataset for each News replication.

    Parameters
    ----------
    n_reps : int
        Number of replications to load (max 50).
    rep_range : (start, end) or None
        Optional slice of replications (0-indexed) to load.
    """
    _ensure_data()
    start, end = rep_range if rep_range else (0, min(n_reps, N_REPS))
    for i in range(start, end):
        yield _load_rep(seed=i + 1)   # seeds are 1-indexed on disk
