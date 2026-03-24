"""IHDP (Infant Health and Development Program) dataset loader.

Semi-synthetic benchmark: real covariates from Hill (2011), simulated outcomes.
Surfaces A (constant TE=4) and B (heterogeneous TE).
1000 replications available via fredjo.com NPZ files.

Train/test split: fredjo.com provides separate train/test NPZ files.
We preserve this canonical split — models are fit on train, evaluated on test.
"""
from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
from loguru import logger

from src.datasets._http import download_file
from src.datasets.base import CausalDataset

DATA_DIR = Path(__file__).parents[2] / "data" / "ihdp"

URLS = {
    "train_1000": "https://www.fredjo.com/files/ihdp_npci_1-1000.train.npz.zip",
    "test_1000":  "https://www.fredjo.com/files/ihdp_npci_1-1000.test.npz.zip",
    "train_100":  "https://www.fredjo.com/files/ihdp_npci_1-100.train.npz",
    "test_100":   "https://www.fredjo.com/files/ihdp_npci_1-100.test.npz",
}


def _ensure_npz(n_reps: int = 1000) -> tuple[Path, Path]:
    """Download and unzip if needed. Returns (train_npz, test_npz) paths."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if n_reps == 1000:
        train_zip = DATA_DIR / "ihdp_npci_1-1000.train.npz.zip"
        test_zip  = DATA_DIR / "ihdp_npci_1-1000.test.npz.zip"
        train_npz = DATA_DIR / "ihdp_npci_1-1000.train.npz"
        test_npz  = DATA_DIR / "ihdp_npci_1-1000.test.npz"

        download_file(URLS["train_1000"], train_zip, timeout=120)
        download_file(URLS["test_1000"],  test_zip, timeout=120)

        if not train_npz.exists():
            with zipfile.ZipFile(train_zip) as z:
                z.extractall(DATA_DIR)
        if not test_npz.exists():
            with zipfile.ZipFile(test_zip) as z:
                z.extractall(DATA_DIR)
    else:
        train_npz = DATA_DIR / "ihdp_npci_1-100.train.npz"
        test_npz  = DATA_DIR / "ihdp_npci_1-100.test.npz"
        download_file(URLS["train_100"], train_npz, timeout=120)
        download_file(URLS["test_100"],  test_npz, timeout=120)

    return train_npz, test_npz


def _build_dataset(
    X_tr, T_tr, Y_tr, mu0_tr, mu1_tr,
    X_te, T_te, Y_te, mu0_te, mu1_te,
    rep_idx: int, n_reps: int, surface: str,
) -> CausalDataset:
    """Build CausalDataset preserving the canonical train/test split.

    Train data → used for model fitting.
    Test data  → held-out evaluation set (tau_true_test for PEHE).
    """
    tau_tr = (mu1_tr - mu0_tr).astype(np.float32)
    tau_te = (mu1_te - mu0_te).astype(np.float32)

    return CausalDataset(
        name=f"ihdp_{surface}",
        # train split
        X=X_tr.astype(np.float32),
        T=T_tr.astype(np.float32),
        Y=Y_tr.astype(np.float32),
        tau_true=tau_tr,
        mu0_true=mu0_tr.astype(np.float32),
        mu1_true=mu1_tr.astype(np.float32),
        # test split (held-out)
        X_test=X_te.astype(np.float32),
        T_test=T_te.astype(np.float32),
        Y_test=Y_te.astype(np.float32),
        tau_true_test=tau_te,
        binary_treatment=True,
        n_replications=n_reps,
        replication_id=rep_idx,
    )


def load_ihdp(
    surface: str = "B",
    n_reps: int = 1000,
    rep_range: tuple[int, int] | None = None,
) -> Iterator[CausalDataset]:
    """Yield CausalDataset for each replication of IHDP.

    Parameters
    ----------
    surface : 'A' or 'B'
        Surface B = heterogeneous TE (from fredjo.com NPZ).
        Surface A = constant TE≈4 (via EconML DGP with train/test split).
    n_reps : 100 or 1000
    rep_range : optional (start, end) to load a subset of replications.
    """
    if surface == "A":
        yield from _load_ihdp_econml_surface(surface="A", n_reps=n_reps, rep_range=rep_range)
        return

    train_npz, test_npz = _ensure_npz(n_reps)

    tr = np.load(train_npz)
    te = np.load(test_npz)

    # NPZ shape: x=(n_samples, n_features, n_reps), others=(n_samples, n_reps)
    total = tr["x"].shape[2]
    start, end = rep_range if rep_range else (0, total)

    for i in range(start, end):
        yield _build_dataset(
            X_tr=tr["x"][:, :, i],
            T_tr=tr["t"][:, i],
            Y_tr=tr["yf"][:, i],
            mu0_tr=tr["mu0"][:, i],
            mu1_tr=tr["mu1"][:, i],
            X_te=te["x"][:, :, i],
            T_te=te["t"][:, i],
            Y_te=te["yf"][:, i],
            mu0_te=te["mu0"][:, i],
            mu1_te=te["mu1"][:, i],
            rep_idx=i,
            n_reps=total,
            surface=surface,
        )


def _load_ihdp_econml_surface(
    surface: str, n_reps: int, rep_range: tuple[int, int] | None
) -> Iterator[CausalDataset]:
    """IHDP via EconML DGP with an explicit 80/20 train/test split.

    EconML's DGP does not provide a canonical split, so we split deterministically.
    mu0/mu1 are not directly exposed by EconML's ihdp_surface_A/B, so they are
    omitted here (tau_true is still available from the returned true_TE array).
    """
    from econml.data.dgps import ihdp_surface_A, ihdp_surface_B
    from sklearn.model_selection import train_test_split

    fn = ihdp_surface_A if surface == "A" else ihdp_surface_B
    start, end = rep_range if rep_range else (0, n_reps)

    for i in range(start, end):
        Y, T, X, true_TE = fn(random_state=i)
        X, T, Y, true_TE = (
            np.asarray(X, dtype=np.float32),
            np.asarray(T, dtype=np.float32),
            np.asarray(Y, dtype=np.float32),
            np.asarray(true_TE, dtype=np.float32),
        )

        idx_tr, idx_te = train_test_split(
            np.arange(len(Y)), test_size=0.2, random_state=i
        )

        yield CausalDataset(
            name=f"ihdp_{surface}",
            X=X[idx_tr], T=T[idx_tr], Y=Y[idx_tr],
            tau_true=true_TE[idx_tr],
            X_test=X[idx_te], T_test=T[idx_te], Y_test=Y[idx_te],
            tau_true_test=true_TE[idx_te],
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
        )
