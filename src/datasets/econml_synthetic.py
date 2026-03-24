"""EconML built-in synthetic DGPs with train/test splits."""
from __future__ import annotations

from typing import Iterator

import numpy as np
from loguru import logger

from src.datasets._split import train_test_split_arrays
from src.datasets.base import CausalDataset


def load_ihdp_econml(
    surface: str = "B",
    n_reps: int = 1000,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """IHDP via EconML DGP with 80/20 train/test split."""
    try:
        from econml.data.dgps import ihdp_surface_A, ihdp_surface_B
    except ImportError:
        logger.error("econml not installed.")
        return

    fn = ihdp_surface_A if surface == "A" else ihdp_surface_B

    for i in range(n_reps):
        Y, T, X, true_TE = fn(random_state=random_state + i)
        X      = np.asarray(X,       dtype=np.float32)
        T      = np.asarray(T,       dtype=np.float32)
        Y      = np.asarray(Y,       dtype=np.float32)
        tau    = np.asarray(true_TE, dtype=np.float32)

        splits = train_test_split_arrays(
            X, T, Y, tau, test_fraction=test_fraction, random_state=random_state + i
        )
        (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te) = splits

        yield CausalDataset(
            name=f"ihdp_econml_{surface}",
            X=X_tr, T=T_tr, Y=Y_tr, tau_true=tau_tr,
            X_test=X_te, T_test=T_te, Y_test=Y_te, tau_true_test=tau_te,
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
        )


def load_partially_linear(
    n: int = 2000,
    n_features: int = 30,
    n_reps: int = 100,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """Partially linear DGP: CATE(x) = exp(2 * x[:,0]). Continuous treatment.

    Domain-guided X/W split follows EconML's own DML documentation:
        X = x[:,0:1]   — the single effect modifier (tau depends only on x_0)
        W = x[:,1:]    — remaining 29 features: pure confounders that drive
                         T and the baseline g(X) but do not modify the effect

    Reference: EconML "Double Machine Learning Examples.ipynb" — uses
        est.fit(Y, T, X=X_1d, W=W_30d) for an identical partially-linear DGP.
    """
    rng_base = np.random.default_rng(random_state)

    for i in range(n_reps):
        rng = np.random.default_rng(rng_base.integers(1_000_000))
        X   = rng.standard_normal((n, n_features)).astype(np.float32)
        tau = np.exp(2 * X[:, 0]).astype(np.float32)
        T   = (X[:, 0] + X[:, 1] + rng.standard_normal(n)).astype(np.float32)
        g_X = (np.sin(X[:, 0]) + X[:, 1] ** 2).astype(np.float32)
        Y   = (tau * T + g_X + rng.standard_normal(n)).astype(np.float32)

        # X_eff: 1-column effect modifier; W_conf: remaining 29 confounders
        X_eff  = X[:, 0:1]
        W_conf = X[:, 1:]

        splits = train_test_split_arrays(
            X_eff, T, Y, tau, W_conf,
            test_fraction=test_fraction, random_state=random_state + i,
        )
        (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te), (W_tr, W_te) = splits

        yield CausalDataset(
            name="econml_partial_linear",
            X=X_tr, T=T_tr, Y=Y_tr, tau_true=tau_tr,
            X_test=X_te, T_test=T_te, Y_test=Y_te, tau_true_test=tau_te,
            W=W_tr, W_test=W_te,
            binary_treatment=False,
            n_replications=n_reps,
            replication_id=i,
        )


def load_make_heterogeneous(
    n: int = 4000,
    n_features: int = 10,
    n_reps: int = 100,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """EconML make_heterogeneous_data DGP."""
    try:
        from econml.data import make_heterogeneous_data
    except ImportError:
        logger.error("econml.data.make_heterogeneous_data not available.")
        return

    for i in range(n_reps):
        data = make_heterogeneous_data(
            n_samples=n, n_features=n_features, random_state=random_state + i
        )
        X   = np.asarray(data["X"],  dtype=np.float32)
        T   = np.asarray(data["T"],  dtype=np.float32)
        Y   = np.asarray(data["Y"],  dtype=np.float32)
        tau = np.asarray(data["TE"], dtype=np.float32)

        splits = train_test_split_arrays(
            X, T, Y, tau, test_fraction=test_fraction, random_state=random_state + i
        )
        (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te) = splits

        is_binary = bool(np.isin(T, [0.0, 1.0]).all())
        yield CausalDataset(
            name="econml_heterogeneous",
            X=X_tr, T=T_tr, Y=Y_tr, tau_true=tau_tr,
            X_test=X_te, T_test=T_te, Y_test=Y_te, tau_true_test=tau_te,
            binary_treatment=is_binary,
            n_replications=n_reps,
            replication_id=i,
        )
