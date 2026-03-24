"""Shared fixtures for all tests."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from src.datasets._split import train_test_split_arrays
from src.datasets.base import CausalDataset


def _make_split(X, T, Y, tau, y0=None, y1=None, prop=None, test_frac=0.2, seed=0):
    """Helper to create a dataset with an explicit train/test split."""
    splits = train_test_split_arrays(X, T, Y, tau, y0, y1, prop,
                                     test_fraction=test_frac, random_state=seed)
    (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te), \
    (y0_tr, y0_te), (y1_tr, y1_te), (prop_tr, prop_te) = splits

    return CausalDataset(
        name="test_binary",
        X=X_tr, T=T_tr, Y=Y_tr,
        tau_true=tau_tr,
        mu0_true=y0_tr, mu1_true=y1_tr,
        propensity=prop_tr,
        X_test=X_te, T_test=T_te, Y_test=Y_te,
        tau_true_test=tau_te,
        binary_treatment=True,
    )


@pytest.fixture(scope="session")
def small_binary_dataset() -> CausalDataset:
    """Tiny binary-treatment dataset with known true ITE and train/test split."""
    rng = np.random.default_rng(0)
    n, p = 300, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    tau = (X[:, 0] + 0.5 * X[:, 1]).astype(np.float32)
    propensity = (1 / (1 + np.exp(-X[:, 0]))).astype(np.float32)
    T = rng.binomial(1, propensity).astype(np.float32)
    Y0 = rng.standard_normal(n).astype(np.float32)
    Y1 = (Y0 + tau).astype(np.float32)
    Y = T * Y1 + (1 - T) * Y0
    return _make_split(X, T, Y, tau, Y0, Y1, propensity)


@pytest.fixture(scope="session")
def small_continuous_dataset() -> CausalDataset:
    """Tiny continuous-treatment dataset with known true CATE and train/test split."""
    rng = np.random.default_rng(1)
    n, p = 300, 5
    X = rng.standard_normal((n, p)).astype(np.float32)
    tau = np.exp(X[:, 0]).astype(np.float32)
    T = (X[:, 0] + rng.standard_normal(n)).astype(np.float32)
    Y = (tau * T + np.sin(X[:, 1]) + rng.standard_normal(n)).astype(np.float32)

    (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te) = \
        train_test_split_arrays(X, T, Y, tau, test_fraction=0.2, random_state=1)
    return CausalDataset(
        name="test_continuous",
        X=X_tr, T=T_tr, Y=Y_tr, tau_true=tau_tr,
        X_test=X_te, T_test=T_te, Y_test=Y_te, tau_true_test=tau_te,
        binary_treatment=False,
    )


@pytest.fixture(scope="session")
def no_ite_dataset() -> CausalDataset:
    """Dataset without per-unit ITE — only ATE known, with train/test split."""
    rng = np.random.default_rng(2)
    n = 300
    X = rng.standard_normal((n, 4)).astype(np.float32)
    T = rng.binomial(1, 0.5, n).astype(np.float32)
    Y = (5.0 * T + X[:, 0] + rng.standard_normal(n)).astype(np.float32)
    (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te) = \
        train_test_split_arrays(X, T, Y, test_fraction=0.2, random_state=2)
    return CausalDataset(
        name="test_no_ite",
        X=X_tr, T=T_tr, Y=Y_tr,
        tau_true=None, ate_true=5.0,
        X_test=X_te, T_test=T_te, Y_test=Y_te,
        tau_true_test=None,
        binary_treatment=True,
    )
