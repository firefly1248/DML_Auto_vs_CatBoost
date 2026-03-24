"""DoWhy-style synthetic dataset generators (custom SCMs, NumPy 2.x compatible)."""
from __future__ import annotations

from typing import Iterator

import numpy as np
from loguru import logger

from src.datasets._split import train_test_split_arrays
from src.datasets.base import CausalDataset


def load_dowhy_linear(
    beta: float = 10.0,
    n: int = 5000,
    n_common_causes: int = 8,
    n_reps: int = 100,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """Linear SCM with known homogeneous ATE = beta.

    DGP:
        W ~ N(0, I_p)
        T = sigmoid(W @ alpha + eps_t) > 0.5   (binary, confounded)
        Y = beta * T + W @ gamma + eps_y
    True ATE = beta by linearity.
    """
    rng_base = np.random.default_rng(random_state)
    p = n_common_causes

    for i in range(n_reps):
        rng = np.random.default_rng(rng_base.integers(1_000_000))
        W     = rng.standard_normal((n, p)).astype(np.float32)
        alpha = rng.standard_normal(p).astype(np.float32)
        gamma = rng.standard_normal(p).astype(np.float32) * 0.5

        logit_T    = W @ alpha + 0.1 * rng.standard_normal(n)
        propensity = (1 / (1 + np.exp(-logit_T))).astype(np.float32)
        T          = (propensity > 0.5).astype(np.float32)
        Y          = (beta * T + W @ gamma + rng.standard_normal(n)).astype(np.float32)

        splits = train_test_split_arrays(
            W, T, Y, propensity, test_fraction=test_fraction, random_state=random_state + i
        )
        (W_tr, W_te), (T_tr, T_te), (Y_tr, Y_te), (prop_tr, _) = splits

        yield CausalDataset(
            name="dowhy_linear",
            X=W_tr, T=T_tr, Y=Y_tr,
            tau_true=None,
            propensity=prop_tr,
            X_test=W_te, T_test=T_te, Y_test=Y_te,
            tau_true_test=None,
            ate_true=float(beta),
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
        )


def load_dowhy_nonlinear(
    n: int = 5000,
    n_common_causes: int = 8,
    n_reps: int = 100,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """Nonlinear SCM with heterogeneous CATE (ITE ground truth known).

    DGP:
        X ~ N(0, I_p)
        P(T=1|X) = sigmoid(X[:,0] + 0.5*X[:,1])
        tau(X) = 1 + X[:,0]^2 + |X[:,2]|
        Y = tau(X)*T + sin(X[:,0]) + X[:,1] - X[:,3]^2 + 0.5*eps
    """
    rng_base = np.random.default_rng(random_state)

    for i in range(n_reps):
        rng = np.random.default_rng(rng_base.integers(1_000_000))
        p   = n_common_causes
        X   = rng.standard_normal((n, p)).astype(np.float32)

        logit     = X[:, 0] + 0.5 * X[:, 1]
        propensity = (1 / (1 + np.exp(-logit))).astype(np.float32)
        T          = rng.binomial(1, propensity).astype(np.float32)
        tau        = (1 + X[:, 0] ** 2 + np.abs(X[:, 2])).astype(np.float32)
        g_X        = (np.sin(X[:, 0]) + X[:, 1] - X[:, 3] ** 2).astype(np.float32)
        Y          = (tau * T + g_X + 0.5 * rng.standard_normal(n)).astype(np.float32)

        splits = train_test_split_arrays(
            X, T, Y, tau, propensity,
            test_fraction=test_fraction, random_state=random_state + i
        )
        (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te), (prop_tr, _) = splits

        yield CausalDataset(
            name="dowhy_nonlinear",
            X=X_tr, T=T_tr, Y=Y_tr,
            tau_true=tau_tr, propensity=prop_tr,
            X_test=X_te, T_test=T_te, Y_test=Y_te,
            tau_true_test=tau_te,
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
        )
