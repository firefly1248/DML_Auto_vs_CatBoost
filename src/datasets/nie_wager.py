"""Nie & Wager (2021) synthetic benchmark datasets A–D.

Four DGPs from "Quasi-oracle estimation of heterogeneous treatment effects"
with known CATE ground truth. Loaded via causalml.
"""
from __future__ import annotations

from typing import Iterator, Literal

import numpy as np
from loguru import logger

from src.datasets._split import train_test_split_arrays
from src.datasets.base import CausalDataset

Setup = Literal["A", "B", "C", "D"]


def load_nie_wager(
    setup: Setup = "B",
    n: int = 5000,
    n_reps: int = 100,
    random_state: int = 0,
    test_fraction: float = 0.2,
) -> Iterator[CausalDataset]:
    """Yield CausalDataset for Nie & Wager synthetic setups.

    Parameters
    ----------
    setup : 'A', 'B', 'C', or 'D'
    n : number of observations per replication
    n_reps : number of replications
    random_state : base seed
    test_fraction : held-out fraction for evaluation
    """
    try:
        from causalml.dataset import synthetic_data
    except ImportError:
        logger.error("causalml not installed. Run: uv add causalml")
        return

    mode_map = {"A": 1, "B": 2, "C": 3, "D": 4}
    mode = mode_map[setup]

    for i in range(n_reps):
        seed = random_state + i
        # causalml's synthetic_data has no seed parameter — use a local
        # Generator to set state without mutating the global numpy RNG.
        rng = np.random.default_rng(seed)
        with _temp_seed(rng.integers(2**31)):
            y, X, treatment, tau, b, e = synthetic_data(mode=mode, n=n, p=10, sigma=1.0)

        X         = X.astype(np.float32)
        treatment = treatment.astype(np.float32)
        y         = y.astype(np.float32)
        tau       = tau.astype(np.float32)
        e         = e.astype(np.float32)

        splits = train_test_split_arrays(
            X, treatment, y, tau, e,
            test_fraction=test_fraction,
            random_state=seed,
        )
        (X_tr, X_te), (T_tr, T_te), (Y_tr, Y_te), (tau_tr, tau_te), (e_tr, _) = splits

        yield CausalDataset(
            name=f"nie_wager_{setup}",
            X=X_tr, T=T_tr, Y=Y_tr,
            tau_true=tau_tr,
            propensity=e_tr,
            X_test=X_te, T_test=T_te, Y_test=Y_te,
            tau_true_test=tau_te,
            binary_treatment=True,
            n_replications=n_reps,
            replication_id=i,
        )


class _temp_seed:
    """Context manager: temporarily set np.random legacy seed, then restore."""

    def __init__(self, seed: int):
        self._seed = int(seed)

    def __enter__(self):
        self._state = np.random.get_state()
        np.random.seed(self._seed)

    def __exit__(self, *_):
        np.random.set_state(self._state)


def load_all_nie_wager_setups(
    n: int = 5000,
    n_reps: int = 100,
    random_state: int = 0,
) -> dict[str, Iterator[CausalDataset]]:
    return {
        setup: load_nie_wager(setup=setup, n=n, n_reps=n_reps, random_state=random_state)
        for setup in ["A", "B", "C", "D"]
    }
