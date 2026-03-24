"""Unified interface for causal inference datasets."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class CausalDataset:
    """Unified container for causal inference datasets.

    Train/test split
    ----------------
    X, T, Y (and optional tau_true/mu0/mu1/propensity) are the **training** split.
    X_test, T_test, Y_test (and tau_true_test) are the **held-out test** split.

    If X_test is None, run_comparison will create an 80/20 split automatically.
    Loaders that have a canonical split (e.g. IHDP) populate both halves.

    Attributes
    ----------
    name : str
        Dataset identifier (e.g. 'ihdp_B', 'twins', 'nie_wager_A').
    X : np.ndarray, shape (n_train, p)
        Training covariates.
    T : np.ndarray, shape (n_train,)
        Training treatment (binary 0/1 or continuous).
    Y : np.ndarray, shape (n_train,)
        Training observed outcome.
    tau_true : np.ndarray or None, shape (n_train,)
        Ground-truth ITE on training set. None for observational datasets.
    mu0_true : np.ndarray or None, shape (n_train,)
        E[Y(0)|X] on training set.
    mu1_true : np.ndarray or None, shape (n_train,)
        E[Y(1)|X] on training set.
    propensity : np.ndarray or None, shape (n_train,)
        True P(T=1|X) on training set.
    X_test : np.ndarray or None, shape (n_test, p)
        Test covariates. If None, split is made automatically in runner.
    T_test : np.ndarray or None, shape (n_test,)
    Y_test : np.ndarray or None, shape (n_test,)
    tau_true_test : np.ndarray or None, shape (n_test,)
        Ground-truth ITE on test set (used for evaluation).
    W : np.ndarray or None, shape (n_train, q)
        Domain-guided pure confounders (training). When set, passed as W= to
        CausalForestDML.fit() so only X is used for forest splits. None for
        all datasets where reference implementations do not split X and W.
    W_test : np.ndarray or None, shape (n_test, q)
        Domain-guided pure confounders (test). Unused at evaluation time
        (CausalForestDML.effect() only takes X), kept for symmetry.
    ate_true : float or None
        True ATE. Auto-computed as mean(tau_true_test) if available,
        else mean(tau_true), else None.
    binary_treatment : bool
        Whether treatment is binary (True) or continuous (False).
    n_replications : int
        Total number of replications (for reporting).
    replication_id : int
        Index of this replication (0-based).
    metadata : dict
        Arbitrary extra information (e.g. policy indicator for Jobs).
    """

    name: str
    X: np.ndarray
    T: np.ndarray
    Y: np.ndarray
    tau_true: Optional[np.ndarray] = None
    mu0_true: Optional[np.ndarray] = None
    mu1_true: Optional[np.ndarray] = None
    propensity: Optional[np.ndarray] = None
    # ── held-out test split ──────────────────────────────────────────────────
    X_test: Optional[np.ndarray] = None
    T_test: Optional[np.ndarray] = None
    Y_test: Optional[np.ndarray] = None
    tau_true_test: Optional[np.ndarray] = None
    # ── domain-guided confounders (W) ────────────────────────────────────────
    # When set, W is passed to CausalForestDML.fit(Y, T, X=X, W=W).
    # X = effect modifiers (forest splits on these).
    # W = pure confounders (first-stage residualisation only, not forest).
    # None = all features in X (default; correct for most datasets).
    W: Optional[np.ndarray] = None
    W_test: Optional[np.ndarray] = None
    # ── labels ──────────────────────────────────────────────────────────────
    ate_true: Optional[float] = None
    binary_treatment: bool = True
    n_replications: int = 1
    replication_id: int = 0
    metadata: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        # ATE: prefer test split ground truth, then train, then None
        if self.ate_true is None:
            if self.tau_true_test is not None:
                self.ate_true = float(np.mean(self.tau_true_test))
            elif self.tau_true is not None:
                self.ate_true = float(np.mean(self.tau_true))

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def p(self) -> int:
        return self.X.shape[1]

    @property
    def has_ite(self) -> bool:
        """True if any ITE ground truth is available (train or test)."""
        return self.tau_true is not None or self.tau_true_test is not None

    @property
    def has_test_split(self) -> bool:
        return self.X_test is not None

    def __repr__(self) -> str:
        gt = "ITE+ATE" if self.has_ite else ("ATE" if self.ate_true else "none")
        split_info = f", test_n={self.X_test.shape[0]}" if self.has_test_split else ""
        return (
            f"CausalDataset(name={self.name!r}, train_n={self.n}, p={self.p}, "
            f"ground_truth={gt}{split_info}, rep={self.replication_id}/{self.n_replications})"
        )
