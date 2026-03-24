"""Formal interface for causal model wrappers.

All model implementations must satisfy the CausalModel Protocol so that
run_comparison.py can call them uniformly without isinstance checks.
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class CausalModel(Protocol):
    """Duck-type interface for DML-style causal effect estimators."""

    @property
    def name(self) -> str:
        """Unique identifier stored in the results CSV."""
        ...

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        W: np.ndarray | None = None,
    ) -> "CausalModel":
        """Fit the model on training data.

        Parameters
        ----------
        X : (n, p)  effect-modifier covariates (used in forest splits)
        T : (n,)    treatment indicator (binary or continuous)
        Y : (n,)    observed outcome
        W : (n, q) or None
            Pure confounders for first-stage residualisation only (not forest).
            None = all features are in X (standard for most datasets).
            Set by loaders that have domain-guided X/W splits (e.g. econml_partial_linear).
        """
        ...

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        """Return per-unit CATE estimates, shape (n,)."""
        ...

    def predict_ate(self, X: np.ndarray) -> float:
        """Return ATE estimate (mean of CATE over X)."""
        ...
