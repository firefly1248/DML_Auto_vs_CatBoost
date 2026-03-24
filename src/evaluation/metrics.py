"""Evaluation metrics for causal inference estimators.

All metrics operate on the **test** split — predictions made on held-out data.
"""
from __future__ import annotations

import numpy as np


def pehe(tau_pred: np.ndarray, tau_true: np.ndarray) -> float:
    """sqrt(E[(tau_pred - tau_true)^2]). Lower is better."""
    return float(np.sqrt(np.mean((tau_pred - tau_true) ** 2)))


def ate_bias(tau_pred: np.ndarray, ate_true: float) -> float:
    """|E[tau_pred] - ATE_true|. Lower is better."""
    return float(abs(np.mean(tau_pred) - ate_true))


def ate_relative_bias(tau_pred: np.ndarray, ate_true: float) -> float:
    """|E[tau_pred] - ATE_true| / |ATE_true|. Lower is better."""
    if abs(ate_true) < 1e-10:
        return float("inf")
    return float(abs(np.mean(tau_pred) - ate_true) / abs(ate_true))


def cate_r2(tau_pred: np.ndarray, tau_true: np.ndarray) -> float:
    """R² of predicted CATE vs true CATE. Higher is better. Range: (-inf, 1]."""
    ss_res = np.sum((tau_true - tau_pred) ** 2)
    ss_tot = np.sum((tau_true - np.mean(tau_true)) ** 2)
    if ss_tot < 1e-12:
        return float("nan")
    return float(1 - ss_res / ss_tot)


def policy_risk(
    tau_pred: np.ndarray,
    tau_true: np.ndarray,
    binary_treatment: bool = True,
) -> float:
    """Fraction of units where the recommended binary policy is wrong.

    Only meaningful for binary treatment (treat if tau > 0).
    Units where tau_true == 0 are excluded (optimal policy is indifferent).

    Returns NaN if binary_treatment is False or if all units have tau_true == 0.
    """
    if not binary_treatment:
        return float("nan")

    # Exclude units where true effect is exactly zero (indifferent)
    mask = tau_true != 0.0
    if mask.sum() == 0:
        return float("nan")

    correct = (np.sign(tau_pred[mask]) == np.sign(tau_true[mask])).mean()
    return float(1 - correct)


# Derived metric names, kept in sync with compute_all_metrics output
METRIC_KEYS = ["pehe", "cate_r2", "policy_risk", "ate_pred", "ate_bias", "ate_rel_bias"]


def compute_all_metrics(
    tau_pred: np.ndarray,
    tau_true: np.ndarray | None,
    ate_true: float | None,
    binary_treatment: bool = True,
) -> dict[str, float]:
    """Compute all available metrics from held-out test predictions.

    Parameters
    ----------
    tau_pred : predicted CATE on test set
    tau_true : ground-truth ITE on test set (None if unavailable)
    ate_true : true ATE (inferred from tau_true if None)
    binary_treatment : passed to policy_risk to guard continuous treatment

    Returns a dict with exactly the keys in METRIC_KEYS.
    """
    results: dict[str, float] = {}

    if tau_true is not None:
        results["pehe"]        = pehe(tau_pred, tau_true)
        results["cate_r2"]     = cate_r2(tau_pred, tau_true)
        results["policy_risk"] = policy_risk(tau_pred, tau_true, binary_treatment)
        if ate_true is None:
            ate_true = float(np.mean(tau_true))
    else:
        results["pehe"]        = float("nan")
        results["cate_r2"]     = float("nan")
        results["policy_risk"] = float("nan")

    results["ate_pred"] = float(np.mean(tau_pred))

    if ate_true is not None:
        results["ate_bias"]     = ate_bias(tau_pred, ate_true)
        results["ate_rel_bias"] = ate_relative_bias(tau_pred, ate_true)
    else:
        results["ate_bias"]     = float("nan")
        results["ate_rel_bias"] = float("nan")

    assert set(results.keys()) == set(METRIC_KEYS), \
        f"Metric key mismatch: {set(results.keys())} != {set(METRIC_KEYS)}"

    return results
