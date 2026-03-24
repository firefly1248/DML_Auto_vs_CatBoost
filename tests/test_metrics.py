"""Tests for evaluation metrics."""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    METRIC_KEYS,
    ate_bias,
    ate_relative_bias,
    cate_r2,
    compute_all_metrics,
    pehe,
    policy_risk,
)


class TestPEHE:
    def test_perfect_prediction(self):
        tau = np.array([1.0, 2.0, 3.0])
        assert pehe(tau, tau) == pytest.approx(0.0)

    def test_constant_error(self):
        assert pehe(np.ones(100), np.zeros(100)) == pytest.approx(1.0)

    def test_symmetry(self):
        rng = np.random.default_rng(42)
        a, b = rng.standard_normal(50), rng.standard_normal(50)
        assert pehe(a, b) == pytest.approx(pehe(b, a))

    def test_non_negative(self):
        rng = np.random.default_rng(0)
        assert pehe(rng.standard_normal(200), rng.standard_normal(200)) >= 0.0

    def test_known_value(self):
        # MSE = ((0-2)^2 + (1-3)^2 + (2-4)^2)/3 = 4 → PEHE = 2.0
        assert pehe(np.array([0., 1., 2.]), np.array([2., 3., 4.])) == pytest.approx(2.0)


class TestATEBias:
    def test_perfect(self):
        assert ate_bias(np.ones(3), 1.0) == pytest.approx(0.0)

    def test_positive_bias(self):
        assert ate_bias(np.full(2, 3.0), 1.0) == pytest.approx(2.0)

    def test_absolute_value(self):
        assert ate_bias(np.full(2, -1.0), 1.0) == pytest.approx(2.0)

    def test_zero_ate_relative_bias(self):
        assert ate_relative_bias(np.ones(10), 0.0) == float("inf")

    def test_relative_bias_known(self):
        assert ate_relative_bias(np.full(2, 1.5), 1.0) == pytest.approx(0.5)


class TestCATER2:
    def test_perfect_r2(self):
        tau = np.array([1., 2., 3., 4.])
        assert cate_r2(tau, tau) == pytest.approx(1.0)

    def test_null_model_r2(self):
        tau_true = np.array([1., 2., 3., 4.])
        assert cate_r2(np.full(4, np.mean(tau_true)), tau_true) == pytest.approx(0.0, abs=1e-6)

    def test_constant_true_cate_returns_nan(self):
        assert np.isnan(cate_r2(np.full(10, 2.0), np.ones(10)))

    def test_range(self):
        rng = np.random.default_rng(5)
        tau_true = rng.standard_normal(100)
        tau_pred = tau_true + 0.5 * rng.standard_normal(100)
        assert cate_r2(tau_pred, tau_true) <= 1.0


class TestPolicyRisk:
    def test_zero_risk(self):
        tau_true = np.array([1., -1., 2.])
        tau_pred = np.array([0.5, -0.5, 1.0])
        assert policy_risk(tau_pred, tau_true) == pytest.approx(0.0)

    def test_max_risk(self):
        assert policy_risk(np.full(3, -1.0), np.ones(3)) == pytest.approx(1.0)

    def test_half_risk(self):
        tau_true = np.array([1., 1., -1., -1.])
        tau_pred = np.array([1., -1., 1., -1.])
        assert policy_risk(tau_pred, tau_true) == pytest.approx(0.5)

    def test_range(self):
        rng = np.random.default_rng(7)
        tau_true = rng.standard_normal(500)
        tau_pred = rng.standard_normal(500)
        risk = policy_risk(tau_pred, tau_true)
        assert 0.0 <= risk <= 1.0

    def test_excludes_zero_true_effects(self):
        # Units with tau_true == 0 should be excluded
        tau_true = np.array([1., 0., -1.])
        tau_pred = np.array([-1., -1., 1.])  # wrong for non-zero units
        # Only units 0 and 2 count → both wrong → risk = 1.0
        assert policy_risk(tau_pred, tau_true) == pytest.approx(1.0)

    def test_all_zeros_returns_nan(self):
        assert np.isnan(policy_risk(np.ones(5), np.zeros(5)))

    def test_returns_nan_for_continuous_treatment(self):
        assert np.isnan(policy_risk(np.ones(5), np.ones(5), binary_treatment=False))


class TestComputeAllMetrics:
    def test_returns_all_required_keys(self):
        rng = np.random.default_rng(0)
        tau_true = rng.standard_normal(100)
        tau_pred = tau_true + 0.1 * rng.standard_normal(100)
        result = compute_all_metrics(tau_pred, tau_true, float(tau_true.mean()))
        assert set(result.keys()) == set(METRIC_KEYS)

    def test_with_full_ground_truth(self):
        rng = np.random.default_rng(99)
        tau_true = rng.standard_normal(100)
        tau_pred = tau_true + 0.1 * rng.standard_normal(100)
        result = compute_all_metrics(tau_pred, tau_true, float(tau_true.mean()))
        assert result["pehe"] >= 0
        assert result["cate_r2"] <= 1.0

    def test_without_ite_ground_truth(self):
        tau_pred = np.random.default_rng(0).standard_normal(100)
        result = compute_all_metrics(tau_pred, tau_true=None, ate_true=1.0)
        assert np.isnan(result["pehe"])
        assert np.isnan(result["cate_r2"])
        assert np.isnan(result["policy_risk"])
        assert not np.isnan(result["ate_bias"])

    def test_without_any_ground_truth(self):
        tau_pred = np.random.default_rng(0).standard_normal(100)
        result = compute_all_metrics(tau_pred, tau_true=None, ate_true=None)
        assert np.isnan(result["ate_bias"])
        assert np.isnan(result["ate_rel_bias"])
        assert not np.isnan(result["ate_pred"])

    def test_ate_inferred_from_tau_true(self):
        tau_true = np.array([2., 4.])  # mean = 3.0
        tau_pred = np.array([3., 3.])
        result = compute_all_metrics(tau_pred, tau_true, ate_true=None)
        assert result["ate_bias"] == pytest.approx(0.0)

    def test_continuous_treatment_policy_risk_nan(self):
        rng = np.random.default_rng(0)
        tau_true = rng.standard_normal(50)
        tau_pred = rng.standard_normal(50)
        result = compute_all_metrics(tau_pred, tau_true, None, binary_treatment=False)
        assert np.isnan(result["policy_risk"])
