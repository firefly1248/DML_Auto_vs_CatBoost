"""Tests for DML model wrappers."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.base import CausalDataset
from src.models.dml_models import AutoDML, CatBoostDML, TunedCatBoostDML


def _fit_predict(model, ds: CausalDataset) -> np.ndarray:
    """Fit on train, predict on test."""
    model.fit(ds.X, ds.T, ds.Y)
    tau_pred = model.predict_cate(ds.X_test)
    assert tau_pred.shape == (ds.X_test.shape[0],)
    assert tau_pred.dtype in (np.float32, np.float64)
    return tau_pred


class TestAutoDML:
    def test_name(self):
        assert AutoDML().name == "auto_dml"

    def test_no_binary_treatment_param(self):
        """AutoDML must not accept binary_treatment — prevents confusion."""
        import inspect
        assert "binary_treatment" not in inspect.signature(AutoDML.__init__).parameters

    def test_fit_predict_binary(self, small_binary_dataset):
        tau_pred = _fit_predict(AutoDML(n_estimators=200, random_state=0), small_binary_dataset)
        assert np.isfinite(tau_pred).all()

    def test_predict_ate_equals_cate_mean(self, small_binary_dataset):
        ds = small_binary_dataset
        m = AutoDML(n_estimators=200, random_state=0)
        m.fit(ds.X, ds.T, ds.Y)
        assert m.predict_ate(ds.X_test) == pytest.approx(
            float(np.mean(m.predict_cate(ds.X_test))), rel=1e-5
        )

    def test_fit_returns_self(self, small_binary_dataset):
        m = AutoDML(n_estimators=100, random_state=0)
        assert m.fit(small_binary_dataset.X, small_binary_dataset.T, small_binary_dataset.Y) is m

    def test_model_none_before_fit(self):
        assert AutoDML()._model is None

    def test_model_set_after_fit(self, small_binary_dataset):
        m = AutoDML(n_estimators=100, random_state=0)
        m.fit(small_binary_dataset.X, small_binary_dataset.T, small_binary_dataset.Y)
        assert m._model is not None


class TestCatBoostDML:
    def test_name(self):
        assert CatBoostDML().name == "catboost_dml"

    def test_no_binary_treatment_param(self):
        """CatBoostDML must not have binary_treatment parameter after fix."""
        import inspect
        assert "binary_treatment" not in inspect.signature(CatBoostDML.__init__).parameters

    def test_fit_predict_binary(self, small_binary_dataset):
        tau_pred = _fit_predict(
            CatBoostDML(n_estimators=200, random_state=0, cb_iterations=100),
            small_binary_dataset,
        )
        assert np.isfinite(tau_pred).all()

    def test_fit_predict_continuous(self, small_continuous_dataset):
        tau_pred = _fit_predict(
            CatBoostDML(n_estimators=200, random_state=0, cb_iterations=100),
            small_continuous_dataset,
        )
        assert np.isfinite(tau_pred).all()

    def test_fit_returns_self(self, small_binary_dataset):
        m = CatBoostDML(n_estimators=100, random_state=0, cb_iterations=50)
        assert m.fit(small_binary_dataset.X, small_binary_dataset.T, small_binary_dataset.Y) is m

    def test_cate_mean_equals_ate(self, small_binary_dataset):
        ds = small_binary_dataset
        m = CatBoostDML(n_estimators=200, random_state=0, cb_iterations=100)
        m.fit(ds.X, ds.T, ds.Y)
        assert m.predict_ate(ds.X_test) == pytest.approx(
            float(np.mean(m.predict_cate(ds.X_test))), rel=1e-5
        )


class TestFitWithW:
    """Verify both models accept and use the domain-guided W= argument."""

    def test_auto_dml_fit_with_W(self, small_continuous_dataset):
        ds = small_continuous_dataset
        rng = np.random.default_rng(0)
        W = rng.standard_normal((ds.X.shape[0], 5)).astype(np.float32)
        m = AutoDML(n_estimators=100, random_state=0)
        m.fit(ds.X, ds.T, ds.Y, W=W)
        tau = m.predict_cate(ds.X_test)
        assert tau.shape == (ds.X_test.shape[0],)
        assert np.isfinite(tau).all()

    def test_catboost_dml_fit_with_W(self, small_continuous_dataset):
        ds = small_continuous_dataset
        rng = np.random.default_rng(0)
        W = rng.standard_normal((ds.X.shape[0], 5)).astype(np.float32)
        m = CatBoostDML(n_estimators=100, random_state=0, cb_iterations=50)
        m.fit(ds.X, ds.T, ds.Y, W=W)
        tau = m.predict_cate(ds.X_test)
        assert tau.shape == (ds.X_test.shape[0],)
        assert np.isfinite(tau).all()

    def test_fit_W_none_same_as_omitted(self, small_binary_dataset):
        """W=None must be equivalent to not passing W at all."""
        ds = small_binary_dataset
        m1 = AutoDML(n_estimators=100, random_state=0)
        m2 = AutoDML(n_estimators=100, random_state=0)
        m1.fit(ds.X, ds.T, ds.Y)
        m2.fit(ds.X, ds.T, ds.Y, W=None)
        np.testing.assert_allclose(
            m1.predict_cate(ds.X_test),
            m2.predict_cate(ds.X_test),
            rtol=1e-10,
        )


class TestTunedCatBoostDML:
    def test_name(self):
        assert TunedCatBoostDML().name == "tuned_catboost_dml"

    def test_fit_predict_binary(self, small_binary_dataset):
        m = TunedCatBoostDML(n_estimators=100, random_state=0)
        m._N_TRIALS = 3  # speed up test
        tau_pred = _fit_predict(m, small_binary_dataset)
        assert np.isfinite(tau_pred).all()

    def test_fit_predict_continuous(self, small_continuous_dataset):
        m = TunedCatBoostDML(n_estimators=100, random_state=0)
        m._N_TRIALS = 3
        tau_pred = _fit_predict(m, small_continuous_dataset)
        assert np.isfinite(tau_pred).all()

    def test_fit_returns_self(self, small_binary_dataset):
        m = TunedCatBoostDML(n_estimators=100, random_state=0)
        m._N_TRIALS = 2
        assert m.fit(small_binary_dataset.X, small_binary_dataset.T, small_binary_dataset.Y) is m

    def test_fit_with_W(self, small_continuous_dataset):
        ds = small_continuous_dataset
        rng = np.random.default_rng(0)
        W = rng.standard_normal((ds.X.shape[0], 5)).astype(np.float32)
        m = TunedCatBoostDML(n_estimators=100, random_state=0)
        m._N_TRIALS = 2
        m.fit(ds.X, ds.T, ds.Y, W=W)
        tau = m.predict_cate(ds.X_test)
        assert tau.shape == (ds.X_test.shape[0],)
        assert np.isfinite(tau).all()

    def test_default_params_used_when_all_trials_fail(self, small_binary_dataset):
        """If Optuna produces no valid score, fallback defaults must be used."""
        import optuna
        from unittest.mock import patch

        m = TunedCatBoostDML(n_estimators=100, random_state=0)
        m._N_TRIALS = 1

        ds = small_binary_dataset
        # Patch study.optimize to do nothing (no completed trials → fallback defaults)
        with patch.object(optuna.Study, "optimize", lambda *a, **kw: None):
            model_y, model_t = m._tune_joint(ds.X, ds.Y, ds.T, seed=0)

        # Both models must use the hardcoded default params
        for cb in (model_y, model_t):
            assert cb.get_params()["depth"] == 6
            assert cb.get_params()["iterations"] == 500


class TestModelRegistry:
    def test_registry_contains_all_models(self):
        from src.models import MODEL_REGISTRY
        assert "auto_dml" in MODEL_REGISTRY
        assert "catboost_dml" in MODEL_REGISTRY
        assert "tuned_catboost_dml" in MODEL_REGISTRY

    def test_all_produce_same_shape_on_test(self, small_binary_dataset):
        ds = small_binary_dataset
        auto  = AutoDML(n_estimators=200, random_state=0)
        cb    = CatBoostDML(n_estimators=200, random_state=0, cb_iterations=100)
        tuned = TunedCatBoostDML(n_estimators=200, random_state=0)
        tuned._N_TRIALS = 2
        auto.fit(ds.X, ds.T, ds.Y)
        cb.fit(ds.X, ds.T, ds.Y)
        tuned.fit(ds.X, ds.T, ds.Y)
        shape = auto.predict_cate(ds.X_test).shape
        assert cb.predict_cate(ds.X_test).shape == shape
        assert tuned.predict_cate(ds.X_test).shape == shape
