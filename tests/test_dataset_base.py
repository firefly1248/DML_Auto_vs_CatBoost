"""Tests for CausalDataset base class."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.base import CausalDataset


def _minimal(n=10, p=2, **kwargs) -> CausalDataset:
    return CausalDataset(
        name="x",
        X=np.zeros((n, p), dtype=np.float32),
        T=np.zeros(n, dtype=np.float32),
        Y=np.zeros(n, dtype=np.float32),
        **kwargs,
    )


class TestCausalDatasetBasic:
    def test_shape_properties(self, small_binary_dataset):
        ds = small_binary_dataset
        assert ds.n == ds.X.shape[0]
        assert ds.p == 5

    def test_has_ite_true(self, small_binary_dataset):
        assert small_binary_dataset.has_ite is True

    def test_has_ite_false(self, no_ite_dataset):
        assert no_ite_dataset.has_ite is False

    def test_has_test_split_true(self, small_binary_dataset):
        assert small_binary_dataset.has_test_split is True

    def test_has_test_split_false(self):
        ds = _minimal()
        assert ds.has_test_split is False

    def test_ate_auto_computed_from_tau_true_test(self):
        """ATE should be inferred from tau_true_test when available."""
        tau_te = np.array([1., 3.])  # mean = 2.0
        tau_tr = np.array([0., 0.])
        ds = CausalDataset(
            name="x", X=np.zeros((2, 1)), T=np.zeros(2), Y=np.zeros(2),
            tau_true=tau_tr,
            X_test=np.zeros((2, 1)), T_test=np.zeros(2), Y_test=np.zeros(2),
            tau_true_test=tau_te,
        )
        assert ds.ate_true == pytest.approx(2.0)

    def test_ate_falls_back_to_tau_true_when_no_test(self):
        tau = np.array([1., 3.])
        ds = _minimal(tau_true=tau)
        assert ds.ate_true == pytest.approx(2.0)

    def test_ate_explicit_not_overridden(self):
        tau = np.array([1., 3.])
        ds = _minimal(tau_true=tau, ate_true=99.0)
        assert ds.ate_true == pytest.approx(99.0)

    def test_metadata_defaults_to_empty_dict(self):
        ds = _minimal()
        assert ds.metadata == {}

    def test_repr_contains_name(self, small_binary_dataset):
        assert "test_binary" in repr(small_binary_dataset)

    def test_repr_shows_ite(self, small_binary_dataset):
        assert "ITE" in repr(small_binary_dataset)

    def test_repr_no_ite(self, no_ite_dataset):
        assert "ITE" not in repr(no_ite_dataset)

    def test_repr_shows_test_n(self, small_binary_dataset):
        assert "test_n=" in repr(small_binary_dataset)

    def test_binary_treatment_default(self):
        assert _minimal().binary_treatment is True


class TestCausalDatasetDataIntegrity:
    def test_X_shape(self, small_binary_dataset):
        ds = small_binary_dataset
        assert ds.X.ndim == 2 and ds.X.shape[1] == ds.p

    def test_T_Y_shape(self, small_binary_dataset):
        ds = small_binary_dataset
        assert ds.T.shape == (ds.n,)
        assert ds.Y.shape == (ds.n,)

    def test_tau_shape(self, small_binary_dataset):
        ds = small_binary_dataset
        assert ds.tau_true.shape == (ds.n,)

    def test_test_split_shape_consistent(self, small_binary_dataset):
        ds = small_binary_dataset
        assert ds.X_test.shape[1] == ds.p
        assert ds.T_test.shape == (ds.X_test.shape[0],)
        assert ds.Y_test.shape == (ds.X_test.shape[0],)
        assert ds.tau_true_test.shape == (ds.X_test.shape[0],)

    def test_propensity_range(self, small_binary_dataset):
        p = small_binary_dataset.propensity
        assert p is not None
        assert np.all(p >= 0) and np.all(p <= 1)

    def test_binary_treatment_values(self, small_binary_dataset):
        assert set(np.unique(small_binary_dataset.T)).issubset({0.0, 1.0})

    def test_jobs_propensity_is_none(self):
        """Jobs dataset must not store policy indicator in propensity field."""
        from src.datasets.base import CausalDataset
        ds = CausalDataset(
            name="jobs", X=np.zeros((5, 3)), T=np.zeros(5), Y=np.zeros(5),
            propensity=None,
            metadata={"policy_indicator": {"train": np.zeros(5), "test": np.zeros(3)}},
        )
        assert ds.propensity is None
        assert "policy_indicator" in ds.metadata
