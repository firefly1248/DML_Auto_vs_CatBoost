"""Tests for synthetic dataset generators (no network I/O required)."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.base import CausalDataset


class TestNieWager:
    def test_yields_causal_datasets(self):
        from src.datasets.nie_wager import load_nie_wager
        datasets = list(load_nie_wager(setup="B", n=200, n_reps=3))
        assert len(datasets) == 3
        assert all(isinstance(d, CausalDataset) for d in datasets)

    @pytest.mark.parametrize("setup", ["A", "B", "C", "D"])
    def test_all_setups_have_test_split(self, setup):
        from src.datasets.nie_wager import load_nie_wager
        ds = next(iter(load_nie_wager(setup=setup, n=300, n_reps=1)))
        assert ds.has_ite
        assert ds.has_test_split
        assert ds.tau_true_test is not None
        assert ds.X_test.shape[1] == ds.p

    def test_train_test_no_overlap(self):
        from src.datasets.nie_wager import load_nie_wager
        ds = next(iter(load_nie_wager(setup="B", n=500, n_reps=1)))
        # Combined size should equal n
        assert ds.n + ds.X_test.shape[0] == 500

    def test_replications_differ(self):
        from src.datasets.nie_wager import load_nie_wager
        d1, d2 = list(load_nie_wager(setup="A", n=200, n_reps=2))
        assert not np.allclose(d1.X, d2.X)

    def test_replication_id_increments(self):
        from src.datasets.nie_wager import load_nie_wager
        ids = [d.replication_id for d in load_nie_wager(setup="B", n=200, n_reps=4)]
        assert ids == [0, 1, 2, 3]

    def test_binary_treatment(self):
        from src.datasets.nie_wager import load_nie_wager
        ds = next(iter(load_nie_wager(setup="A", n=300, n_reps=1)))
        assert ds.binary_treatment is True
        assert set(np.unique(ds.T)).issubset({0.0, 1.0})

    def test_no_global_rng_mutation(self):
        """Nie & Wager loader must not permanently mutate global numpy RNG."""
        from src.datasets.nie_wager import load_nie_wager
        np.random.seed(999)
        before = np.random.randint(0, 1_000_000)
        np.random.seed(999)
        list(load_nie_wager(setup="B", n=200, n_reps=2))
        after = np.random.randint(0, 1_000_000)
        assert before == after, "Global RNG state was permanently altered by load_nie_wager"


class TestDoWhyNonlinear:
    def test_has_test_split(self):
        from src.datasets.dowhy_synthetic import load_dowhy_nonlinear
        ds = next(iter(load_dowhy_nonlinear(n=300, n_common_causes=4, n_reps=1)))
        assert ds.has_test_split
        assert ds.tau_true_test is not None

    def test_propensity_in_unit_interval(self):
        from src.datasets.dowhy_synthetic import load_dowhy_nonlinear
        ds = next(iter(load_dowhy_nonlinear(n=200, n_reps=1)))
        assert np.all(ds.propensity >= 0) and np.all(ds.propensity <= 1)

    def test_train_test_sizes(self):
        from src.datasets.dowhy_synthetic import load_dowhy_nonlinear
        ds = next(iter(load_dowhy_nonlinear(n=500, n_reps=1, test_fraction=0.2)))
        assert ds.n + ds.X_test.shape[0] == 500


class TestEconMLPartialLinear:
    def test_has_test_split(self):
        from src.datasets.econml_synthetic import load_partially_linear
        ds = next(iter(load_partially_linear(n=300, n_features=5, n_reps=1)))
        assert ds.has_test_split
        assert ds.binary_treatment is False

    def test_cate_is_exponential_on_test(self):
        from src.datasets.econml_synthetic import load_partially_linear
        ds = next(iter(load_partially_linear(n=500, n_features=5, n_reps=1)))
        expected = np.exp(2 * ds.X_test[:, 0])
        np.testing.assert_allclose(ds.tau_true_test, expected, rtol=1e-5)

    def test_tau_positive(self):
        from src.datasets.econml_synthetic import load_partially_linear
        ds = next(iter(load_partially_linear(n=300, n_reps=1)))
        assert np.all(ds.tau_true > 0)
        assert np.all(ds.tau_true_test > 0)


class TestDoWhyLinear:
    def test_known_ate_no_ite(self):
        from src.datasets.dowhy_synthetic import load_dowhy_linear
        beta = 7.5
        ds = next(iter(load_dowhy_linear(beta=beta, n=500, n_reps=1)))
        assert ds.ate_true == pytest.approx(beta)
        assert ds.tau_true is None
        assert ds.tau_true_test is None

    def test_has_test_split(self):
        from src.datasets.dowhy_synthetic import load_dowhy_linear
        ds = next(iter(load_dowhy_linear(n=300, n_reps=1)))
        assert ds.has_test_split
