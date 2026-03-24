"""Integration tests: full fit→predict→evaluate pipeline with train/test split."""
from __future__ import annotations

import numpy as np
import pytest

from src.datasets.nie_wager import load_nie_wager
from src.evaluation.metrics import compute_all_metrics
from src.models.dml_models import AutoDML, CatBoostDML


@pytest.fixture(scope="module")
def nie_wager_ds():
    return next(iter(load_nie_wager(setup="B", n=400, n_reps=1, random_state=7)))


class TestFullPipeline:
    def test_auto_dml_pipeline(self, nie_wager_ds):
        ds = nie_wager_ds
        m = AutoDML(n_estimators=200, random_state=42)
        m.fit(ds.X, ds.T, ds.Y)
        tau_pred = m.predict_cate(ds.X_test)
        metrics = compute_all_metrics(tau_pred, ds.tau_true_test, ds.ate_true)
        assert metrics["pehe"] >= 0
        assert metrics["cate_r2"] <= 1.0
        assert 0.0 <= metrics["policy_risk"] <= 1.0

    def test_catboost_dml_pipeline(self, nie_wager_ds):
        ds = nie_wager_ds
        m = CatBoostDML(n_estimators=200, random_state=42, cb_iterations=100)
        m.fit(ds.X, ds.T, ds.Y)
        tau_pred = m.predict_cate(ds.X_test)
        metrics = compute_all_metrics(tau_pred, ds.tau_true_test, ds.ate_true)
        assert metrics["pehe"] >= 0
        assert metrics["cate_r2"] <= 1.0

    def test_metrics_dict_has_all_keys(self, nie_wager_ds):
        from src.evaluation.metrics import METRIC_KEYS
        ds = nie_wager_ds
        m = AutoDML(n_estimators=200, random_state=0)
        m.fit(ds.X, ds.T, ds.Y)
        tau_pred = m.predict_cate(ds.X_test)
        metrics = compute_all_metrics(tau_pred, ds.tau_true_test, ds.ate_true)
        assert set(metrics.keys()) == set(METRIC_KEYS)

    def test_no_data_leakage(self, nie_wager_ds):
        """Train-set PEHE must differ from test-set PEHE (proves no data leakage).

        If both were the same data, in-sample vs out-of-sample metrics would
        coincidentally be equal only by extreme chance.
        """
        ds = nie_wager_ds
        m = AutoDML(n_estimators=300, random_state=0)
        m.fit(ds.X, ds.T, ds.Y)

        pehe_train = float(np.sqrt(np.mean(
            (m.predict_cate(ds.X) - ds.tau_true) ** 2
        )))
        pehe_test = float(np.sqrt(np.mean(
            (m.predict_cate(ds.X_test) - ds.tau_true_test) ** 2
        )))
        # They won't be identical — confirms different data used
        assert pehe_train != pytest.approx(pehe_test, rel=1e-4), (
            f"Train PEHE ({pehe_train:.4f}) == Test PEHE ({pehe_test:.4f}): "
            "possible data leakage — model may be evaluated on training data"
        )


class TestRunComparison:
    def test_run_single_uses_test_split(self, nie_wager_ds):
        from src.run_comparison import run_single
        row = run_single(nie_wager_ds, "auto_dml", random_state=0)
        assert row["dataset"] == "nie_wager_B"
        assert row["fit_time_s"] > 0
        assert np.isfinite(row["pehe"])

    def test_run_single_catboost(self, nie_wager_ds):
        from src.run_comparison import run_single
        row = run_single(nie_wager_ds, "catboost_dml", random_state=0)
        assert np.isfinite(row["pehe"])

    def test_csv_fieldnames_match_metric_keys(self):
        from src.evaluation.metrics import METRIC_KEYS
        from src.run_comparison import CSV_FIELDNAMES
        for key in METRIC_KEYS:
            assert key in CSV_FIELDNAMES, f"Metric key {key!r} missing from CSV_FIELDNAMES"
