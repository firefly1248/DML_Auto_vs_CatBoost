"""DML model wrappers.

Three variants of CausalForestDML:
1. AutoDML          — model_y='auto', model_t='auto'
2. CatBoostDML      — CatBoostRegressor with default hyperparameters
3. TunedCatBoostDML — CatBoostRegressor tuned via Optuna (TPE, 10 trials, early stopping)

All implement the CausalModel Protocol defined in src/models/base.py.

Note: CausalForestDML always requires *regressors* for both model_y and model_t.
      It estimates E[T|X] via regression (propensity as a conditional mean),
      which works for both binary and continuous treatments.
"""
from __future__ import annotations

import numpy as np

from src.config import CB_ITERATIONS, DML_N_ESTIMATORS, GLOBAL_SEED


class _BaseDML:
    """Shared predict logic for all CausalForestDML wrappers."""

    _model = None

    def predict_cate(self, X: np.ndarray) -> np.ndarray:
        return self._model.effect(X).flatten()

    def predict_ate(self, X: np.ndarray) -> float:
        return float(np.mean(self.predict_cate(X)))


class AutoDML(_BaseDML):
    """CausalForestDML with EconML's auto first-stage selection."""

    def __init__(
        self,
        n_estimators: int = DML_N_ESTIMATORS,
        random_state: int = GLOBAL_SEED,
        **kwargs,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.kwargs = kwargs

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        W: np.ndarray | None = None,
    ) -> "AutoDML":
        from econml.dml import CausalForestDML

        self._model = CausalForestDML(
            model_y="auto",
            model_t="auto",
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            **self.kwargs,
        )
        self._model.fit(Y, T, X=X, W=W)
        return self

    @property
    def name(self) -> str:
        return "auto_dml"


class CatBoostDML(_BaseDML):
    """CausalForestDML with CatBoostRegressor as first-stage models.

    Uses default CatBoost hyperparameters for a fair 'out-of-the-box' comparison.
    Both model_y and model_t are CatBoostRegressors — CausalForestDML estimates
    propensity as E[T|X] via regression regardless of treatment type.
    """

    def __init__(
        self,
        n_estimators: int = DML_N_ESTIMATORS,
        random_state: int = GLOBAL_SEED,
        cb_iterations: int = CB_ITERATIONS,
        **kwargs,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.cb_iterations = cb_iterations
        self.kwargs = kwargs

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        W: np.ndarray | None = None,
    ) -> "CatBoostDML":
        from catboost import CatBoostRegressor
        from econml.dml import CausalForestDML

        model_y = CatBoostRegressor(
            iterations=self.cb_iterations,
            random_seed=self.random_state,
            verbose=0,
        )
        model_t = CatBoostRegressor(
            iterations=self.cb_iterations,
            random_seed=self.random_state,
            verbose=0,
        )
        self._model = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            **self.kwargs,
        )
        self._model.fit(Y, T, X=X, W=W)
        return self

    @property
    def name(self) -> str:
        return "catboost_dml"


class TunedCatBoostDML(_BaseDML):
    """CausalForestDML with Optuna-tuned CatBoostRegressor first-stage models.

    Uses Optuna (TPE sampler) with a 15% holdout and CatBoost early stopping
    to jointly optimise depth, learning_rate, and l2_leaf_reg — and to set
    the optimal number of iterations — for model_y and model_t independently.

    After N_TRIALS Optuna trials the best hyperparameters (including the
    early-stopped iteration count) are used to construct an unfitted
    CatBoostRegressor that CausalForestDML then fits on the full training set.
    """

    _N_TRIALS: int = 10          # Optuna trials per first-stage model
    _VAL_FRACTION: float = 0.15  # Holdout fraction for early stopping
    _EARLY_STOPPING: int = 50    # CatBoost early_stopping_rounds

    def __init__(
        self,
        n_estimators: int = DML_N_ESTIMATORS,
        random_state: int = GLOBAL_SEED,
        **kwargs,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.kwargs = kwargs

    def _tuned_cb(self, features: np.ndarray, target: np.ndarray):
        """Return an unfitted CatBoostRegressor with Optuna-selected hyperparameters."""
        import optuna
        from catboost import CatBoostRegressor
        from sklearn.model_selection import train_test_split

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        feat_tr, feat_val, tgt_tr, tgt_val = train_test_split(
            features, target,
            test_size=self._VAL_FRACTION,
            random_state=self.random_state,
        )

        # Defaults used when no trial succeeds (e.g. tiny datasets where
        # early stopping fires immediately or val set is empty).
        _DEFAULT_PARAMS = {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0}
        _DEFAULT_ITERS  = 500

        best_score: list[float] = [float("inf")]
        best_params: list[dict] = [_DEFAULT_PARAMS.copy()]
        best_iters: list[int]   = [_DEFAULT_ITERS]

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth":         trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 0.5, 10.0, log=True),
            }
            cb = CatBoostRegressor(
                iterations=1000,
                early_stopping_rounds=self._EARLY_STOPPING,
                random_seed=self.random_state,
                verbose=0,
                **params,
            )
            cb.fit(feat_tr, tgt_tr, eval_set=(feat_val, tgt_val))
            val_scores = cb.best_score_.get("validation", {})
            score = float(val_scores.get("RMSE", cb.best_score_.get("learn", {}).get("RMSE", float("inf"))))
            if score < best_score[0]:
                best_score[0] = score
                best_params[0] = params.copy()
                best_iters[0] = int(cb.best_iteration_) + 1
            return score

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=self._N_TRIALS, show_progress_bar=False)

        return CatBoostRegressor(
            iterations=best_iters[0],
            random_seed=self.random_state,
            verbose=0,
            **best_params[0],
        )

    def fit(
        self,
        X: np.ndarray,
        T: np.ndarray,
        Y: np.ndarray,
        W: np.ndarray | None = None,
    ) -> "TunedCatBoostDML":
        from econml.dml import CausalForestDML

        # First-stage features = [X, W] concatenated — mirrors EconML's internal behaviour
        first_stage_features = np.hstack([X, W]) if W is not None else X

        model_y = self._tuned_cb(first_stage_features, Y)
        model_t = self._tuned_cb(first_stage_features, T)

        self._model = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            **self.kwargs,
        )
        self._model.fit(Y, T, X=X, W=W)
        return self

    @property
    def name(self) -> str:
        return "tuned_catboost_dml"
