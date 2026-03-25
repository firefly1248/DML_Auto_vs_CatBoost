"""DML model wrappers.

Three variants of CausalForestDML:
1. AutoDML          — model_y='auto', model_t='auto'
2. CatBoostDML      — CatBoostRegressor with default hyperparameters
3. TunedCatBoostDML — CatBoostRegressor tuned via Optuna (TPE, CB_TUNE_TRIALS trials)
                      using Robinson's R-loss as the tuning objective.

All implement the CausalModel Protocol defined in src/models/base.py.

Note: CausalForestDML always requires *regressors* for both model_y and model_t.
      It estimates E[T|X] via regression (propensity as a conditional mean),
      which works for both binary and continuous treatments.

## Why R-loss for TunedCatBoostDML?

Standard RMSE tunes model_y and model_t independently, minimising prediction error
on Y and T separately.  This is a *proxy* for CATE quality — a better nuisance
model is necessary but not sufficient for better CATE.

Robinson's R-loss (pseudo-outcome loss) tunes both models *jointly*:

    R-loss = mean( (Ỹ - θ̂(X) · T̃)² )

where  Ỹ = Y - ŷ,  T̃ = T - t̂,  and  θ̂ = Ỹ·T̃ / T̃²  (constant CATE estimate).

This is the same loss that CausalForestDML minimises internally in the second stage,
so we directly optimise the criterion that matters for causal effect estimation.
"""
from __future__ import annotations

import numpy as np

from src.config import CB_ITERATIONS, CB_TUNE_TRIALS, DML_N_ESTIMATORS, GLOBAL_SEED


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
        # Cast to float64: 'auto' mode uses sklearn Lasso with precomputed Gram matrices,
        # which fail validation on float32 data due to ~1e-6 rounding errors.
        X64 = X.astype(np.float64)
        W64 = W.astype(np.float64) if W is not None else None
        self._model.fit(Y.astype(np.float64), T.astype(np.float64), X=X64, W=W64)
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

    Tuning objective: Robinson's R-loss (see module docstring).

    Both model_y and model_t are tuned *jointly* in each Optuna trial — they share
    the same depth/learning_rate/l2_leaf_reg but use different random seeds.
    Early stopping (IncToDec) determines the optimal iteration count for each.

    After CB_TUNE_TRIALS trials the best hyperparameters are used to build unfitted
    CatBoostRegressors that CausalForestDML fits on the full training set via
    its internal cross-fitting procedure.
    """

    _N_TRIALS: int = CB_TUNE_TRIALS  # Optuna trials (from config)
    _EARLY_STOPPING: int = 50        # CatBoost od_wait rounds

    def __init__(
        self,
        n_estimators: int = DML_N_ESTIMATORS,
        random_state: int = GLOBAL_SEED,
        **kwargs,
    ) -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.kwargs = kwargs

    def _tune_joint(
        self,
        features: np.ndarray,
        Y: np.ndarray,
        T: np.ndarray,
        seed: int,
    ) -> tuple:
        """Return (model_y, model_t) unfitted CatBoostRegressors tuned via R-loss.

        For each Optuna trial both models are fitted with the same hyperparameters.
        R-loss is computed on the validation set:

            R-loss = mean( (Ỹ - θ̂·T̃)² )
            θ̂ = sum(Ỹ·T̃) / sum(T̃²)   [constant CATE estimate]

        This directly optimises the criterion used by CausalForestDML in stage 2.
        Adaptive val fraction ensures at least ~200 rows in the validation set.
        best_iter_y / best_iter_t are stored as Optuna trial user attributes.
        MedianPruner discards clearly inferior trials after 5 completed ones.
        """
        import optuna
        from catboost import CatBoostRegressor
        from sklearn.model_selection import train_test_split

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        # Adaptive val fraction: at least ~200 rows in validation
        val_fraction = float(np.clip(200 / max(len(features), 1), 0.15, 0.25))

        feat_tr, feat_val, Y_tr, Y_val, T_tr, T_val = train_test_split(
            features, Y, T,
            test_size=val_fraction,
            random_state=seed,
        )

        _DEFAULT_PARAMS = {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0}
        _DEFAULT_ITERS  = 500

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth":         trial.suggest_int("depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg":   trial.suggest_float("l2_leaf_reg", 0.5, 10.0, log=True),
            }

            # Fit model_y and model_t with the same hyperparams, different seeds
            cb_y = CatBoostRegressor(
                iterations=1000, od_type="IncToDec", od_wait=self._EARLY_STOPPING,
                random_seed=seed, verbose=0, **params,
            )
            cb_y.fit(feat_tr, Y_tr, eval_set=(feat_val, Y_val))

            cb_t = CatBoostRegressor(
                iterations=1000, od_type="IncToDec", od_wait=self._EARLY_STOPPING,
                random_seed=seed + 1, verbose=0, **params,
            )
            cb_t.fit(feat_tr, T_tr, eval_set=(feat_val, T_val))

            # Robinson's R-loss on validation residuals
            Y_res = Y_val - cb_y.predict(feat_val)
            T_res = T_val - cb_t.predict(feat_val)
            denom = float(np.sum(T_res ** 2))
            theta = float(np.sum(Y_res * T_res)) / denom if denom > 1e-10 else 0.0
            r_loss = float(np.mean((Y_res - theta * T_res) ** 2))

            trial.set_user_attr("best_iter_y", int(cb_y.best_iteration_) + 1)
            trial.set_user_attr("best_iter_t", int(cb_t.best_iteration_) + 1)
            return r_loss

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        )
        study.optimize(objective, n_trials=self._N_TRIALS, show_progress_bar=False)

        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if completed:
            best = min(completed, key=lambda t: t.value)
            best_params  = {k: best.params[k] for k in ("depth", "learning_rate", "l2_leaf_reg")}
            best_iter_y  = best.user_attrs.get("best_iter_y", _DEFAULT_ITERS)
            best_iter_t  = best.user_attrs.get("best_iter_t", _DEFAULT_ITERS)
        else:
            best_params = _DEFAULT_PARAMS
            best_iter_y = best_iter_t = _DEFAULT_ITERS

        model_y = CatBoostRegressor(
            iterations=best_iter_y, random_seed=seed,     verbose=0, **best_params,
        )
        model_t = CatBoostRegressor(
            iterations=best_iter_t, random_seed=seed + 1, verbose=0, **best_params,
        )
        return model_y, model_t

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

        model_y, model_t = self._tune_joint(first_stage_features, Y, T, seed=self.random_state)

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
