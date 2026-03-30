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

Robinson's R-loss (pseudo-outcome loss) evaluates both models *jointly*:

    R-loss = mean( (Ỹ - θ̂(X) · T̃)² )

where  Ỹ = Y - ŷ,  T̃ = T - t̂,  and  θ̂ = Ỹ·T̃ / T̃²  (constant CATE estimate).

This is the same loss that CausalForestDML minimises internally in the second stage,
so we directly optimise the criterion that matters for causal effect estimation.

## TunedCatBoostDML tuning design

- **8 hyperparameters** — 4 per model (depth, learning_rate, l2_leaf_reg,
  min_data_in_leaf), separate for model_y and model_t. The outcome model
  (continuous Y, high noise) and treatment model (often binary T) benefit from
  different tree depths and regularisation strengths. TPE handles 8D well because
  it builds a Parzen-estimator surrogate independently per parameter.

- **Adaptive many-fold CV R-loss** — always CV, never a single split:
    n >= 600  → 3-fold CV  (standard setting for larger datasets)
    n <  600  → min(20, n // _MIN_VAL_SAMPLES) folds, approaching LOO.
  For small datasets (ACIC n≈320, IHDP n≈478) a single val split has high variance;
  averaging over many folds stabilises the R-loss estimate. Each fold keeps at least
  _MIN_VAL_SAMPLES (~30) samples in the validation set.

- **Nested early stopping**: within each outer CV fold, a small inner hold-out
  (~15–25% of the fold's training data) guides CatBoost's IncToDec early stopping.
  The mean best_iteration across folds is used for the final unfitted models.

- **TPESampler** for search. MedianPruner receives per-fold R-loss via
  trial.report() after each fold and can prune early — more folds give the pruner
  more decision points, which is especially useful in the many-fold regime.
"""
from __future__ import annotations

import numpy as np

from src.config import CB_ITERATIONS, CB_THREAD_COUNT, CB_TUNE_TRIALS, DML_N_ESTIMATORS, GLOBAL_SEED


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
            n_jobs=1,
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
            n_jobs=1,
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
    Separate hyperparameters for model_y and model_t (8 params total). Sampler: TPE.

    Adaptive CV strategy (always CV, never single split):
      n >= _LARGE_N_THRESHOLD (600): _K_FOLDS_LARGE (3) folds.
      n <  _LARGE_N_THRESHOLD      : min(_K_FOLDS_MAX, n // _MIN_VAL_SAMPLES) folds,
                                     approaching LOO for small datasets.

    After CB_TUNE_TRIALS trials the best hyperparameters are used to build unfitted
    CatBoostRegressors that CausalForestDML fits on the full training set via
    its internal cross-fitting procedure.
    """

    _N_TRIALS: int = CB_TUNE_TRIALS  # Optuna trials (from config)
    _EARLY_STOPPING: int = 50        # CatBoost od_wait rounds
    _K_FOLDS_LARGE: int = 3          # CV folds for n >= _LARGE_N_THRESHOLD
    _K_FOLDS_MAX: int = 20           # maximum folds for small-n (approaching LOO)
    _LARGE_N_THRESHOLD: int = 600    # above this, use _K_FOLDS_LARGE
    _MIN_VAL_SAMPLES: int = 30       # minimum validation samples per fold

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

        Search space (separate 4 params for each model, 8 total):
            depth_{y,t}            ∈ [4, 10]
            learning_rate_{y,t}    ∈ [0.01, 0.3]  (log)
            l2_leaf_reg_{y,t}      ∈ [0.5, 10.0]  (log)
            min_data_in_leaf_{y,t} ∈ [5, 50]

        Adaptive CV strategy (always CV, never single split):
          - n >= _LARGE_N_THRESHOLD (600): _K_FOLDS_LARGE (3) folds
          - n <  _LARGE_N_THRESHOLD      : min(_K_FOLDS_MAX, n // _MIN_VAL_SAMPLES) folds,
            approaching LOO. Averaging many small val sets stabilises the R-loss
            estimate far better than one noisy single split.
            Examples: ACIC 2019 n≈320 → 10 folds; IHDP n≈478 → 15 folds.

        Within each fold an inner hold-out (~15–25% of fold train) drives CatBoost
        early stopping. The mean best_iteration across folds is used for final models.
        """
        import optuna
        from catboost import CatBoostRegressor
        from sklearn.model_selection import KFold, train_test_split

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        n = len(features)
        if n >= self._LARGE_N_THRESHOLD:
            n_folds = self._K_FOLDS_LARGE
        else:
            # Approach LOO for small datasets: many small val folds average out noise.
            n_folds = min(self._K_FOLDS_MAX, n // self._MIN_VAL_SAMPLES)
            n_folds = max(n_folds, 3)

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(kf.split(features))

        _DEFAULT_P = {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "min_data_in_leaf": 20}
        _DEFAULT_ITERS = 300

        def _fit_cb(params: dict, X_tr, y_tr, X_es, y_es, cb_seed: int) -> CatBoostRegressor:
            cb = CatBoostRegressor(
                iterations=1000, od_type="IncToDec", od_wait=self._EARLY_STOPPING,
                random_seed=cb_seed, verbose=0, thread_count=CB_THREAD_COUNT, **params,
            )
            cb.fit(X_tr, y_tr, eval_set=(X_es, y_es))
            return cb

        def _r_loss(Y_res: np.ndarray, T_res: np.ndarray) -> float:
            denom = float(np.sum(T_res ** 2))
            theta = float(np.sum(Y_res * T_res)) / denom if denom > 1e-10 else 0.0
            return float(np.mean((Y_res - theta * T_res) ** 2))

        def objective(trial: optuna.Trial) -> float:
            # Separate hyperparameters for outcome and treatment models.
            # TPE handles 8D well via independent Parzen estimators per parameter.
            p_y = {
                "depth":             trial.suggest_int("depth_y", 4, 10),
                "learning_rate":     trial.suggest_float("lr_y", 0.01, 0.3, log=True),
                "l2_leaf_reg":       trial.suggest_float("l2_y", 0.5, 10.0, log=True),
                "min_data_in_leaf":  trial.suggest_int("min_leaf_y", 5, 50),
            }
            p_t = {
                "depth":             trial.suggest_int("depth_t", 4, 10),
                "learning_rate":     trial.suggest_float("lr_t", 0.01, 0.3, log=True),
                "l2_leaf_reg":       trial.suggest_float("l2_t", 0.5, 10.0, log=True),
                "min_data_in_leaf":  trial.suggest_int("min_leaf_t", 5, 50),
            }

            fold_losses: list[float] = []
            iter_y_list: list[int]   = []
            iter_t_list: list[int]   = []

            for fold_idx, (tr_idx, val_idx) in enumerate(splits):
                feat_tr, feat_val = features[tr_idx], features[val_idx]
                Y_tr, Y_val = Y[tr_idx], Y[val_idx]
                T_tr, T_val = T[tr_idx], T[val_idx]

                # Inner hold-out for early stopping within this fold's training set
                es_frac = float(np.clip(150 / max(len(feat_tr), 1), 0.10, 0.25))
                feat_tr2, feat_es, Y_tr2, Y_es, T_tr2, T_es = train_test_split(
                    feat_tr, Y_tr, T_tr, test_size=es_frac, random_state=seed + fold_idx,
                )

                cb_y = _fit_cb(p_y, feat_tr2, Y_tr2, feat_es, Y_es, seed)
                cb_t = _fit_cb(p_t, feat_tr2, T_tr2, feat_es, T_es, seed + 1)
                iter_y_list.append(int(cb_y.best_iteration_) + 1)
                iter_t_list.append(int(cb_t.best_iteration_) + 1)

                fold_losses.append(_r_loss(
                    Y_val - cb_y.predict(feat_val),
                    T_val - cb_t.predict(feat_val),
                ))

                # Report to MedianPruner after each fold
                trial.report(float(np.mean(fold_losses)), step=fold_idx)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            trial.set_user_attr("best_iter_y", int(np.mean(iter_y_list)))
            trial.set_user_attr("best_iter_t", int(np.mean(iter_t_list)))
            return float(np.mean(fold_losses))

        # TPE: robust surrogate model, handles noisy objectives well.
        # 4D search space → 50 trials is sufficient for good coverage.
        sampler = optuna.samplers.TPESampler(seed=seed)
        pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)

        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
        study.optimize(objective, n_trials=self._N_TRIALS, show_progress_bar=False)

        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if completed:
            best = min(completed, key=lambda t: t.value)
            p_y = {
                "depth":            best.params["depth_y"],
                "learning_rate":    best.params["lr_y"],
                "l2_leaf_reg":      best.params["l2_y"],
                "min_data_in_leaf": best.params["min_leaf_y"],
            }
            p_t = {
                "depth":            best.params["depth_t"],
                "learning_rate":    best.params["lr_t"],
                "l2_leaf_reg":      best.params["l2_t"],
                "min_data_in_leaf": best.params["min_leaf_t"],
            }
            best_iter_y = best.user_attrs.get("best_iter_y", _DEFAULT_ITERS)
            best_iter_t = best.user_attrs.get("best_iter_t", _DEFAULT_ITERS)
        else:
            p_y = p_t = _DEFAULT_P
            best_iter_y = best_iter_t = _DEFAULT_ITERS

        model_y = CatBoostRegressor(iterations=best_iter_y, random_seed=seed,     verbose=0, thread_count=CB_THREAD_COUNT, **p_y)
        model_t = CatBoostRegressor(iterations=best_iter_t, random_seed=seed + 1, verbose=0, thread_count=CB_THREAD_COUNT, **p_t)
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
            n_jobs=1,
            random_state=self.random_state,
            **self.kwargs,
        )
        self._model.fit(Y, T, X=X, W=W)
        return self

    @property
    def name(self) -> str:
        return "tuned_catboost_dml"
