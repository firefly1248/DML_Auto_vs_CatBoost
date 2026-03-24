"""Model wrappers for causal inference comparison."""
from src.models.dml_models import AutoDML, CatBoostDML, TunedCatBoostDML

__all__ = ["AutoDML", "CatBoostDML", "TunedCatBoostDML"]

MODEL_REGISTRY = {
    "auto_dml":           AutoDML,
    "catboost_dml":       CatBoostDML,
    "tuned_catboost_dml": TunedCatBoostDML,
}
