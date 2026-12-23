"""Optional dependencies, resolved once so the rest of the package stays clean."""

from __future__ import annotations

import warnings

from sklearn.ensemble import GradientBoostingClassifier

try:
    import lightgbm as lgb

    HAS_LGBM = True
except ImportError:
    lgb = None
    HAS_LGBM = False
    warnings.warn("LightGBM not installed: using scikit-learn gradient boosting.", stacklevel=2)

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    optuna = None
    HAS_OPTUNA = False
    warnings.warn("Optuna not installed: using default hyperparameters.", stacklevel=2)

try:
    import shap

    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False
    warnings.warn("SHAP not installed: skipping explainability.", stacklevel=2)

__all__ = [
    "HAS_LGBM",
    "HAS_OPTUNA",
    "HAS_SHAP",
    "GradientBoostingClassifier",
    "lgb",
    "optuna",
    "shap",
]
