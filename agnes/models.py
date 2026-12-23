"""Base learners, probability calibration and the stacking hybrid.

What it does: Defines the four base models, corrects their probabilities, and combines SVM
    and RF.
Changed from v4.2: The hybrid used to read a global CFG for its thread count. It now reads
    it from the RF it was given.
Why: A class that depends on a hidden global is hard to test and reuse.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ._optional import HAS_LGBM, GradientBoostingClassifier, lgb


def build_models(cfg, svm_params, rf_params, lgbm_params):
    models = {}
    models["SVM"] = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel=cfg.svm_kernel,
                    C=svm_params.get("C", cfg.svm_C),
                    gamma=svm_params.get("gamma", cfg.svm_gamma),
                    probability=True,
                    class_weight="balanced",
                    random_state=cfg.random_state,
                ),
            ),
        ]
    )
    models["RF"] = RandomForestClassifier(
        n_estimators=rf_params.get("n_estimators", cfg.rf_n_estimators),
        min_samples_leaf=rf_params.get("min_samples_leaf", cfg.rf_min_samples_leaf),
        max_features=rf_params.get("max_features", cfg.rf_max_features),
        max_depth=rf_params.get("max_depth", cfg.rf_max_depth),
        class_weight="balanced_subsample",
        random_state=cfg.random_state,
        n_jobs=cfg.model_n_jobs,
    )
    if HAS_LGBM:
        models["LGBM"] = lgb.LGBMClassifier(
            n_estimators=lgbm_params.get("n_estimators", cfg.lgbm_n_estimators),
            max_depth=lgbm_params.get("max_depth", cfg.lgbm_max_depth),
            learning_rate=lgbm_params.get("learning_rate", cfg.lgbm_learning_rate),
            num_leaves=lgbm_params.get("num_leaves", cfg.lgbm_num_leaves),
            subsample=lgbm_params.get("subsample", cfg.lgbm_subsample),
            colsample_bytree=lgbm_params.get("colsample_bytree", cfg.lgbm_colsample_bytree),
            min_child_samples=lgbm_params.get("min_child_samples", cfg.lgbm_min_child_samples),
            reg_alpha=lgbm_params.get("reg_alpha", cfg.lgbm_reg_alpha),
            reg_lambda=lgbm_params.get("reg_lambda", cfg.lgbm_reg_lambda),
            class_weight="balanced",
            random_state=cfg.random_state,
            verbosity=-1,
            n_jobs=cfg.model_n_jobs,
        )
    else:
        models["LGBM"] = GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, subsample=0.8, random_state=cfg.random_state
        )
    models["LR"] = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    C=cfg.lr_C, max_iter=cfg.lr_max_iter, class_weight="balanced", random_state=cfg.random_state
                ),
            ),
        ]
    )
    return models


def _make_calibrated(model, method, X_val, y_val):
    """Create a calibrated wrapper that works across sklearn versions."""
    # Try cv="prefit" first (sklearn < 1.6)
    try:
        cal = CalibratedClassifierCV(model, method=method, cv="prefit")
        cal.fit(X_val, y_val)
        return cal
    except (TypeError, ValueError):
        pass
    # sklearn >= 1.6: use FrozenEstimator
    try:
        from sklearn.frozen import FrozenEstimator

        cal = CalibratedClassifierCV(FrozenEstimator(model), method=method, cv=3)
        cal.fit(X_val, y_val)
        return cal
    except ImportError:
        pass
    # Last resort: re-fit with cv=3 (slightly less ideal but works)
    cal = CalibratedClassifierCV(model, method=method, cv=3)
    cal.fit(X_val, y_val)
    return cal


def calibrate_models(models, X_val, y_val, cfg):
    calibrated = {}
    method_map = {"SVM": "sigmoid", "RF": "isotonic", "LGBM": "isotonic", "LR": "isotonic"}
    for name, model in models.items():
        calibrated[name] = _make_calibrated(model, method_map.get(name, "isotonic"), X_val, y_val)
    return calibrated


class StackingHybridSVMRF(BaseEstimator, ClassifierMixin):
    _estimator_type = "classifier"

    def __init__(self, svm_model, rf_model, use_top_features=True, meta_C=1.0, cv_folds=5, random_state=42):
        self.svm_model = svm_model
        self.rf_model = rf_model
        self.use_top_features = use_top_features
        self.meta_C = meta_C
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.meta_learner_ = None
        self.cal_svm_ = None
        self.cal_rf_ = None
        self.classes_ = np.array([0, 1])
        self.meta_scaler_ = StandardScaler()

    def fit(self, X_train, y_train, X_val, y_val):
        n = len(X_train)
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        # Out-of-fold: each training row is predicted by a model that never saw it. Otherwise the
        # meta-learner would learn from overconfident predictions.
        oof_svm = np.zeros(n)
        oof_rf = np.zeros(n)

        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr = y_train[tr_idx]

            svm_f = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            kernel=self.svm_model.named_steps["svm"].kernel
                            if hasattr(self.svm_model, "named_steps")
                            else "rbf",
                            C=self.svm_model.named_steps["svm"].C if hasattr(self.svm_model, "named_steps") else 10.0,
                            gamma=self.svm_model.named_steps["svm"].gamma
                            if hasattr(self.svm_model, "named_steps")
                            else "scale",
                            probability=True,
                            class_weight="balanced",
                            random_state=self.random_state,
                        ),
                    ),
                ]
            )
            svm_f.fit(X_tr, y_tr)
            oof_svm[val_idx] = svm_f.predict_proba(X_va)[:, 1]

            rf_f = RandomForestClassifier(
                n_estimators=self.rf_model.n_estimators,
                max_depth=self.rf_model.max_depth,
                min_samples_leaf=self.rf_model.min_samples_leaf,
                max_features=self.rf_model.max_features,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=self.rf_model.n_jobs,
            )
            rf_f.fit(X_tr, y_tr)
            oof_rf[val_idx] = rf_f.predict_proba(X_va)[:, 1]

        # The fold models were only for training the meta-learner. Refit on all training data for use.
        self.svm_model.fit(X_train, y_train)
        self.rf_model.fit(X_train, y_train)

        self.cal_svm_ = _make_calibrated(self.svm_model, "sigmoid", X_val, y_val)
        self.cal_rf_ = _make_calibrated(self.rf_model, "isotonic", X_val, y_val)

        # The meta-learner is a logistic regression that decides how far to trust each model.
        meta_train = np.column_stack([oof_svm, oof_rf])
        if self.use_top_features:
            for col in ["g_mean", "tau_mean"]:
                if col in X_train.columns:
                    meta_train = np.column_stack([meta_train, X_train[col].values])

        self.meta_scaler_ = StandardScaler()
        meta_scaled = self.meta_scaler_.fit_transform(meta_train)
        self.meta_learner_ = LogisticRegression(C=self.meta_C, max_iter=5000, random_state=self.random_state)
        self.meta_learner_.fit(meta_scaled, y_train)
        self.classes_ = np.array([0, 1])
        return self

    def _build_meta(self, X):
        # Use calibrated probabilities if available; fall back to raw models if calibration failed.
        p_svm = (
            self.cal_svm_.predict_proba(X)[:, 1] if self.cal_svm_ is not None else self.svm_model.predict_proba(X)[:, 1]
        )
        p_rf = self.cal_rf_.predict_proba(X)[:, 1] if self.cal_rf_ is not None else self.rf_model.predict_proba(X)[:, 1]
        meta = np.column_stack([p_svm, p_rf])
        if self.use_top_features:
            for col in ["g_mean", "tau_mean"]:
                if col in X.columns:
                    meta = np.column_stack([meta, X[col].values])
        return self.meta_scaler_.transform(meta)

    def predict_proba(self, X):
        return self.meta_learner_.predict_proba(self._build_meta(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
