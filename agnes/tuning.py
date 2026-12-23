"""Bayesian hyperparameter optimisation with Optuna.

What it does: Tries settings for each model and keeps the one with the best cross-validated
    AUC.
Changed from v4.2: Moved unchanged.
Why: Optuna uses earlier trials to choose the next one, so it needs fewer tries than a full
    grid.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ._optional import HAS_LGBM, HAS_OPTUNA, lgb, optuna


def optimise_svm(X_train, y_train, cfg):
    """Bayesian HPO for SVM. Trials run in parallel via Optuna n_jobs."""
    if not HAS_OPTUNA:
        return {"C": cfg.svm_C, "gamma": cfg.svm_gamma}

    def objective(trial):
        C = trial.suggest_float("C", 0.1, 1000.0, log=True)
        gamma = trial.suggest_float("gamma", 1e-5, 1.0, log=True)
        # n_jobs=1 inside model, parallelism handled at trial level
        model = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svm",
                    SVC(
                        kernel="rbf",
                        C=C,
                        gamma=gamma,
                        probability=True,
                        class_weight="balanced",
                        random_state=cfg.random_state,
                    ),
                ),
            ]
        )
        cv = StratifiedKFold(n_splits=cfg.optuna_cv_folds, shuffle=True, random_state=cfg.random_state)
        return np.mean(
            [
                roc_auc_score(
                    y_train[vi], model.fit(X_train.iloc[ti], y_train[ti]).predict_proba(X_train.iloc[vi])[:, 1]
                )
                for ti, vi in cv.split(X_train, y_train)
            ]
        )

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_state))
    study.optimize(objective, n_trials=cfg.optuna_n_trials, n_jobs=cfg.optuna_n_jobs, show_progress_bar=False)
    return study.best_params


def optimise_rf(X_train, y_train, cfg):
    """Bayesian HPO for RF. Trials run in parallel via Optuna n_jobs."""
    if not HAS_OPTUNA:
        return {
            "n_estimators": cfg.rf_n_estimators,
            "max_depth": cfg.rf_max_depth,
            "min_samples_leaf": cfg.rf_min_samples_leaf,
            "max_features": cfg.rf_max_features,
        }

    def objective(trial):
        # n_jobs=cfg.model_n_jobs inside model, enough to utilise multi-core without oversubscribing
        model = RandomForestClassifier(
            n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
            max_depth=trial.suggest_int("max_depth", 10, 60),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 8),
            max_features=trial.suggest_float("max_features", 0.2, 0.8),
            class_weight="balanced_subsample",
            random_state=cfg.random_state,
            n_jobs=cfg.model_n_jobs,
        )
        cv = StratifiedKFold(n_splits=cfg.optuna_cv_folds, shuffle=True, random_state=cfg.random_state)
        return np.mean(
            [
                roc_auc_score(
                    y_train[vi], model.fit(X_train.iloc[ti], y_train[ti]).predict_proba(X_train.iloc[vi])[:, 1]
                )
                for ti, vi in cv.split(X_train, y_train)
            ]
        )

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_state))
    study.optimize(objective, n_trials=cfg.optuna_n_trials, n_jobs=cfg.optuna_n_jobs, show_progress_bar=False)
    return study.best_params


def optimise_lgbm(X_train, y_train, cfg):
    """Bayesian HPO for LightGBM. Trials run in parallel via Optuna n_jobs."""
    if not HAS_OPTUNA or not HAS_LGBM:
        return {}

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        }
        # n_jobs=cfg.model_n_jobs inside model
        model = lgb.LGBMClassifier(
            **params, class_weight="balanced", random_state=cfg.random_state, verbosity=-1, n_jobs=cfg.model_n_jobs
        )
        cv = StratifiedKFold(n_splits=cfg.optuna_cv_folds, shuffle=True, random_state=cfg.random_state)
        return np.mean(
            [
                roc_auc_score(
                    y_train[vi], model.fit(X_train.iloc[ti], y_train[ti]).predict_proba(X_train.iloc[vi])[:, 1]
                )
                for ti, vi in cv.split(X_train, y_train)
            ]
        )

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=cfg.random_state))
    study.optimize(objective, n_trials=cfg.optuna_n_trials, n_jobs=cfg.optuna_n_jobs, show_progress_bar=False)
    return study.best_params


def run_parallel_hpo(X_train, y_train, cfg):
    """
    Run all 3 model HPO searches concurrently using ThreadPoolExecutor.

    SVM, RF, and LGBM optimisation run in separate threads.
    Each study internally parallelises its trials via Optuna's n_jobs.
    Thread-safe because sklearn/lgbm release the GIL during C-level computation.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(optimise_svm, X_train, y_train, cfg): "SVM",
            executor.submit(optimise_rf, X_train, y_train, cfg): "RF",
            executor.submit(optimise_lgbm, X_train, y_train, cfg): "LGBM",
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as e:
                print(f"    [!] {name} HPO failed: {e}, using defaults")
                if name == "SVM":
                    results[name] = {"C": cfg.svm_C, "gamma": cfg.svm_gamma}
                elif name == "RF":
                    results[name] = {
                        "n_estimators": cfg.rf_n_estimators,
                        "max_depth": cfg.rf_max_depth,
                        "min_samples_leaf": cfg.rf_min_samples_leaf,
                        "max_features": cfg.rf_max_features,
                    }
                else:
                    results[name] = {}

    return results.get("SVM", {}), results.get("RF", {}), results.get("LGBM", {})
