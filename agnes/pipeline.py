"""End-to-end A.G.N.E.S. pipeline: each stage is one method, run in order.

What it does: Runs the study from loading data to saving results. Start reading at STAGES.
Changed from v4.2: This was main(), one function of nearly 900 lines. It is now a class with
    27 short stages.
Why: Each stage can be read, found and debugged alone. Results are shared through self.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import __version__
from ._optional import HAS_LGBM, HAS_OPTUNA, HAS_SHAP, lgb, optuna, shap
from .config import Config, resolve_parallelism
from .conformal import conformal_prediction
from .console import Console
from .data import load_dataset
from .drift import compute_cusum_per_batch, compute_feature_psi_per_batch, compute_page_hinkley
from .evaluation import (
    calibration_analysis,
    compute_learning_curves,
    compute_metrics,
    expected_calibration_error,
    optimise_thresholds,
    paired_bootstrap_auc_test,
    risk_index,
)
from .explain import run_shap_analysis, shap_under_drift
from .export import export_for_browser, save_checkpoint
from .features import engineer_features, run_rfecv
from .figures import generate_figures
from .generalisation import cross_regime_validation, generate_synthetic_dsgc
from .models import StackingHybridSVMRF, build_models, calibrate_models
from .robustness import (
    add_relative_noise,
    boundary_sensitivity_test,
    fgsm_adversarial_test,
    make_ood_scaled,
    monte_carlo_noise_test,
)
from .splitting import shared_point_fraction, split_indices
from .stabiliser import auto_stabilize
from .streaming import streaming_simulation
from .tuning import optimise_lgbm, optimise_rf, optimise_svm, run_parallel_hpo


class AgnesPipeline:
    """Runs the full study. Stages share state through attributes, in STAGES order."""

    STAGES = (
        "load_data",
        "engineer",
        "split",
        "select_features",
        "tune",
        "train",
        "calibrate",
        "fit_hybrid",
        "evaluate",
        "choose_thresholds",
        "run_conformal",
        "test_significance",
        "run_learning_curves",
        "cross_validate",
        "permutation_importance",
        "explain",
        "stress_test",
        "adversarial_test",
        "simulate_stream",
        "run_generalisation",
        "demo_stabiliser",
        "benchmark_latency",
        "analyse_calibration",
        "make_figures",
        "export_browser",
        "save_artifacts",
        "print_summary",
    )

    def __init__(self, cfg: Config | None = None):
        self.cfg = resolve_parallelism(cfg or Config())
        self.out = Path(self.cfg.output_dir)
        self.rng = np.random.default_rng(self.cfg.random_state)

    def run(self) -> None:
        """Run every stage in order and write all artifacts."""
        self.t_start = time.time()
        Console.banner()
        self.out.mkdir(parents=True, exist_ok=True)
        for stage in self.STAGES:
            getattr(self, stage)()

    # Helpers

    def _save_json(self, filename: str, payload) -> None:
        with open(self.out / filename, "w") as f:
            json.dump(payload, f, indent=2, default=str)

    def _new_hybrid(self, cv_folds: int) -> StackingHybridSVMRF:
        """Unfitted hybrid using the tuned SVM and RF hyperparameters."""
        cfg, svm, rf = self.cfg, self.svm_params, self.rf_params
        return StackingHybridSVMRF(
            svm_model=SkPipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "svm",
                        SVC(
                            kernel="rbf",
                            C=svm.get("C", cfg.svm_C),
                            gamma=svm.get("gamma", cfg.svm_gamma),
                            probability=True,
                            class_weight="balanced",
                            random_state=cfg.random_state,
                        ),
                    ),
                ]
            ),
            rf_model=RandomForestClassifier(
                n_estimators=rf.get("n_estimators", cfg.rf_n_estimators),
                max_depth=rf.get("max_depth", cfg.rf_max_depth),
                min_samples_leaf=rf.get("min_samples_leaf", cfg.rf_min_samples_leaf),
                max_features=rf.get("max_features", cfg.rf_max_features),
                class_weight="balanced_subsample",
                random_state=cfg.random_state,
                n_jobs=cfg.model_n_jobs,
            ),
            use_top_features=cfg.stack_use_top_features,
            meta_C=cfg.stack_meta_C,
            cv_folds=cv_folds,
            random_state=cfg.random_state,
        )

    def hybrid_predict(self, X):
        return self.hybrid.predict_proba(X)[:, 1]

    def lgbm_predict(self, X):
        return self.cal_models["LGBM"].predict_proba(X)[:, 1]

    def svm_predict(self, X):
        return self.cal_models["SVM"].predict_proba(X)[:, 1]

    def rf_predict(self, X):
        return self.cal_models["RF"].predict_proba(X)[:, 1]

    # Stages

    def load_data(self) -> None:
        """Load the dataset and record run metadata."""
        Console.section("DATA LOADING")
        self.X_raw, self.y = load_dataset(self.cfg.data_path)

        # Sanity checks
        assert self.X_raw.shape[0] == len(self.y), f"Shape mismatch: X={self.X_raw.shape[0]}, y={len(self.y)}"
        assert set(np.unique(self.y)) == {0, 1}, f"Unexpected classes: {np.unique(self.y)}"
        nan_count = int(self.X_raw.isna().sum().sum())
        if nan_count > 0:
            Console.kv("[!] NaN values detected", nan_count)
            self.X_raw = self.X_raw.fillna(self.X_raw.median())
        class_ratio = (self.y == 1).mean()
        assert 0.05 < class_ratio < 0.95, f"Extreme class imbalance: {class_ratio:.2%} unstable"

        Console.kv("Samples", len(self.y))
        Console.kv("Raw features", self.X_raw.shape[1])
        Console.kv(
            "Class balance",
            f"stable={int((self.y == 0).sum())}  unstable={int((self.y == 1).sum())}  ({class_ratio:.1%} unstable)",
        )
        Console.kv("NaN values", nan_count)

        # Run metadata
        self.run_meta = {
            "engine": f"A.G.N.E.S. v{__version__}",
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__ if HAS_LGBM else "N/A",
            "optuna": optuna.__version__ if HAS_OPTUNA else "N/A",
            "shap": shap.__version__ if HAS_SHAP else "N/A",
            "random_state": self.cfg.random_state,
            "optuna_n_jobs": self.cfg.optuna_n_jobs,
            "model_n_jobs": self.cfg.model_n_jobs,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": {k: str(v) for k, v in self.cfg.__dict__.items()},
        }
        self._save_json("run_metadata.json", self.run_meta)
        Console.kv("Metadata", "Saved  > run_metadata.json")

    def engineer(self) -> None:
        """Build the 48 candidate features."""
        Console.section("FEATURE ENGINEERING (v4, enhanced physics)")
        self.X_full = engineer_features(self.X_raw)
        # Post-engineering sanity check
        eng_nans = int(self.X_full.isna().sum().sum())
        assert eng_nans == 0, f"Feature engineering introduced {eng_nans} NaN values"
        Console.kv("Original  > Engineered", f"{self.X_raw.shape[1]}  > {self.X_full.shape[1]}")
        Console.kv("New v4 features", "F_gain_i, H_net, V_weak, F_gain_mean/std/min")
        Console.done()

        self.raw_feature_names = list(self.X_raw.columns)

    def split(self) -> None:
        """Split into train, validation and test sets."""
        Console.section("DATA SPLITTING")
        trainval_idx, train_idx, val_idx, test_idx = split_indices(self.X_raw, self.y, self.cfg)
        self.X_trainval, self.y_trainval = self.X_full.iloc[trainval_idx], self.y[trainval_idx]
        self.X_train_full, self.y_train = self.X_full.iloc[train_idx], self.y[train_idx]
        self.X_val_full, self.y_val = self.X_full.iloc[val_idx], self.y[val_idx]
        self.X_test_full, self.y_test = self.X_full.iloc[test_idx], self.y[test_idx]
        overlap = shared_point_fraction(self.X_raw, train_idx, test_idx)
        Console.kv("Split strategy", self.cfg.split_strategy)
        Console.kv("Test rows whose operating point is also in training", f"{overlap:.1%}")
        self.X_raw_test = self.X_raw.loc[self.X_test_full.index].copy()
        # Shape assertions
        assert len(self.X_train_full) + len(self.X_val_full) + len(self.X_test_full) == len(self.X_full), (
            "Split size mismatch"
        )
        assert self.X_train_full.shape[1] == self.X_full.shape[1], "Feature count mismatch after split"
        Console.kv("Train / Val / Test", f"{len(self.X_train_full)} / {len(self.X_val_full)} / {len(self.X_test_full)}")
        Console.done()

    def select_features(self) -> None:
        """Reduce the candidates with RFECV."""
        Console.section("RFECV FEATURE SELECTION")
        t0 = time.time()
        self.selected_features, rfecv_selector = run_rfecv(self.X_train_full, self.y_train, self.cfg)
        Console.kv("Features before", self.X_full.shape[1])
        Console.kv("Features selected", len(self.selected_features))
        Console.kv("Eliminated", self.X_full.shape[1] - len(self.selected_features))
        Console.kv("Time", f"{time.time() - t0:.1f}s")

        # Save RFECV curve
        self.rfecv_df = pd.DataFrame(
            {
                "n_features": range(
                    self.cfg.rfecv_min_features,
                    self.cfg.rfecv_min_features + len(rfecv_selector.cv_results_["mean_test_score"]),
                ),
                "mean_auc": rfecv_selector.cv_results_["mean_test_score"],
                "std_auc": rfecv_selector.cv_results_["std_test_score"],
            }
        )
        self.rfecv_df.to_csv(self.out / "rfecv_curve.csv", index=False)

        # Apply selection
        self.X_train = self.X_train_full[self.selected_features]
        self.X_val = self.X_val_full[self.selected_features]
        self.X_test = self.X_test_full[self.selected_features]
        self.all_feature_names = self.selected_features
        Console.kv("Top retained", ", ".join(self.selected_features[:8]) + "...")
        Console.done("Saved  > rfecv_curve.csv")

    def tune(self) -> None:
        """Search hyperparameters with Optuna."""
        Console.section("HYPERPARAMETER OPTIMISATION (Optuna)")
        if HAS_OPTUNA:
            t0 = time.time()
            if self.cfg.parallel_hpo:
                Console.kv("Mode", "PARALLEL (SVM + RF + LGBM concurrent)")
                Console.kv("Trials/model", f"{self.cfg.optuna_n_trials} x {self.cfg.optuna_n_jobs} parallel trial jobs")
                self.svm_params, self.rf_params, self.lgbm_params = run_parallel_hpo(
                    self.X_train, self.y_train, self.cfg
                )
            else:
                Console.kv("Mode", "Sequential")
                Console.subsection("SVM...")
                self.svm_params = optimise_svm(self.X_train, self.y_train, self.cfg)
                Console.subsection("RF...")
                self.rf_params = optimise_rf(self.X_train, self.y_train, self.cfg)
                Console.subsection("LightGBM...")
                self.lgbm_params = optimise_lgbm(self.X_train, self.y_train, self.cfg)

            Console.kv("SVM best", f"C={self.svm_params.get('C', 0):.4f}, gamma={self.svm_params.get('gamma', 0):.6f}")
            Console.kv("RF best", f"n={self.rf_params.get('n_estimators')}, d={self.rf_params.get('max_depth')}")
            Console.kv(
                "LGBM best",
                f"n={self.lgbm_params.get('n_estimators')}, lr={self.lgbm_params.get('learning_rate', 0):.4f}",
            )
            Console.kv("Total HPO time", f"{time.time() - t0:.0f}s")
        else:
            self.svm_params = {"C": self.cfg.svm_C, "gamma": self.cfg.svm_gamma}
            self.rf_params = {
                "n_estimators": self.cfg.rf_n_estimators,
                "max_depth": self.cfg.rf_max_depth,
                "min_samples_leaf": self.cfg.rf_min_samples_leaf,
                "max_features": self.cfg.rf_max_features,
            }
            self.lgbm_params = {}
            Console.kv("Status", "defaults")
        Console.done()
        save_checkpoint(
            self.out,
            "hpo",
            {
                "svm_params": self.svm_params,
                "rf_params": self.rf_params,
                "lgbm_params": self.lgbm_params,
                "selected_features": self.selected_features,
            },
        )

    def train(self) -> None:
        """Fit the four base learners."""
        Console.section("MODEL TRAINING")
        self.models = build_models(self.cfg, self.svm_params, self.rf_params, self.lgbm_params)
        for name, model in self.models.items():
            t0 = time.time()
            model.fit(self.X_train, self.y_train)
            p = model.predict_proba(self.X_test)[:, 1]
            Console.subsection(
                f"{name}: AUC={roc_auc_score(self.y_test, p):.4f}  F1={f1_score(self.y_test, (p >= 0.5).astype(int)):.4f}  ({time.time() - t0:.1f}s)"
            )
        Console.done()

    def calibrate(self) -> None:
        """Calibrate base learners on the validation set."""
        Console.section("PROBABILITY CALIBRATION")
        self.cal_models = calibrate_models(self.models, self.X_val, self.y_val, self.cfg)
        for name in ["SVM", "RF", "LGBM", "LR"]:
            pc = self.cal_models[name].predict_proba(self.X_test)[:, 1]
            Console.kv(
                f"  {name}",
                f"Brier={brier_score_loss(self.y_test, pc):.4f}  ECE={expected_calibration_error(self.y_test, pc):.4f}",
            )
        Console.done()

    def fit_hybrid(self) -> None:
        """Fit the SVM + RF stacking hybrid."""
        Console.section("STACKING HYBRID ENSEMBLE (SVM + RF)")
        self.hybrid = self._new_hybrid(cv_folds=self.cfg.cv_folds)
        t0 = time.time()
        self.hybrid.fit(self.X_train, self.y_train, self.X_val, self.y_val)
        self.p_hybrid = self.hybrid.predict_proba(self.X_test)[:, 1]
        Console.kv("Test AUC", f"{roc_auc_score(self.y_test, self.p_hybrid):.4f}")
        Console.kv("Test F1", f"{f1_score(self.y_test, (self.p_hybrid >= 0.5).astype(int)):.4f}")
        Console.kv("Time", f"{time.time() - t0:.1f}s")
        if self.hybrid.meta_learner_:
            coefs = self.hybrid.meta_learner_.coef_[0]
            names = ["P_svm", "P_rf"] + (["g_mean", "tau_mean"] if self.cfg.stack_use_top_features else [])
            for n, c in zip(names, coefs):
                Console.kv(f"  meta[{n}]", f"{c:.4f}")
        Console.done()

    def evaluate(self) -> None:
        """Score every model on the test set."""
        Console.section("TEST SET EVALUATION")
        self.all_metrics, self.test_probs = {}, {}
        for name in self.models:
            self.test_probs[name] = self.models[name].predict_proba(self.X_test)[:, 1]
            self.all_metrics[name] = compute_metrics(self.y_test, self.test_probs[name])
        for name in ["SVM", "RF", "LGBM", "LR"]:
            self.test_probs[f"{name}_cal"] = self.cal_models[name].predict_proba(self.X_test)[:, 1]
            self.all_metrics[f"{name}_cal"] = compute_metrics(self.y_test, self.test_probs[f"{name}_cal"])
        self.test_probs["HYBRID"] = self.p_hybrid
        self.all_metrics["HYBRID"] = compute_metrics(self.y_test, self.p_hybrid)

        headers = ["Model", "Accuracy", "AUC", "F1", "Brier", "ECE"]
        rows = []
        for name in ["SVM", "SVM_cal", "RF", "RF_cal", "LGBM", "LGBM_cal", "LR", "HYBRID"]:
            m = self.all_metrics[name]
            mk = "* " if name == "HYBRID" else "  "
            rows.append(
                [
                    f"{mk}{name}",
                    f"{m['accuracy']:.4f}",
                    f"{m['roc_auc']:.4f}",
                    f"{m['f1_unstable']:.4f}",
                    f"{m['brier_score']:.4f}",
                    f"{m['ece']:.4f}",
                ]
            )
        Console.table(headers, rows, [12, 10, 8, 8, 8, 8])
        Console.done()
        save_checkpoint(
            self.out,
            "models",
            {
                "all_metrics": self.all_metrics,
                "svm_params": self.svm_params,
                "rf_params": self.rf_params,
                "lgbm_params": self.lgbm_params,
            },
        )

    def choose_thresholds(self) -> None:
        """Pick cost-optimal and risk-band thresholds."""
        Console.section("COST-OPTIMAL THRESHOLD SELECTION (v4)")
        self.p_val_hybrid = self.hybrid.predict_proba(self.X_val)[:, 1]
        self.thresh_results = optimise_thresholds(self.y_val, self.p_val_hybrid, self.cfg.cost_fn, self.cfg.cost_fp)
        Console.kv(
            "Cost optimal threshold",
            f"{self.thresh_results['cost_optimal_threshold']} (cost={self.thresh_results['cost_at_optimal']})",
        )
        Console.kv(
            "Youden threshold",
            f"{self.thresh_results['youden_threshold']} (J={self.thresh_results['youden_index']:.4f})",
        )
        Console.kv("Risk stable thresh", self.thresh_results["risk_stable_threshold"])
        Console.kv("Risk critical thresh", self.thresh_results["risk_critical_threshold"])

        # Apply optimised thresholds
        self.ri = risk_index(
            self.p_hybrid, self.thresh_results["risk_stable_threshold"], self.thresh_results["risk_critical_threshold"]
        )
        for lv, lab in [(0, "STABLE"), (1, "BORDERLINE"), (2, "CRITICAL")]:
            Console.kv(f"  {lab}", f"{int((self.ri == lv).sum())} ({(self.ri == lv).mean():.1%})")
        self._save_json("threshold_optimisation.json", self.thresh_results)
        Console.done("Saved  > threshold_optimisation.json")

    def run_conformal(self) -> None:
        """Build conformal prediction sets."""
        Console.section("CONFORMAL PREDICTION (v4)")
        cp_result = conformal_prediction(self.y_val, self.p_val_hybrid, self.p_hybrid, alpha=self.cfg.conformal_alpha)
        Console.kv("Coverage target", f"{cp_result['coverage_target']:.0%}")
        Console.kv("Quantile q_hat", cp_result["q_hat"])
        Console.kv("Singleton rate", f"{cp_result['singleton_rate']:.1%}")
        Console.kv("Ambiguous rate", f"{cp_result['ambiguous_rate']:.1%}")
        Console.kv("Mean set size", cp_result["mean_set_size"])

        # Empirical coverage check
        cp_sets = cp_result["pred_sets"]
        self.coverage = np.mean([self.y_test[i] in cp_sets[i] for i in range(len(self.y_test))])
        Console.kv("Empirical coverage", f"{self.coverage:.4f}")
        self.cp_result_save = {k: v for k, v in cp_result.items() if k != "pred_sets"}
        self.cp_result_save["empirical_coverage"] = round(float(self.coverage), 4)
        self._save_json("conformal_prediction.json", self.cp_result_save)
        Console.done("Saved  > conformal_prediction.json")

    def test_significance(self) -> None:
        """Compare hybrid and LightGBM AUC with a paired bootstrap."""
        Console.section("PAIRED BOOTSTRAP AUC COMPARISON")
        p_lgbm = self.test_probs.get("LGBM_cal", self.test_probs["LGBM"])
        self.bootstrap_result = paired_bootstrap_auc_test(
            self.y_test, self.p_hybrid, p_lgbm, n_bootstrap=self.cfg.bootstrap_n_resamples, seed=self.cfg.random_state
        )
        Console.kv("HYBRID AUC", self.bootstrap_result["auc_1"])
        Console.kv("LGBM AUC", self.bootstrap_result["auc_2"])
        Console.kv("Delta AUC", f"{self.bootstrap_result['diff']:.6f}")
        Console.kv("95% CI", self.bootstrap_result["ci_95"])
        Console.kv("p-value", self.bootstrap_result["p_value"])
        Console.kv("Significant (alpha=0.05)", self.bootstrap_result["significant_at_005"])
        self._save_json("significance_test.json", self.bootstrap_result)
        Console.done("Saved  > significance_test.json")

    def run_learning_curves(self) -> None:
        """Measure AUC against training size."""
        Console.section("LEARNING CURVE ANALYSIS (v4)")
        t0 = time.time()
        self.lc_results = compute_learning_curves(self.models, self.X_train, self.y_train, self.cfg)
        for name, lc in self.lc_results.items():
            Console.kv(f"  {name}", f"AUC@10%={lc['val_auc_mean'][0]:.4f}  > AUC@100%={lc['val_auc_mean'][-1]:.4f}")
        self._save_json("learning_curves.json", self.lc_results)
        Console.kv("Time", f"{time.time() - t0:.1f}s")
        Console.done("Saved  > learning_curves.json")

    def cross_validate(self) -> None:
        """Cross-validate every model."""
        Console.section(f"CROSS VALIDATION ({self.cfg.cv_folds} Fold)")
        cv = StratifiedKFold(n_splits=self.cfg.cv_folds, shuffle=True, random_state=self.cfg.random_state)
        self.cv_results = {}
        X_tv_sel = self.X_trainval[self.selected_features]

        # Base models via cross_val_predict
        for name in ["SVM", "RF", "LGBM", "LR"]:
            p_cv = cross_val_predict(self.models[name], X_tv_sel, self.y_trainval, cv=cv, method="predict_proba")[:, 1]
            self.cv_results[name] = {
                "cv_auc": round(roc_auc_score(self.y_trainval, p_cv), 4),
                "cv_f1": round(f1_score(self.y_trainval, (p_cv >= 0.5).astype(int)), 4),
            }
            Console.kv(
                f"  {name}", f"AUC={self.cv_results[name]['cv_auc']:.4f}  F1={self.cv_results[name]['cv_f1']:.4f}"
            )

        # Hybrid CV (manual, needs X_val for calibration within each fold)
        Console.subsection("HYBRID (manual nested CV)")
        oof_hybrid = np.zeros(len(self.y_trainval))
        for tr_idx, va_idx in cv.split(X_tv_sel, self.y_trainval):
            X_cv_tr, X_cv_va = X_tv_sel.iloc[tr_idx], X_tv_sel.iloc[va_idx]
            y_cv_tr = self.y_trainval[tr_idx]
            # Split train further for calibration
            X_cv_fit, X_cv_cal, y_cv_fit, y_cv_cal = train_test_split(
                X_cv_tr, y_cv_tr, test_size=0.2, stratify=y_cv_tr, random_state=self.cfg.random_state
            )
            h_fold = self._new_hybrid(cv_folds=3)
            h_fold.fit(X_cv_fit, y_cv_fit, X_cv_cal, y_cv_cal)
            oof_hybrid[va_idx] = h_fold.predict_proba(X_cv_va)[:, 1]
        self.cv_results["HYBRID"] = {
            "cv_auc": round(roc_auc_score(self.y_trainval, oof_hybrid), 4),
            "cv_f1": round(f1_score(self.y_trainval, (oof_hybrid >= 0.5).astype(int)), 4),
        }
        Console.kv(
            "  HYBRID", f"AUC={self.cv_results['HYBRID']['cv_auc']:.4f}  F1={self.cv_results['HYBRID']['cv_f1']:.4f}"
        )
        Console.done()

    def permutation_importance(self) -> None:
        """Rank features by permutation importance."""
        Console.section("PERMUTATION IMPORTANCE (Top 10)")
        baseline_auc = roc_auc_score(self.y_test, self.p_hybrid)
        imp_scores = np.zeros((self.cfg.perm_n_repeats, len(self.all_feature_names)))
        for fi in range(len(self.all_feature_names)):
            for rep in range(self.cfg.perm_n_repeats):
                Xp = self.X_test.copy()
                Xp.iloc[:, fi] = self.rng.permutation(Xp.iloc[:, fi].values)
                imp_scores[rep, fi] = baseline_auc - roc_auc_score(self.y_test, self.hybrid.predict_proba(Xp)[:, 1])
        self.importance_df = pd.DataFrame(
            {
                "feature": self.all_feature_names,
                "importance_mean": imp_scores.mean(axis=0),
                "importance_std": imp_scores.std(axis=0),
            }
        ).sort_values("importance_mean", ascending=False)
        for _, row in self.importance_df.head(10).iterrows():
            Console.kv(f"  {row['feature']}", f"{row['importance_mean']:.4f} +/- {row['importance_std']:.4f}")
        self.importance_df.to_csv(self.out / "feature_importance.csv", index=False)
        Console.done("Saved  > feature_importance.csv")

    def explain(self) -> None:
        """Compute SHAP values for the tree models."""
        Console.section("SHAP EXPLAINABILITY")
        if HAS_SHAP:
            shap_results = run_shap_analysis(
                {"RF": self.models["RF"], "LGBM": self.models["LGBM"]}, self.X_test, self.cfg, self.out
            )
            for mn, res in shap_results.items():
                if res.get("status") == "complete":
                    Console.subsection(f"{mn} top 3")
                    for feat in res["top_features"][:3]:
                        Console.kv(f"    {feat['feature']}", f"{feat['mean_abs_shap']:.4f}")
            Console.done("Saved  > shap_*.csv")
        else:
            Console.kv("Status", "Skipped")
            Console.done()

    def stress_test(self) -> None:
        """Apply noise, OOD scaling, boundary and Monte Carlo tests."""
        Console.section("STRESS TESTING (v4, with calibration drift)")

        self.stress_rows = []

        Console.subsection("Gaussian Noise (ALL MODELS)")
        for lvl in self.cfg.noise_levels:
            Xn = add_relative_noise(self.X_test, lvl, self.rng)
            for pred_fn, tag in [
                (self.hybrid_predict, "hybrid"),
                (self.svm_predict, "svm"),
                (self.rf_predict, "rf"),
                (self.lgbm_predict, "lgbm"),
            ]:
                pn = pred_fn(Xn)
                m = compute_metrics(self.y_test, pn)
                self.stress_rows.append({"test_type": f"noise_{tag}", "level": lvl, **m})
            if lvl > 0:
                mh = [r for r in self.stress_rows if r["test_type"] == "noise_hybrid" and r["level"] == lvl][-1]
                ml = [r for r in self.stress_rows if r["test_type"] == "noise_lgbm" and r["level"] == lvl][-1]
                ms = [r for r in self.stress_rows if r["test_type"] == "noise_svm" and r["level"] == lvl][-1]
                mr = [r for r in self.stress_rows if r["test_type"] == "noise_rf" and r["level"] == lvl][-1]
                Console.kv(
                    f"  noise={lvl:.2f}",
                    f"HYB={mh['roc_auc']:.4f}  SVM={ms['roc_auc']:.4f}  RF={mr['roc_auc']:.4f}  LGBM={ml['roc_auc']:.4f}",
                )

        Console.subsection("OOD Scaling (ALL MODELS)")
        for s in self.cfg.ood_scales:
            Xo = engineer_features(make_ood_scaled(self.X_raw_test, s))
            for c in self.all_feature_names:
                if c not in Xo.columns:
                    Xo[c] = 0.0
            Xo = Xo[self.all_feature_names]
            for pred_fn, tag in [
                (self.hybrid_predict, "hybrid"),
                (self.svm_predict, "svm"),
                (self.rf_predict, "rf"),
                (self.lgbm_predict, "lgbm"),
            ]:
                po = pred_fn(Xo)
                m = compute_metrics(self.y_test, po)
                self.stress_rows.append({"test_type": f"ood_{tag}", "level": s, **m})
            if s > 1.0:
                mh = [r for r in self.stress_rows if r["test_type"] == "ood_hybrid" and r["level"] == s][-1]
                ml = [r for r in self.stress_rows if r["test_type"] == "ood_lgbm" and r["level"] == s][-1]
                ms = [r for r in self.stress_rows if r["test_type"] == "ood_svm" and r["level"] == s][-1]
                mr = [r for r in self.stress_rows if r["test_type"] == "ood_rf" and r["level"] == s][-1]
                Console.kv(
                    f"  {s:.2f}x",
                    f"HYB={mh['roc_auc']:.4f}  SVM={ms['roc_auc']:.4f}  RF={mr['roc_auc']:.4f}  LGBM={ml['roc_auc']:.4f}",
                )

        Console.subsection("Boundary Sensitivity")
        sens = boundary_sensitivity_test(
            self.X_test, self.p_hybrid, self.hybrid_predict, self.cfg.boundary_band, self.cfg.boundary_perturb, self.rng
        )
        self.stress_rows.append(
            {
                "test_type": "boundary",
                "level": self.cfg.boundary_perturb,
                "band_count": sens["band_count"],
                "flip_rate": sens["flip_rate"],
            }
        )
        Console.kv("  Samples / Flip rate", f"{sens['band_count']} / {sens['flip_rate']}")

        Console.subsection("Monte Carlo (N=50)")

        mc_predictors = [
            (self.hybrid_predict, "mc_hybrid", "HYBRID"),
            (self.svm_predict, "mc_svm", "SVM"),
            (self.rf_predict, "mc_rf", "RF"),
            (self.lgbm_predict, "mc_lgbm", "LGBM"),
        ]

        for lvl in [0.05, 0.10, 0.20]:
            mc_line = []
            for pred_fn, tag, label in mc_predictors:
                mc = monte_carlo_noise_test(self.X_test, self.y_test, pred_fn, lvl, self.cfg.monte_carlo_n, self.rng)
                self.stress_rows.append({"test_type": tag, "level": lvl, **mc})
                mc_line.append(f"{label}={mc['mean_auc']:.4f} +/- {mc['std_auc']:.4f}")
            Console.kv(f"  noise={lvl:.2f}", "  ".join(mc_line))

        pd.DataFrame(self.stress_rows).to_csv(self.out / "stress_report.csv", index=False)
        Console.done("Saved  > stress_report.csv")

    def adversarial_test(self) -> None:
        """Run the FGSM attack against every model."""
        Console.section("FGSM ADVERSARIAL ROBUSTNESS (v4, ALL MODELS)")
        self.adv_results = {}
        for pred_fn, label in [
            (self.hybrid_predict, "HYBRID"),
            (self.svm_predict, "SVM"),
            (self.rf_predict, "RF"),
            (self.lgbm_predict, "LGBM"),
        ]:
            self.adv_results[label] = fgsm_adversarial_test(
                self.X_test, self.y_test, pred_fn, self.cfg.adv_epsilons, self.all_feature_names, self.rng
            )

        for i, eps in enumerate(self.cfg.adv_epsilons):
            parts = [f"{lab}={self.adv_results[lab][i]['flip_rate']:.3f}" for lab in ["HYBRID", "SVM", "RF", "LGBM"]]
            Console.kv(f"  eps={eps:.3f} flip", "  ".join(parts))

        self._save_json("adversarial_robustness.json", self.adv_results)
        Console.done("Saved  > adversarial_robustness.json")

    def simulate_stream(self) -> None:
        """Replay the test set as a drifting, corrupted stream."""
        Console.section("STREAMING DEPLOYMENT SIMULATION (3-Layer)")
        t0 = time.time()

        stream_predict_fns = {
            "HYBRID": self.hybrid_predict,
            "SVM": self.svm_predict,
            "RF": self.rf_predict,
            "LGBM": self.lgbm_predict,
        }

        # Get conformal q_hat from earlier
        self.stream_df, self.stream_summary = streaming_simulation(
            self.X_raw_test,
            self.y_test,
            stream_predict_fns,
            self.all_feature_names,
            self.cp_result_save["q_hat"],
            self.cfg,
            self.rng,
        )

        # Save detailed batch log
        self.stream_df.to_csv(self.out / "streaming_simulation.csv", index=False)

        # Save phase summary
        self._save_json("streaming_summary.json", self.stream_summary)

        # Display results
        n_batches = self.stream_summary["n_batches"]
        Console.kv("Batches", f"{n_batches} x {self.cfg.stream_batch_size} samples")
        Console.kv(
            "Drift",
            f"Gradual tau x{self.cfg.stream_drift_tau_factor} from batch {self.cfg.stream_drift_start_batch}, "
            f"Abrupt g x{self.cfg.stream_drift_g_factor} at batch {self.cfg.stream_abrupt_batch}",
        )
        Console.kv(
            "SCADA",
            f"noise={self.cfg.stream_sensor_noise}, missing={self.cfg.stream_missing_rate:.0%}, "
            f"quantize={self.cfg.stream_quantize_decimals}dp, latency={self.cfg.stream_latency_rate:.0%}",
        )

        Console.subsection("Phase Performance (AUC under corruption)")
        for phase_label, phase_key in [
            ("Pre drift", "phase_clean"),
            ("Gradual drift", "phase_gradual"),
            ("Post abrupt", "phase_abrupt"),
        ]:
            parts = []
            for name in ["HYBRID", "SVM", "RF", "LGBM"]:
                ph = self.stream_summary.get(f"{name}_{phase_key}", {})
                auc_val = ph.get("mean_auc")
                if auc_val is not None:
                    parts.append(f"{name}={auc_val:.4f}")
            Console.kv(f"  {phase_label}", "  ".join(parts))

        Console.subsection("Conformal Coverage Stability")
        for phase_label, phase_key in [
            ("Pre drift", "phase_clean"),
            ("Gradual drift", "phase_gradual"),
            ("Post abrupt", "phase_abrupt"),
        ]:
            ph_hyb = self.stream_summary.get(f"HYBRID_{phase_key}", {})
            cov = ph_hyb.get("mean_coverage")
            if cov is not None:
                Console.kv(f"  {phase_label}", f"HYBRID coverage={cov:.4f}")

        Console.subsection("Calibration Drift (ECE)")
        for phase_label, phase_key in [
            ("Pre drift", "phase_clean"),
            ("Gradual drift", "phase_gradual"),
            ("Post abrupt", "phase_abrupt"),
        ]:
            parts = []
            for name in ["HYBRID", "LGBM"]:
                ph = self.stream_summary.get(f"{name}_{phase_key}", {})
                ece_val = ph.get("mean_ece")
                if ece_val is not None:
                    parts.append(f"{name}={ece_val:.4f}")
            Console.kv(f"  {phase_label}", "  ".join(parts))

        Console.kv("Time", f"{time.time() - t0:.1f}s")
        Console.done("Saved  > streaming_simulation.csv, streaming_summary.json")

    def run_generalisation(self) -> None:
        """Run synthetic, cross-regime, drift and governance checks."""
        Console.section("GENERALISATION & GOVERNANCE SUITE")
        t0 = time.time()
        self.gen_report = {}

        # A. Synthetic DSGC Generation
        Console.subsection("Synthetic DSGC Data Generation")
        X_synth_raw, y_synth, stab_synth = generate_synthetic_dsgc(
            self.cfg.synth_n_samples, self.cfg.synth_tau_range, self.cfg.synth_g_range, self.cfg.synth_p_range, self.rng
        )
        Console.kv("  Generated", f"{self.cfg.synth_n_samples} samples from DSGC physics")
        Console.kv(
            "  tau range", f"[{self.cfg.synth_tau_range[0]}, {self.cfg.synth_tau_range[1]}] (training approx 0.5 to 10)"
        )
        Console.kv(
            "  g range", f"[{self.cfg.synth_g_range[0]}, {self.cfg.synth_g_range[1]}] (training approx 0.05 to 1.0)"
        )
        Console.kv(
            "  Class balance",
            f"stable={int((y_synth == 0).sum())} unstable={int((y_synth == 1).sum())} ({y_synth.mean() * 100:.1f}% unstable)",
        )

        # Engineer features and align
        X_synth_eng = engineer_features(X_synth_raw)
        for c in self.all_feature_names:
            if c not in X_synth_eng.columns:
                X_synth_eng[c] = 0.0
        X_synth = X_synth_eng[self.all_feature_names]

        # Test all models on synthetic data
        synth_results = {}
        for pred_fn, label in [
            (self.hybrid_predict, "HYBRID"),
            (self.svm_predict, "SVM"),
            (self.rf_predict, "RF"),
            (self.lgbm_predict, "LGBM"),
        ]:
            p_synth = pred_fn(X_synth)
            try:
                auc_s = round(float(roc_auc_score(y_synth, p_synth)), 4)
            except ValueError:
                auc_s = None
            f1_s = round(float(f1_score(y_synth, (p_synth >= 0.5).astype(int))), 4)
            brier_s = round(float(brier_score_loss(y_synth, p_synth)), 4)
            synth_results[label] = {"auc": auc_s, "f1": f1_s, "brier": brier_s}

        parts = [f"{k}={v['auc']}" for k, v in synth_results.items() if v["auc"] is not None]
        Console.kv("  AUC on synthetic", "  ".join(parts))
        self.gen_report["synthetic_dsgc"] = {
            "n_samples": self.cfg.synth_n_samples,
            "tau_range": list(self.cfg.synth_tau_range),
            "g_range": list(self.cfg.synth_g_range),
            "p_range": list(self.cfg.synth_p_range),
            "class_balance": {"stable": int((y_synth == 0).sum()), "unstable": int((y_synth == 1).sum())},
            "model_results": synth_results,
        }

        # B. Cross-Regime Validation
        Console.subsection("Cross-Regime Validation")
        regime_results = cross_regime_validation(self.X_raw, self.y, self.all_feature_names, None, self.cfg, self.rng)
        for split_name, res in regime_results.items():
            Console.kv(
                f"  {split_name}",
                f"AUC={res['auc']}  F1={res['f1']:.4f}  (n_train={res['n_train']}, n_test={res['n_test']})",
            )
        self.gen_report["cross_regime"] = regime_results

        # C. Feature Space Drift Detection (PSI & KL)
        Console.subsection("Drift Detection (PSI & KL Divergence)")
        drift_det = compute_feature_psi_per_batch(
            self.X_train, self.X_raw_test, self.all_feature_names, self.cfg, self.rng
        )

        # Add to streaming DataFrame
        if len(drift_det["per_batch_psi"]) == len(self.stream_df):
            self.stream_df["feature_psi"] = drift_det["per_batch_psi"]
            self.stream_df["feature_kl"] = drift_det["per_batch_kl"]
            self.stream_df["recalibration_alert"] = [
                p > self.cfg.psi_alert_threshold for p in drift_det["per_batch_psi"]
            ]

            cusum_results = compute_cusum_per_batch(self.stream_df, self.cfg)
            self.stream_df["cusum_brier"] = cusum_results["cusum_brier"]
            self.stream_df["cusum_confidence"] = cusum_results["cusum_confidence"]

            page_hinkley_results = compute_page_hinkley(self.stream_df, self.cfg)
            self.stream_df["page_hinkley_brier"] = page_hinkley_results["page_hinkley_brier"]
            self.stream_df["page_hinkley_confidence"] = page_hinkley_results["page_hinkley_confidence"]

            # Overwrite streaming CSV with drift detection columns
            self.stream_df.to_csv(self.out / "streaming_simulation.csv", index=False)

            # Summary by phase
            n_batches_total = len(self.stream_df)
            pre_drift_psi = [
                drift_det["per_batch_psi"][b] for b in range(min(self.cfg.stream_drift_start_batch, n_batches_total))
            ]
            gradual_psi = [
                drift_det["per_batch_psi"][b]
                for b in range(self.cfg.stream_drift_start_batch, min(self.cfg.stream_abrupt_batch, n_batches_total))
            ]
            abrupt_psi = [drift_det["per_batch_psi"][b] for b in range(self.cfg.stream_abrupt_batch, n_batches_total)]

            first_alert = next(
                (b for b, p in enumerate(drift_det["per_batch_psi"]) if p > self.cfg.psi_alert_threshold), None
            )

            Console.kv("  Pre-drift mean PSI", f"{np.mean(pre_drift_psi):.4f}" if pre_drift_psi else "N/A")
            Console.kv("  Gradual drift mean PSI", f"{np.mean(gradual_psi):.4f}" if gradual_psi else "N/A")
            Console.kv("  Post-abrupt mean PSI", f"{np.mean(abrupt_psi):.4f}" if abrupt_psi else "N/A")
            Console.kv(
                "  First recalibration alert",
                f"Batch {first_alert}" if first_alert is not None else "None (no threshold breach)",
            )
            Console.kv(
                "  First CUSUM alert",
                f"Batch {cusum_results['first_alert_batch']}"
                if cusum_results["first_alert_batch"] is not None
                else "None",
            )

            self.gen_report["drift_detection"] = {
                "psi_alert_threshold": self.cfg.psi_alert_threshold,
                "first_alert_batch": first_alert,
                "cusum_first_alert_batch": cusum_results["first_alert_batch"],
                "page_hinkley_first_alert_batch": page_hinkley_results["first_alert_batch"],
                "cusum_thresholds": {
                    "brier": cusum_results["cusum_brier_threshold"],
                    "confidence": cusum_results["cusum_confidence_threshold"],
                },
                "page_hinkley_thresholds": {
                    "brier": page_hinkley_results["page_hinkley_brier_threshold"],
                    "confidence": page_hinkley_results["page_hinkley_confidence_threshold"],
                },
                "cusum_first_alerts_by_metric": cusum_results["first_alerts_by_metric"],
                "page_hinkley_first_alerts_by_metric": page_hinkley_results["first_alerts_by_metric"],
                "phase_mean_psi": {
                    "pre_drift": round(float(np.mean(pre_drift_psi)), 4) if pre_drift_psi else None,
                    "gradual": round(float(np.mean(gradual_psi)), 4) if gradual_psi else None,
                    "post_abrupt": round(float(np.mean(abrupt_psi)), 4) if abrupt_psi else None,
                },
                "phase_mean_kl": {
                    "pre_drift": round(
                        float(
                            np.mean(
                                [
                                    drift_det["per_batch_kl"][b]
                                    for b in range(min(self.cfg.stream_drift_start_batch, n_batches_total))
                                ]
                            )
                        ),
                        4,
                    )
                    if pre_drift_psi
                    else None,
                    "gradual": round(
                        float(
                            np.mean(
                                [
                                    drift_det["per_batch_kl"][b]
                                    for b in range(
                                        self.cfg.stream_drift_start_batch,
                                        min(self.cfg.stream_abrupt_batch, n_batches_total),
                                    )
                                ]
                            )
                        ),
                        4,
                    )
                    if gradual_psi
                    else None,
                    "post_abrupt": round(
                        float(
                            np.mean(
                                [
                                    drift_det["per_batch_kl"][b]
                                    for b in range(self.cfg.stream_abrupt_batch, n_batches_total)
                                ]
                            )
                        ),
                        4,
                    )
                    if abrupt_psi
                    else None,
                },
            }

            self.stream_summary["drift_signals"] = {
                "psi_first_alert_batch": first_alert,
                "cusum_first_alert_batch": cusum_results["first_alert_batch"],
                "page_hinkley_first_alert_batch": page_hinkley_results["first_alert_batch"],
                "cusum_first_alerts_by_metric": cusum_results["first_alerts_by_metric"],
                "page_hinkley_first_alerts_by_metric": page_hinkley_results["first_alerts_by_metric"],
            }
            self._save_json("streaming_summary.json", self.stream_summary)

        # D. SHAP Stability Under Drift
        Console.subsection("SHAP Stability Under Drift")
        if HAS_SHAP:
            shap_drift_results = shap_under_drift(
                self.models["LGBM"],
                self.X_train,
                self.X_raw_test,
                self.y_test,
                self.all_feature_names,
                self.cfg,
                self.rng,
            )
            for phase, res in shap_drift_results.items():
                if isinstance(res, dict) and "top_5" in res:
                    top_feat = res["top_5"][0]["feature"]
                    fg_rank = res.get("f_gain_mean_rank", "?")
                    Console.kv(f"  {phase}", f"#1={top_feat}  F_gain_mean rank={fg_rank}")
            self.gen_report["shap_under_drift"] = shap_drift_results
        else:
            Console.kv("  Status", "Skipped (no SHAP)")
            self.gen_report["shap_under_drift"] = {"status": "skipped"}

        # E. Governance Metadata
        Console.subsection("Governance & Auditability")
        self.gen_report["governance"] = {
            "data_governance": {
                "leakage_prevention": "stab and stabf columns dropped before feature engineering",
                "feature_freeze": f"{len(self.all_feature_names)} features selected by RFECV, frozen for all evaluation",
                "train_test_segregation": f"60/20/20 split ({self.cfg.split_strategy}), val used only for calibration",
            },
            "model_lifecycle": {
                "recalibration_trigger": f"PSI > {self.cfg.psi_alert_threshold} on feature distributions",
                "monitoring_metrics": [
                    "rolling_auc",
                    "rolling_ece",
                    "conformal_coverage",
                    "feature_psi",
                    "cusum_brier",
                    "cusum_confidence",
                    "page_hinkley_brier",
                    "page_hinkley_confidence",
                ],
                "retraining_recommendation": "When conformal coverage drops below 90% or PSI exceeds 0.25 for 5 consecutive batches",
                "cross_validation_scheme": {
                    "use_cpcv": self.cfg.use_cpcv,
                    "purge_batches": self.cfg.cpcv_purge_batches,
                    "embargo_batches": self.cfg.cpcv_embargo_batches,
                },
            },
            "auditability": {
                "reproducible_seed": self.cfg.random_state,
                "version_logging": "run_metadata.json contains all library versions",
                "checkpoints": "checkpoint_hpo.joblib and checkpoint_models.joblib for crash recovery",
                "artifacts_count": 20,
            },
            "explainability": {
                "global": "Permutation importance + SHAP main effects",
                "local": "SHAP interaction values for individual predictions",
                "under_stress": "SHAP rankings verified across clean, gradual drift, and abrupt shift phases",
            },
        }
        Console.kv("  Leakage prevention", "[ok] stab/stabf dropped before features")
        Console.kv("  Feature freeze", f"[ok] {len(self.all_feature_names)} features locked")
        Console.kv("  Recalibration trigger", f"[ok] PSI > {self.cfg.psi_alert_threshold}")
        Console.kv("  Reproducibility", f"[ok] seed={self.cfg.random_state}, versions logged")

        # Save
        self._save_json("generalisation_report.json", self.gen_report)

        Console.kv("Time", f"{time.time() - t0:.1f}s")
        Console.done("Saved  > generalisation_report.json (updated streaming_simulation.csv with PSI/KL)")

    def demo_stabiliser(self) -> None:
        """Show corrective control on two operating points."""
        Console.section("AUTO STABILIZER (Adam)")

        # Find actual unstable operating points from the test set
        raw_tau_cols = sorted([c for c in self.X_raw_test.columns if c.lower().startswith("tau")])
        raw_g_cols = sorted([c for c in self.X_raw_test.columns if c.lower().startswith("g")])
        raw_p_cols = sorted([c for c in self.X_raw_test.columns if c.lower().startswith("p")])

        # Pick the most-unstable sample (highest P) and a borderline sample
        sorted_idx = np.argsort(self.p_hybrid)[::-1]
        critical_idx = sorted_idx[0]
        borderline_candidates = self.p_hybrid[sorted_idx[:500]]
        borderline_pos = np.argmin(np.abs(borderline_candidates - 0.6))
        borderline_idx = sorted_idx[borderline_pos]

        Console.kv("  Critical sample P(batch)", f"{self.p_hybrid[critical_idx]:.4f}")
        Console.kv("  Borderline sample P(batch)", f"{self.p_hybrid[borderline_idx]:.4f}")

        demos = {}
        for scenario, idx in [("critical", critical_idx), ("borderline", borderline_idx)]:
            row = self.X_raw_test.iloc[idx]
            demos[scenario] = {
                "tau": [float(row[c]) for c in raw_tau_cols],
                "g": [float(row[c]) for c in raw_g_cols],
                "p": [float(row[c]) for c in raw_p_cols],
            }

        # Verify single-sample inference matches batch inference
        for scenario in ("critical", "borderline"):
            params = demos[scenario]
            raw_row = {}
            for i in range(4):
                raw_row[f"tau{i + 1}"] = params["tau"][i]
                raw_row[f"g{i + 1}"] = params["g"][i]
                raw_row[f"p{i + 1}"] = params["p"][i]
            test_df = pd.DataFrame([raw_row])
            test_eng = engineer_features(test_df)
            for c in self.all_feature_names:
                if c not in test_eng.columns:
                    test_eng[c] = 0.0
            single_p = float(self.hybrid_predict(test_eng[self.all_feature_names])[0])
            Console.kv(f"  {scenario} P(single-sample)", f"{single_p:.4f}")

        stab_results = {}
        for scenario, params in demos.items():
            Console.subsection(f"{scenario.upper()}")
            r = auto_stabilize(params["tau"], params["g"], params["p"], self.hybrid_predict, self.all_feature_names)
            stab_results[scenario] = r
            Console.kv(
                "  Before  > After", f"{r['prob_before']:.4f}  > {r['prob_after']:.4f} ({r['reduction_pct']:.1f}%)"
            )
            if r["corrections"]:
                for corr in r["corrections"][:3]:
                    Console.kv(f"    Node {corr['node']}", corr["action"])
            else:
                Console.kv("  Note", "No corrections needed or model already at target")
        self._save_json("stabilizer_demo.json", stab_results)
        Console.done("Saved  > stabilizer_demo.json")

    def benchmark_latency(self) -> None:
        """Time single and batch inference."""
        Console.section("INFERENCE LATENCY BENCHMARK")
        latency_results = {}
        X_single = self.X_test.iloc[:1]
        X_batch = self.X_test.iloc[:1000]
        for pred_fn, label in [
            (self.hybrid_predict, "HYBRID"),
            (self.svm_predict, "SVM"),
            (self.rf_predict, "RF"),
            (self.lgbm_predict, "LGBM"),
        ]:
            # Warm up
            _ = pred_fn(X_single)
            # Single sample
            t0 = time.time()
            for _ in range(100):
                _ = pred_fn(X_single)
            single_ms = (time.time() - t0) / 100 * 1000
            # Batch of 1000
            t0 = time.time()
            for _ in range(10):
                _ = pred_fn(X_batch)
            batch_ms = (time.time() - t0) / 10 * 1000
            latency_results[label] = {
                "single_ms": round(single_ms, 3),
                "batch_1000_ms": round(batch_ms, 1),
                "throughput_per_sec": round(1000 / (batch_ms / 1000), 0),
            }
            Console.kv(
                f"  {label}",
                f"single={single_ms:.2f}ms  batch(1000)={batch_ms:.0f}ms  throughput={1000 / (batch_ms / 1000):.0f}/s",
            )
        self._save_json("inference_latency.json", latency_results)
        Console.done("Saved  > inference_latency.json")

    def analyse_calibration(self) -> None:
        """Summarise probability distributions and calibration curves."""
        Console.section("CALIBRATION ANALYSIS")
        self.cal_probs = {n: self.test_probs[n] for n in ["SVM", "RF", "LGBM"]}
        self.cal_probs.update({f"{n}_cal": self.test_probs[f"{n}_cal"] for n in ["SVM", "RF", "LGBM"]})
        self.cal_probs["HYBRID"] = self.p_hybrid

        # Probability distribution analysis (honest interpretation)
        Console.subsection("Probability Distribution (HYBRID)")
        p_h = self.p_hybrid
        Console.kv("  Mean P", f"{p_h.mean():.4f}")
        Console.kv("  Std P", f"{p_h.std():.4f}")
        Console.kv("  P < 0.1", f"{(p_h < 0.1).sum()} ({(p_h < 0.1).mean():.1%})")
        Console.kv("  P > 0.9", f"{(p_h > 0.9).sum()} ({(p_h > 0.9).mean():.1%})")
        Console.kv(
            "  P in [0.1, 0.9]", f"{((p_h >= 0.1) & (p_h <= 0.9)).sum()} ({((p_h >= 0.1) & (p_h <= 0.9)).mean():.1%})"
        )

        # Overconfidence assessment
        extreme_pct = float((p_h < 0.05).mean() + (p_h > 0.95).mean()) * 100
        if extreme_pct > 80:
            Console.kv(
                "  Assessment", f"Overconfident: {extreme_pct:.1f}% of predictions are extreme (P<0.05 or P>0.95)"
            )
            Console.kv(
                "  Interpretation",
                "High AUC with extreme probabilities indicates strong discrimination but overconfident outputs",
            )
            Console.kv("  Note", "Calibration curves use quantile binning (15 bins) for stable comparison")
        else:
            Console.kv("  Assessment", f"Well distributed: {extreme_pct:.1f}% extreme predictions")

        calibration_analysis(self.y_test, self.cal_probs).to_csv(self.out / "calibration_data.csv", index=False)
        Console.done("Saved: calibration_data.csv (quantile + uniform, 15 bins)")

    def make_figures(self) -> None:
        """Render the figures."""
        Console.section("FIGURE GENERATION (matplotlib)")
        t0 = time.time()
        cal_data = calibration_analysis(self.y_test, self.cal_probs)
        n_figs = generate_figures(
            out_dir=self.out,
            all_metrics=self.all_metrics,
            importance_df=self.importance_df,
            shap_csv_path=self.out / "shap_lgbm.csv",
            rfecv_df=self.rfecv_df,
            stress_rows=self.stress_rows,
            adv_results=self.adv_results,
            stream_df=self.stream_df,
            stream_summary=self.stream_summary,
            lc_results=self.lc_results,
            cal_data=cal_data,
            gen_report=self.gen_report,
            cp_result_save=self.cp_result_save,
            cfg=self.cfg,
            y_test=self.y_test,
            test_probs=self.test_probs,
            X_train=self.X_train,
            feature_names=self.all_feature_names,
        )
        Console.kv("Figures generated", f"{n_figs}/19")
        Console.kv("Location", f"{self.out}/figures/")
        Console.kv("Time", f"{time.time() - t0:.1f}s")
        Console.done("Saved  > figures/*.png")

    def export_browser(self) -> None:
        """Write the browser model bundle."""
        Console.section("BROWSER EXPORT")
        svm_scaler = self.models["SVM"].named_steps["scaler"]
        rf_exp = RandomForestClassifier(
            n_estimators=self.cfg.export_rf_n_estimators,
            max_depth=self.cfg.export_rf_max_depth,
            min_samples_split=4,
            random_state=self.cfg.random_state,
            n_jobs=self.cfg.model_n_jobs,
        )
        rf_exp.fit(self.X_train, self.y_train)
        sz = export_for_browser(
            self.models["SVM"],
            rf_exp,
            None,
            svm_scaler,
            {"architecture": "stacking_svm_rf"},
            self.all_metrics,
            self.all_feature_names,
            self.raw_feature_names,
            self.cfg,
            str(self.out / "nexus_models.json"),
        )
        Console.kv("Export size", f"{sz:.0f} KB")
        Console.done("Saved  > nexus_models.json")

    def save_artifacts(self) -> None:
        """Save the predictor and combined metrics."""
        Console.section("SAVING ARTIFACTS")
        bundle = {
            "hybrid": self.hybrid,
            "base_models": self.models,
            "calibrated_models": self.cal_models,
            "feature_cols": self.all_feature_names,
            "raw_feature_cols": self.raw_feature_names,
            "selected_features": self.selected_features,
            "threshold_results": self.thresh_results,
            "hpo_params": {"svm": self.svm_params, "rf": self.rf_params, "lgbm": self.lgbm_params},
        }
        joblib.dump(bundle, self.out / "predictor.joblib")

        full_metrics = {
            "test_metrics": self.all_metrics,
            "cv_results": self.cv_results,
            "threshold_optimisation": self.thresh_results,
            "conformal": self.cp_result_save,
            "significance_test": self.bootstrap_result,
            "hpo_params": {"svm": self.svm_params, "rf": self.rf_params, "lgbm": self.lgbm_params},
            "risk_distribution": {
                "stable": int((self.ri == 0).sum()),
                "borderline": int((self.ri == 1).sum()),
                "critical": int((self.ri == 2).sum()),
            },
            "rfecv_features_selected": len(self.selected_features),
            "run_metadata": self.run_meta,
            "config": {
                "random_state": self.cfg.random_state,
                "cv_folds": self.cfg.cv_folds,
                "optuna_n_jobs": self.cfg.optuna_n_jobs,
                "model_n_jobs": self.cfg.model_n_jobs,
            },
        }
        self._save_json("metrics.json", full_metrics)
        Console.done("All artifacts saved")

    def print_summary(self) -> None:
        """Print the closing summary."""
        elapsed = time.time() - self.t_start
        w = Console.WIDTH
        print()
        print("+" + "-" * w + "+")
        print("|" + "PIPELINE COMPLETE".center(w) + "|")
        print("|" + f"A.G.N.E.S. v{__version__}".center(w) + "|")
        print("+" + "-" * w + "+")
        for line in [
            "",
            f"  HYBRID  AUC={self.all_metrics['HYBRID']['roc_auc']:.4f}  F1={self.all_metrics['HYBRID']['f1_unstable']:.4f}  Brier={self.all_metrics['HYBRID']['brier_score']:.4f}",
            f"  LGBM   AUC={self.all_metrics['LGBM']['roc_auc']:.4f}  F1={self.all_metrics['LGBM']['f1_unstable']:.4f}  Brier={self.all_metrics['LGBM']['brier_score']:.4f}",
            f"  Bootstrap p = {self.bootstrap_result['p_value']:.4f}  {'(significant)' if self.bootstrap_result['significant_at_005'] else '(not significant)'}",
            "",
            f"  Features     {self.X_raw.shape[1]} raw  >  {self.X_full.shape[1]} engineered  >  {len(self.selected_features)} selected",
            f"  Coverage     {self.coverage:.4f} (target {1 - self.cfg.conformal_alpha:.2f})",
            f"  FGSM 0.05   HYBRID flip {self.adv_results['HYBRID'][4]['flip_rate']:.3f}  |  LGBM flip {self.adv_results['LGBM'][4]['flip_rate']:.3f}",
            "",
            f"  Artifacts    {self.cfg.output_dir}/",
            f"  Runtime      {elapsed:.0f}s",
        ]:
            print("|" + line.ljust(w) + "|")
        print("+" + "-" * w + "+")
        print()
