"""Metrics, thresholds, significance testing and learning curves.

What it does: Scores predictions and picks decision thresholds.
Changed from v4.2: Moved, with one fix: the bootstrap p-value is capped at 1.
Why: The old formula counted ties on both sides and could return 1.88, which is not a valid
    probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import learning_curve as sklearn_learning_curve


def expected_calibration_error(y_true, p, n_bins=15):
    """
    Expected Calibration Error with 15 bins.

    Uses uniform binning with final bin including p=1.0.
    15 bins provides finer resolution than the standard 10,
    better capturing miscalibration in models with extreme
    probability outputs.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    # Of the cases given about 80% risk, about 80% should be unstable. ECE measures the gap.
    ece = 0.0
    for b in range(len(bins) - 1):
        lo, hi = bins[b], bins[b + 1]
        if b < len(bins) - 2:
            mask = (p >= lo) & (p < hi)
        else:
            mask = (p >= lo) & (p <= hi)  # final bin includes p=1.0
        if mask.sum() == 0:
            continue
        ece += mask.sum() * abs(y_true[mask].mean() - p[mask].mean())
    return ece / max(len(y_true), 1)


def compute_metrics(y_true, p, threshold=0.5):
    y_pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "f1_unstable": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "precision_unstable": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_unstable": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p)), 4),
        "ece": round(float(expected_calibration_error(y_true, p)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def risk_index(p, stable_thresh, critical_thresh):
    # NOTE: function itself is GENERAL (3-level bucketing of any probability).
    # The argument names (stable_thresh / critical_thresh) lean grid-themed
    # but the logic is reusable for any 3-tier risk classification.
    r = np.zeros_like(p, dtype=int)
    r[(p >= stable_thresh) & (p < critical_thresh)] = 1
    r[p >= critical_thresh] = 2
    return r


def calibration_analysis(y_true, probs_dict, n_bins=15):
    """
    Calibration curve analysis using quantile binning.

    Uses strategy='quantile' to ensure evenly populated bins, which
    produces more stable curves when models output extreme probabilities
    (near 0 or 1). This is the correct approach for well discriminating
    models where uniform bins leave most bins empty.

    Also computes uniform binning for comparison and interpretation.
    """
    rows = []
    for name, p in probs_dict.items():
        # Quantile strategy: evenly populated bins (primary)
        try:
            frac_q, pred_q = calibration_curve(y_true, p, n_bins=n_bins, strategy="quantile")
            for f, pr in zip(frac_q, pred_q):
                rows.append(
                    {
                        "model": name,
                        "strategy": "quantile",
                        "mean_predicted": round(float(pr), 4),
                        "fraction_positive": round(float(f), 4),
                    }
                )
        except ValueError:
            pass

        # Uniform strategy: equal width bins (for comparison)
        try:
            frac_u, pred_u = calibration_curve(y_true, p, n_bins=n_bins, strategy="uniform")
            for f, pr in zip(frac_u, pred_u):
                rows.append(
                    {
                        "model": name,
                        "strategy": "uniform",
                        "mean_predicted": round(float(pr), 4),
                        "fraction_positive": round(float(f), 4),
                    }
                )
        except ValueError:
            pass

    return pd.DataFrame(rows)


def optimise_thresholds(y_val, p_val, cost_fn=10.0, cost_fp=1.0):
    """
    Find optimal decision threshold and 3-level risk thresholds
    minimising expected operational cost on the validation set.

    Cost = cost_fn * FN + cost_fp * FP
    """
    # Binary threshold optimisation
    best_cost, best_thresh = np.inf, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred = (p_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        cost = cost_fn * fn + cost_fp * fp
        if cost < best_cost:
            best_cost = cost
            best_thresh = round(t, 2)

    # Youden index (sensitivity + specificity minus 1) for reference
    best_youden, youden_thresh = -1, 0.5
    for t in np.arange(0.05, 0.95, 0.01):
        y_pred = (p_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        j = sens + spec - 1
        if j > best_youden:
            best_youden = j
            youden_thresh = round(t, 2)

    # 3-level thresholds: low = where P(unstable|stable) < 5%, high = where P(stable|unstable) < 5%
    sorted_p_stable = np.sort(p_val[y_val == 0])
    sorted_p_unstable = np.sort(p_val[y_val == 1])

    risk_low = round(float(np.percentile(sorted_p_stable, 95)), 3) if len(sorted_p_stable) > 0 else 0.2
    risk_high = round(float(np.percentile(sorted_p_unstable, 5)), 3) if len(sorted_p_unstable) > 0 else 0.55

    # Guard against near-perfect models where thresholds collapse
    # If risk_low < 0.05, the model is so good that almost all stable samples
    # have P near 0, use sensible operational defaults
    if risk_low < 0.05:
        risk_low = 0.15
    if risk_high > 0.95:
        risk_high = 0.60
    # Ensure separation
    if risk_high <= risk_low + 0.05:
        risk_low = 0.15
        risk_high = 0.60

    return {
        "cost_optimal_threshold": best_thresh,
        "cost_at_optimal": best_cost,
        "youden_threshold": youden_thresh,
        "youden_index": round(best_youden, 4),
        "risk_stable_threshold": risk_low,
        "risk_critical_threshold": risk_high,
    }


def paired_bootstrap_auc_test(y_true, p1, p2, n_bootstrap=2000, seed=42):
    """
    Paired bootstrap test for AUC comparison.

    Tests H0: AUC(model1) = AUC(model2) via paired resampling.
    Returns difference, 95% CI, and two-sided p-value.

    Note: This is a bootstrap procedure, not the DeLong variance-based
    test. Named explicitly to avoid confusion in peer review.
    """
    auc1 = roc_auc_score(y_true, p1)
    auc2 = roc_auc_score(y_true, p2)
    diff = auc1 - auc2

    n = len(y_true)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, n, replace=True)
        try:
            d = roc_auc_score(y_true[idx], p1[idx]) - roc_auc_score(y_true[idx], p2[idx])
            diffs.append(d)
        except ValueError:
            pass

    diffs = np.array(diffs)
    ci_lo = np.percentile(diffs, 2.5)
    ci_hi = np.percentile(diffs, 97.5)

    # Two-sided p-value, capped at 1 because ties count on both sides
    p_value = min(1.0, 2 * min((diffs >= 0).mean(), (diffs <= 0).mean()))

    return {
        "auc_1": round(float(auc1), 6),
        "auc_2": round(float(auc2), 6),
        "diff": round(float(diff), 6),
        "ci_95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "p_value": round(float(p_value), 4),
        "significant_at_005": bool(p_value < 0.05),
    }


def compute_learning_curves(models, X_train, y_train, cfg):
    """Compute AUC vs training size for each model."""
    results = {}
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.random_state)

    for name, model in models.items():
        train_sizes, train_scores, val_scores = sklearn_learning_curve(
            model,
            X_train,
            y_train,
            train_sizes=cfg.lc_train_fracs,
            cv=cv,
            scoring="roc_auc",
            n_jobs=cfg.optuna_n_jobs,
        )
        results[name] = {
            "train_sizes": train_sizes.tolist(),
            "train_auc_mean": np.mean(train_scores, axis=1).round(4).tolist(),
            "train_auc_std": np.std(train_scores, axis=1).round(4).tolist(),
            "val_auc_mean": np.mean(val_scores, axis=1).round(4).tolist(),
            "val_auc_std": np.std(val_scores, axis=1).round(4).tolist(),
        }

    return results
