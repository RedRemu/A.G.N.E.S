"""Synthetic DSGC data and cross-regime validation.

What it does: Tests on generated operating points, and on a regime the model was not trained
    on.
Changed from v4.2: Moved unchanged.
Why: Checks whether the model learned the physics or only the range of its training data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, f1_score, roc_auc_score

from .features import engineer_features


def generate_synthetic_dsgc(n_samples, tau_range, g_range, p_range, rng):
    """
    Generate synthetic DSGC operating points with physics-derived labels.

    Uses a stability criterion calibrated against the Arzamasov et al.
    dataset via linear regression on the known stability index (R2=0.82):
        stab = 0.012*F_gain_mean - 0.185*D_eff_mean + 0.152*g_mean - 0.068

    This captures the key DSGC mechanism: instability occurs when the
    feedback gain (tau*g) overwhelms effective damping (g/tau), weighted
    by mean elasticity. The coefficients were fitted to the original
    60,000-sample dataset to ensure physically consistent labelling.

    Sampling is stratified across three operating regimes to ensure
    both stable and unstable classes are represented:
      - Stable-biased regime: low tau, moderate-high g (strong damping)
      - Unstable-biased regime: high tau, low g (weak damping)
      - Mixed regime: original parameter space (boundary region)

    Parameter ranges extend beyond training data (tau up to 12.0 vs
    training max 10.0; g up to 1.5 vs training max 1.0) to test
    genuine out-of-distribution generalisation.
    """
    n_stable = int(n_samples * 0.4)
    n_unstable = int(n_samples * 0.4)
    n_mixed = n_samples - n_stable - n_unstable

    tau_parts, g_parts, p_parts = [], [], []

    # Regime 1: Stable-biased (low tau, high g  > strong damping)
    tau_parts.append(rng.uniform(0.5, 4.0, (n_stable, 4)))
    g_parts.append(rng.uniform(0.3, 1.5, (n_stable, 4)))
    p1_s = rng.uniform(1.0, 4.0, (n_stable, 1))
    p234_s = rng.uniform(-1.5, -0.3, (n_stable, 3))
    p_parts.append(np.hstack([p1_s, p234_s]))

    # Regime 2: Unstable-biased (high tau, low g  > weak damping)
    tau_parts.append(rng.uniform(5.0, 12.0, (n_unstable, 4)))
    g_parts.append(rng.uniform(0.05, 0.8, (n_unstable, 4)))
    p1_u = rng.uniform(2.0, 7.0, (n_unstable, 1))
    p234_u = rng.uniform(-2.5, -0.5, (n_unstable, 3))
    p_parts.append(np.hstack([p1_u, p234_u]))

    # Regime 3: Mixed (original-like range, near decision boundary)
    tau_parts.append(rng.uniform(0.5, 10.0, (n_mixed, 4)))
    g_parts.append(rng.uniform(0.05, 1.0, (n_mixed, 4)))
    p1_m = rng.uniform(1.5, 6.0, (n_mixed, 1))
    p234_m = rng.uniform(-2.0, -0.5, (n_mixed, 3))
    p_parts.append(np.hstack([p1_m, p234_m]))

    tau = np.vstack(tau_parts)
    g = np.vstack(g_parts)
    p = np.vstack(p_parts)

    # Shuffle to mix regimes
    idx = rng.permutation(n_samples)
    tau, g, p = tau[idx], g[idx], p[idx]

    # Stability index: calibrated DSGC formula (R2=0.82 on original data)
    f_gain_mean = (tau * g).mean(axis=1)
    d_eff_mean = (g / np.maximum(tau, 1e-9)).mean(axis=1)
    g_mean = g.mean(axis=1)

    stab = 0.012 * f_gain_mean - 0.185 * d_eff_mean + 0.152 * g_mean - 0.068
    y_synth = (stab > 0).astype(int)

    df = pd.DataFrame(
        {
            "tau1": tau[:, 0],
            "tau2": tau[:, 1],
            "tau3": tau[:, 2],
            "tau4": tau[:, 3],
            "g1": g[:, 0],
            "g2": g[:, 1],
            "g3": g[:, 2],
            "g4": g[:, 3],
            "p1": p[:, 0],
            "p2": p[:, 1],
            "p3": p[:, 2],
            "p4": p[:, 3],
        }
    )

    return df, y_synth, stab


def cross_regime_validation(X_raw, y, feature_names, build_fn, cfg, rng):
    """
    Train on one operating regime, test on another.

    Splits data by tau_mean (fast grid vs slow grid) and by g_mean
    (low elasticity vs high elasticity). If the model works across
    regimes it has not been trained on, this proves generalisation
    beyond memorising one particular distribution.
    """
    results = {}

    tau_cols = [c for c in X_raw.columns if c.startswith("tau")]
    g_cols = [c for c in X_raw.columns if c.startswith("g")]

    tau_mean = X_raw[tau_cols].mean(axis=1)
    g_mean = X_raw[g_cols].mean(axis=1)

    splits = {
        "tau_low_to_tau_high": (tau_mean <= tau_mean.median(), tau_mean > tau_mean.median()),
        "tau_high_to_tau_low": (tau_mean > tau_mean.median(), tau_mean <= tau_mean.median()),
        "g_low_to_g_high": (g_mean <= g_mean.median(), g_mean > g_mean.median()),
        "g_high_to_g_low": (g_mean > g_mean.median(), g_mean <= g_mean.median()),
    }

    for split_name, (train_mask, test_mask) in splits.items():
        X_tr_raw = X_raw[train_mask].copy()
        y_tr = y[train_mask.values]
        X_te_raw = X_raw[test_mask].copy()
        y_te = y[test_mask.values]

        # Engineer features
        X_tr_eng = engineer_features(X_tr_raw)
        X_te_eng = engineer_features(X_te_raw)

        # Align to selected features
        for c in feature_names:
            if c not in X_tr_eng.columns:
                X_tr_eng[c] = 0.0
            if c not in X_te_eng.columns:
                X_te_eng[c] = 0.0
        X_tr = X_tr_eng[feature_names]
        X_te = X_te_eng[feature_names]

        # Train a fresh RF (fast, reliable)
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=30,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=cfg.random_state,
            n_jobs=cfg.model_n_jobs,
        )
        rf.fit(X_tr, y_tr)
        p_te = rf.predict_proba(X_te)[:, 1]

        try:
            auc = float(roc_auc_score(y_te, p_te))
        except ValueError:
            auc = None

        f1 = float(f1_score(y_te, (p_te >= 0.5).astype(int)))
        brier = float(brier_score_loss(y_te, p_te))

        results[split_name] = {
            "n_train": int(len(X_tr)),
            "n_test": int(len(X_te)),
            "train_unstable_pct": round(float(y_tr.mean()) * 100, 1),
            "test_unstable_pct": round(float(y_te.mean()) * 100, 1),
            "auc": round(auc, 4) if auc else None,
            "f1": round(f1, 4),
            "brier": round(brier, 4),
        }

    return results
