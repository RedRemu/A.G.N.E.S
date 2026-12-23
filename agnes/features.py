"""Physics-informed feature engineering and feature selection.

What it does: Builds 48 features from the 12 raw inputs, then RFECV removes the weak ones.
Changed from v4.2: Moved unchanged.
Why: Features such as tau * g hand the model a physical relationship it would otherwise have
    to discover.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

from .config import Config


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Physics-informed feature engineering for DSGC networks.

    v4 additions:
      - F_gain_i = tau_i * g_i     Feedback gain (absolute loop magnitude)
      - H_net = D_eff_std / D_eff_mean   Network heterogeneity (CV of damping)
      - V_weak = max(|p_i| / g_i)        Worst-case vulnerability index
      - F_gain aggregates (mean, std, min)
    """
    Xn = X.copy()

    tau_cols = sorted([c for c in Xn.columns if c.lower().startswith("tau")])
    g_cols = sorted([c for c in Xn.columns if c.lower().startswith("g")])
    p_cols = sorted([c for c in Xn.columns if c.lower().startswith("p")])

    # Per-node physics features
    if tau_cols and g_cols and len(tau_cols) == len(g_cols):
        for i, (tc, gc) in enumerate(zip(tau_cols, g_cols), 1):
            safe_tau = Xn[tc].replace(0, 1e-9)
            Xn[f"D_eff_{i}"] = Xn[gc] / safe_tau  # Effective damping
            Xn[f"R_{i}"] = 1.0 / safe_tau  # Responsiveness
            # Slow reaction (high tau) with strong price response (high g) overshoots and oscillates.
            Xn[f"F_gain_{i}"] = Xn[tc] * Xn[gc]  # (v4) Feedback gain

        g_mean_row = Xn[g_cols].mean(axis=1)
        for i, gc in enumerate(g_cols, 1):
            Xn[f"dg_{i}"] = Xn[gc] - g_mean_row

    # Aggregate features
    if tau_cols:
        Xn["tau_mean"] = Xn[tau_cols].mean(axis=1)
        Xn["tau_std"] = Xn[tau_cols].std(axis=1)
        Xn["tau_max"] = Xn[tau_cols].max(axis=1)
        Xn["tau_range"] = Xn[tau_cols].max(axis=1) - Xn[tau_cols].min(axis=1)

    if g_cols:
        Xn["g_mean"] = Xn[g_cols].mean(axis=1)
        Xn["g_std"] = Xn[g_cols].std(axis=1)
        Xn["g_range"] = Xn[g_cols].max(axis=1) - Xn[g_cols].min(axis=1)

    if p_cols:
        Xn["p_imbalance"] = Xn[p_cols].abs().max(axis=1)
        Xn["p_std"] = Xn[p_cols].std(axis=1)
        Xn["p_total"] = Xn[p_cols].sum(axis=1)

    # Cross-node interaction features
    d_eff_cols = [c for c in Xn.columns if c.startswith("D_eff_")]
    r_cols = [c for c in Xn.columns if c.startswith("R_")]
    f_gain_cols = [c for c in Xn.columns if c.startswith("F_gain_")]

    if d_eff_cols:
        Xn["D_eff_mean"] = Xn[d_eff_cols].mean(axis=1)
        Xn["D_eff_std"] = Xn[d_eff_cols].std(axis=1)
        Xn["D_eff_min"] = Xn[d_eff_cols].min(axis=1)
        # (v4) Network heterogeneity index
        safe_mean = Xn["D_eff_mean"].replace(0, 1e-9)
        Xn["H_net"] = Xn["D_eff_std"] / safe_mean

    if r_cols:
        Xn["R_mean"] = Xn[r_cols].mean(axis=1)
        Xn["R_min"] = Xn[r_cols].min(axis=1)

    if f_gain_cols:
        Xn["F_gain_mean"] = Xn[f_gain_cols].mean(axis=1)
        Xn["F_gain_std"] = Xn[f_gain_cols].std(axis=1)
        Xn["F_gain_min"] = Xn[f_gain_cols].min(axis=1)

    # (v4) Worst-case vulnerability: max(|p_i| / g_i)
    if p_cols and g_cols and len(p_cols) == len(g_cols):
        vuln_cols = []
        for i, (pc, gc) in enumerate(zip(p_cols, g_cols), 1):
            safe_g = Xn[gc].replace(0, 1e-9)
            col_name = f"V_{i}"
            Xn[col_name] = Xn[pc].abs() / safe_g
            vuln_cols.append(col_name)
        Xn["V_weak"] = Xn[vuln_cols].max(axis=1)
        # Drop per-node vulnerability (keep aggregate)
        Xn.drop(columns=vuln_cols, inplace=True)

    return Xn


def run_rfecv(X_train: pd.DataFrame, y_train: np.ndarray, cfg: Config) -> tuple[list[str], RFECV]:
    """
    Recursive Feature Elimination with Cross-Validation.

    Uses a lightweight RF as the estimator, targeting AUC.
    Returns the list of selected feature names.
    """
    estimator = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=cfg.random_state,
        n_jobs=cfg.model_n_jobs,
    )

    selector = RFECV(
        estimator=estimator,
        step=cfg.rfecv_step,
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=cfg.random_state),
        scoring="roc_auc",
        min_features_to_select=cfg.rfecv_min_features,
        n_jobs=cfg.optuna_n_jobs,
    )

    selector.fit(X_train, y_train)

    selected = list(X_train.columns[selector.support_])
    return selected, selector
