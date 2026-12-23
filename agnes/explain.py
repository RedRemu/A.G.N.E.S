"""SHAP explainability, including stability under drift.

What it does: Measures how much each feature pushes the tree models towards a prediction.
Changed from v4.2: Moved unchanged. The two functions sat about 330 lines apart in v4.2.
Why: If F_gain stays on top under drift, the model is still relying on the same physics.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ._optional import HAS_SHAP, shap
from .features import engineer_features


def run_shap_analysis(models, X_test, cfg, output_dir):
    if not HAS_SHAP:
        return {"status": "skipped"}
    shap_results = {}
    n = min(cfg.shap_n_samples, len(X_test))
    rng = np.random.default_rng(cfg.random_state)
    idx = rng.choice(len(X_test), n, replace=False)
    X_sub = X_test.iloc[idx]

    for model_name in ["RF", "LGBM"]:
        if model_name not in models:
            continue
        core = models[model_name]
        if hasattr(core, "estimator"):
            core = core.estimator
        try:
            explainer = shap.TreeExplainer(core)
            sv = explainer.shap_values(X_sub)
            if isinstance(sv, list):
                sv = sv[1]
            mean_abs = np.abs(sv).mean(axis=0)
            df = pd.DataFrame({"feature": X_test.columns, "mean_abs_shap": mean_abs}).sort_values(
                "mean_abs_shap", ascending=False
            )
            df.to_csv(output_dir / f"shap_{model_name.lower()}.csv", index=False)
            shap_results[model_name] = {"top_features": df.head(10).to_dict("records"), "status": "complete"}

            if cfg.shap_interaction and n <= 300:
                try:
                    svi = explainer.shap_interaction_values(X_sub)
                    if isinstance(svi, list):
                        svi = svi[1]
                    interactions = []
                    nf = svi.shape[1]
                    for i in range(nf):
                        for j in range(i + 1, nf):
                            interactions.append(
                                {
                                    "feature_1": X_test.columns[i],
                                    "feature_2": X_test.columns[j],
                                    "mean_interaction": round(float(np.abs(svi[:, i, j]).mean()), 6),
                                }
                            )
                    int_df = pd.DataFrame(interactions).sort_values("mean_interaction", ascending=False)
                    int_df.head(20).to_csv(output_dir / f"shap_{model_name.lower()}_interactions.csv", index=False)
                    shap_results[model_name]["top_interactions"] = int_df.head(5).to_dict("records")
                except Exception as e:
                    shap_results[model_name]["interactions_error"] = str(e)
        except Exception as e:
            shap_results[model_name] = {"status": f"error: {e}"}

    with open(output_dir / "shap_summary.json", "w") as f:
        json.dump(shap_results, f, indent=2, default=str)
    return shap_results


def shap_under_drift(lgbm_model, X_train_ref, X_raw_test, y_test, feature_names, cfg, rng):
    """
    Compute SHAP feature rankings under different drift phases.

    Compares whether feature importance (and therefore model reasoning)
    remains physics-consistent across:
      - Clean (no drift)
      - Gradual drift (tau scaled up)
      - Post-abrupt (tau scaled up + g scaled down)

    If F_gain_mean stays dominant across all phases, the model's reasoning
    is robust. If it shifts, that signals fragile explainability.
    """
    if not HAS_SHAP:
        return {"status": "skipped_no_shap"}

    n_samp = min(cfg.shap_drift_n_samples, len(X_raw_test))
    idx = rng.choice(len(X_raw_test), size=n_samp, replace=False)

    phases = {}

    for phase_name, tau_factor, g_factor in [
        ("clean", 1.0, 1.0),
        ("gradual_drift", cfg.stream_drift_tau_factor, 1.0),
        ("post_abrupt", cfg.stream_drift_tau_factor, cfg.stream_drift_g_factor),
    ]:
        X_batch_raw = X_raw_test.iloc[idx].copy()
        tau_cols = [c for c in X_batch_raw.columns if c.lower().startswith("tau")]
        g_cols = [c for c in X_batch_raw.columns if c.lower().startswith("g")]

        if tau_factor != 1.0 and tau_cols:
            X_batch_raw[tau_cols] = X_batch_raw[tau_cols] * tau_factor
        if g_factor != 1.0 and g_cols:
            X_batch_raw[g_cols] = X_batch_raw[g_cols] * g_factor

        X_eng = engineer_features(X_batch_raw)
        for c in feature_names:
            if c not in X_eng.columns:
                X_eng[c] = 0.0
        X_phase = X_eng[feature_names]

        try:
            explainer = shap.TreeExplainer(lgbm_model)
            shap_values = explainer.shap_values(X_phase)
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # class 1 (unstable)

            mean_abs = np.abs(shap_values).mean(axis=0)
            ranking = sorted(zip(feature_names, mean_abs.tolist()), key=lambda x: -x[1])

            phases[phase_name] = {
                "top_5": [{"feature": f, "mean_abs_shap": round(v, 4)} for f, v in ranking[:5]],
                "f_gain_mean_rank": next((i + 1 for i, (f, _) in enumerate(ranking) if f == "F_gain_mean"), None),
                "f_gain_mean_shap": round(dict(ranking).get("F_gain_mean", 0.0), 4),
            }
        except Exception as e:
            phases[phase_name] = {"status": "error", "message": str(e)}

    return phases
