"""Model export and checkpoints.

What it does: Saves a small JSON model for the browser, and checkpoints of finished stages.
Changed from v4.2: Moved unchanged, except that the student number was removed.
Why: The website needs plain JSON because a browser cannot load Python model files.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np


def export_for_browser(
    svm_model, rf_model, lgbm_model, scaler, hybrid_info, metrics, feature_names, raw_feature_names, cfg, output_path
):
    svm_core = svm_model
    if hasattr(svm_model, "named_steps"):
        svm_core = svm_model.named_steps.get("svm", svm_model)
    if hasattr(svm_core, "estimator"):
        inner = svm_core.estimator
        if hasattr(inner, "named_steps"):
            svm_core = inner.named_steps.get("svm", inner)

    n_sv = len(svm_core.support_vectors_)
    n_keep = min(cfg.export_max_svs, n_sv)
    sv_imp = np.abs(svm_core.dual_coef_[0])
    top_idx = np.argsort(sv_imp)[-n_keep:]

    svm_export = {
        "sv": [[round(float(x), 4) for x in svm_core.support_vectors_[i]] for i in top_idx],
        "dc": [round(float(svm_core.dual_coef_[0][i]), 5) for i in top_idx],
        "b": round(float(svm_core.intercept_[0]), 6),
        "gamma": round(float(svm_core._gamma), 6),
        "n_sv": n_keep,
    }

    # Unwrap RF to find the actual RandomForestClassifier with .estimators_
    rf_core = rf_model
    for _ in range(5):  # max unwrap depth
        if hasattr(rf_core, "estimators_"):
            break
        if hasattr(rf_core, "estimator"):
            rf_core = rf_core.estimator
        elif hasattr(rf_core, "base_estimator"):
            rf_core = rf_core.base_estimator
        else:
            break
    rf_trees = []
    for est in rf_core.estimators_[: cfg.export_rf_n_estimators]:
        t = est.tree_
        rf_trees.append(
            [
                {
                    "f": int(t.feature[i]),
                    "t": round(float(t.threshold[i]), 5),
                    "l": int(t.children_left[i]),
                    "r": int(t.children_right[i]),
                    "v": [round(float(vv), 1) for vv in t.value[i][0]],
                }
                for i in range(t.node_count)
            ]
        )

    export = {
        "engine": "A.G.N.E.S. v4.1",
        "author": "Husain Ali Al Hashem",
        "institution": "University of Portsmouth",
        "scaler": {
            "mean": [round(float(x), 6) for x in scaler.mean_],
            "scale": [round(float(x), 6) for x in scaler.scale_],
            "names": raw_feature_names,
        },
        "features": feature_names,
        "raw_features": raw_feature_names,
        "svm": svm_export,
        "rf": {"trees": rf_trees, "n_classes": 2},
        "hybrid_info": hybrid_info,
        "metrics": metrics,
    }

    with open(output_path, "w") as f:
        json.dump(export, f, separators=(",", ":"))
    return os.path.getsize(output_path) / 1024


def save_checkpoint(out_dir: Path, stage: str, data: dict):
    """Save stage-wise checkpoint for crash resilience."""
    cp_path = out_dir / f"checkpoint_{stage}.joblib"
    joblib.dump({"stage": stage, "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), **data}, cp_path)
    return cp_path
