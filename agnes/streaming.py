"""Streaming deployment simulation with drift and sensor corruption.

What it does: Replays the test set as 120 batches, shifts tau and g, then corrupts the
    readings.
Changed from v4.2: Moved unchanged.
Why: It imitates deployment. Limit: labels are not recomputed after tau and g are shifted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from .evaluation import expected_calibration_error, risk_index
from .features import engineer_features


def streaming_simulation(X_raw_test, y_test, predict_fns, feature_names, conformal_q_hat, cfg, rng):
    """
    Three-layer real-time deployment simulation.

    Layer 1: STREAMING REPLAY
      Replays test data as time-ordered batches, logging per-batch
      predictions, risk levels, and conformal coverage.

    Layer 2: CONCEPT DRIFT
      Gradual drift: tau scales linearly from 1.0 to drift_tau_factor,
      simulating aging inverters with increasing reaction times.
      Abrupt shift: at batch=abrupt_batch, g drops by drift_g_factor,
      simulating sudden network reconfiguration.

    Layer 3: SCADA CORRUPTION
      Gaussian sensor noise, ADC quantisation, missing values
      (forward-filled), and measurement latency (stale predictions).
    """
    n = len(X_raw_test)
    bs = cfg.stream_batch_size
    n_batches = n // bs

    # Pre-compute conformal threshold for singleton/ambiguous classification
    q_hat = conformal_q_hat

    batch_log = []
    prev_probs = {name: None for name in predict_fns}  # for latency simulation

    for b in range(n_batches):
        idx_start = b * bs
        idx_end = idx_start + bs
        X_batch_raw = X_raw_test.iloc[idx_start:idx_end].copy()
        y_batch = y_test[idx_start:idx_end]

        # Layer 2: Concept Drift
        # Gradual drift: tau increases linearly after drift_start_batch
        tau_cols = [c for c in X_batch_raw.columns if c.lower().startswith("tau")]
        g_cols = [c for c in X_batch_raw.columns if c.lower().startswith("g")]

        drift_factor_tau = 1.0
        drift_factor_g = 1.0
        drift_type = "none"

        if b >= cfg.stream_drift_start_batch:
            # y_batch keeps its original labels here. Real drift could change the true stability too.
            # Gradual tau drift (aging inverters)
            progress = min((b - cfg.stream_drift_start_batch) / max(n_batches - cfg.stream_drift_start_batch, 1), 1.0)
            drift_factor_tau = 1.0 + progress * (cfg.stream_drift_tau_factor - 1.0)
            if tau_cols:
                X_batch_raw[tau_cols] = X_batch_raw[tau_cols] * drift_factor_tau
            drift_type = "gradual"

        if b >= cfg.stream_abrupt_batch:
            # Abrupt g shift (network reconfiguration)
            drift_factor_g = cfg.stream_drift_g_factor
            if g_cols:
                X_batch_raw[g_cols] = X_batch_raw[g_cols] * drift_factor_g
            drift_type = "abrupt" if b == cfg.stream_abrupt_batch else "gradual+abrupt"

        # Feature engineering on drifted raw data
        X_batch_eng = engineer_features(X_batch_raw)
        for c in feature_names:
            if c not in X_batch_eng.columns:
                X_batch_eng[c] = 0.0
        X_batch = X_batch_eng[feature_names]

        # Layer 3: SCADA Corruption
        # NOTE: "SCADA" is grid telemetry terminology, but the corruptions
        # below (noise, quantisation, missing values, latency) are GENERAL
        # and apply to any sensor / telemetry pipeline.
        X_corrupted = X_batch.copy()

        # 3a. Gaussian sensor noise
        noise = rng.normal(0, cfg.stream_sensor_noise, size=X_corrupted.shape)
        feat_std = X_corrupted.std(axis=0).values.copy()
        feat_std[feat_std == 0] = 1e-9
        X_corrupted.iloc[:, :] = X_corrupted.values + noise * feat_std[None, :]

        # 3b. ADC quantisation
        X_corrupted = X_corrupted.round(cfg.stream_quantize_decimals)

        # 3c. Missing values (random dropout  > forward fill)
        missing_mask = rng.random(size=X_corrupted.shape) < cfg.stream_missing_rate
        X_corrupted = X_corrupted.mask(missing_mask)
        X_corrupted = X_corrupted.ffill().bfill().fillna(0.0)

        # Inference on all models
        batch_entry = {
            "batch": b,
            "n_samples": bs,
            "drift_type": drift_type,
            "drift_factor_tau": round(drift_factor_tau, 4),
            "drift_factor_g": round(drift_factor_g, 4),
        }

        for name, pred_fn in predict_fns.items():
            # Clean inference (no SCADA corruption)
            p_clean = pred_fn(X_batch)

            # Corrupted inference (with SCADA imperfections)
            p_corrupt = pred_fn(X_corrupted)

            # 3d. Latency simulation: some predictions use stale values
            if prev_probs[name] is not None and len(prev_probs[name]) == bs:
                latency_mask = rng.random(bs) < cfg.stream_latency_rate
                p_corrupt[latency_mask] = prev_probs[name][latency_mask]
            prev_probs[name] = p_corrupt.copy()

            # Metrics: clean
            try:
                auc_clean = float(roc_auc_score(y_batch, p_clean))
            except ValueError:
                auc_clean = None
            brier_clean = float(brier_score_loss(y_batch, p_clean))
            ece_clean = float(expected_calibration_error(y_batch, p_clean))

            # Metrics: corrupted
            try:
                auc_corrupt = float(roc_auc_score(y_batch, p_corrupt))
            except ValueError:
                auc_corrupt = None
            brier_corrupt = float(brier_score_loss(y_batch, p_corrupt))
            ece_corrupt = float(expected_calibration_error(y_batch, p_corrupt))

            # Risk index
            ri = risk_index(p_corrupt, 0.15, 0.60)
            n_stable = int((ri == 0).sum())
            n_border = int((ri == 1).sum())
            n_critical = int((ri == 2).sum())

            # Conformal coverage
            # Check if true label falls in conformal prediction set
            conf_correct = 0
            conf_singleton = 0
            conf_ambiguous = 0
            for i in range(bs):
                pset = set()
                if (1 - p_corrupt[i]) <= q_hat:
                    pset.add(1)
                if p_corrupt[i] <= q_hat:
                    pset.add(0)
                if len(pset) == 0:
                    pset.add(1 if p_corrupt[i] >= 0.5 else 0)
                if y_batch[i] in pset:
                    conf_correct += 1
                if len(pset) == 1:
                    conf_singleton += 1
                else:
                    conf_ambiguous += 1

            batch_entry[f"{name}_auc_clean"] = round(auc_clean, 4) if auc_clean else None
            batch_entry[f"{name}_auc_corrupt"] = round(auc_corrupt, 4) if auc_corrupt else None
            batch_entry[f"{name}_brier_clean"] = round(brier_clean, 4)
            batch_entry[f"{name}_brier_corrupt"] = round(brier_corrupt, 4)
            batch_entry[f"{name}_ece_clean"] = round(ece_clean, 4)
            batch_entry[f"{name}_ece_corrupt"] = round(ece_corrupt, 4)
            batch_entry[f"{name}_risk_stable"] = n_stable
            batch_entry[f"{name}_risk_border"] = n_border
            batch_entry[f"{name}_risk_critical"] = n_critical
            batch_entry[f"{name}_confidence_mean"] = round(float(np.maximum(p_corrupt, 1.0 - p_corrupt).mean()), 4)
            batch_entry[f"{name}_conf_coverage"] = round(conf_correct / bs, 4)
            batch_entry[f"{name}_conf_singleton"] = round(conf_singleton / bs, 4)
            batch_entry[f"{name}_conf_ambiguous"] = round(conf_ambiguous / bs, 4)

        batch_log.append(batch_entry)

    # Compute rolling window summaries
    df = pd.DataFrame(batch_log)
    w = cfg.stream_rolling_window
    summary = {"n_batches": n_batches, "batch_size": bs}

    for name in predict_fns:
        # Rolling metrics
        auc_col = f"{name}_auc_corrupt"
        ece_col = f"{name}_ece_corrupt"
        brier_col = f"{name}_brier_corrupt"
        conf_mean_col = f"{name}_confidence_mean"
        cov_col = f"{name}_conf_coverage"

        if auc_col in df.columns:
            df[f"{name}_rolling_auc"] = df[auc_col].rolling(w, min_periods=1).mean().round(4)
            df[f"{name}_rolling_ece"] = df[ece_col].rolling(w, min_periods=1).mean().round(4)
            df[f"{name}_rolling_brier"] = df[brier_col].rolling(w, min_periods=1).mean().round(4)
            df[f"{name}_rolling_confidence"] = df[conf_mean_col].rolling(w, min_periods=1).mean().round(4)
            df[f"{name}_rolling_coverage"] = df[cov_col].rolling(w, min_periods=1).mean().round(4)

        # Phase summaries
        pre_drift = df[df["batch"] < cfg.stream_drift_start_batch]
        post_gradual = df[(df["batch"] >= cfg.stream_drift_start_batch) & (df["batch"] < cfg.stream_abrupt_batch)]
        post_abrupt = df[df["batch"] >= cfg.stream_abrupt_batch]

        summary[f"{name}_phase_clean"] = {
            "mean_auc": round(float(pre_drift[auc_col].mean()), 4) if len(pre_drift) > 0 else None,
            "mean_ece": round(float(pre_drift[ece_col].mean()), 4) if len(pre_drift) > 0 else None,
            "mean_brier": round(float(pre_drift[brier_col].mean()), 4) if len(pre_drift) > 0 else None,
            "mean_coverage": round(float(pre_drift[cov_col].mean()), 4) if len(pre_drift) > 0 else None,
        }
        summary[f"{name}_phase_gradual"] = {
            "mean_auc": round(float(post_gradual[auc_col].mean()), 4) if len(post_gradual) > 0 else None,
            "mean_ece": round(float(post_gradual[ece_col].mean()), 4) if len(post_gradual) > 0 else None,
            "mean_brier": round(float(post_gradual[brier_col].mean()), 4) if len(post_gradual) > 0 else None,
            "mean_coverage": round(float(post_gradual[cov_col].mean()), 4) if len(post_gradual) > 0 else None,
        }
        summary[f"{name}_phase_abrupt"] = {
            "mean_auc": round(float(post_abrupt[auc_col].mean()), 4) if len(post_abrupt) > 0 else None,
            "mean_ece": round(float(post_abrupt[ece_col].mean()), 4) if len(post_abrupt) > 0 else None,
            "mean_brier": round(float(post_abrupt[brier_col].mean()), 4) if len(post_abrupt) > 0 else None,
            "mean_coverage": round(float(post_abrupt[cov_col].mean()), 4) if len(post_abrupt) > 0 else None,
        }

    return df, summary
