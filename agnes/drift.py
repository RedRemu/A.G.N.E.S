"""Drift detectors: PSI, KL divergence, CUSUM and Page-Hinkley.

What it does: Watches the stream and raises an alert when something seems to have changed.
Changed from v4.2: Moved, minus add_drift_detection_to_streaming, which nothing called.
Why: PSI watches the inputs. CUSUM and Page-Hinkley watch the quality of the predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import engineer_features


def _sequential_threshold(baseline_values, threshold_scale=5.0):
    baseline = np.asarray(baseline_values, dtype=float)
    baseline = baseline[np.isfinite(baseline)]
    if baseline.size == 0:
        return 0.0, 1e-6
    baseline_mean = float(np.mean(baseline))
    baseline_std = max(float(np.std(baseline, ddof=0)), 1e-6)
    return baseline_mean, threshold_scale * baseline_std


def compute_cusum_per_batch(
    stream_df, cfg, brier_col="HYBRID_rolling_brier", confidence_col="HYBRID_rolling_confidence"
):
    """
    Run one-sided CUSUM on rolling Brier and rolling confidence streams.

    Brier alerts on upward shifts (worse calibration), while confidence alerts
    on downward shifts (model becoming less certain).
    """
    baseline_end = max(5, min(int(cfg.stream_drift_start_batch), len(stream_df)))
    results = {}
    first_alerts = {}

    for label, col, direction in [
        ("brier", brier_col, "increase"),
        ("confidence", confidence_col, "decrease"),
    ]:
        if col not in stream_df.columns:
            results[f"cusum_{label}"] = [None] * len(stream_df)
            first_alerts[label] = None
            continue

        series = pd.to_numeric(stream_df[col], errors="coerce").astype(float).to_numpy()
        series = np.where(np.isfinite(series), series, np.nan)
        series = pd.Series(series).ffill().bfill().fillna(0.0).to_numpy()

        transformed = series if direction == "increase" else -series
        baseline_mean, threshold = _sequential_threshold(transformed[:baseline_end])
        # The allowance ignores small wobbles. Only a sustained shift builds up the score.
        allowance = threshold / 10.0

        cusum_scores = []
        s_pos = 0.0
        first_alert = None
        for batch_idx, value in enumerate(transformed):
            s_pos = max(0.0, s_pos + value - baseline_mean - allowance)
            score = round(float(s_pos), 4)
            cusum_scores.append(score)
            if first_alert is None and s_pos > threshold:
                first_alert = batch_idx

        results[f"cusum_{label}"] = cusum_scores
        results[f"cusum_{label}_threshold"] = round(float(threshold), 4)
        first_alerts[label] = first_alert

    valid_alerts = [v for v in first_alerts.values() if v is not None]
    results["first_alert_batch"] = min(valid_alerts) if valid_alerts else None
    results["first_alerts_by_metric"] = first_alerts
    return results


def compute_page_hinkley(stream_df, cfg, brier_col="HYBRID_rolling_brier", confidence_col="HYBRID_rolling_confidence"):
    """
    Run Page-Hinkley style monitoring using cumulative deviation from
    the running mean for rolling Brier and rolling confidence streams.
    """
    baseline_end = max(5, min(int(cfg.stream_drift_start_batch), len(stream_df)))
    results = {}
    first_alerts = {}

    for label, col, direction in [
        ("brier", brier_col, "increase"),
        ("confidence", confidence_col, "decrease"),
    ]:
        if col not in stream_df.columns:
            results[f"page_hinkley_{label}"] = [None] * len(stream_df)
            first_alerts[label] = None
            continue

        series = pd.to_numeric(stream_df[col], errors="coerce").astype(float).to_numpy()
        series = np.where(np.isfinite(series), series, np.nan)
        series = pd.Series(series).ffill().bfill().fillna(0.0).to_numpy()

        transformed = series if direction == "increase" else -series
        _, threshold = _sequential_threshold(transformed[:baseline_end])
        delta = threshold / 10.0

        ph_scores = []
        # Page-Hinkley compares each value with the running mean, not a fixed baseline. Early on that
        # mean rests on very few batches, which helps explain the false alarm at batch 9.
        cumulative = 0.0
        cumulative_min = 0.0
        running_mean = 0.0
        first_alert = None

        for batch_idx, value in enumerate(transformed, start=1):
            running_mean += (value - running_mean) / batch_idx
            cumulative += value - running_mean - delta
            cumulative_min = min(cumulative_min, cumulative)
            score = max(0.0, cumulative - cumulative_min)
            ph_scores.append(round(float(score), 4))
            if first_alert is None and score > threshold:
                first_alert = batch_idx - 1

        results[f"page_hinkley_{label}"] = ph_scores
        results[f"page_hinkley_{label}_threshold"] = round(float(threshold), 4)
        first_alerts[label] = first_alert

    valid_alerts = [v for v in first_alerts.values() if v is not None]
    results["first_alert_batch"] = min(valid_alerts) if valid_alerts else None
    results["first_alerts_by_metric"] = first_alerts
    return results


def compute_psi(train_dist, test_dist, n_bins=10):
    """
    Population Stability Index (PSI).

    Measures distribution shift between training and test data.
    PSI < 0.10  > no significant shift
    PSI 0.10 to 0.25  > moderate shift, monitor
    PSI > 0.25  > significant shift, recalibrate

    Reference: Yurdakul (2018), Statistical Properties of PSI.
    """
    # Bin edges from training distribution
    edges = np.percentile(train_dist, np.linspace(0, 100, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    train_counts = np.histogram(train_dist, bins=edges)[0]
    test_counts = np.histogram(test_dist, bins=edges)[0]

    # Add small constant to avoid division by zero / log(0)
    train_pct = (train_counts + 1e-6) / (train_counts.sum() + n_bins * 1e-6)
    test_pct = (test_counts + 1e-6) / (test_counts.sum() + n_bins * 1e-6)

    # Zero when both distributions match. Above 0.25 is the usual rule of thumb for a big shift.
    psi = np.sum((test_pct - train_pct) * np.log(test_pct / train_pct))
    return float(psi)


def compute_kl_divergence(train_dist, test_dist, n_bins=10):
    """
    Symmetrised KL divergence (Jensen Shannon style).
    Measures information-theoretic distance between distributions.
    """
    edges = np.percentile(np.concatenate([train_dist, test_dist]), np.linspace(0, 100, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf

    train_counts = np.histogram(train_dist, bins=edges)[0].astype(float) + 1e-6
    test_counts = np.histogram(test_dist, bins=edges)[0].astype(float) + 1e-6

    train_p = train_counts / train_counts.sum()
    test_q = test_counts / test_counts.sum()

    # Symmetrised: 0.5 * KL(P||Q) + 0.5 * KL(Q||P)
    kl_pq = np.sum(train_p * np.log(train_p / test_q))
    kl_qp = np.sum(test_q * np.log(test_q / train_p))
    return float(0.5 * kl_pq + 0.5 * kl_qp)


def compute_feature_psi_per_batch(X_train, X_raw_test, feature_names, cfg, rng):
    """
    Compute actual feature space PSI for each streaming phase.

    This is the rigorous version: compares the per-feature distribution
    of each batch against the training data using the full PSI formula.
    Returns per-phase aggregate PSI.
    """
    tau_cols = [c for c in X_raw_test.columns if c.lower().startswith("tau")]
    g_cols = [c for c in X_raw_test.columns if c.lower().startswith("g")]

    bs = cfg.stream_batch_size
    n_batches = len(X_raw_test) // bs
    results = {"per_batch_psi": [], "per_batch_kl": []}

    for b in range(n_batches):
        idx_s = b * bs
        idx_e = idx_s + bs
        X_batch_raw = X_raw_test.iloc[idx_s:idx_e].copy()

        # Apply drift (same logic as streaming simulation)
        drift_factor_tau = 1.0
        drift_factor_g = 1.0
        if b >= cfg.stream_drift_start_batch:
            progress = min((b - cfg.stream_drift_start_batch) / max(n_batches - cfg.stream_drift_start_batch, 1), 1.0)
            drift_factor_tau = 1.0 + progress * (cfg.stream_drift_tau_factor - 1.0)
            if tau_cols:
                X_batch_raw[tau_cols] = X_batch_raw[tau_cols] * drift_factor_tau
        if b >= cfg.stream_abrupt_batch:
            drift_factor_g = cfg.stream_drift_g_factor
            if g_cols:
                X_batch_raw[g_cols] = X_batch_raw[g_cols] * drift_factor_g

        # Engineer features
        X_eng = engineer_features(X_batch_raw)
        for c in feature_names:
            if c not in X_eng.columns:
                X_eng[c] = 0.0
        X_batch = X_eng[feature_names]

        # Compute PSI and KL per feature, then average
        psi_per_feat = []
        kl_per_feat = []
        for fi, fname in enumerate(feature_names):
            train_vals = X_train.iloc[:, fi].values
            batch_vals = X_batch[fname].values
            psi_per_feat.append(compute_psi(train_vals, batch_vals))
            kl_per_feat.append(compute_kl_divergence(train_vals, batch_vals))

        results["per_batch_psi"].append(round(float(np.mean(psi_per_feat)), 4))
        results["per_batch_kl"].append(round(float(np.mean(kl_per_feat)), 4))

    return results
