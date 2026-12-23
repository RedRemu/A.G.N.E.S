"""Noise, out-of-distribution, boundary and adversarial stress tests.

What it does: Disturbs the inputs in different ways and measures how much the predictions
    change.
Changed from v4.2: Moved unchanged. These functions were in two separate parts of v4.2.
Why: A model can score well on clean data and still fall apart when sensors are slightly
    wrong.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def add_relative_noise(X, level, rng):
    if level <= 0:
        return X.copy()
    Xn = X.copy()
    std = Xn.std(axis=0).replace(0, 1e-9)
    Xn.iloc[:, :] = Xn.values + rng.normal(0, 1, size=Xn.shape) * (level * std.values)
    return Xn


def make_ood_scaled(X, scale):
    Xo = X.copy()
    for prefix in ["tau", "g"]:
        cols = [c for c in Xo.columns if c.lower().startswith(prefix)]
        if cols:
            Xo[cols] = Xo[cols] * scale
    return Xo


def boundary_sensitivity_test(X, p, predict_fn, band, perturb, rng):
    mask = (p >= band[0]) & (p <= band[1])
    if mask.sum() == 0:
        return {"band_count": 0, "flip_rate": None}
    Xb = X.loc[mask].copy()
    y0 = (p[mask] >= 0.5).astype(int)
    cols = [c for c in Xb.columns if c.lower().startswith(("tau", "g"))]
    if not cols:
        return {"band_count": int(mask.sum()), "flip_rate": None}
    sign = rng.choice([-1, 1], size=(len(Xb), len(cols)))
    Xp = Xb.copy()
    Xp[cols] = Xp[cols].values * (1.0 + perturb * sign)
    y1 = (predict_fn(Xp) >= 0.5).astype(int)
    return {"band_count": int(mask.sum()), "flip_rate": round(float((y1 != y0).mean()), 4)}


def monte_carlo_noise_test(X, y, predict_fn, level, n_trials, rng):
    aucs = []
    for _ in range(n_trials):
        pn = predict_fn(add_relative_noise(X, level, rng))
        try:
            aucs.append(roc_auc_score(y, pn))
        except ValueError:
            pass
    if not aucs:
        return {"mean_auc": None, "std_auc": None, "min_auc": None}
    return {
        "mean_auc": round(float(np.mean(aucs)), 4),
        "std_auc": round(float(np.std(aucs)), 4),
        "min_auc": round(float(np.min(aucs)), 4),
    }


def fgsm_adversarial_test(X_test, y_test, predict_fn, epsilons, feature_names, rng):
    """
    Fast Gradient Sign Method adversarial attack on tabular model.

    For each sample, computes dP/dx via finite differences and perturbs
    in the direction that maximally changes the prediction.
    Reports flip rate at each epsilon level.
    """
    results = []
    n = len(X_test)
    eps_fd = 0.001  # finite-difference step

    # Compute gradients for all features (vectorised per feature)
    # A Random Forest has no usable gradient, so nudge each feature and see how the output moves.
    # Trees are step functions, so most nudges change nothing. That is why RF looks almost immune:
    # partly real robustness, partly an attack that cannot see where to push.
    p_base = predict_fn(X_test)
    grads = np.zeros((n, len(feature_names)))

    for fi in range(len(feature_names)):
        X_pert = X_test.copy()
        X_pert.iloc[:, fi] = X_pert.iloc[:, fi] + eps_fd
        p_pert = predict_fn(X_pert)
        grads[:, fi] = (p_pert - p_base) / eps_fd

    # Sign of gradient (FGSM direction)
    sign_grads = np.sign(grads)

    # Normalise by feature std for scale-invariance
    feat_std = X_test.std(axis=0).values.copy()  # .copy() to make writable
    feat_std[feat_std == 0] = 1e-9

    y_base = (p_base >= 0.5).astype(int)

    for eps in epsilons:
        # Perturb: for unstable to stable attacks, flip sign for stable samples
        X_adv = X_test.copy()
        # Attack direction: maximise P for stable samples, minimise P for unstable
        direction = np.where(y_base[:, None] == 0, 1, -1)  # attack towards wrong class
        perturbation = eps * feat_std[None, :] * sign_grads * direction
        X_adv.iloc[:, :] = X_adv.values + perturbation

        p_adv = predict_fn(X_adv)
        y_adv = (p_adv >= 0.5).astype(int)

        flip_rate = float((y_adv != y_base).mean())
        try:
            auc_adv = roc_auc_score(y_test, p_adv)
        except ValueError:
            auc_adv = None

        results.append(
            {
                "epsilon": eps,
                "flip_rate": round(flip_rate, 4),
                "auc_after_attack": round(auc_adv, 4) if auc_adv else None,
                "mean_perturbation_norm": round(float(np.linalg.norm(perturbation, axis=1).mean()), 4),
            }
        )

    return results
