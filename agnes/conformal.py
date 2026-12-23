"""Split conformal prediction.

What it does: Returns a set of possible labels for each sample instead of a single guess.
Changed from v4.2: Moved unchanged.
Why: It gives a coverage promise, but only while new data looks like the calibration data.
    Drift breaks it.
"""

from __future__ import annotations

import numpy as np


def conformal_prediction(y_cal, p_cal, p_test, alpha=0.05):
    """
    Split conformal prediction for classification.

    Produces prediction sets with guaranteed 1 minus alpha marginal coverage.
    Uses nonconformity score: 1 minus P(true class).
    """
    # Calibration: compute nonconformity scores
    scores = np.where(y_cal == 1, 1 - p_cal, p_cal)  # 1 - P(correct class)

    # Quantile (with finite-sample correction)
    n = len(scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    # q_hat is how "wrong" the model may look and still have its label kept in the set.
    q_hat = np.quantile(scores, min(q_level, 1.0))

    # Test: build prediction sets
    n_test = len(p_test)
    pred_sets = []
    set_sizes = []

    for i in range(n_test):
        pset = set()
        # Check class 1 (unstable)
        if (1 - p_test[i]) <= q_hat:
            pset.add(1)
        # Check class 0 (stable)
        if p_test[i] <= q_hat:
            pset.add(0)
        if len(pset) == 0:
            # Edge case: include most likely class
            pset.add(1 if p_test[i] >= 0.5 else 0)
        pred_sets.append(pset)
        set_sizes.append(len(pset))

    set_sizes = np.array(set_sizes)

    return {
        "q_hat": round(float(q_hat), 4),
        "alpha": alpha,
        "coverage_target": 1 - alpha,
        "singleton_rate": round(float((set_sizes == 1).mean()), 4),
        "ambiguous_rate": round(float((set_sizes == 2).mean()), 4),
        "empty_rate": round(float((set_sizes == 0).mean()), 4),
        "mean_set_size": round(float(set_sizes.mean()), 4),
        "pred_sets": pred_sets,
    }
