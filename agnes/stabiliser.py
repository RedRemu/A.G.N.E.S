"""Corrective tau/g search that lowers predicted instability.

What it does: Adjusts tau and g step by step until the predicted risk drops below a target.
Changed from v4.2: Moved unchanged.
Why: It lowers the prediction of the model. That is not proof that a real grid would be
    stable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import engineer_features


def auto_stabilize(
    tau, g, p, predict_fn, feature_cols, max_iters=500, target_prob=0.15, lr=0.3, eps=0.02, beta1=0.9, beta2=0.999
):
    """
    Gradient-based controller that adjusts tau and g to reduce P(unstable).

    Uses Adam optimiser with physics-informed constraints:
      - tau can only DECREASE (faster response = more stable)
      - g can only INCREASE (stronger damping = more stable)
      - p is FIXED (power demand is not controllable)

    These constraints align with DSGC theory: instability arises from
    high tau*g feedback gain with slow response. The corrective action
    is to speed up response (lower tau) and strengthen damping (raise g).
    """
    tau_orig = list(tau)
    g_orig = list(g)
    tau_curr = list(tau)
    g_curr = list(g)
    p_fixed = list(p)
    m_adam, v_adam = np.zeros(8), np.zeros(8)
    adam_eps = 1e-8
    curr_lr = lr

    def get_prob(t, gv):
        raw = {}
        for i in range(4):
            raw[f"tau{i + 1}"], raw[f"p{i + 1}"], raw[f"g{i + 1}"] = t[i], p_fixed[i], gv[i]
        row = pd.DataFrame([raw])
        eng = engineer_features(row)
        for c in feature_cols:
            if c not in eng.columns:
                eng[c] = 0.0
        return float(predict_fn(eng[feature_cols])[0])

    prob_before = get_prob(tau_curr, g_curr)
    best_prob = prob_before
    best_tau = list(tau_curr)
    best_g = list(g_curr)

    if prob_before <= target_prob:
        return {
            "prob_before": round(prob_before, 4),
            "prob_after": round(prob_before, 4),
            "reduction_pct": 0.0,
            "iterations": 0,
            "tau_before": tau_orig,
            "tau_after": tau_orig,
            "g_before": g_orig,
            "g_after": g_orig,
            "corrections": [],
        }

    stall_count = 0
    for iteration in range(max_iters):
        cp = get_prob(tau_curr, g_curr)
        if cp <= target_prob:
            break

        # Compute gradients via finite differences
        grads = np.zeros(8)
        for i in range(4):
            tp = list(tau_curr)
            tp[i] += eps
            grads[i] = (get_prob(tp, g_curr) - cp) / eps
        for i in range(4):
            gp = list(g_curr)
            gp[i] += eps
            grads[4 + i] = (get_prob(tau_curr, gp) - cp) / eps

        # Physics constraint on gradient direction
        # tau: only decrease (positive grad means increasing tau raises P, good)
        for i in range(4):
            if grads[i] < 0:
                grads[i] = 0.0
        # g: only increase (negative grad means increasing g lowers P, good)
        for i in range(4):
            if grads[4 + i] > 0:
                grads[4 + i] = 0.0

        gn = np.linalg.norm(grads)
        if gn < 1e-8:
            # Flat gradients: use physics heuristic
            for i in range(4):
                grads[i] = 0.1
                grads[4 + i] = -0.1
            gn = np.linalg.norm(grads)

        if gn > 5.0:
            grads = grads / gn * 5.0

        # Adam update
        t_step = iteration + 1
        m_adam = beta1 * m_adam + (1 - beta1) * grads
        v_adam = beta2 * v_adam + (1 - beta2) * grads**2
        m_hat = m_adam / (1 - beta1**t_step)
        v_hat = v_adam / (1 - beta2**t_step)
        updates = curr_lr * m_hat / (np.sqrt(v_hat) + adam_eps)

        # Apply with physics bounds
        tn = list(tau_curr)
        gn_new = list(g_curr)
        for i in range(4):
            tn[i] = max(0.5, tau_curr[i] - updates[i])
            tn[i] = min(tn[i], tau_orig[i])  # Never above original
        for i in range(4):
            gn_new[i] = max(g_orig[i], g_curr[i] - updates[4 + i])  # Never below original
            gn_new[i] = min(gn_new[i], 2.0)

        np_new = get_prob(tn, gn_new)

        if np_new < cp:
            tau_curr = tn
            g_curr = gn_new
            stall_count = 0
            if np_new < best_prob:
                best_prob = np_new
                best_tau = list(tau_curr)
                best_g = list(g_curr)
        else:
            stall_count += 1
            if stall_count > 20:
                curr_lr *= 0.8
                stall_count = 0
            if curr_lr < 1e-4:
                break

    tau_final = [round(vv, 3) for vv in best_tau]
    g_final = [round(vv, 4) for vv in best_g]
    prob_after = get_prob(tau_final, g_final)

    corrections = []
    for i in range(4):
        if abs(tau_orig[i] - tau_final[i]) > 0.05:
            corrections.append(
                {
                    "node": i + 1,
                    "param": f"tau{i + 1}",
                    "before": round(tau_orig[i], 3),
                    "after": tau_final[i],
                    "delta": round(tau_final[i] - tau_orig[i], 3),
                    "action": f"Reduce reaction time by {abs(tau_orig[i] - tau_final[i]):.1f}s",
                }
            )
        if abs(g_orig[i] - g_final[i]) > 0.01:
            corrections.append(
                {
                    "node": i + 1,
                    "param": f"g{i + 1}",
                    "before": round(g_orig[i], 4),
                    "after": g_final[i],
                    "delta": round(g_final[i] - g_orig[i], 4),
                    "action": f"Increase elasticity by {abs(g_orig[i] - g_final[i]):.3f}",
                }
            )

    return {
        "prob_before": round(prob_before, 4),
        "prob_after": round(prob_after, 4),
        "reduction_pct": round((prob_before - prob_after) / max(prob_before, 1e-9) * 100, 1),
        "iterations": min(iteration + 1, max_iters),
        "tau_before": tau_orig,
        "tau_after": tau_final,
        "g_before": g_orig,
        "g_after": g_final,
        "corrections": corrections,
    }
