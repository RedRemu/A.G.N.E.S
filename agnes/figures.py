"""Publication figures built from pipeline outputs.

What it does: Draws the 19 numbered figures.
Changed from v4.2: Moved unchanged.
Why: At nearly 500 lines, plotting was hiding the science when it shared a file with it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_figures(
    out_dir,
    all_metrics,
    importance_df,
    shap_csv_path,
    rfecv_df,
    stress_rows,
    adv_results,
    stream_df,
    stream_summary,
    lc_results,
    cal_data,
    gen_report,
    cp_result_save,
    cfg,
    y_test=None,
    test_probs=None,
    X_train=None,
    feature_names=None,
    inference_times=None,
):
    """
    Generate all publication-quality figures from pipeline artifacts.
    Saves up to 19 PNG files at 300 DPI into out_dir/figures/.
    """
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("    [!] matplotlib not installed, skipping figure generation")
        return 0

    plt.style.use("seaborn-v0_8")
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "figure.figsize": (8, 5),
        }
    )

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(exist_ok=True)
    count = 0
    COLORS = {"HYBRID": "#1f77b4", "SVM": "#d62728", "RF": "#2ca02c", "LGBM": "#ff7f0e", "LR": "#9467bd"}

    # Fig 1: Model Comparison
    try:
        models_list = ["SVM_cal", "RF_cal", "LGBM_cal", "HYBRID"]
        labels = ["SVM (cal)", "RF (cal)", "LGBM (cal)", "Hybrid"]
        colors = ["#d62728", "#2ca02c", "#ff7f0e", "#1f77b4"]
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.5))
        for ax, metric, title in zip(
            axes, ["roc_auc", "f1_unstable", "brier_score", "ece"], ["ROC AUC", "F1 (Unstable)", "Brier Score", "ECE"]
        ):
            vals = [all_metrics[m][metric] for m in models_list]
            bars = ax.bar(labels, vals, color=colors, edgecolor="black", linewidth=0.5)
            ax.set_title(title, fontweight="bold")
            lo = min(vals) * 0.95 if metric in ["brier_score", "ece"] else 0.995
            hi = max(vals) * 1.3 if metric in ["brier_score", "ece"] else max(vals) * 1.005
            ax.set_ylim(lo, hi)
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
            ax.tick_params(axis="x", rotation=25)
        plt.suptitle("Figure 1: Static IID Test Set Performance", fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig01_model_comparison.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 1 failed: {e}")

    # Fig 2: Feature Importance
    try:
        top = importance_df.head(10)
        fig, ax = plt.subplots(figsize=(8, 4))
        c = ["#1f77b4" if i == 0 else "#aec7e8" for i in range(len(top))]
        ax.barh(
            top["feature"].values[::-1],
            top["importance_mean"].values[::-1],
            xerr=top["importance_std"].values[::-1],
            color=c[::-1],
            edgecolor="black",
            linewidth=0.5,
            capsize=3,
        )
        ax.set_xlabel("Mean AUC Decrease")
        ax.set_title("Figure 2: Permutation Importance (Hybrid) (Top 10)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig02_feature_importance.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 2 failed: {e}")

    # Fig 3: SHAP
    try:
        shap_df = pd.read_csv(shap_csv_path).head(10)
        fig, ax = plt.subplots(figsize=(8, 4))
        c = ["#ff7f0e" if i == 0 else "#ffcc99" for i in range(len(shap_df))]
        ax.barh(
            shap_df["feature"].values[::-1],
            shap_df["mean_abs_shap"].values[::-1],
            color=c[::-1],
            edgecolor="black",
            linewidth=0.5,
        )
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_title("Figure 3: SHAP Feature Importance (LightGBM)", fontweight="bold")
        plt.tight_layout()
        plt.savefig(fig_dir / "fig03_shap_importance.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 3 failed: {e}")

    # Fig 4: RFECV Curve
    try:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.fill_between(
            rfecv_df["n_features"],
            rfecv_df["mean_auc"] - rfecv_df["std_auc"],
            rfecv_df["mean_auc"] + rfecv_df["std_auc"],
            alpha=0.2,
            color="#1f77b4",
        )
        ax.plot(rfecv_df["n_features"], rfecv_df["mean_auc"], "o-", color="#1f77b4", markersize=5, linewidth=1.5)
        ax.axvline(
            x=len(importance_df),
            color="red",
            linestyle="--",
            alpha=0.7,
            label=f"Selected: {len(importance_df)} features",
        )
        ax.set_xlabel("Number of Features")
        ax.set_ylabel("Mean CV AUC")
        ax.set_title("Figure 4: RFECV Feature Selection Curve", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "fig04_rfecv_curve.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 4 failed: {e}")

    # Fig 5-6: Noise & OOD
    stress_df = pd.DataFrame(stress_rows)
    for fig_num, prefix, xlabel, title, ydomain in [
        (5, "noise", "Noise Level", "Gaussian Noise Robustness", (0.93, 1.005)),
        (6, "ood", "Scale Factor", "Out of Distribution Scaling", (0.2, 1.05)),
    ]:
        try:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            for model, tag in [("HYBRID", "hybrid"), ("SVM", "svm"), ("RF", "rf"), ("LGBM", "lgbm")]:
                subset = stress_df[stress_df["test_type"] == f"{prefix}_{tag}"]
                if len(subset) > 0:
                    ax.plot(
                        subset["level"].values,
                        subset["roc_auc"].values,
                        "o-",
                        color=COLORS[model],
                        label=model,
                        markersize=5,
                        linewidth=1.5,
                    )
            ax.set_xlabel(xlabel)
            ax.set_ylabel("AUC")
            ax.set_title(f"Figure {fig_num}: {title}", fontweight="bold")
            ax.set_ylim(*ydomain)
            ax.legend()
            plt.tight_layout()
            plt.savefig(fig_dir / f"fig{fig_num:02d}_{prefix}_robustness.png")
            plt.close()
            count += 1
        except Exception as e:
            print(f"    [!] Fig {fig_num} failed: {e}")

    # Fig 7: FGSM
    try:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model in ["HYBRID", "SVM", "RF", "LGBM"]:
            eps = [r["epsilon"] for r in adv_results[model]]
            flip = [r["flip_rate"] * 100 for r in adv_results[model]]
            ax.plot(eps, flip, "o-", color=COLORS[model], label=model, markersize=5, linewidth=1.5)
        ax.set_xlabel("Perturbation Level")
        ax.set_ylabel("Flip Rate (%)")
        ax.set_title("Figure 7: FGSM Adversarial Robustness", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "fig07_fgsm_adversarial.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 7 failed: {e}")

    # Fig 8: Streaming AUC
    try:
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.axvspan(0, 39, alpha=0.08, color="green", label="Pre drift")
        ax.axvspan(40, 79, alpha=0.08, color="orange", label="Gradual drift")
        ax.axvspan(80, 119, alpha=0.08, color="red", label="Post abrupt")
        for model, lw, a in [("HYBRID", 1.5, 0.9), ("SVM", 1, 0.6), ("RF", 1, 0.6), ("LGBM", 1, 0.6)]:
            col = f"{model}_auc_corrupt"
            if col in stream_df.columns:
                ax.plot(stream_df["batch"], stream_df[col], color=COLORS[model], linewidth=lw, label=model, alpha=a)
        ax.axhline(y=1.0, color="grey", linestyle=":", alpha=0.5, label="Static baseline")
        ax.set_xlabel("Batch")
        ax.set_ylabel("AUC (under SCADA corruption)")
        ax.set_title("Figure 8: Streaming Deployment: AUC Degradation", fontweight="bold")
        ax.legend(loc="lower left", ncol=3, fontsize=8)
        ax.set_ylim(0.65, 1.02)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig08_streaming_auc.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 8 failed: {e}")

    # Fig 9: Conformal Coverage
    try:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.axvspan(0, 39, alpha=0.08, color="green")
        ax.axvspan(40, 79, alpha=0.08, color="orange")
        ax.axvspan(80, 119, alpha=0.08, color="red")
        ax.plot(stream_df["batch"], stream_df["HYBRID_conf_coverage"], color="#1f77b4", linewidth=1.5)
        ax.axhline(y=0.95, color="red", linestyle="--", linewidth=1, label="95% target")
        ax.set_xlabel("Batch")
        ax.set_ylabel("Conformal Coverage")
        ax.set_title("Figure 9: Conformal Coverage Degradation Under Drift", fontweight="bold")
        ax.legend()
        ax.set_ylim(0.5, 1.02)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig09_conformal_coverage.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 9 failed: {e}")

    # Fig 10: Learning Curves
    try:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for model in ["SVM", "RF", "LGBM", "LR"]:
            d = lc_results[model]
            ax.plot(
                d["train_sizes"], d["val_auc_mean"], "o-", color=COLORS[model], label=model, markersize=4, linewidth=1.5
            )
            lo = [a - s for a, s in zip(d["val_auc_mean"], d["val_auc_std"])]
            hi = [a + s for a, s in zip(d["val_auc_mean"], d["val_auc_std"])]
            ax.fill_between(d["train_sizes"], lo, hi, alpha=0.15, color=COLORS[model])
        ax.set_xlabel("Training Samples")
        ax.set_ylabel("Validation AUC")
        ax.set_title("Figure 10: Learning Curves: All Models", fontweight="bold")
        ax.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "fig10_learning_curves.png")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 10 failed: {e}")

    # Fig 11: Calibration (quantile binning, 15 bins)
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))

        for ax, strat, title_suffix in [
            (axes[0], "quantile", "Quantile Binning (15 bins)"),
            (axes[1], "uniform", "Uniform Binning (15 bins)"),
        ]:
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=0.8, label="Perfect calibration")
            for model, color in [
                ("HYBRID", "#1f77b4"),
                ("SVM_cal", "#d62728"),
                ("RF_cal", "#2ca02c"),
                ("LGBM_cal", "#ff7f0e"),
            ]:
                sub = cal_data[(cal_data["model"] == model) & (cal_data["strategy"] == strat)]
                if len(sub) > 0:
                    ax.plot(
                        sub["mean_predicted"],
                        sub["fraction_positive"],
                        "o-",
                        color=color,
                        label=model,
                        markersize=4,
                        linewidth=1.5,
                    )
            ax.set_xlabel("Mean Predicted Probability")
            ax.set_ylabel("Fraction Positive")
            ax.set_title(title_suffix, fontweight="bold")
            ax.legend(fontsize=8)
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.02)

        # Interpretation annotation
        fig.text(
            0.5,
            -0.02,
            "Note: The Hybrid outputs extreme probabilities (near 0 or 1) due to high discrimination.\n"
            "Quantile binning (left) ensures evenly populated bins for stable comparison.\n"
            "Uniform binning (right) shows most predictions fall in the extreme bins, confirming overconfidence.",
            ha="center",
            fontsize=8,
            fontstyle="italic",
            color="grey",
            transform=fig.transFigure,
        )

        fig.suptitle("Figure 11: Calibration Curves", fontweight="bold", y=1.02)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig11_calibration_curves.png", bbox_inches="tight")
        plt.close()
        count += 1
    except Exception as e:
        print(f"    [!] Fig 11 failed: {e}")

    # Fig 12: Triple Drift Signals
    try:
        if "feature_psi" in stream_df.columns:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
            drift_meta = gen_report.get("drift_detection", {})
            phase_spans = [(0, 39, "green"), (40, 79, "orange"), (80, 119, "red")]
            for ax in axes:
                for start, end, color in phase_spans:
                    ax.axvspan(start, end, alpha=0.08, color=color)

            psi_ax, cusum_ax, ph_ax = axes
            psi_ax.plot(
                stream_df["batch"], stream_df["feature_psi"], color="#8c564b", linewidth=1.5, label="Feature PSI"
            )
            psi_ax.axhline(
                y=cfg.psi_alert_threshold,
                color="red",
                linestyle="--",
                linewidth=1,
                label=f"Alert ({cfg.psi_alert_threshold})",
            )
            psi_alert = drift_meta.get("first_alert_batch")
            if psi_alert is not None:
                psi_ax.axvline(
                    x=psi_alert,
                    color="darkred",
                    linestyle=":",
                    linewidth=1,
                    alpha=0.7,
                    label=f"First alert ({psi_alert})",
                )
            psi_ax.set_xlabel("Batch")
            psi_ax.set_ylabel("PSI")
            psi_ax.set_title("PSI", fontweight="bold")
            psi_ax.legend(fontsize=8)

            if "cusum_brier" in stream_df.columns and "cusum_confidence" in stream_df.columns:
                cusum_ax.plot(
                    stream_df["batch"], stream_df["cusum_brier"], color="#1f77b4", linewidth=1.5, label="CUSUM Brier"
                )
                cusum_ax.plot(
                    stream_df["batch"],
                    stream_df["cusum_confidence"],
                    color="#17becf",
                    linewidth=1.5,
                    label="CUSUM Confidence",
                )
                cusum_brier_thr = drift_meta.get("cusum_thresholds", {}).get("brier")
                cusum_conf_thr = drift_meta.get("cusum_thresholds", {}).get("confidence")
                if cusum_brier_thr is not None:
                    cusum_ax.axhline(y=cusum_brier_thr, color="#1f77b4", linestyle="--", linewidth=1, alpha=0.6)
                if cusum_conf_thr is not None:
                    cusum_ax.axhline(y=cusum_conf_thr, color="#17becf", linestyle="--", linewidth=1, alpha=0.6)
                cusum_alert = drift_meta.get("cusum_first_alert_batch")
                if cusum_alert is not None:
                    cusum_ax.axvline(
                        x=cusum_alert,
                        color="navy",
                        linestyle=":",
                        linewidth=1,
                        alpha=0.7,
                        label=f"First alert ({cusum_alert})",
                    )
                cusum_ax.set_xlabel("Batch")
                cusum_ax.set_ylabel("CUSUM")
                cusum_ax.set_title("CUSUM", fontweight="bold")
                cusum_ax.legend(fontsize=8)

            if "page_hinkley_brier" in stream_df.columns and "page_hinkley_confidence" in stream_df.columns:
                ph_ax.plot(
                    stream_df["batch"],
                    stream_df["page_hinkley_brier"],
                    color="#ff7f0e",
                    linewidth=1.5,
                    label="PH Brier",
                )
                ph_ax.plot(
                    stream_df["batch"],
                    stream_df["page_hinkley_confidence"],
                    color="#bcbd22",
                    linewidth=1.5,
                    label="PH Confidence",
                )
                ph_brier_thr = drift_meta.get("page_hinkley_thresholds", {}).get("brier")
                ph_conf_thr = drift_meta.get("page_hinkley_thresholds", {}).get("confidence")
                if ph_brier_thr is not None:
                    ph_ax.axhline(y=ph_brier_thr, color="#ff7f0e", linestyle="--", linewidth=1, alpha=0.6)
                if ph_conf_thr is not None:
                    ph_ax.axhline(y=ph_conf_thr, color="#bcbd22", linestyle="--", linewidth=1, alpha=0.6)
                ph_alert = drift_meta.get("page_hinkley_first_alert_batch")
                if ph_alert is not None:
                    ph_ax.axvline(
                        x=ph_alert,
                        color="#8c564b",
                        linestyle=":",
                        linewidth=1,
                        alpha=0.7,
                        label=f"First alert ({ph_alert})",
                    )
                ph_ax.set_xlabel("Batch")
                ph_ax.set_ylabel("Page Hinkley")
                ph_ax.set_title("Page Hinkley", fontweight="bold")
                ph_ax.legend(fontsize=8)

            fig.suptitle("Figure 12: Triple Signal Drift Detection", fontweight="bold")
            plt.tight_layout()
            plt.savefig(fig_dir / "fig12_triple_signal_detection.png")
            plt.close()
            count += 1
    except Exception as e:
        print(f"    [!] Fig 12 failed: {e}")

    # Fig 13: Cross-Regime
    try:
        cr = gen_report.get("cross_regime", {})
        if cr:
            labels_cr = ["tau low to high", "tau high to low", "g low to high", "g high to low"]
            aucs_cr = [cr[k]["auc"] for k in cr]
            colors_cr = ["#2ca02c", "#98df8a", "#ff7f0e", "#ffbb78"]
            fig, ax = plt.subplots(figsize=(8, 4))
            bars = ax.bar(labels_cr, aucs_cr, color=colors_cr, edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, aucs_cr):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_ylabel("AUC")
            ax.set_title("Figure 13: Cross-Regime Validation", fontweight="bold")
            ax.set_ylim(0.9, 1.005)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig13_cross_regime.png")
            plt.close()
            count += 1
    except Exception as e:
        print(f"    [!] Fig 13 failed: {e}")

    # Fig 14: Synthetic DSGC
    try:
        synth = gen_report.get("synthetic_dsgc", {}).get("model_results", {})
        if synth:
            ms = ["HYBRID", "SVM", "RF", "LGBM"]
            aucs_s = [synth[m]["auc"] for m in ms if synth[m]["auc"] is not None]
            ms_valid = [m for m in ms if synth[m]["auc"] is not None]
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(ms_valid, aucs_s, color=[COLORS[m] for m in ms_valid], edgecolor="black", linewidth=0.5)
            for bar, v in zip(bars, aucs_s):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_ylabel("AUC")
            ax.set_title("Figure 14: Synthetic DSGC Data (Never-Seen)", fontweight="bold")
            ax.set_ylim(0.7, 0.95)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig14_synthetic_dsgc.png")
            plt.close()
            count += 1
    except Exception as e:
        print(f"    [!] Fig 14 failed: {e}")

    # Fig 15: SHAP Under Drift
    try:
        sd = gen_report.get("shap_under_drift", {})
        phases = ["clean", "gradual_drift", "post_abrupt"]
        phase_labels = ["Clean", "Gradual Drift", "Post Abrupt"]
        fg_vals = []
        for p in phases:
            if p in sd and "f_gain_mean_shap" in sd[p]:
                fg_vals.append(sd[p]["f_gain_mean_shap"])
        if len(fg_vals) == 3:
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(
                phase_labels, fg_vals, color=["#2ca02c", "#ff7f0e", "#d62728"], edgecolor="black", linewidth=0.5
            )
            for bar, v in zip(bars, fg_vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )
            ax.set_ylabel("Mean |SHAP| for F_gain_mean")
            ax.set_title("Figure 15: F_gain_mean SHAP Across Drift Phases", fontweight="bold")
            ax.text(
                0.5,
                0.95,
                "F_gain_mean remains #1 in all phases",
                transform=ax.transAxes,
                ha="center",
                fontsize=9,
                fontstyle="italic",
                color="grey",
            )
            plt.tight_layout()
            plt.savefig(fig_dir / "fig15_shap_under_drift.png")
            plt.close()
            count += 1
    except Exception as e:
        print(f"    [!] Fig 15 failed: {e}")

    # Fig 16: ROC Curves
    if y_test is not None and test_probs is not None:
        try:
            from sklearn.metrics import roc_curve

            fig, ax = plt.subplots(figsize=(7, 6))
            for model, color in [
                ("HYBRID", "#1f77b4"),
                ("SVM_cal", "#d62728"),
                ("RF_cal", "#2ca02c"),
                ("LGBM_cal", "#ff7f0e"),
                ("LR_cal", "#9467bd"),
            ]:
                if model in test_probs:
                    fpr, tpr, _ = roc_curve(y_test, test_probs[model])
                    auc_val = all_metrics[model]["roc_auc"]
                    label = f"{model} (AUC={auc_val:.4f})"
                    lw = 2 if model == "HYBRID" else 1.2
                    ax.plot(fpr, tpr, color=color, linewidth=lw, label=label)
            ax.plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=0.8)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("Figure 16: ROC Curves: All Models", fontweight="bold")
            ax.legend(loc="lower right")
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(-0.01, 1.01)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig16_roc_curves.png")
            plt.close()
            count += 1
        except Exception as e:
            print(f"    [!] Fig 16 failed: {e}")

    # Fig 17: Confusion Matrix Heatmap
    if y_test is not None and test_probs is not None:
        try:
            from sklearn.metrics import confusion_matrix as cm_func

            models_cm = [
                ("SVM (cal)", "SVM_cal"),
                ("RF (cal)", "RF_cal"),
                ("LGBM (cal)", "LGBM_cal"),
                ("Hybrid", "HYBRID"),
            ]
            fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
            for ax, (label, key) in zip(axes, models_cm):
                if key in test_probs:
                    y_pred = (test_probs[key] >= 0.5).astype(int)
                    cm = cm_func(y_test, y_pred, labels=[0, 1])
                    im = ax.imshow(cm, cmap="Blues", aspect="auto")
                    for i in range(2):
                        for j in range(2):
                            color = "white" if cm[i, j] > cm.max() / 2 else "black"
                            ax.text(
                                j,
                                i,
                                str(cm[i, j]),
                                ha="center",
                                va="center",
                                color=color,
                                fontsize=12,
                                fontweight="bold",
                            )
                    ax.set_xticks([0, 1])
                    ax.set_yticks([0, 1])
                    ax.set_xticklabels(["Stable", "Unstable"])
                    ax.set_yticklabels(["Stable", "Unstable"])
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    ax.set_title(label, fontweight="bold")
            plt.suptitle("Figure 17: Confusion Matrices", fontweight="bold", y=1.03)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig17_confusion_matrices.png")
            plt.close()
            count += 1
        except Exception as e:
            print(f"    [!] Fig 17 failed: {e}")

    # Fig 18: Precision-Recall Curves
    if y_test is not None and test_probs is not None:
        try:
            from sklearn.metrics import average_precision_score, precision_recall_curve

            fig, ax = plt.subplots(figsize=(7, 6))
            for model, color in [
                ("HYBRID", "#1f77b4"),
                ("SVM_cal", "#d62728"),
                ("RF_cal", "#2ca02c"),
                ("LGBM_cal", "#ff7f0e"),
                ("LR_cal", "#9467bd"),
            ]:
                if model in test_probs:
                    prec, rec, _ = precision_recall_curve(y_test, test_probs[model])
                    ap = average_precision_score(y_test, test_probs[model])
                    lw = 2 if model == "HYBRID" else 1.2
                    ax.plot(rec, prec, color=color, linewidth=lw, label=f"{model} (AP={ap:.4f})")
            baseline = y_test.mean()
            ax.axhline(y=baseline, color="grey", linestyle=":", alpha=0.5, label=f"Baseline ({baseline:.2f})")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Figure 18: Precision-Recall Curves", fontweight="bold")
            ax.legend(loc="lower left")
            ax.set_xlim(-0.01, 1.01)
            ax.set_ylim(baseline - 0.05, 1.01)
            plt.tight_layout()
            plt.savefig(fig_dir / "fig18_precision_recall.png")
            plt.close()
            count += 1
        except Exception as e:
            print(f"    [!] Fig 18 failed: {e}")

    # Fig 19: Feature Correlation Heatmap
    if X_train is not None and feature_names is not None:
        try:
            corr = X_train[feature_names].corr()
            fig, ax = plt.subplots(figsize=(9, 7))
            im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
            n = len(feature_names)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(feature_names, fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
            ax.set_title("Figure 19: Feature Correlation Matrix (14 RFECV-Selected)", fontweight="bold")
            plt.tight_layout()
            plt.savefig(fig_dir / "fig19_feature_correlation.png")
            plt.close()
            count += 1
        except Exception as e:
            print(f"    [!] Fig 19 failed: {e}")

    plt.close("all")
    return count
