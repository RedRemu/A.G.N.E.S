"""Pipeline configuration.

What it does: Holds every setting in one place: seeds, split sizes, drift strength,
    thresholds.
Changed from v4.2: Added split_strategy. data_filename became data_path because the data
    moved to data/.
Why: With no numbers buried in the code, two runs can be compared by their settings alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    """Every tunable setting in one place."""

    data_path: str = "data/smart_grid_stability_augmented.csv.xlsx"
    output_dir: str = "artifacts"
    random_state: int = 42
    test_size: float = 0.20
    split_strategy: str = "random"  # "random" (published results) | "grouped" (no shared points)
    val_size: float = 0.25
    risk_stable: float = 0.20
    risk_critical: float = 0.55
    cv_folds: int = 5
    # Parallelism (single layer only, prevents nested thread oversubscription)
    parallel_mode: str = "trials"  # "trials" | "models" | "off"
    optuna_n_jobs: int = 6  # parallel Optuna trials (Ryzen 4800H sweet spot)
    model_n_jobs: int = 1  # threads inside estimators (kept at 1 when trials are parallel)
    parallel_hpo: bool = False  # derived by resolve_parallelism()

    # Optuna
    optuna_n_trials: int = 25
    optuna_cv_folds: int = 3

    # SVM defaults
    svm_C: float = 10.0
    svm_kernel: str = "rbf"
    svm_gamma: str | float = "scale"

    # RF defaults
    rf_n_estimators: int = 500
    rf_min_samples_leaf: int = 2
    rf_max_features: float = 0.4
    rf_max_depth: int | None = None

    # LightGBM defaults
    lgbm_n_estimators: int = 300
    lgbm_max_depth: int = 7
    lgbm_learning_rate: float = 0.05
    lgbm_num_leaves: int = 63
    lgbm_subsample: float = 0.8
    lgbm_colsample_bytree: float = 0.8
    lgbm_min_child_samples: int = 20
    lgbm_reg_alpha: float = 0.01
    lgbm_reg_lambda: float = 0.1

    # LR
    lr_C: float = 1.0
    lr_max_iter: int = 5000

    # Stacking
    stack_use_top_features: bool = True
    stack_meta_C: float = 1.0

    # RFECV
    rfecv_min_features: int = 12
    rfecv_step: int = 2

    # Stress testing
    noise_levels: list[float] = field(default_factory=lambda: [0.00, 0.01, 0.03, 0.05, 0.10, 0.15, 0.20])
    ood_scales: list[float] = field(default_factory=lambda: [1.00, 1.10, 1.25, 1.50, 2.00])
    boundary_band: tuple[float, float] = (0.30, 0.60)
    boundary_perturb: float = 0.05
    monte_carlo_n: int = 50

    # Adversarial
    adv_epsilons: list[float] = field(default_factory=lambda: [0.001, 0.005, 0.01, 0.02, 0.05, 0.10])

    # Conformal prediction
    conformal_alpha: float = 0.05  # 95% coverage

    # Learning curve
    lc_train_fracs: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    # Threshold optimisation cost matrix
    # NOTE: function optimise_thresholds() itself is GENERAL, but these
    # defaults reflect grid asymmetry (a missed instability is much worse than
    # a false alarm). Re-tune cost_fn / cost_fp for your domain's cost ratio.
    cost_fn: float = 10.0  # cost of missed instability (FN)
    cost_fp: float = 1.0  # cost of false alarm (FP)

    # Permutation importance
    perm_n_repeats: int = 5

    # SHAP
    shap_n_samples: int = 500
    shap_interaction: bool = True

    # DeLong bootstrap
    bootstrap_n_resamples: int = 2000

    # Streaming simulation
    stream_batch_size: int = 100
    stream_rolling_window: int = 10  # batches for rolling metrics
    stream_drift_start_batch: int = 40  # when gradual drift begins
    stream_abrupt_batch: int = 80  # abrupt regime change
    stream_drift_tau_factor: float = 1.5  # tau scales up to this by end (aging inverters)
    stream_drift_g_factor: float = 0.7  # g abruptly drops to this (reconfiguration)
    stream_sensor_noise: float = 0.02  # SCADA Gaussian noise level
    stream_missing_rate: float = 0.05  # fraction of missing sensor values
    stream_quantize_decimals: int = 2  # sensor ADC resolution
    stream_latency_rate: float = 0.10  # fraction of stale predictions

    # Generalisation & governance
    synth_n_samples: int = 5000  # synthetic DSGC samples to generate
    synth_tau_range: tuple = (0.5, 15.0)  # wider than training (original ~1-10)
    synth_g_range: tuple = (0.05, 2.0)  # wider than training (original ~0.05-1.0)
    synth_p_range: tuple = (-7.0, 7.0)  # wider than training (original ~-5 to 5)
    psi_alert_threshold: float = 0.25  # PSI > this triggers recalibration alert
    use_cpcv: bool = False  # combinatorial purged CV (disabled for this dataset)
    cpcv_purge_batches: int = 0  # batches purged before validation folds
    cpcv_embargo_batches: int = 0  # batches embargoed after validation folds
    shap_drift_n_samples: int = 200  # samples per phase for SHAP-under-drift

    # Export
    export_max_svs: int = 500
    export_rf_n_estimators: int = 20
    export_rf_max_depth: int = 10
    export_lgbm_n_estimators: int = 40
    export_lgbm_max_depth: int = 4


def resolve_parallelism(cfg: Config) -> Config:
    """Enforce a single layer of parallelism for stability/reproducibility."""
    mode = (cfg.parallel_mode or "trials").lower()
    if mode == "trials":
        cfg.optuna_n_jobs = max(1, int(cfg.optuna_n_jobs))
        cfg.model_n_jobs = 1
        cfg.parallel_hpo = False
    elif mode == "models":
        cfg.optuna_n_jobs = 1
        cfg.model_n_jobs = 1
        cfg.parallel_hpo = True
    else:  # "off"
        cfg.optuna_n_jobs = 1
        cfg.model_n_jobs = 1
        cfg.parallel_hpo = False
    return cfg
