import numpy as np
import pandas as pd
import pytest

from agnes.config import Config
from agnes.conformal import conformal_prediction
from agnes.drift import compute_cusum_per_batch, compute_page_hinkley, compute_psi
from agnes.evaluation import compute_metrics, expected_calibration_error, risk_index
from agnes.features import engineer_features
from agnes.splitting import operating_point_groups, shared_point_fraction, split_indices


def test_feature_formulas(raw):
    out = engineer_features(raw)
    assert out.shape[1] == 48
    assert np.allclose(out["F_gain_1"], raw["tau1"] * raw["g1"])
    assert np.allclose(out["D_eff_2"], raw["g2"] / raw["tau2"])
    assert not out.isna().any().any()


def test_groups_find_all_six_copies(raw):
    counts = np.bincount(operating_point_groups(raw))
    assert len(counts) == 120
    assert (counts == 6).all()


@pytest.mark.parametrize("seed", [0, 42, 2026])
def test_grouped_split_shares_no_points(raw, labels, seed):
    trainval, train, val, test = split_indices(raw, labels, Config(split_strategy="grouped", random_state=seed))
    assert shared_point_fraction(raw, trainval, test) == 0
    assert shared_point_fraction(raw, train, val) == 0
    assert sorted([*train, *val, *test]) == list(range(len(raw)))


def test_random_split_does_share_points(raw, labels):
    _, train, _, test = split_indices(raw, labels, Config(split_strategy="random"))
    assert shared_point_fraction(raw, train, test) > 0.9


def test_unknown_split_is_rejected(raw, labels):
    with pytest.raises(ValueError):
        split_indices(raw, labels, Config(split_strategy="nope"))


def test_perfect_predictions_score_perfectly():
    y = np.array([0, 0, 1, 1])
    m = compute_metrics(y, y.astype(float))
    assert m["accuracy"] == 1 and m["roc_auc"] == 1 and m["brier_score"] == 0


def test_calibration_error_of_known_gap():
    y = np.array([1] * 5 + [0] * 5)
    assert expected_calibration_error(y, np.full(10, 0.9)) == pytest.approx(0.4)


def test_risk_bands():
    assert risk_index(np.array([0.1, 0.4, 0.9]), 0.2, 0.6).tolist() == [0, 1, 2]


def test_conformal_reaches_target_coverage():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=8000)
    y = (rng.uniform(size=8000) < p).astype(int)
    res = conformal_prediction(y[:4000], p[:4000], p[4000:], alpha=0.1)
    covered = np.mean([t in s for t, s in zip(y[4000:], res["pred_sets"])])
    assert covered == pytest.approx(0.9, abs=0.02)


def test_psi_is_small_without_drift_and_large_with_it():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert compute_psi(a, rng.normal(size=5000)) < 0.05
    assert compute_psi(a, rng.normal(2, 1, 5000)) > 0.25


def test_detectors_flag_a_step_change():
    rng = np.random.default_rng(0)
    brier = np.r_[rng.normal(0.05, 0.002, 40), rng.normal(0.20, 0.002, 40)]
    df = pd.DataFrame({"HYBRID_rolling_brier": brier, "HYBRID_rolling_confidence": 1 - brier})
    for detect in (compute_cusum_per_batch, compute_page_hinkley):
        assert 40 <= detect(df, Config())["first_alert_batch"] <= 45
