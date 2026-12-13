"""Mathematical verification tests for GBDT log-odds, calibration, and regimes."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from quant_tree_turnover.config import ModelConfig, RegimeParamConfig
from quant_tree_turnover.ml.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    compute_calibration_metrics,
)
from quant_tree_turnover.ml.gbdt import GradientTreeEnsemble
from quant_tree_turnover.ml.regime_model import RegimeAwareEnsemble
from quant_tree_turnover.models.schemas import FEATURE_NAMES, FeatureVector, VolatilityRegime


def _make_synthetic_binary_data(
    n_samples: int = 400, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 1.0, size=(n_samples, len(FEATURE_NAMES)))
    logits = 1.2 * x[:, 0] - 0.9 * x[:, 1] + 0.6 * x[:, 12] + 0.35 * x[:, 3]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n_samples) < probs).astype(float)
    return x, y


def test_gbdt_log_odds_identity_exact() -> None:
    """Verify ln(p_Up_raw / p_Down_raw) == F0 + eta * sum(f_m(x)) to < 1e-10."""
    x, y = _make_synthetic_binary_data(n_samples=350, seed=7)
    model = GradientTreeEnsemble(
        n_estimators=25,
        learning_rate=0.08,
        max_depth=3,
        min_samples_leaf=15,
        l2_reg=2.0,
        subsample=0.85,
        random_state=7,
    )
    model.fit(x, y)

    f0_arr, tree_sum, raw_log_odds = model.predict_components(x[:50])
    proba = model.predict_proba(x[:50])

    assert proba.shape == (50, 2)
    np.testing.assert_allclose(proba[:, 0] + proba[:, 1], 1.0, atol=1e-12)

    p_down = proba[:, 0]
    p_up = proba[:, 1]
    assert np.all((p_up > 0.0) & (p_up < 1.0))
    assert np.all((p_down > 0.0) & (p_down < 1.0))

    reconstructed_log_odds = f0_arr + model.learning_rate * tree_sum
    observed_log_odds = np.log(p_up / p_down)

    max_err_formula = float(np.max(np.abs(observed_log_odds - reconstructed_log_odds)))
    max_err_raw = float(np.max(np.abs(observed_log_odds - raw_log_odds)))
    assert max_err_formula < 1e-10
    assert max_err_raw < 1e-10

    single = model.explain_single(x[0], FEATURE_NAMES)
    assert math.isclose(single["f0"], float(f0_arr[0]), abs_tol=1e-12)
    assert math.isclose(single["eta"], model.learning_rate, abs_tol=1e-12)
    assert math.isclose(single["tree_sum"], float(tree_sum[0]), abs_tol=1e-12)
    assert math.isclose(single["raw_log_odds"], float(raw_log_odds[0]), abs_tol=1e-12)
    assert math.isclose(
        math.log(single["raw_p_up"] / (1.0 - single["raw_p_up"])),
        single["f0"] + single["eta"] * single["tree_sum"],
        abs_tol=1e-10,
    )


def test_calibrators_and_calibration_metrics() -> None:
    """Verify Platt and Isotonic calibrators stay in (0, 1) and metrics are valid."""
    rng = np.random.default_rng(11)
    z = rng.normal(0.0, 1.5, size=300)
    raw_p = 1.0 / (1.0 + np.exp(-z))
    true_p = 1.0 / (1.0 + np.exp(-(0.8 * z + 0.1)))
    y = (rng.uniform(0.0, 1.0, size=300) < true_p).astype(float)

    platt = PlattCalibrator().fit(z, y)
    platt_probs = platt.predict_proba(z, temperature=1.0)
    assert np.all((platt_probs > 0.0) & (platt_probs < 1.0))
    assert np.allclose(platt_probs + (1.0 - platt_probs), 1.0, atol=1e-12)

    iso = IsotonicCalibrator().fit(raw_p, y)
    iso_probs = iso.predict_proba(raw_p)
    assert np.all((iso_probs > 0.0) & (iso_probs < 1.0))
    assert np.allclose(iso_probs + (1.0 - iso_probs), 1.0, atol=1e-12)

    metrics = compute_calibration_metrics(y, platt_probs, n_bins=10)
    assert 0.0 <= metrics["brier_score"] <= 0.5
    assert metrics["log_loss"] > 0.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert len(metrics["reliability_bins"]) >= 1
    total_count = sum(b["count"] for b in metrics["reliability_bins"])
    assert total_count == len(y)


def test_regime_aware_ensemble_distinct_regimes_and_json_roundtrip(tmp_path: Path) -> None:
    """Verify LOW_VOL vs HIGH_VOL differences and safe JSON save/load round-trip."""
    x_all, y_all = _make_synthetic_binary_data(n_samples=600, seed=99)
    rng = np.random.default_rng(99)
    regimes = [
        VolatilityRegime.LOW_VOL
        if i % 3 == 0
        else (VolatilityRegime.HIGH_VOL if i % 3 == 1 else VolatilityRegime.NORMAL_VOL)
        for i in range(len(y_all))
    ]
    # Give HIGH_VOL noisier outcomes so regime calibrators/trees also differ structurally
    flip_mask = np.array(
        [
            (r == VolatilityRegime.HIGH_VOL) and (rng.uniform(0, 1) < 0.25)
            for r in regimes
        ]
    )
    y_all = np.where(flip_mask, 1.0 - y_all, y_all)

    model_cfg = ModelConfig(
        n_estimators=20,
        learning_rate=0.08,
        max_depth=3,
        min_samples_leaf=10,
        min_regime_samples=60,
        regime_blend_weight=0.65,
        calibration_method="platt",
    )
    regime_cfg = RegimeParamConfig(
        low_vol_temperature=0.85,
        normal_vol_temperature=1.00,
        high_vol_temperature=1.45,
    )

    global_ensemble = GradientTreeEnsemble(
        n_estimators=model_cfg.n_estimators,
        learning_rate=model_cfg.learning_rate,
        max_depth=model_cfg.max_depth,
        min_samples_leaf=model_cfg.min_samples_leaf,
        random_state=99,
    ).fit(x_all[:400], y_all[:400])
    _, _, cal_z = global_ensemble.predict_components(x_all[400:])
    global_calibrator = PlattCalibrator().fit(cal_z, y_all[400:])

    regime_ensembles = {}
    regime_calibrators = {}
    for offset, reg in enumerate((VolatilityRegime.LOW_VOL, VolatilityRegime.HIGH_VOL), start=1):
        tr_mask = np.array([r == reg for r in regimes[:400]])
        cal_mask = np.array([r == reg for r in regimes[400:]])
        reg_ens = GradientTreeEnsemble(
            n_estimators=model_cfg.n_estimators,
            learning_rate=model_cfg.learning_rate,
            max_depth=model_cfg.max_depth,
            min_samples_leaf=model_cfg.min_samples_leaf,
            random_state=99 + offset,
        ).fit(x_all[:400][tr_mask], y_all[:400][tr_mask])
        _, _, reg_cal_z = reg_ens.predict_components(x_all[400:][cal_mask])
        reg_cal = PlattCalibrator().fit(reg_cal_z, y_all[400:][cal_mask])
        regime_ensembles[reg] = reg_ens
        regime_calibrators[reg] = reg_cal

    ensemble = RegimeAwareEnsemble(
        model_cfg=model_cfg,
        regime_cfg=regime_cfg,
        global_ensemble=global_ensemble,
        global_calibrator=global_calibrator,
        regime_ensembles=regime_ensembles,
        regime_calibrators=regime_calibrators,
    )

    sample_features = {name: float(val) for name, val in zip(FEATURE_NAMES, x_all[10], strict=True)}
    sample_features["price_vs_strike_pct"] = 0.015
    now = datetime.now(UTC)

    fv_low = FeatureVector(
        market_id="m-test",
        asset="BTC-USD",
        timestamp=now,
        regime=VolatilityRegime.LOW_VOL,
        features=sample_features,
    )
    fv_high = FeatureVector(
        market_id="m-test",
        asset="BTC-USD",
        timestamp=now,
        regime=VolatilityRegime.HIGH_VOL,
        features=sample_features,
    )

    pred_low = ensemble.predict(fv_low)
    pred_high = ensemble.predict(fv_high)

    assert math.isclose(pred_low.p_up + pred_low.p_down, 1.0, abs_tol=1e-9)
    assert math.isclose(pred_high.p_up + pred_high.p_down, 1.0, abs_tol=1e-9)
    assert 0.0 < pred_low.p_up < 1.0
    assert 0.0 < pred_high.p_up < 1.0
    assert pred_low.p_up != pytest.approx(pred_high.p_up, abs=1e-4)

    # Verify JSON-only save/load round-trip
    artifact_path = tmp_path / "model.json"
    ensemble.save(artifact_path)
    raw_text = artifact_path.read_text(encoding="utf-8")
    parsed = json.loads(raw_text)
    assert isinstance(parsed, dict)

    loaded = RegimeAwareEnsemble.load(artifact_path)
    pred_low_reloaded = loaded.predict(fv_low)
    pred_high_reloaded = loaded.predict(fv_high)

    assert math.isclose(pred_low_reloaded.p_up, pred_low.p_up, abs_tol=1e-10)
    assert math.isclose(pred_low_reloaded.raw_log_odds, pred_low.raw_log_odds, abs_tol=1e-10)
    assert math.isclose(pred_high_reloaded.p_up, pred_high.p_up, abs_tol=1e-10)
