"""Chronological GBDT + probability calibration training pipeline."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from quant_tree_turnover.config import AppConfig, ModelConfig
from quant_tree_turnover.ml.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    compute_calibration_metrics,
)
from quant_tree_turnover.ml.gbdt import GradientTreeEnsemble, sigmoid
from quant_tree_turnover.ml.regime_model import Calibrator, RegimeAwareEnsemble
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    FeatureVector,
    MarketSnapshot,
    RegimeMetrics,
    Side,
    TrainingReport,
    VolatilityRegime,
)


def _build_ensemble(model_cfg: ModelConfig, seed: int) -> GradientTreeEnsemble:
    return GradientTreeEnsemble(
        n_estimators=model_cfg.n_estimators,
        learning_rate=model_cfg.learning_rate,
        max_depth=model_cfg.max_depth,
        min_samples_leaf=model_cfg.min_samples_leaf,
        l2_reg=model_cfg.l2_reg,
        subsample=model_cfg.subsample,
        random_state=seed,
    )


def _fit_calibrator(
    method: str,
    raw_log_odds: np.ndarray,
    raw_p_up: np.ndarray,
    y: np.ndarray,
) -> Calibrator:
    if method.lower() == "isotonic":
        return IsotonicCalibrator().fit(raw_p_up, y)
    return PlattCalibrator().fit(raw_log_odds, y)


def _split_chronological(
    snapshots_by_cycle: list[list[MarketSnapshot]],
) -> tuple[list[MarketSnapshot], list[MarketSnapshot], list[MarketSnapshot]]:
    """Split labeled snapshots strictly chronologically (60% train / 20% cal / 20% test)."""
    labeled_cycles: list[list[MarketSnapshot]] = []
    for cycle in snapshots_by_cycle:
        labeled = [snap for snap in cycle if snap.true_outcome is not None]
        if labeled:
            labeled_cycles.append(labeled)

    if not labeled_cycles:
        raise ValueError("No labeled MarketSnapshots (true_outcome != None) found for training.")

    labeled_cycles.sort(key=lambda cycle: cycle[0].timestamp)
    n_cycles = len(labeled_cycles)

    if n_cycles >= 5:
        train_end = max(1, int(0.60 * n_cycles))
        cal_end = max(train_end + 1, int(0.80 * n_cycles))
        if cal_end >= n_cycles:
            cal_end = n_cycles - 1
            train_end = min(train_end, cal_end - 1)
        train_snaps = [s for c in labeled_cycles[:train_end] for s in c]
        cal_snaps = [s for c in labeled_cycles[train_end:cal_end] for s in c]
        test_snaps = [s for c in labeled_cycles[cal_end:] for s in c]
        return train_snaps, cal_snaps, test_snaps

    flat = sorted(
        (s for c in labeled_cycles for s in c),
        key=lambda s: s.timestamp,
    )
    n_total = len(flat)
    if n_total < 3:
        raise ValueError(f"Need at least 3 labeled snapshots to split, got {n_total}.")
    train_end = max(1, int(0.60 * n_total))
    cal_end = max(train_end + 1, int(0.80 * n_total))
    if cal_end >= n_total:
        cal_end = n_total - 1
        train_end = min(train_end, cal_end - 1)
    return flat[:train_end], flat[train_end:cal_end], flat[cal_end:]


def _fvs_to_arrays(
    fvs: list[FeatureVector],
    snaps: list[MarketSnapshot],
) -> tuple[np.ndarray, np.ndarray, list[VolatilityRegime]]:
    X = np.asarray([fv.to_ordered_list() for fv in fvs], dtype=np.float64)
    y = np.asarray(
        [1.0 if s.true_outcome == Side.UP else 0.0 for s in snaps],
        dtype=np.float64,
    )
    regimes = [fv.regime for fv in fvs]
    return X, y, regimes


def train_model(
    config: AppConfig,
    snapshots_by_cycle: list[list[MarketSnapshot]] | None = None,
) -> tuple[RegimeAwareEnsemble, TrainingReport]:
    """Train chronological GBDT + regime calibration pipeline and save JSON artifact."""
    from quant_tree_turnover.data.features import FeatureExtractor

    if snapshots_by_cycle is None:
        from quant_tree_turnover.data.simulator import CryptoUpDownSimulator

        sim = CryptoUpDownSimulator(config, seed=config.data.seed)
        snapshots_by_cycle = sim.generate_historical_dataset(
            hours=config.data.train_hours,
            evals_per_hour=config.engine.evals_per_hour,
        )

    train_snaps, cal_snaps, test_snaps = _split_chronological(snapshots_by_cycle)

    extractor = FeatureExtractor(config.regimes)
    train_fvs = extractor.extract_batch(train_snaps)
    cal_fvs = extractor.extract_batch(cal_snaps)
    test_fvs = extractor.extract_batch(test_snaps)

    X_train, y_train, regimes_train = _fvs_to_arrays(train_fvs, train_snaps)
    X_cal, y_cal, regimes_cal = _fvs_to_arrays(cal_fvs, cal_snaps)
    _, y_test, regimes_test = _fvs_to_arrays(test_fvs, test_snaps)

    global_ensemble = _build_ensemble(config.model, seed=config.data.seed).fit(X_train, y_train)
    _, _, cal_z_global = global_ensemble.predict_components(X_cal)
    cal_p_global = np.asarray(sigmoid(cal_z_global), dtype=np.float64)
    global_calibrator = _fit_calibrator(
        config.model.calibration_method,
        cal_z_global,
        cal_p_global,
        y_cal,
    )

    regime_ensembles: dict[VolatilityRegime, GradientTreeEnsemble] = {}
    regime_calibrators: dict[VolatilityRegime, Calibrator] = {}
    min_cal_samples = max(20, config.model.min_regime_samples // 4)
    blend_w = float(config.model.regime_blend_weight)

    for offset, regime in enumerate(VolatilityRegime, start=1):
        train_idx = np.array(
            [i for i, r in enumerate(regimes_train) if r == regime],
            dtype=np.int64,
        )
        cal_idx = np.array(
            [i for i, r in enumerate(regimes_cal) if r == regime],
            dtype=np.int64,
        )

        if train_idx.size < config.model.min_regime_samples:
            continue
        if np.unique(y_train[train_idx]).size < 2:
            continue

        reg_ens = _build_ensemble(
            config.model,
            seed=config.data.seed + offset,
        ).fit(X_train[train_idx], y_train[train_idx])
        regime_ensembles[regime] = reg_ens

        if cal_idx.size >= min_cal_samples and np.unique(y_cal[cal_idx]).size >= 2:
            _, _, z_r_cal = reg_ens.predict_components(X_cal[cal_idx])
            blended_z_cal = (1.0 - blend_w) * cal_z_global[cal_idx] + blend_w * z_r_cal
            blended_p_cal = np.asarray(sigmoid(blended_z_cal), dtype=np.float64)
            regime_calibrators[regime] = _fit_calibrator(
                config.model.calibration_method,
                blended_z_cal,
                blended_p_cal,
                y_cal[cal_idx],
            )

    ensemble = RegimeAwareEnsemble(
        model_cfg=config.model,
        regime_cfg=config.regimes,
        global_ensemble=global_ensemble,
        global_calibrator=global_calibrator,
        regime_ensembles=regime_ensembles,
        regime_calibrators=regime_calibrators,
    )

    preds = ensemble.predict_batch(test_fvs)
    raw_probs = np.array([p.raw_p_up for p in preds], dtype=np.float64)
    cal_probs = np.array([p.p_up for p in preds], dtype=np.float64)

    raw_metrics = compute_calibration_metrics(y_test, raw_probs)
    cal_metrics = compute_calibration_metrics(y_test, cal_probs)

    regime_metrics: dict[str, RegimeMetrics] = {}
    for regime in VolatilityRegime:
        r_idx = np.array([i for i, r in enumerate(regimes_test) if r == regime], dtype=np.int64)
        if r_idx.size == 0:
            regime_metrics[regime.value] = RegimeMetrics(regime=regime, samples=0)
        else:
            rm = compute_calibration_metrics(y_test[r_idx], cal_probs[r_idx])
            regime_metrics[regime.value] = RegimeMetrics(
                regime=regime,
                samples=int(r_idx.size),
                brier_score=float(rm["brier_score"]),
                log_loss=float(rm["log_loss"]),
                ece=float(rm["ece"]),
            )

    saved_path = ensemble.save(config.model.artifact_path)

    report = TrainingReport(
        trained_at=datetime.now(UTC),
        total_samples=len(train_snaps) + len(cal_snaps) + len(test_snaps),
        train_samples=len(train_snaps),
        cal_samples=len(cal_snaps),
        test_samples=len(test_snaps),
        f0=float(global_ensemble.f0),
        eta=float(global_ensemble.learning_rate),
        n_estimators=int(global_ensemble.n_estimators),
        raw_brier=float(raw_metrics["brier_score"]),
        calibrated_brier=float(cal_metrics["brier_score"]),
        raw_log_loss=float(raw_metrics["log_loss"]),
        calibrated_log_loss=float(cal_metrics["log_loss"]),
        raw_ece=float(raw_metrics["ece"]),
        calibrated_ece=float(cal_metrics["ece"]),
        reliability_bins=cal_metrics["reliability_bins"],
        feature_importances=ensemble.feature_importances(FEATURE_NAMES),
        regime_metrics=regime_metrics,
        artifact_path=str(saved_path),
    )

    return ensemble, report
