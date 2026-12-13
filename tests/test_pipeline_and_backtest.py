"""End-to-end tests for data simulator, 22-feature extraction, training, and backtest."""

from __future__ import annotations

import math
from pathlib import Path

from quant_tree_turnover.config import AppConfig, DataConfig, EngineConfig, ModelConfig
from quant_tree_turnover.data.features import FeatureExtractor, classify_regime
from quant_tree_turnover.data.simulator import CryptoUpDownSimulator
from quant_tree_turnover.data.storage import StateStore
from quant_tree_turnover.engine.backtest import Backtester
from quant_tree_turnover.ml.trainer import train_model
from quant_tree_turnover.models.schemas import FEATURE_NAMES, VolatilityRegime


def test_simulator_determinism_and_22_features() -> None:
    """Verify simulator reproducibility, multi-asset generation, and clean 22 features."""
    cfg = AppConfig(
        data=DataConfig(
            assets=["BTC-USD", "ETH-USD", "SOL-USD"],
            market_durations_sec=[300, 900, 1800],
            seed=123,
        )
    )
    sim_a = CryptoUpDownSimulator(cfg, seed=123)
    sim_b = CryptoUpDownSimulator(cfg, seed=123)

    cycles_a = sim_a.generate_historical_dataset(hours=1.5, evals_per_hour=120)
    cycles_b = sim_b.generate_historical_dataset(hours=1.5, evals_per_hour=120)

    assert len(cycles_a) == len(cycles_b) == 180
    assert cycles_a[0][0].spot_price == cycles_b[0][0].spot_price
    assert cycles_a[-1][0].spot_price == cycles_b[-1][0].spot_price

    assets_seen = {snap.asset for cycle in cycles_a for snap in cycle}
    assert assets_seen == {"BTC-USD", "ETH-USD", "SOL-USD"}

    extractor = FeatureExtractor(cfg.regimes)
    first_cycle_fvs = extractor.extract_batch(cycles_a[10])
    assert len(first_cycle_fvs) == len(cycles_a[10])

    for fv in first_cycle_fvs:
        assert set(fv.features.keys()) == set(FEATURE_NAMES)
        ordered = fv.to_ordered_list()
        assert len(ordered) == 22
        assert all(math.isfinite(v) for v in ordered)

    # Check regime classifier boundaries
    assert classify_regime(0.0001, cfg.regimes) == VolatilityRegime.LOW_VOL
    assert classify_regime(cfg.regimes.low_vol_threshold + 0.0002, cfg.regimes) == (
        VolatilityRegime.NORMAL_VOL
    )
    assert classify_regime(cfg.regimes.high_vol_threshold + 0.0005, cfg.regimes) == (
        VolatilityRegime.HIGH_VOL
    )


def test_chronological_training_and_backtest_end_to_end(tmp_path: Path) -> None:
    """Verify train_model + Backtester produce valid metrics and 100-150 evals/hr cadence."""
    artifact_path = tmp_path / "model.json"
    db_path = tmp_path / "state.db"
    trace_path = tmp_path / "trace.jsonl"

    cfg = AppConfig(
        engine=EngineConfig(
            initial_capital=10_000.0,
            evals_per_hour=120,
            min_edge=0.01,
            min_score=0.05,
        ),
        model=ModelConfig(
            n_estimators=25,
            learning_rate=0.08,
            max_depth=3,
            min_samples_leaf=20,
            min_regime_samples=100,
            artifact_path=str(artifact_path),
        ),
        data=DataConfig(
            seed=42,
            train_hours=8.0,
            backtest_hours=4.0,
            db_path=str(db_path),
            decision_trace_path=str(trace_path),
        ),
    )

    sim = CryptoUpDownSimulator(cfg, seed=42)
    train_cycles = sim.generate_historical_dataset(hours=8.0, evals_per_hour=120)
    model, train_report = train_model(cfg, snapshots_by_cycle=train_cycles)

    assert artifact_path.exists()
    assert train_report.total_samples > 0
    assert train_report.train_samples > 0
    assert train_report.cal_samples > 0
    assert train_report.test_samples > 0
    assert 0.0 <= train_report.calibrated_brier <= 0.5
    assert 0.0 <= train_report.calibrated_ece <= 1.0

    store = StateStore(db_path)
    store.save_training_report(train_report)

    backtester = Backtester(cfg, model=model, store=store)
    bt_cycles = sim.generate_historical_dataset(hours=4.0, evals_per_hour=120)
    report = backtester.run(snapshots_by_cycle=bt_cycles)

    assert report.eval_cycles == 480
    assert 100.0 <= report.evals_per_hour <= 150.0
    assert report.total_trades > 0
    assert report.capital_turnover_multiple > 0.0
    assert math.isfinite(report.final_equity)
    assert math.isfinite(report.sharpe_ratio)
    assert 0.0 <= report.win_rate <= 1.0
