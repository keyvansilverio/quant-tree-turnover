"""Chronological out-of-sample backtester."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.data.feeds import HistoricalFeed
from quant_tree_turnover.data.simulator import CryptoUpDownSimulator
from quant_tree_turnover.data.storage import DecisionTraceLogger, StateStore
from quant_tree_turnover.engine.broker import SimulatedBroker
from quant_tree_turnover.engine.loop import TradingEngine, compute_backtest_report
from quant_tree_turnover.ml.regime_model import RegimeAwareEnsemble
from quant_tree_turnover.ml.trainer import train_model
from quant_tree_turnover.models.schemas import BacktestReport, MarketSnapshot


class Backtester:
    """Executes chronological out-of-sample backtests and persists results."""

    def __init__(
        self,
        config: AppConfig,
        model: RegimeAwareEnsemble | None = None,
        store: StateStore | None = None,
        trace_logger: DecisionTraceLogger | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.store = store
        self.trace_logger = trace_logger

    def _prepare_model_and_cycles(
        self,
        hours: float,
        evals_per_hour: int,
        snapshots_by_cycle: list[list[MarketSnapshot]] | None,
    ) -> tuple[RegimeAwareEnsemble, list[list[MarketSnapshot]]]:
        if snapshots_by_cycle is not None:
            if self.model is not None:
                return self.model, snapshots_by_cycle
            split_idx = max(5, int(0.60 * len(snapshots_by_cycle)))
            train_cycles = snapshots_by_cycle[:split_idx]
            test_cycles = snapshots_by_cycle[split_idx:]
            model, train_report = train_model(self.config, snapshots_by_cycle=train_cycles)
            self.model = model
            if self.store is not None:
                self.store.save_training_report(train_report)
            return model, test_cycles

        artifact_path = Path(self.config.model.artifact_path)
        if self.model is None and artifact_path.exists():
            self.model = RegimeAwareEnsemble.load(artifact_path)

        if self.model is not None:
            sim = CryptoUpDownSimulator(self.config, seed=self.config.data.seed + 1000)
            test_cycles = sim.generate_historical_dataset(
                hours=hours,
                evals_per_hour=evals_per_hour,
            )
            return self.model, test_cycles

        # No trained model supplied or saved yet: generate full timeline and split strictly
        train_hours = self.config.data.train_hours
        sim = CryptoUpDownSimulator(self.config, seed=self.config.data.seed)
        all_cycles = sim.generate_historical_dataset(
            hours=train_hours + hours,
            evals_per_hour=evals_per_hour,
        )
        n_train_cycles = max(5, int(round(train_hours * evals_per_hour)))
        if n_train_cycles >= len(all_cycles):
            n_train_cycles = max(5, int(0.65 * len(all_cycles)))
        train_cycles = all_cycles[:n_train_cycles]
        test_cycles = all_cycles[n_train_cycles:]

        model, train_report = train_model(self.config, snapshots_by_cycle=train_cycles)
        self.model = model
        if self.store is not None:
            self.store.save_training_report(train_report)
        return model, test_cycles

    def run(
        self,
        hours: float | None = None,
        evals_per_hour: int | None = None,
        snapshots_by_cycle: list[list[MarketSnapshot]] | None = None,
    ) -> BacktestReport:
        """Run chronological out-of-sample evaluation and persist BacktestReport."""
        backtest_hours = float(hours if hours is not None else self.config.data.backtest_hours)
        cadence = int(evals_per_hour or self.config.engine.evals_per_hour)

        model, test_cycles = self._prepare_model_and_cycles(
            hours=backtest_hours,
            evals_per_hour=cadence,
            snapshots_by_cycle=snapshots_by_cycle,
        )

        feed = HistoricalFeed(test_cycles)
        broker = SimulatedBroker()
        engine = TradingEngine(
            config=self.config,
            model=model,
            feed=feed,
            broker=broker,
            store=self.store,
            trace_logger=self.trace_logger,
        )

        started_at = datetime.now(UTC)
        while feed.has_next():
            engine.run_cycle()
        completed_at = datetime.now(UTC)

        actual_cycles = len(test_cycles)
        actual_hours = actual_cycles / float(cadence) if cadence > 0 else backtest_hours
        report = compute_backtest_report(
            run_id=f"bt-{uuid.uuid4().hex[:10]}",
            started_at=started_at,
            completed_at=completed_at,
            hours_simulated=actual_hours,
            eval_cycles=actual_cycles,
            evals_per_hour=float(cadence),
            initial_capital=engine.allocator.initial_capital,
            final_equity=engine.allocator.total_equity,
            equity_curve=engine.equity_curve,
            settled_trades=engine.settled_trades,
        )
        if self.store is not None:
            self.store.save_backtest_report(report)
        return report
