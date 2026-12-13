"""Core trading engine loop: settle-first cycle, simulation runner, and paper loop."""

from __future__ import annotations

import logging
import math
import signal
import threading
import uuid
from datetime import UTC, datetime

import numpy as np

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.data.features import FeatureExtractor
from quant_tree_turnover.data.feeds import MarketDataFeed
from quant_tree_turnover.data.storage import DecisionTraceLogger, StateStore
from quant_tree_turnover.engine.allocator import CapitalAllocator
from quant_tree_turnover.engine.broker import (
    ExecutionBroker,
    position_to_trade_record,
)
from quant_tree_turnover.engine.scoring import CapitalTurnoverScorer
from quant_tree_turnover.ml.regime_model import RegimeAwareEnsemble
from quant_tree_turnover.models.schemas import (
    AllocationDecision,
    BacktestReport,
    CapitalState,
    DecisionTrace,
    MarketSnapshot,
    ModelPrediction,
    OpportunityScore,
    RegimeMetrics,
    TradeRecord,
    VolatilityRegime,
)

logger = logging.getLogger(__name__)


def compute_backtest_report(
    *,
    run_id: str,
    started_at: datetime,
    completed_at: datetime,
    hours_simulated: float,
    eval_cycles: int,
    evals_per_hour: float,
    initial_capital: float,
    final_equity: float,
    equity_curve: list[CapitalState],
    settled_trades: list[TradeRecord],
) -> BacktestReport:
    """Compute standardized BacktestReport performance, drawdown, Sharpe, and turnover."""
    total_pnl = final_equity - initial_capital
    return_pct = (total_pnl / initial_capital * 100.0) if initial_capital > 0.0 else 0.0

    total_trades = len(settled_trades)
    wins = sum(1 for trade in settled_trades if trade.outcome == "WIN")
    losses = total_trades - wins
    win_rate = (wins / total_trades) if total_trades > 0 else 0.0
    avg_trade_pnl = (
        sum(trade.realized_pnl for trade in settled_trades) / total_trades
        if total_trades > 0
        else 0.0
    )

    equities = [initial_capital, *[state.total_equity for state in equity_curve]]
    cycle_returns = [
        (equities[i] - equities[i - 1]) / equities[i - 1]
        for i in range(1, len(equities))
        if equities[i - 1] > 0.0
    ]

    if len(cycle_returns) >= 2:
        arr = np.asarray(cycle_returns, dtype=np.float64)
        std_r = float(np.std(arr, ddof=1))
        if std_r > 1e-12:
            cycles_per_year = max(evals_per_hour, 1.0) * 24.0 * 365.0
            sharpe_ratio = float((np.mean(arr) / std_r) * math.sqrt(cycles_per_year))
        else:
            sharpe_ratio = 0.0
    else:
        sharpe_ratio = 0.0

    peak = equities[0]
    max_drawdown_pct = 0.0
    for eq in equities:
        peak = max(peak, eq)
        if peak > 0.0:
            dd = (peak - eq) / peak * 100.0
            max_drawdown_pct = max(max_drawdown_pct, dd)

    capital_turnover_multiple = equity_curve[-1].turnover_multiple if equity_curve else 0.0
    avg_utilization_pct = (
        float(np.mean([state.utilization_pct for state in equity_curve]))
        if equity_curve
        else 0.0
    )

    regime_breakdown: dict[str, RegimeMetrics] = {}
    for regime in VolatilityRegime:
        reg_trades = [trade for trade in settled_trades if trade.regime == regime]
        n_reg = len(reg_trades)
        if n_reg == 0:
            regime_breakdown[regime.value] = RegimeMetrics(regime=regime)
        else:
            reg_wins = sum(1 for trade in reg_trades if trade.outcome == "WIN")
            regime_breakdown[regime.value] = RegimeMetrics(
                regime=regime,
                samples=n_reg,
                trades=n_reg,
                win_rate=reg_wins / n_reg,
                total_pnl=sum(trade.realized_pnl for trade in reg_trades),
                avg_score=sum(trade.score_at_entry for trade in reg_trades) / n_reg,
            )

    return BacktestReport(
        run_id=run_id,
        started_at=started_at,
        completed_at=completed_at,
        hours_simulated=hours_simulated,
        eval_cycles=eval_cycles,
        evals_per_hour=evals_per_hour,
        initial_capital=initial_capital,
        final_equity=final_equity,
        total_pnl=total_pnl,
        return_pct=return_pct,
        total_trades=total_trades,
        wins=wins,
        losses=losses,
        win_rate=win_rate,
        avg_trade_pnl=avg_trade_pnl,
        sharpe_ratio=sharpe_ratio,
        max_drawdown_pct=max_drawdown_pct,
        capital_turnover_multiple=capital_turnover_multiple,
        avg_utilization_pct=avg_utilization_pct,
        regime_breakdown=regime_breakdown,
    )


class TradingEngine:
    """High-frequency evaluation loop with zero-cycle-lag settlement capital reuse."""

    def __init__(
        self,
        config: AppConfig,
        model: RegimeAwareEnsemble,
        feed: MarketDataFeed,
        broker: ExecutionBroker,
        store: StateStore | None = None,
        trace_logger: DecisionTraceLogger | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.feed = feed
        self.broker = broker
        self.store = store
        self.trace_logger = trace_logger

        self.feature_extractor = FeatureExtractor(config.regimes)
        self.scorer = CapitalTurnoverScorer(
            config.engine,
            config.regimes,
            spot_long_only=bool(config.binance.enabled and config.binance.spot_long_only),
        )
        self.allocator = CapitalAllocator(config.engine, config.regimes)

        self.cycle_id: int = 0
        self.equity_curve: list[CapitalState] = []
        self.settled_trades: list[TradeRecord] = []
        self.decision_traces: list[DecisionTrace] = []
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Signal the paper trading loop to stop cleanly after the current cycle."""
        self._stop_event.set()

    def _settle_and_release(self, cycle_time: datetime) -> list[TradeRecord]:
        """Step 1: Settle matured positions and immediately credit free capital before scoring."""
        settled = self.broker.settle_matured(
            cycle_time,
            outcome_resolver=self.feed.resolve_outcome,
        )
        for trade in settled:
            self.allocator.release_settled_position(trade.trade_id, trade.payout)
            self.settled_trades.append(trade)
            if self.store is not None:
                self.store.upsert_trade(trade)
        return settled

    def run_cycle(self, now: datetime | None = None) -> tuple[CapitalState, list[DecisionTrace]]:
        """Execute one settle-first -> predict -> score -> allocate -> execute cycle."""
        if now is not None:
            cycle_time = now
            self._settle_and_release(cycle_time)
            snapshots = self.feed.next_snapshots()
        elif getattr(self.feed, "_live_enabled", False):
            cycle_time = datetime.now(UTC)
            self._settle_and_release(cycle_time)
            snapshots = self.feed.next_snapshots()
        else:
            snapshots = self.feed.next_snapshots()
            cycle_time = snapshots[0].timestamp if snapshots else datetime.now(UTC)
            self._settle_and_release(cycle_time)

        self.cycle_id += 1

        if not snapshots:
            state = self.allocator.snapshot_state(cycle_time)
            self.equity_curve.append(state)
            if self.store is not None:
                self.store.record_equity(state)
            return state, []

        features = self.feature_extractor.extract_batch(snapshots)
        predictions = self.model.predict_batch(features)
        pairs = list(zip(snapshots, predictions, strict=True))

        snapshot_by_market: dict[str, MarketSnapshot] = {}
        scored_by_market: dict[
            str,
            tuple[ModelPrediction, OpportunityScore, OpportunityScore, OpportunityScore],
        ] = {}
        for snap, pred in pairs:
            opp_up, opp_down = self.scorer.score_market(snap, pred)
            best = self.scorer.select_best_side(opp_up, opp_down)
            snapshot_by_market[snap.market_id] = snap
            scored_by_market[snap.market_id] = (pred, opp_up, opp_down, best)

        ranked_eligible = self.scorer.rank_opportunities(pairs)
        decisions = self.allocator.allocate_batch(ranked_eligible, cycle_time)
        decision_by_market: dict[str, AllocationDecision] = {
            dec.opportunity.market_id: dec for dec in decisions
        }

        for dec in decisions:
            if dec.status != "TAKEN":
                continue
            snap = snapshot_by_market[dec.opportunity.market_id]
            pos = self.broker.open_position(dec, snap, now=cycle_time)
            self.allocator.register_position(pos)
            if self.store is not None:
                self.store.upsert_trade(position_to_trade_record(pos))

        state = self.allocator.snapshot_state(cycle_time)
        self.equity_curve.append(state)

        traces: list[DecisionTrace] = []
        for snap in snapshots:
            pred, opp_up, opp_down, best = scored_by_market[snap.market_id]
            alloc = decision_by_market.get(snap.market_id)
            selected_side = best.side if best.eligible else None
            metadata = {"best_skip_reason": best.skip_reason} if best.skip_reason else {}
            traces.append(
                DecisionTrace(
                    cycle_id=self.cycle_id,
                    timestamp=cycle_time,
                    market_id=snap.market_id,
                    asset=snap.asset,
                    regime=pred.regime,
                    prediction=pred,
                    opportunity_up=opp_up,
                    opportunity_down=opp_down,
                    selected_side=selected_side,
                    allocation=alloc,
                    capital_after=state,
                    metadata=metadata,
                )
            )

        self.decision_traces.extend(traces)

        if self.store is not None:
            self.store.record_equity(state)
            self.store.record_decisions(traces)
        if self.trace_logger is not None:
            self.trace_logger.log_batch(traces)

        return state, traces

    def run_simulation(
        self,
        hours: float = 6.0,
        evals_per_hour: int | None = None,
    ) -> BacktestReport:
        """Run fast-forward simulation cycles and return a BacktestReport."""
        cadence = float(evals_per_hour or self.config.engine.evals_per_hour)
        n_cycles = max(1, int(round(hours * cadence)))
        started_at = datetime.now(UTC)

        for _ in range(n_cycles):
            self.run_cycle()

        completed_at = datetime.now(UTC)
        report = compute_backtest_report(
            run_id=f"sim-{uuid.uuid4().hex[:10]}",
            started_at=started_at,
            completed_at=completed_at,
            hours_simulated=hours,
            eval_cycles=n_cycles,
            evals_per_hour=cadence,
            initial_capital=self.allocator.initial_capital,
            final_equity=self.allocator.total_equity,
            equity_curve=self.equity_curve,
            settled_trades=self.settled_trades,
        )
        if self.store is not None:
            self.store.save_backtest_report(report)
        return report

    def run_paper_loop(self, max_cycles: int | None = None) -> None:
        """Run real-time paper evaluation cycles with graceful SIGINT/SIGTERM handling."""
        self._stop_event.clear()
        interval_sec = 3600.0 / float(self.config.engine.evals_per_hour)

        prev_handlers: dict[int, object] = {}

        def _handle_signal(signum: int, _frame: object) -> None:
            logger.info("Received signal %s; stopping paper loop cleanly", signum)
            self.stop()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, _handle_signal)
            except ValueError:
                # Signal registration is only allowed from the main interpreter thread.
                pass

        cycles_run = 0
        try:
            while not self._stop_event.is_set():
                self.run_cycle()
                cycles_run += 1
                if max_cycles is not None and cycles_run >= max_cycles:
                    break
                self._stop_event.wait(timeout=interval_sec)
        finally:
            for sig, handler in prev_handlers.items():
                try:
                    signal.signal(sig, handler)  # type: ignore[arg-type]
                except (ValueError, TypeError):
                    pass
