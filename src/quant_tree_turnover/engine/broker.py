"""Execution broker protocol and simulated/paper implementations."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Protocol, runtime_checkable

from quant_tree_turnover.models.schemas import (
    AllocationDecision,
    MarketSnapshot,
    Position,
    Side,
    TradeRecord,
)


@runtime_checkable
class ExecutionBroker(Protocol):
    """Protocol for opening binary positions and settling matured trades."""

    def open_position(
        self,
        decision: AllocationDecision,
        snapshot: MarketSnapshot,
        now: datetime | None = None,
    ) -> Position:
        """Open a position for a TAKEN allocation decision."""

    def settle_matured(
        self,
        now: datetime,
        outcome_resolver: Callable[[str], Side | None] | None = None,
    ) -> list[TradeRecord]:
        """Settle all positions whose settlement_time <= now and outcome is known."""

    def get_open_positions(self) -> list[Position]:
        """Return currently open positions."""


def position_to_trade_record(position: Position) -> TradeRecord:
    """Convert an open Position to an OPEN TradeRecord for persistence."""
    return TradeRecord(
        trade_id=position.trade_id,
        market_id=position.market_id,
        asset=position.asset,
        side=position.side,
        entry_time=position.entry_time,
        close_time=position.close_time,
        settlement_time=position.settlement_time,
        entry_price=position.entry_price,
        entry_cost_per_share=position.entry_cost_per_share,
        shares=position.shares,
        total_cost=position.total_cost,
        payoff_per_share=position.payoff_per_share,
        predicted_prob=position.predicted_prob,
        score_at_entry=position.score_at_entry,
        regime=position.regime,
        status="OPEN",
        outcome=None,
        payout=0.0,
        realized_pnl=0.0,
        settled_at=None,
    )


class _BaseBroker:
    """Shared in-memory position book and deterministic settlement logic."""

    def __init__(self, id_prefix: str) -> None:
        self._id_prefix = id_prefix
        self._seq = 0
        self._positions: dict[str, Position] = {}
        self._settled_trades: list[TradeRecord] = []

    def open_position(
        self,
        decision: AllocationDecision,
        snapshot: MarketSnapshot,
        now: datetime | None = None,
    ) -> Position:
        """Open a binary position from an approved allocation decision."""
        if decision.status != "TAKEN" or decision.allocated_usd <= 0.0 or decision.shares <= 0.0:
            raise ValueError(
                "Cannot open position for non-TAKEN decision: "
                f"{decision.status} ({decision.reason})"
            )

        self._seq += 1
        trade_id = f"{self._id_prefix}-{self._seq:06d}"
        entry_time = now or snapshot.timestamp
        settlement_time = snapshot.close_time + timedelta(seconds=snapshot.settlement_delay_sec)
        opp = decision.opportunity

        position = Position(
            trade_id=trade_id,
            market_id=snapshot.market_id,
            asset=snapshot.asset,
            side=opp.side,
            entry_time=entry_time,
            close_time=snapshot.close_time,
            settlement_time=settlement_time,
            entry_price=opp.entry_price,
            entry_cost_per_share=opp.entry_cost,
            shares=decision.shares,
            total_cost=decision.allocated_usd,
            payoff_per_share=opp.payoff,
            predicted_prob=opp.p_win,
            score_at_entry=opp.score,
            regime=opp.regime,
            true_outcome=snapshot.true_outcome,
        )
        self._positions[trade_id] = position
        return position

    def settle_matured(
        self,
        now: datetime,
        outcome_resolver: Callable[[str], Side | None] | None = None,
    ) -> list[TradeRecord]:
        """Settle every open position whose settlement_time has elapsed and outcome is resolved."""
        settled: list[TradeRecord] = []
        for trade_id in list(self._positions.keys()):
            pos = self._positions[trade_id]
            if now < pos.settlement_time:
                continue

            outcome = pos.true_outcome
            if outcome is None and outcome_resolver is not None:
                outcome = outcome_resolver(pos.market_id)
            if outcome is None:
                continue

            del self._positions[trade_id]
            is_win = outcome == pos.side
            payout = pos.shares * pos.payoff_per_share if is_win else 0.0
            realized_pnl = payout - pos.total_cost
            record = TradeRecord(
                trade_id=pos.trade_id,
                market_id=pos.market_id,
                asset=pos.asset,
                side=pos.side,
                entry_time=pos.entry_time,
                close_time=pos.close_time,
                settlement_time=pos.settlement_time,
                entry_price=pos.entry_price,
                entry_cost_per_share=pos.entry_cost_per_share,
                shares=pos.shares,
                total_cost=pos.total_cost,
                payoff_per_share=pos.payoff_per_share,
                predicted_prob=pos.predicted_prob,
                score_at_entry=pos.score_at_entry,
                regime=pos.regime,
                status="SETTLED",
                outcome="WIN" if is_win else "LOSS",
                payout=payout,
                realized_pnl=realized_pnl,
                settled_at=now,
            )
            self._settled_trades.append(record)
            settled.append(record)

        return settled

    def get_open_positions(self) -> list[Position]:
        """Return currently open positions."""
        return list(self._positions.values())

    @property
    def settled_trades(self) -> list[TradeRecord]:
        """Return all settled trade records in settlement order."""
        return list(self._settled_trades)


class SimulatedBroker(_BaseBroker):
    """Deterministic in-memory execution broker for backtests and fast simulation."""

    def __init__(self) -> None:
        super().__init__(id_prefix="sim")


class PaperBroker(_BaseBroker):
    """Live-cadence paper trading broker delegating outcome resolution to live feeds."""

    def __init__(self) -> None:
        super().__init__(id_prefix="ppr")
