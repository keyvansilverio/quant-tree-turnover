"""Capital allocator, fractional Kelly sizing, risk limits, and immediate capital reuse."""

from __future__ import annotations

from datetime import datetime

from quant_tree_turnover.config import EngineConfig, RegimeParamConfig
from quant_tree_turnover.models.schemas import (
    AllocationDecision,
    CapitalState,
    OpportunityScore,
    Position,
    VolatilityRegime,
)


class CapitalAllocator:
    """Manages free vs locked capital, exposure caps, Kelly sizing, and settlement release."""

    def __init__(self, engine_cfg: EngineConfig, regime_cfg: RegimeParamConfig) -> None:
        self.engine_cfg = engine_cfg
        self.regime_cfg = regime_cfg
        self.initial_capital: float = float(engine_cfg.initial_capital)
        self.free_capital: float = float(engine_cfg.initial_capital)
        self.locked_capital: float = 0.0
        self.realized_pnl: float = 0.0
        self.cumulative_volume_deployed: float = 0.0
        self.open_positions: dict[str, Position] = {}
        self.high_watermark_equity: float = float(engine_cfg.initial_capital)
        self._regime_kelly_mults: dict[VolatilityRegime, float] = {
            VolatilityRegime.LOW_VOL: regime_cfg.low_vol_kelly_mult,
            VolatilityRegime.NORMAL_VOL: regime_cfg.normal_vol_kelly_mult,
            VolatilityRegime.HIGH_VOL: regime_cfg.high_vol_kelly_mult,
        }

    @property
    def total_equity(self) -> float:
        """Current mark-to-cost equity equal to free plus locked capital."""
        return self.free_capital + self.locked_capital

    def is_drawdown_breached(self) -> bool:
        """Return True when equity drawdown from high watermark reaches the daily limit."""
        if self.high_watermark_equity <= 0.0:
            return False
        drawdown = (self.high_watermark_equity - self.total_equity) / self.high_watermark_equity
        return drawdown >= self.engine_cfg.max_daily_drawdown_pct

    def register_position(self, position: Position) -> None:
        """Track an opened position without double-deducting already-allocated capital."""
        self.open_positions[position.trade_id] = position

    def release_settled_position(self, trade_id: str, payout: float) -> float:
        """Release locked capital and credit payout immediately back into free capital."""
        pos = self.open_positions.pop(trade_id, None)
        if pos is None:
            raise KeyError(f"Cannot release unknown open position: {trade_id}")

        pnl = payout - pos.total_cost
        self.locked_capital = max(0.0, self.locked_capital - pos.total_cost)
        self.free_capital += payout
        self.realized_pnl += pnl
        self.high_watermark_equity = max(self.high_watermark_equity, self.total_equity)
        return pnl

    def allocate_batch(
        self,
        ranked_opportunities: list[OpportunityScore],
        now: datetime,
    ) -> list[AllocationDecision]:
        """Allocate capital in strict descending score order under risk and depth caps."""
        del now  # Reserved for future intraday windowing; drawdown tracks HWM directly.
        ordered = sorted(ranked_opportunities, key=lambda o: o.score, reverse=True)

        if self.is_drawdown_breached():
            return [
                AllocationDecision(
                    opportunity=opp,
                    allocated_usd=0.0,
                    shares=0.0,
                    kelly_fraction=0.0,
                    status="SKIPPED",
                    reason="daily_drawdown_circuit_breaker",
                )
                for opp in ordered
            ]

        equity = self.total_equity
        active_markets = {pos.market_id for pos in self.open_positions.values()}
        asset_exposure: dict[str, float] = {}
        for pos in self.open_positions.values():
            asset_exposure[pos.asset] = asset_exposure.get(pos.asset, 0.0) + pos.total_cost

        decisions: list[AllocationDecision] = []
        for opp in ordered:
            if not opp.eligible:
                decisions.append(
                    AllocationDecision(
                        opportunity=opp,
                        allocated_usd=0.0,
                        shares=0.0,
                        kelly_fraction=0.0,
                        status="SKIPPED",
                        reason=opp.skip_reason or "ineligible",
                    )
                )
                continue

            if opp.market_id in active_markets:
                decisions.append(
                    AllocationDecision(
                        opportunity=opp,
                        allocated_usd=0.0,
                        shares=0.0,
                        kelly_fraction=0.0,
                        status="SKIPPED",
                        reason="existing_market_position",
                    )
                )
                continue

            denom = max(opp.payoff - opp.entry_cost, 1e-6)
            full_kelly = max(0.0, (opp.p_win * opp.payoff - opp.entry_cost) / denom)
            regime_mult = self._regime_kelly_mults.get(opp.regime, 1.0)
            scaled_kelly = full_kelly * self.engine_cfg.kelly_fraction * regime_mult
            target_usd = scaled_kelly * equity

            cap_free = max(0.0, self.free_capital)
            cap_util = max(0.0, self.engine_cfg.max_utilization_pct * equity - self.locked_capital)
            cap_pos = max(0.0, self.engine_cfg.max_position_pct * equity)
            current_asset_exp = asset_exposure.get(opp.asset, 0.0)
            cap_asset = max(
                0.0,
                self.engine_cfg.max_asset_exposure_pct * equity - current_asset_exp,
            )
            cap_depth = max(0.0, opp.available_depth_usd * self.engine_cfg.max_book_depth_fraction)

            allocated_usd = min(target_usd, cap_free, cap_util, cap_pos, cap_asset, cap_depth)

            if allocated_usd < self.engine_cfg.min_order_usd:
                reason = self._skip_reason_for_cap(
                    cap_free=cap_free,
                    cap_util=cap_util,
                    cap_asset=cap_asset,
                )
                decisions.append(
                    AllocationDecision(
                        opportunity=opp,
                        allocated_usd=0.0,
                        shares=0.0,
                        kelly_fraction=scaled_kelly,
                        status="SKIPPED",
                        reason=reason,
                    )
                )
                continue

            shares = allocated_usd / opp.entry_cost
            self.free_capital -= allocated_usd
            self.locked_capital += allocated_usd
            self.cumulative_volume_deployed += allocated_usd
            active_markets.add(opp.market_id)
            asset_exposure[opp.asset] = current_asset_exp + allocated_usd

            decisions.append(
                AllocationDecision(
                    opportunity=opp,
                    allocated_usd=allocated_usd,
                    shares=shares,
                    kelly_fraction=scaled_kelly,
                    status="TAKEN",
                    reason="allocated",
                )
            )

        return decisions

    def _skip_reason_for_cap(self, cap_free: float, cap_util: float, cap_asset: float) -> str:
        min_order = self.engine_cfg.min_order_usd
        if cap_free < min_order:
            return "insufficient_free_capital"
        if cap_util < min_order:
            return "max_utilization_reached"
        if cap_asset < min_order:
            return "max_asset_exposure_reached"
        return "below_min_order_usd"

    def snapshot_state(self, now: datetime) -> CapitalState:
        """Capture point-in-time capital utilization and turnover metrics."""
        equity = self.total_equity
        utilization_pct = (self.locked_capital / equity * 100.0) if equity > 0.0 else 0.0
        turnover_multiple = (
            self.cumulative_volume_deployed / self.initial_capital
            if self.initial_capital > 0.0
            else 0.0
        )
        return CapitalState(
            timestamp=now,
            initial_capital=self.initial_capital,
            free_capital=self.free_capital,
            locked_capital=self.locked_capital,
            realized_pnl=self.realized_pnl,
            total_equity=equity,
            utilization_pct=utilization_pct,
            cumulative_volume_deployed=self.cumulative_volume_deployed,
            turnover_multiple=turnover_multiple,
            open_positions_count=len(self.open_positions),
        )
