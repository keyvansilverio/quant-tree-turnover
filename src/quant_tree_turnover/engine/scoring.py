"""Capital turnover scoring and opportunity ranking."""

from __future__ import annotations

from quant_tree_turnover.config import EngineConfig, RegimeParamConfig
from quant_tree_turnover.models.schemas import (
    MarketSnapshot,
    ModelPrediction,
    OpportunityScore,
    Side,
    VolatilityRegime,
)


class CapitalTurnoverScorer:
    """Scores binary Up/Down opportunities by expected return per unit capital-hour."""

    def __init__(
        self,
        engine_cfg: EngineConfig,
        regime_cfg: RegimeParamConfig,
        spot_long_only: bool = False,
    ) -> None:
        self.engine_cfg = engine_cfg
        self.regime_cfg = regime_cfg
        self.spot_long_only = spot_long_only
        self._regime_edge_mults: dict[VolatilityRegime, float] = {
            VolatilityRegime.LOW_VOL: regime_cfg.low_vol_min_edge_mult,
            VolatilityRegime.NORMAL_VOL: regime_cfg.normal_vol_min_edge_mult,
            VolatilityRegime.HIGH_VOL: regime_cfg.high_vol_min_edge_mult,
        }

    def _effective_min_edge(self, regime: VolatilityRegime) -> float:
        return self.engine_cfg.min_edge * self._regime_edge_mults.get(regime, 1.0)

    def score_side(
        self,
        snapshot: MarketSnapshot,
        prediction: ModelPrediction,
        side: Side,
    ) -> OpportunityScore:
        """Compute fee-adjusted edge, turnover score, and eligibility for one side."""
        if side == Side.UP:
            entry_price = snapshot.up_ask
            bid_price = snapshot.up_bid
            p_win = prediction.p_up
            available_depth_usd = snapshot.book_depth_ask
        else:
            entry_price = snapshot.down_ask
            bid_price = snapshot.down_bid
            p_win = prediction.p_down
            available_depth_usd = snapshot.book_depth_bid

        spread_bps = max(0.0, (entry_price - bid_price) * 10_000.0)

        entry_cost = entry_price * (1.0 + snapshot.fee_rate) + self.engine_cfg.fixed_fee
        tau_hours = max(
            (snapshot.time_remaining_sec + snapshot.settlement_delay_sec) / 3600.0,
            self.engine_cfg.min_tau_hours,
        )
        edge = p_win * snapshot.payoff - entry_cost
        score = edge / (entry_cost * tau_hours)

        effective_min_edge = self._effective_min_edge(prediction.regime)

        eligible = False
        skip_reason: str | None = None
        if self.spot_long_only and side == Side.DOWN:
            skip_reason = "spot_long_only"
        elif entry_cost >= snapshot.payoff:
            skip_reason = "cost_exceeds_payoff"
        elif edge <= 0.0:
            skip_reason = "negative_edge"
        elif edge < effective_min_edge:
            skip_reason = "edge_below_threshold"
        elif score < self.engine_cfg.min_score:
            skip_reason = "score_below_threshold"
        elif spread_bps > self.engine_cfg.max_spread_bps:
            skip_reason = "spread_too_wide"
        elif available_depth_usd < self.engine_cfg.min_book_depth_usd:
            skip_reason = "insufficient_depth"
        else:
            eligible = True

        return OpportunityScore(
            market_id=snapshot.market_id,
            asset=snapshot.asset,
            side=side,
            p_win=p_win,
            payoff=snapshot.payoff,
            entry_price=entry_price,
            entry_cost=entry_cost,
            tau_hours=tau_hours,
            edge=edge,
            score=score,
            regime=prediction.regime,
            eligible=eligible,
            skip_reason=skip_reason,
            available_depth_usd=available_depth_usd,
            spread_bps=spread_bps,
            time_remaining_sec=snapshot.time_remaining_sec,
        )

    def score_market(
        self,
        snapshot: MarketSnapshot,
        prediction: ModelPrediction,
    ) -> tuple[OpportunityScore, OpportunityScore]:
        """Evaluate both UP and DOWN sides for a single market."""
        return (
            self.score_side(snapshot, prediction, Side.UP),
            self.score_side(snapshot, prediction, Side.DOWN),
        )

    @staticmethod
    def select_best_side(
        opp_up: OpportunityScore,
        opp_down: OpportunityScore,
    ) -> OpportunityScore:
        """Pick the highest-scoring eligible side, or highest-scoring side if neither eligible."""
        if opp_up.eligible and opp_down.eligible:
            return opp_up if opp_up.score >= opp_down.score else opp_down
        if opp_up.eligible:
            return opp_up
        if opp_down.eligible:
            return opp_down
        return opp_up if opp_up.score >= opp_down.score else opp_down

    def rank_opportunities(
        self,
        pairs: list[tuple[MarketSnapshot, ModelPrediction]],
    ) -> list[OpportunityScore]:
        """Evaluate all markets, keep best eligible side per market, sort descending by score."""
        eligible_best: list[OpportunityScore] = []
        for snapshot, prediction in pairs:
            opp_up, opp_down = self.score_market(snapshot, prediction)
            best = self.select_best_side(opp_up, opp_down)
            if best.eligible:
                eligible_best.append(best)
        eligible_best.sort(key=lambda opp: opp.score, reverse=True)
        return eligible_best
