"""Tests for capital turnover scoring, risk limits, and zero-lag capital reuse."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from quant_tree_turnover.config import AppConfig, EngineConfig, RegimeParamConfig
from quant_tree_turnover.data.feeds import MarketDataFeed
from quant_tree_turnover.engine.allocator import CapitalAllocator
from quant_tree_turnover.engine.broker import SimulatedBroker
from quant_tree_turnover.engine.loop import TradingEngine
from quant_tree_turnover.engine.scoring import CapitalTurnoverScorer
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    MarketSnapshot,
    ModelPrediction,
    Side,
    VolatilityRegime,
)


def _snapshot(
    market_id: str,
    asset: str = "BTC-USD",
    now: datetime | None = None,
    time_remaining_sec: float = 300.0,
    up_ask: float = 0.50,
    down_ask: float = 0.52,
    up_bid: float = 0.49,
    down_bid: float = 0.51,
    fee_rate: float = 0.015,
    payoff: float = 1.0,
    settlement_delay_sec: float = 5.0,
    book_depth_ask: float = 5000.0,
    book_depth_bid: float = 5000.0,
    true_outcome: Side | None = Side.UP,
) -> MarketSnapshot:
    ts = now or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    return MarketSnapshot(
        market_id=market_id,
        asset=asset,
        timestamp=ts,
        close_time=ts + timedelta(seconds=time_remaining_sec),
        strike_price=90_000.0,
        spot_price=90_100.0,
        duration_sec=max(time_remaining_sec, 60.0),
        time_remaining_sec=time_remaining_sec,
        up_bid=up_bid,
        up_ask=up_ask,
        down_bid=down_bid,
        down_ask=down_ask,
        bid_vol_1=500.0,
        ask_vol_1=500.0,
        bid_vol_5=2000.0,
        ask_vol_5=2000.0,
        book_depth_bid=book_depth_bid,
        book_depth_ask=book_depth_ask,
        fee_rate=fee_rate,
        payoff=payoff,
        settlement_delay_sec=settlement_delay_sec,
        recent_returns=[0.0001, 0.0002, -0.0001, 0.00015, 0.0001],
        true_outcome=true_outcome,
    )


def _prediction(
    market_id: str,
    p_up: float = 0.65,
    regime: VolatilityRegime = VolatilityRegime.NORMAL_VOL,
    now: datetime | None = None,
) -> ModelPrediction:
    ts = now or datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    p_down = 1.0 - p_up
    log_odds = math.log(p_up / p_down)
    return ModelPrediction(
        market_id=market_id,
        timestamp=ts,
        regime=regime,
        f0=0.0,
        eta=0.08,
        tree_sum=log_odds / 0.08,
        raw_log_odds=log_odds,
        raw_p_up=p_up,
        p_up=p_up,
        p_down=p_down,
        calibration_method="platt",
        top_features={FEATURE_NAMES[0]: 0.1},
    )


def test_turnover_score_formula_exact_and_skip_reasons() -> None:
    """Verify C_s, tau_s, Score_s formulas and explicit skip_reason guards."""
    engine_cfg = EngineConfig(
        fee_rate=0.015,
        fixed_fee=0.01,
        settlement_delay_sec=5.0,
        min_edge=0.02,
        min_score=0.50,
        max_spread_bps=400.0,
        min_book_depth_usd=100.0,
    )
    regime_cfg = RegimeParamConfig()
    scorer = CapitalTurnoverScorer(engine_cfg=engine_cfg, regime_cfg=regime_cfg)

    snap = _snapshot(
        "m-formula",
        time_remaining_sec=295.0,
        up_ask=0.50,
        up_bid=0.49,
        down_ask=0.52,
        down_bid=0.51,
        fee_rate=0.015,
        payoff=1.0,
        settlement_delay_sec=5.0,
        book_depth_ask=1000.0,
    )
    pred = _prediction("m-formula", p_up=0.65, regime=VolatilityRegime.NORMAL_VOL)
    ranked = scorer.rank_opportunities([(snap, pred)])
    assert len(ranked) == 1
    opp = ranked[0]
    assert opp.side == Side.UP
    assert opp.eligible is True

    expected_c = 0.50 * (1.0 + 0.015) + 0.01
    expected_tau = (295.0 + 5.0) / 3600.0
    expected_edge = 0.65 * 1.0 - expected_c
    expected_score = expected_edge / (expected_c * expected_tau)

    assert math.isclose(opp.entry_cost, expected_c, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(opp.tau_hours, expected_tau, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(opp.edge, expected_edge, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(opp.score, expected_score, rel_tol=1e-12, abs_tol=1e-12)

    # Negative edge -> skipped with negative_edge
    neg_snap = _snapshot("m-neg", up_ask=0.70, up_bid=0.69, down_ask=0.70, down_bid=0.69)
    neg_pred = _prediction("m-neg", p_up=0.50)
    neg_up, neg_down = scorer.score_market(neg_snap, neg_pred)
    assert not neg_up.eligible and neg_up.skip_reason == "negative_edge"
    assert not neg_down.eligible and neg_down.skip_reason == "negative_edge"

    # Low score (positive edge >= min_edge, very long tau so score < min_score)
    slow_snap = _snapshot(
        "m-slow",
        time_remaining_sec=72_000.0,  # 20 hours
        up_ask=0.50,
        up_bid=0.49,
        down_ask=0.60,
        down_bid=0.59,
    )
    slow_pred = _prediction("m-slow", p_up=0.56)
    slow_up, _ = scorer.score_market(slow_snap, slow_pred)
    assert slow_up.edge >= engine_cfg.min_edge
    assert slow_up.score < engine_cfg.min_score
    assert not slow_up.eligible
    assert slow_up.skip_reason == "score_below_threshold"

    # Wide spread -> spread_too_wide
    wide_snap = _snapshot("m-wide", up_ask=0.55, up_bid=0.40)
    wide_up, _ = scorer.score_market(wide_snap, _prediction("m-wide", p_up=0.75))
    assert not wide_up.eligible
    assert wide_up.skip_reason == "spread_too_wide"

    # Insufficient depth -> insufficient_depth
    thin_snap = _snapshot("m-thin", book_depth_ask=25.0)
    thin_up, _ = scorer.score_market(thin_snap, _prediction("m-thin", p_up=0.75))
    assert not thin_up.eligible
    assert thin_up.skip_reason == "insufficient_depth"


def test_allocator_descending_priority_and_risk_limits() -> None:
    """Verify scarce capital goes to highest Score_s first and risk caps hold."""
    now = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    engine_cfg = EngineConfig(
        initial_capital=1_000.0,
        kelly_fraction=1.0,
        max_position_pct=0.40,
        max_asset_exposure_pct=0.70,
        max_utilization_pct=0.80,
        max_book_depth_fraction=0.50,
        max_daily_drawdown_pct=0.15,
        min_order_usd=25.0,
        min_score=0.05,
        min_edge=0.01,
    )
    regime_cfg = RegimeParamConfig()
    scorer = CapitalTurnoverScorer(engine_cfg, regime_cfg)
    allocator = CapitalAllocator(engine_cfg, regime_cfg)

    # Market A: shorter tau -> higher score; Market B: lower score; Market C: medium score
    pairs = [
        (
            _snapshot("m-low-score", asset="ETH-USD", time_remaining_sec=1800.0, up_ask=0.45),
            _prediction("m-low-score", p_up=0.65),
        ),
        (
            _snapshot("m-high-score", asset="BTC-USD", time_remaining_sec=120.0, up_ask=0.45),
            _prediction("m-high-score", p_up=0.72),
        ),
        (
            _snapshot("m-mid-score", asset="SOL-USD", time_remaining_sec=400.0, up_ask=0.45),
            _prediction("m-mid-score", p_up=0.68),
        ),
    ]
    ranked = scorer.rank_opportunities(pairs)
    assert [o.market_id for o in ranked] == ["m-high-score", "m-mid-score", "m-low-score"]

    decisions = allocator.allocate_batch(ranked, now=now)
    taken = [d for d in decisions if d.status == "TAKEN"]
    assert len(taken) >= 2
    assert taken[0].opportunity.market_id == "m-high-score"
    # Max position cap: <= 40% of 1000 = 400
    assert all(d.allocated_usd <= 400.0 + 1e-6 for d in taken)

    state = allocator.snapshot_state(now)
    # Utilization cap: <= 80% of 1000 = 800
    assert state.locked_capital <= 800.0 + 1e-6
    assert math.isclose(state.free_capital + state.locked_capital, state.total_equity, abs_tol=1e-6)

    # Asset exposure cap check: try two high-score BTC-USD markets when max_asset_exposure_pct=0.50
    cfg_asset = EngineConfig(
        initial_capital=1_000.0,
        kelly_fraction=1.0,
        max_position_pct=0.40,
        max_asset_exposure_pct=0.50,
        max_utilization_pct=0.95,
        min_order_usd=25.0,
    )
    alloc_asset = CapitalAllocator(cfg_asset, regime_cfg)
    btc_pairs = [
        (_snapshot("btc-1", asset="BTC-USD", time_remaining_sec=120.0), _prediction("btc-1", 0.80)),
        (_snapshot("btc-2", asset="BTC-USD", time_remaining_sec=150.0), _prediction("btc-2", 0.78)),
    ]
    btc_decisions = alloc_asset.allocate_batch(
        CapitalTurnoverScorer(cfg_asset, regime_cfg).rank_opportunities(btc_pairs), now=now
    )
    btc_total = sum(d.allocated_usd for d in btc_decisions if d.status == "TAKEN")
    assert btc_total <= 500.0 + 1e-6

    # Drawdown circuit breaker check: simulate loss exceeding 15% of HWM
    alloc_dd = CapitalAllocator(engine_cfg, regime_cfg)
    dd_snap = _snapshot("dd-1", time_remaining_sec=120.0)
    dd_opp = scorer.rank_opportunities([(dd_snap, _prediction("dd-1", 0.75))])
    first_dec = alloc_dd.allocate_batch(dd_opp, now=now)
    assert first_dec[0].status == "TAKEN"
    dd_broker = SimulatedBroker()
    pos = dd_broker.open_position(first_dec[0], dd_snap, now=now)
    alloc_dd.register_position(pos)
    # Settle with 0 payout so realized loss exceeds 15% (pos cost was up to 400 -> 40% loss)
    alloc_dd.release_settled_position(pos.trade_id, payout=0.0)
    next_opp = scorer.rank_opportunities(
        [(_snapshot("dd-2", time_remaining_sec=120.0), _prediction("dd-2", 0.85))]
    )
    blocked = alloc_dd.allocate_batch(next_opp, now=now + timedelta(minutes=1))
    assert blocked[0].status == "SKIPPED"
    assert "drawdown" in blocked[0].reason.lower()


class _DeterministicTwoStepFeed(MarketDataFeed):
    """Stub feed delivering cycle N market (settles at N+1) and cycle N+1 new market."""

    def __init__(self, t0: datetime) -> None:
        self.t0 = t0
        self.step_idx = 0
        self.outcomes = {"mkt-cycle-0": Side.UP, "mkt-cycle-1": Side.UP}

    def next_snapshots(self) -> list[MarketSnapshot]:
        if self.step_idx == 0:
            self.step_idx += 1
            return [
                _snapshot(
                    market_id="mkt-cycle-0",
                    asset="BTC-USD",
                    now=self.t0,
                    time_remaining_sec=25.0,
                    settlement_delay_sec=5.0,
                    up_ask=0.45,
                    up_bid=0.44,
                    book_depth_ask=10_000.0,
                    true_outcome=Side.UP,
                )
            ]
        t1 = self.t0 + timedelta(seconds=30)
        self.step_idx += 1
        return [
            _snapshot(
                market_id="mkt-cycle-1",
                asset="ETH-USD",
                now=t1,
                time_remaining_sec=60.0,
                settlement_delay_sec=5.0,
                up_ask=0.45,
                up_bid=0.44,
                book_depth_ask=10_000.0,
                true_outcome=Side.UP,
            )
        ]

    def resolve_outcome(self, market_id: str) -> Side | None:
        return self.outcomes.get(market_id)


class _ConstantStubModel:
    """Stub RegimeAwareEnsemble returning a deterministic high-edge prediction."""

    def __init__(self, p_up: float = 0.78) -> None:
        self.p_up = p_up

    def predict(self, fv) -> ModelPrediction:
        return _prediction(fv.market_id, p_up=self.p_up, regime=fv.regime, now=fv.timestamp)

    def predict_batch(self, fvs) -> list[ModelPrediction]:
        return [self.predict(fv) for fv in fvs]


def test_immediate_capital_reuse_on_exact_settlement_cycle() -> None:
    """CRITICAL: Cycle N locks 90% capital; Cycle N+1 settles it and reuses capital immediately."""
    t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
    cfg = AppConfig(
        engine=EngineConfig(
            initial_capital=1_000.0,
            kelly_fraction=1.0,
            max_position_pct=0.90,
            max_asset_exposure_pct=0.90,
            max_utilization_pct=0.90,
            max_book_depth_fraction=0.90,
            min_order_usd=200.0,
            fee_rate=0.015,
            settlement_delay_sec=5.0,
        )
    )
    feed = _DeterministicTwoStepFeed(t0)
    broker = SimulatedBroker()
    engine = TradingEngine(
        config=cfg,
        model=_ConstantStubModel(p_up=0.95),  # type: ignore[arg-type]
        feed=feed,
        broker=broker,
    )

    # Cycle 0: opens mkt-cycle-0 locking up to 90% ($900) of $1,000 initial capital
    state0, traces0 = engine.run_cycle(now=t0)
    assert len(traces0) == 1
    assert traces0[0].allocation is not None
    assert traces0[0].allocation.status == "TAKEN"
    assert state0.open_positions_count == 1
    assert state0.locked_capital >= 890.0
    assert state0.free_capital <= 110.0

    # Cycle 1 at t0 + 30s == exact settlement_time (25s remaining + 5s delay):
    # Settle mkt-cycle-0 FIRST and allocate freed capital + profit to mkt-cycle-1 in SAME cycle!
    t1 = t0 + timedelta(seconds=30)
    state1, traces1 = engine.run_cycle(now=t1)
    assert len(traces1) == 1
    alloc1 = traces1[0].allocation
    assert alloc1 is not None
    assert alloc1.status == "TAKEN"
    # Freed capital + profit > initial $1,000, so 90% allocation on cycle 1 exceeds original $900!
    assert alloc1.allocated_usd > 900.0
    assert state1.realized_pnl > 0.0
    assert state1.open_positions_count == 1
    assert state1.cumulative_volume_deployed > 1_800.0
    assert state1.turnover_multiple > 1.8
