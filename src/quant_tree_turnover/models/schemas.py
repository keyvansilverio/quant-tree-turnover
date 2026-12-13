"""Canonical Pydantic v2 schemas shared across data, ML, trading engine, and dashboard."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class VolatilityRegime(StrEnum):
    """Market volatility regime controlling ensemble blending and sizing."""

    LOW_VOL = "LOW_VOL"
    NORMAL_VOL = "NORMAL_VOL"
    HIGH_VOL = "HIGH_VOL"


class Side(StrEnum):
    """Binary market outcome side."""

    UP = "UP"
    DOWN = "DOWN"


FEATURE_NAMES: tuple[str, ...] = (
    "price_vs_strike_pct",
    "bs_moneyness_z",
    "abs_distance_to_strike_pct",
    "momentum_30s",
    "momentum_120s",
    "realized_vol_1m",
    "realized_vol_5m",
    "realized_vol_15m",
    "vol_short_long_ratio",
    "time_remaining_sec",
    "time_remaining_frac",
    "inv_sqrt_time_gamma",
    "order_book_imbalance_l1",
    "order_book_imbalance_l5",
    "spread_up_bps",
    "spread_down_bps",
    "book_depth_bid",
    "book_depth_ask",
    "book_depth_ratio",
    "microprice_skew",
    "implied_prob_up",
    "implied_prob_down",
)


class MarketSnapshot(BaseModel):
    """Point-in-time market state and Level-1/Level-5 order book snapshot."""

    market_id: str
    asset: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    close_time: datetime
    strike_price: float = Field(gt=0.0)
    spot_price: float = Field(gt=0.0)
    duration_sec: float = Field(gt=0.0)
    time_remaining_sec: float = Field(ge=0.0)
    up_bid: float = Field(ge=0.0, le=1.0)
    up_ask: float = Field(gt=0.0, le=1.0)
    down_bid: float = Field(ge=0.0, le=1.0)
    down_ask: float = Field(gt=0.0, le=1.0)
    bid_vol_1: float = Field(ge=0.0)
    ask_vol_1: float = Field(ge=0.0)
    bid_vol_5: float = Field(ge=0.0)
    ask_vol_5: float = Field(ge=0.0)
    book_depth_bid: float = Field(ge=0.0)
    book_depth_ask: float = Field(ge=0.0)
    fee_rate: float = Field(ge=0.0, default=0.015)
    payoff: float = Field(gt=0.0, default=1.0)
    settlement_delay_sec: float = Field(ge=0.0, default=5.0)
    recent_returns: list[float] = Field(default_factory=list)
    true_outcome: Side | None = None


class FeatureVector(BaseModel):
    """Ordered model input features extracted from a MarketSnapshot."""

    market_id: str
    asset: str
    timestamp: datetime
    regime: VolatilityRegime
    features: dict[str, float]

    def to_ordered_list(self) -> list[float]:
        """Return feature values in canonical FEATURE_NAMES order."""
        return [float(self.features[name]) for name in FEATURE_NAMES]


class ModelPrediction(BaseModel):
    """Calibrated probability prediction with full GBDT log-odds trace."""

    market_id: str
    timestamp: datetime
    regime: VolatilityRegime
    f0: float
    eta: float
    tree_sum: float
    raw_log_odds: float
    raw_p_up: float = Field(ge=0.0, le=1.0)
    p_up: float = Field(ge=0.0, le=1.0)
    p_down: float = Field(ge=0.0, le=1.0)
    calibration_method: str
    top_features: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_probabilities(self) -> ModelPrediction:
        total = self.p_up + self.p_down
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"p_up + p_down must equal 1.0, got {total}")
        return self


class OpportunityScore(BaseModel):
    """Capital turnover evaluation for one side (UP or DOWN) of a market."""

    market_id: str
    asset: str
    side: Side
    p_win: float = Field(ge=0.0, le=1.0)
    payoff: float = Field(gt=0.0)
    entry_price: float = Field(gt=0.0)
    entry_cost: float = Field(gt=0.0)
    tau_hours: float = Field(gt=0.0)
    edge: float
    score: float
    regime: VolatilityRegime
    eligible: bool
    skip_reason: str | None = None
    available_depth_usd: float = Field(ge=0.0, default=0.0)
    spread_bps: float = Field(ge=0.0, default=0.0)
    time_remaining_sec: float = Field(ge=0.0, default=0.0)


class AllocationDecision(BaseModel):
    """Capital allocation result for a ranked opportunity."""

    opportunity: OpportunityScore
    allocated_usd: float = Field(ge=0.0)
    shares: float = Field(ge=0.0)
    kelly_fraction: float = Field(ge=0.0)
    status: str  # "TAKEN" | "SKIPPED"
    reason: str


class Position(BaseModel):
    """Active open binary position locking capital until settlement."""

    trade_id: str
    market_id: str
    asset: str
    side: Side
    entry_time: datetime
    close_time: datetime
    settlement_time: datetime
    entry_price: float = Field(gt=0.0)
    entry_cost_per_share: float = Field(gt=0.0)
    shares: float = Field(gt=0.0)
    total_cost: float = Field(gt=0.0)
    payoff_per_share: float = Field(gt=0.0)
    predicted_prob: float = Field(ge=0.0, le=1.0)
    score_at_entry: float
    regime: VolatilityRegime
    true_outcome: Side | None = None


class TradeRecord(BaseModel):
    """Persisted open or settled trade record."""

    trade_id: str
    market_id: str
    asset: str
    side: Side
    entry_time: datetime
    close_time: datetime
    settlement_time: datetime
    entry_price: float
    entry_cost_per_share: float
    shares: float
    total_cost: float
    payoff_per_share: float
    predicted_prob: float
    score_at_entry: float
    regime: VolatilityRegime
    status: str  # "OPEN" | "SETTLED"
    outcome: str | None = None  # "WIN" | "LOSS" | None
    payout: float = 0.0
    realized_pnl: float = 0.0
    settled_at: datetime | None = None


class CapitalState(BaseModel):
    """Real-time snapshot of free vs locked capital and cumulative turnover."""

    timestamp: datetime
    initial_capital: float
    free_capital: float
    locked_capital: float
    realized_pnl: float
    total_equity: float
    utilization_pct: float
    cumulative_volume_deployed: float
    turnover_multiple: float
    open_positions_count: int


class DecisionTrace(BaseModel):
    """Full audit trace for one market evaluation in a decision cycle."""

    cycle_id: int
    timestamp: datetime
    market_id: str
    asset: str
    regime: VolatilityRegime
    prediction: ModelPrediction
    opportunity_up: OpportunityScore
    opportunity_down: OpportunityScore
    selected_side: Side | None = None
    allocation: AllocationDecision | None = None
    capital_after: CapitalState
    metadata: dict[str, Any] = Field(default_factory=dict)


class RegimeMetrics(BaseModel):
    """Performance and calibration diagnostics for a single volatility regime."""

    regime: VolatilityRegime
    samples: int = 0
    brier_score: float = 0.0
    log_loss: float = 0.0
    ece: float = 0.0
    trades: int = 0
    win_rate: float = 0.0
    total_pnl: float = 0.0
    avg_score: float = 0.0


class TrainingReport(BaseModel):
    """Summary returned after chronological GBDT + calibration training."""

    trained_at: datetime
    total_samples: int
    train_samples: int
    cal_samples: int
    test_samples: int
    f0: float
    eta: float
    n_estimators: int
    raw_brier: float
    calibrated_brier: float
    raw_log_loss: float
    calibrated_log_loss: float
    raw_ece: float
    calibrated_ece: float
    reliability_bins: list[dict[str, float]] = Field(default_factory=list)
    feature_importances: dict[str, float] = Field(default_factory=dict)
    regime_metrics: dict[str, RegimeMetrics] = Field(default_factory=dict)
    artifact_path: str


class BacktestReport(BaseModel):
    """Out-of-sample backtest summary report."""

    run_id: str
    started_at: datetime
    completed_at: datetime
    hours_simulated: float
    eval_cycles: int
    evals_per_hour: float
    initial_capital: float
    final_equity: float
    total_pnl: float
    return_pct: float
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    avg_trade_pnl: float
    sharpe_ratio: float
    max_drawdown_pct: float
    capital_turnover_multiple: float
    avg_utilization_pct: float
    regime_breakdown: dict[str, RegimeMetrics] = Field(default_factory=dict)
