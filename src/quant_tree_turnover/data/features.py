"""Feature engineering and volatility regime classification for binary crypto markets."""

from __future__ import annotations

import math

import numpy as np

from quant_tree_turnover.config import RegimeParamConfig
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    FeatureVector,
    MarketSnapshot,
    VolatilityRegime,
)


def classify_regime(realized_vol_5m: float, regime_cfg: RegimeParamConfig) -> VolatilityRegime:
    """Classify current market volatility into LOW_VOL, NORMAL_VOL, or HIGH_VOL."""
    vol = float(realized_vol_5m) if math.isfinite(realized_vol_5m) else 0.0
    if vol < regime_cfg.low_vol_threshold:
        return VolatilityRegime.LOW_VOL
    if vol >= regime_cfg.high_vol_threshold:
        return VolatilityRegime.HIGH_VOL
    return VolatilityRegime.NORMAL_VOL


def _rms(values: list[float]) -> float:
    """Compute root-mean-square return volatility safely without NaN/Inf."""
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def _safe_float(value: float, default: float = 0.0) -> float:
    return float(value) if math.isfinite(value) else default


class FeatureExtractor:
    """Extracts canonical 22-feature vectors from MarketSnapshot instances."""

    def __init__(self, regime_cfg: RegimeParamConfig | None = None) -> None:
        self.regime_cfg = regime_cfg or RegimeParamConfig()

    def extract(self, snapshot: MarketSnapshot) -> FeatureVector:
        """Compute all 22 features in FEATURE_NAMES with zero NaN/Inf values."""
        returns = [float(r) for r in snapshot.recent_returns if math.isfinite(r)]

        price_vs_strike_pct = (snapshot.spot_price - snapshot.strike_price) / snapshot.strike_price
        abs_distance_to_strike_pct = abs(price_vs_strike_pct)

        momentum_30s = returns[-1] if returns else 0.0
        momentum_120s = float(sum(returns[-4:])) if returns else 0.0

        realized_vol_1m = _rms(returns[-2:])
        realized_vol_5m = _rms(returns[-10:])
        realized_vol_15m = _rms(returns[-30:])

        if realized_vol_15m > 1e-9:
            vol_short_long_ratio = realized_vol_1m / realized_vol_15m
        else:
            vol_short_long_ratio = 1.0

        time_remaining_sec = max(float(snapshot.time_remaining_sec), 0.0)
        time_remaining_frac = min(1.0, time_remaining_sec / max(float(snapshot.duration_sec), 1.0))
        inv_sqrt_time_gamma = 1.0 / math.sqrt(max(time_remaining_sec / 60.0, 0.25))

        # Effective volatility over remaining horizon (returns are 30s-scaled)
        effective_vol = max(realized_vol_5m, 1e-4)
        horizon_vol = effective_vol * math.sqrt(max(time_remaining_sec, 1.0) / 30.0)
        log_moneyness = math.log(max(snapshot.spot_price, 1e-9) / max(snapshot.strike_price, 1e-9))
        bs_moneyness_z = max(-20.0, min(20.0, log_moneyness / max(horizon_vol, 1e-6)))

        l1_total = snapshot.bid_vol_1 + snapshot.ask_vol_1
        order_book_imbalance_l1 = (
            (snapshot.bid_vol_1 - snapshot.ask_vol_1) / l1_total if l1_total > 1e-9 else 0.0
        )

        l5_total = snapshot.bid_vol_5 + snapshot.ask_vol_5
        order_book_imbalance_l5 = (
            (snapshot.bid_vol_5 - snapshot.ask_vol_5) / l5_total if l5_total > 1e-9 else 0.0
        )

        spread_up_bps = max(0.0, (snapshot.up_ask - snapshot.up_bid) * 10_000.0)
        spread_down_bps = max(0.0, (snapshot.down_ask - snapshot.down_bid) * 10_000.0)

        book_depth_bid = float(snapshot.book_depth_bid)
        book_depth_ask = float(snapshot.book_depth_ask)
        total_depth = book_depth_bid + book_depth_ask
        book_depth_ratio = book_depth_bid / total_depth if total_depth > 1e-9 else 0.5

        mid_up = 0.5 * (snapshot.up_bid + snapshot.up_ask)
        mid_down = 0.5 * (snapshot.down_bid + snapshot.down_ask)
        if l1_total > 1e-9:
            microprice_up = (
                snapshot.up_ask * snapshot.bid_vol_1 + snapshot.up_bid * snapshot.ask_vol_1
            ) / l1_total
        else:
            microprice_up = mid_up
        microprice_skew = microprice_up - mid_up

        mid_sum = mid_up + mid_down
        if mid_sum > 1e-9:
            implied_prob_up = max(0.001, min(0.999, mid_up / mid_sum))
            implied_prob_down = 1.0 - implied_prob_up
        else:
            implied_prob_up = 0.5
            implied_prob_down = 0.5

        raw_features = {
            "price_vs_strike_pct": _safe_float(price_vs_strike_pct),
            "bs_moneyness_z": _safe_float(bs_moneyness_z),
            "abs_distance_to_strike_pct": _safe_float(abs_distance_to_strike_pct),
            "momentum_30s": _safe_float(momentum_30s),
            "momentum_120s": _safe_float(momentum_120s),
            "realized_vol_1m": _safe_float(realized_vol_1m),
            "realized_vol_5m": _safe_float(realized_vol_5m),
            "realized_vol_15m": _safe_float(realized_vol_15m),
            "vol_short_long_ratio": _safe_float(vol_short_long_ratio, 1.0),
            "time_remaining_sec": _safe_float(time_remaining_sec),
            "time_remaining_frac": _safe_float(time_remaining_frac),
            "inv_sqrt_time_gamma": _safe_float(inv_sqrt_time_gamma, 1.0),
            "order_book_imbalance_l1": _safe_float(order_book_imbalance_l1),
            "order_book_imbalance_l5": _safe_float(order_book_imbalance_l5),
            "spread_up_bps": _safe_float(spread_up_bps),
            "spread_down_bps": _safe_float(spread_down_bps),
            "book_depth_bid": _safe_float(book_depth_bid),
            "book_depth_ask": _safe_float(book_depth_ask),
            "book_depth_ratio": _safe_float(book_depth_ratio, 0.5),
            "microprice_skew": _safe_float(microprice_skew),
            "implied_prob_up": _safe_float(implied_prob_up, 0.5),
            "implied_prob_down": _safe_float(implied_prob_down, 0.5),
        }

        # Guarantee canonical ordering and completeness across all 22 keys
        ordered_features = {name: raw_features[name] for name in FEATURE_NAMES}
        regime = classify_regime(ordered_features["realized_vol_5m"], self.regime_cfg)

        return FeatureVector(
            market_id=snapshot.market_id,
            asset=snapshot.asset,
            timestamp=snapshot.timestamp,
            regime=regime,
            features=ordered_features,
        )

    def extract_batch(self, snapshots: list[MarketSnapshot]) -> list[FeatureVector]:
        """Extract features for a batch of MarketSnapshot instances."""
        return [self.extract(snapshot) for snapshot in snapshots]
