"""Correlated multi-asset crypto simulator with Markov-switching stochastic volatility."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.models.schemas import MarketSnapshot, Side, VolatilityRegime

_DEFAULT_SPOTS: dict[str, float] = {
    "BTC-USD": 95_000.0,
    "ETH-USD": 3_400.0,
    "SOL-USD": 190.0,
}

_ASSET_VOL_BETA: dict[str, float] = {
    "BTC-USD": 1.00,
    "ETH-USD": 1.12,
    "SOL-USD": 1.28,
}

_REGIME_BASE_SIGMA: dict[VolatilityRegime, float] = {
    VolatilityRegime.LOW_VOL: 0.00046,
    VolatilityRegime.NORMAL_VOL: 0.00112,
    VolatilityRegime.HIGH_VOL: 0.00235,
}

_REGIME_ORDER: tuple[VolatilityRegime, ...] = (
    VolatilityRegime.LOW_VOL,
    VolatilityRegime.NORMAL_VOL,
    VolatilityRegime.HIGH_VOL,
)

# Per-30s Markov transition probabilities across (LOW_VOL, NORMAL_VOL, HIGH_VOL)
_TRANSITION_MATRIX_30S: np.ndarray = np.array(
    [
        [0.985, 0.014, 0.001],
        [0.010, 0.980, 0.010],
        [0.002, 0.023, 0.975],
    ],
    dtype=np.float64,
)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _build_correlation_matrix(assets: list[str]) -> np.ndarray:
    n = len(assets)
    if assets == ["BTC-USD", "ETH-USD", "SOL-USD"]:
        return np.array(
            [
                [1.00, 0.82, 0.72],
                [0.82, 1.00, 0.78],
                [0.72, 0.78, 1.00],
            ],
            dtype=np.float64,
        )
    corr = np.full((n, n), 0.75, dtype=np.float64)
    np.fill_diagonal(corr, 1.0)
    return corr


@dataclass
class _ActiveMarket:
    market_id: str
    asset: str
    duration_sec: int
    open_time: datetime
    close_time: datetime
    strike_price: float


class CryptoUpDownSimulator:
    """Simulates correlated crypto paths, Markov volatility regimes, and binary order books."""

    def __init__(
        self,
        config: AppConfig,
        seed: int | None = None,
        start_time: datetime | None = None,
    ) -> None:
        self.config = config
        self._seed = config.data.seed if seed is None else seed
        self._rng = np.random.default_rng(self._seed)
        self.assets = list(config.data.assets)
        self.durations = list(config.data.market_durations_sec)

        self._now = start_time or datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        self._market_seq = 0
        self._resolved_outcomes: dict[str, Side] = {}

        corr = _build_correlation_matrix(self.assets)
        self._cholesky = np.linalg.cholesky(corr)

        self._spots: dict[str, float] = {
            asset: _DEFAULT_SPOTS.get(asset, 100.0) for asset in self.assets
        }
        self._returns_history: dict[str, list[float]] = {asset: [] for asset in self.assets}
        self._order_flow: dict[str, float] = {asset: 0.0 for asset in self.assets}
        self._regime_idx: int = 1  # Start in NORMAL_VOL

        # Warm up 35 steps so realized volatility & momentum windows are populated immediately
        for _ in range(35):
            self._evolve_prices(dt_sec=30.0)

        self._active_markets: dict[tuple[str, int], _ActiveMarket] = {}
        self._init_markets()

    @property
    def current_time(self) -> datetime:
        """Current simulation timestamp."""
        return self._now

    @property
    def current_regime(self) -> VolatilityRegime:
        """Current latent Markov volatility state."""
        return _REGIME_ORDER[self._regime_idx]

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Return settled binary outcome for a closed market, or None if still open."""
        return self._resolved_outcomes.get(market_id)

    def _next_market_id(self, asset: str, duration_sec: int) -> str:
        self._market_seq += 1
        ticker = asset.split("-")[0]
        return f"{ticker}-{duration_sec}s-{self._market_seq:06d}"

    def _init_markets(self) -> None:
        for a_idx, asset in enumerate(self.assets):
            for d_idx, dur in enumerate(self.durations):
                # Stagger initial expiries so rolling settlements occur smoothly across cycles
                n_slots = max(dur // 30, 1)
                elapsed_steps = (a_idx * 3 + d_idx * 4) % n_slots
                elapsed_sec = elapsed_steps * 30
                open_time = self._now - timedelta(seconds=elapsed_sec)
                close_time = open_time + timedelta(seconds=dur)
                if close_time <= self._now:
                    close_time = self._now + timedelta(seconds=dur)
                    open_time = self._now

                spot = self._spots[asset]
                if elapsed_sec > 0:
                    sigma = _REGIME_BASE_SIGMA[self.current_regime] * _ASSET_VOL_BETA.get(
                        asset, 1.1
                    )
                    past_ret = float(
                        self._rng.normal(0.0, sigma * math.sqrt(max(elapsed_sec / 30.0, 1.0)))
                    )
                    strike = spot / math.exp(past_ret)
                else:
                    strike = spot

                market_id = self._next_market_id(asset, dur)
                self._active_markets[(asset, dur)] = _ActiveMarket(
                    market_id=market_id,
                    asset=asset,
                    duration_sec=dur,
                    open_time=open_time,
                    close_time=close_time,
                    strike_price=strike,
                )

    def _step_regime(self, dt_sec: float) -> None:
        scale = max(dt_sec / 30.0, 0.1)
        row = _TRANSITION_MATRIX_30S[self._regime_idx].copy()
        if abs(scale - 1.0) > 1e-6:
            off_diag = row.copy()
            off_diag[self._regime_idx] = 0.0
            off_diag = np.clip(off_diag * scale, 0.0, 0.45)
            row = off_diag
            row[self._regime_idx] = max(0.05, 1.0 - float(off_diag.sum()))
            row /= row.sum()
        self._regime_idx = int(self._rng.choice(3, p=row))

    def _evolve_prices(self, dt_sec: float) -> None:
        self._step_regime(dt_sec)
        regime = _REGIME_ORDER[self._regime_idx]
        base_sigma = _REGIME_BASE_SIGMA[regime] * math.sqrt(max(dt_sec, 1.0) / 30.0)

        z = self._rng.normal(0.0, 1.0, size=len(self.assets))
        eps = self._cholesky @ z
        flow_shocks = self._rng.normal(0.0, 1.0, size=len(self.assets))

        for idx, asset in enumerate(self.assets):
            history = self._returns_history[asset]
            mom_2 = sum(history[-2:]) if history else 0.0
            prev_flow = self._order_flow[asset]

            # Causal drift depends ONLY on observable past flow & momentum (zero future leak)
            drift = 0.00028 * math.tanh(prev_flow) + 0.14 * mom_2
            sigma_i = base_sigma * _ASSET_VOL_BETA.get(asset, 1.1)
            ret = float(drift + sigma_i * eps[idx])
            ret = max(-0.15, min(0.15, ret))

            self._spots[asset] = max(1e-4, self._spots[asset] * math.exp(ret))
            history.append(ret)
            if len(history) > 60:
                del history[:-60]

            # Update observable order-flow shock for next step's order book & drift
            self._order_flow[asset] = float(0.55 * prev_flow + 0.45 * flow_shocks[idx])

    def _settle_and_roll_markets(self) -> None:
        for key, market in list(self._active_markets.items()):
            if self._now >= market.close_time:
                spot = self._spots[market.asset]
                outcome = Side.UP if spot >= market.strike_price else Side.DOWN
                self._resolved_outcomes[market.market_id] = outcome

                asset, dur = key
                self._active_markets[key] = _ActiveMarket(
                    market_id=self._next_market_id(asset, dur),
                    asset=asset,
                    duration_sec=dur,
                    open_time=self._now,
                    close_time=self._now + timedelta(seconds=dur),
                    strike_price=spot,
                )

    def _build_snapshot(self, market: _ActiveMarket) -> MarketSnapshot:
        spot = self._spots[market.asset]
        strike = market.strike_price
        time_rem = max((market.close_time - self._now).total_seconds(), 1.0)
        flow = self._order_flow[market.asset]
        regime = self.current_regime

        # Market makers quote using a noisy, slightly stale/unconditional-vol binary pricing model
        mm_sigma = 0.00115 * _ASSET_VOL_BETA.get(market.asset, 1.1)
        mm_horizon_vol = mm_sigma * math.sqrt(max(time_rem, 1.0) / 30.0)
        log_moneyness = math.log(max(spot, 1e-9) / max(strike, 1e-9))
        mm_fair_up = _norm_cdf(log_moneyness / max(mm_horizon_vol, 1e-6))

        noise_std = {
            VolatilityRegime.LOW_VOL: 0.028,
            VolatilityRegime.NORMAL_VOL: 0.034,
            VolatilityRegime.HIGH_VOL: 0.044,
        }[regime]
        quote_noise = float(self._rng.normal(0.0, noise_std))
        mid_up = float(np.clip(mm_fair_up + quote_noise, 0.04, 0.96))

        if regime == VolatilityRegime.LOW_VOL:
            half_spread = float(self._rng.uniform(0.005, 0.009))
        elif regime == VolatilityRegime.NORMAL_VOL:
            half_spread = float(self._rng.uniform(0.007, 0.013))
        else:
            # Occasional wider spreads in high volatility so spread filter gets exercised
            if self._rng.random() < 0.05:
                half_spread = float(self._rng.uniform(0.024, 0.030))
            else:
                half_spread = float(self._rng.uniform(0.011, 0.020))

        up_bid = round(float(np.clip(mid_up - half_spread, 0.01, 0.97)), 4)
        up_ask = round(float(np.clip(mid_up + half_spread, up_bid + 0.002, 0.99)), 4)

        mid_down = 1.0 - mid_up
        down_bid = round(float(np.clip(mid_down - half_spread, 0.01, 0.97)), 4)
        down_ask = round(float(np.clip(mid_down + half_spread, down_bid + 0.002, 0.99)), 4)

        # Order book levels reflect current informed flow shock
        obi_tilt = float(np.tanh(0.85 * flow + float(self._rng.normal(0.0, 0.30))))
        base_l1 = float(self._rng.uniform(150.0, 420.0))
        bid_vol_1 = round(max(10.0, base_l1 * (1.0 + 0.55 * obi_tilt)), 2)
        ask_vol_1 = round(max(10.0, base_l1 * (1.0 - 0.55 * obi_tilt)), 2)

        l5_mult = float(self._rng.uniform(2.8, 4.5))
        bid_vol_5 = round(max(bid_vol_1, bid_vol_1 * l5_mult), 2)
        ask_vol_5 = round(max(ask_vol_1, ask_vol_1 * l5_mult), 2)

        # Occasional thin liquidity so depth filter is exercised, otherwise ample USD depth
        if self._rng.random() < 0.02:
            depth_scale = float(self._rng.uniform(0.08, 0.14))
        else:
            depth_scale = float(self._rng.uniform(0.85, 1.45))
        book_depth_bid = round(max(15.0, bid_vol_5 * max(up_bid, 0.25) * depth_scale), 2)
        book_depth_ask = round(max(15.0, ask_vol_5 * max(up_ask, 0.25) * depth_scale), 2)

        return MarketSnapshot(
            market_id=market.market_id,
            asset=market.asset,
            timestamp=self._now,
            close_time=market.close_time,
            strike_price=round(strike, 6),
            spot_price=round(spot, 6),
            duration_sec=float(market.duration_sec),
            time_remaining_sec=time_rem,
            up_bid=up_bid,
            up_ask=up_ask,
            down_bid=down_bid,
            down_ask=down_ask,
            bid_vol_1=bid_vol_1,
            ask_vol_1=ask_vol_1,
            bid_vol_5=bid_vol_5,
            ask_vol_5=ask_vol_5,
            book_depth_bid=book_depth_bid,
            book_depth_ask=book_depth_ask,
            fee_rate=self.config.engine.fee_rate,
            payoff=1.0,
            settlement_delay_sec=self.config.engine.settlement_delay_sec,
            recent_returns=list(self._returns_history[market.asset][-30:]),
            true_outcome=None,
        )

    def step(self, dt_sec: float = 30.0) -> list[MarketSnapshot]:
        """Advance simulation by dt_sec and return snapshots for all active markets."""
        self._now = self._now + timedelta(seconds=dt_sec)
        self._evolve_prices(dt_sec=dt_sec)
        self._settle_and_roll_markets()
        return [self._build_snapshot(m) for m in self._active_markets.values()]

    def generate_historical_dataset(
        self,
        hours: float,
        evals_per_hour: int = 120,
    ) -> list[list[MarketSnapshot]]:
        """Generate chronological market cycles with true_outcome populated leak-free."""
        dt_sec = 3600.0 / float(evals_per_hour)
        n_cycles = max(1, int(round(hours * evals_per_hour)))

        # Use a clean simulator instance seeded from self._seed so repeated calls are deterministic
        sim = CryptoUpDownSimulator(self.config, seed=self._seed, start_time=self._now)
        cycles: list[list[MarketSnapshot]] = [sim.step(dt_sec=dt_sec) for _ in range(n_cycles)]

        # Continue stepping forward so every market emitted in `cycles` settles naturally
        max_duration = max(self.durations) if self.durations else 1800
        tail_steps = int(math.ceil(max_duration / dt_sec)) + 2
        for _ in range(tail_steps):
            sim.step(dt_sec=dt_sec)

        for cycle in cycles:
            for snap in cycle:
                outcome = sim.resolve_outcome(snap.market_id)
                if outcome is None:
                    outcome = Side.UP if snap.spot_price >= snap.strike_price else Side.DOWN
                snap.true_outcome = outcome

        return cycles
