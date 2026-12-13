"""Real-time Binance Spot order book + kline feed and historical kline dataset builder."""

from __future__ import annotations

import logging
import math
from datetime import UTC, datetime
from statistics import NormalDist
from typing import Any

import httpx

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.models.schemas import MarketSnapshot, Side

logger = logging.getLogger(__name__)

MAINNET_REST_URL = "https://api.binance.com"
TESTNET_REST_URL = "https://testnet.binance.vision"

_STD_NORM = NormalDist()

ASSET_TO_BINANCE: dict[str, str] = {
    "BTC-USD": "BTCUSDT",
    "ETH-USD": "ETHUSDT",
    "SOL-USD": "SOLUSDT",
}
BINANCE_TO_ASSET: dict[str, str] = {v: k for k, v in ASSET_TO_BINANCE.items()}


def asset_to_binance_symbol(asset: str) -> str:
    """Convert internal asset label (e.g. BTC-USD) or Binance symbol to e.g. BTCUSDT."""
    if asset in ASSET_TO_BINANCE:
        return ASSET_TO_BINANCE[asset]
    cleaned = asset.replace("-", "").upper()
    if cleaned.endswith("USD") and not cleaned.endswith("USDT"):
        return cleaned + "T"
    return cleaned


def binance_symbol_to_asset(symbol: str) -> str:
    """Convert Binance symbol (e.g. BTCUSDT) to internal asset label (e.g. BTC-USD)."""
    upper = symbol.upper()
    if upper in BINANCE_TO_ASSET:
        return BINANCE_TO_ASSET[upper]
    if upper.endswith("USDT"):
        return f"{upper[:-4]}-USD"
    return upper


def _digital_fair_prob(
    spot: float,
    strike: float,
    vol_30s: float,
    time_remaining_sec: float,
    drift_bias: float = 0.0,
) -> float:
    """Compute bounded digital call probability P(S_T > K) under current volatility."""
    eff_vol = max(vol_30s, 1.5e-4)
    horizon_vol = eff_vol * math.sqrt(max(time_remaining_sec, 5.0) / 30.0)
    log_m = math.log(max(spot, 1e-9) / max(strike, 1e-9))
    z = (log_m + drift_bias) / max(horizon_vol, 1e-6)
    z = max(-4.5, min(4.5, z))
    return max(0.02, min(0.98, _STD_NORM.cdf(z)))


def _parse_kline_row(raw: list[Any]) -> dict[str, float | int]:
    return {
        "open_time_ms": int(raw[0]),
        "open": float(raw[1]),
        "high": float(raw[2]),
        "low": float(raw[3]),
        "close": float(raw[4]),
        "volume": float(raw[5]),
        "close_time_ms": int(raw[6]),
        "quote_volume": float(raw[7]),
        "trades": int(raw[8]),
        "taker_buy_base": float(raw[9]),
        "taker_buy_quote": float(raw[10]),
    }


def fetch_binance_klines(
    symbol: str,
    interval: str = "1m",
    hours: float = 48.0,
    base_url: str = MAINNET_REST_URL,
    timeout_sec: float = 10.0,
    client: httpx.Client | None = None,
) -> list[dict[str, float | int]]:
    """Fetch chronological Binance Spot klines covering `hours` up to now."""
    end_ms = int(datetime.now(UTC).timestamp() * 1000)
    start_ms = end_ms - int(hours * 3600.0 * 1000.0)

    owns_client = client is None
    http = client or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_sec)
    rows: list[dict[str, float | int]] = []
    cursor = start_ms
    try:
        while cursor < end_ms:
            resp = http.get(
                "/api/v3/klines",
                params={
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            parsed = [_parse_kline_row(item) for item in batch]
            rows.extend(parsed)
            last_open = int(parsed[-1]["open_time_ms"])
            if last_open <= cursor or len(batch) < 1000:
                break
            cursor = last_open + 60_000
    finally:
        if owns_client:
            http.close()

    # Deduplicate by open_time_ms while preserving chronological order
    seen: set[int] = set()
    deduped: list[dict[str, float | int]] = []
    for row in sorted(rows, key=lambda r: int(r["open_time_ms"])):
        ts = int(row["open_time_ms"])
        if ts not in seen:
            seen.add(ts)
            deduped.append(row)
    return deduped


def _rms_vol_5m(recent_returns: list[float]) -> float:
    tail = recent_returns[-10:]
    if not tail:
        return 0.0008
    return math.sqrt(sum(r * r for r in tail) / len(tail))


def _quote_binary_sides(mkt_p_up: float, half_spread: float) -> tuple[float, float, float, float]:
    up_bid = max(0.01, min(0.97, round(mkt_p_up - half_spread, 4)))
    up_ask = max(up_bid + 0.002, min(0.99, round(mkt_p_up + half_spread, 4)))
    down_bid = max(0.01, min(0.97, round((1.0 - mkt_p_up) - half_spread, 4)))
    down_ask = max(down_bid + 0.002, min(0.99, round((1.0 - mkt_p_up) + half_spread, 4)))
    return up_bid, up_ask, down_bid, down_ask


def _klines_to_30s_returns(klines: list[dict[str, float | int]]) -> list[float]:
    """Convert 1m klines into 30s-variance-equivalent causal log returns."""
    returns: list[float] = []
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    for idx in range(1, len(klines)):
        prev_c = float(klines[idx - 1]["close"])
        curr_c = float(klines[idx]["close"])
        if prev_c > 0.0 and curr_c > 0.0:
            r1m = math.log(curr_c / prev_c)
            r30s = r1m * inv_sqrt2
            returns.append(r30s)
            returns.append(r30s)
    return returns[-60:]


def build_binance_training_cycles(
    config: AppConfig,
    hours: float = 48.0,
    client: httpx.Client | None = None,
) -> list[list[MarketSnapshot]]:
    """Build leak-free chronological Up/Down MarketSnapshot cycles from real Binance klines."""
    base_url = TESTNET_REST_URL if config.binance.testnet else MAINNET_REST_URL
    symbols = [asset_to_binance_symbol(s) for s in (config.binance.symbols or config.data.assets)]
    durations = sorted(set(config.data.market_durations_sec)) or [300, 900, 1800]

    klines_by_sym: dict[str, list[dict[str, float | int]]] = {}
    for sym in symbols:
        klines = fetch_binance_klines(
            sym,
            interval="1m",
            hours=hours,
            base_url=base_url,
            timeout_sec=config.binance.request_timeout_sec,
            client=client,
        )
        if len(klines) < 60:
            raise RuntimeError(f"Insufficient Binance klines for {sym}: got {len(klines)}")
        klines_by_sym[sym] = klines

    min_len = min(len(v) for v in klines_by_sym.values())
    max_dur_min = max(d // 60 for d in durations)
    start_idx = 30
    end_idx = min_len - max_dur_min - 1
    if end_idx <= start_idx:
        raise RuntimeError(f"Not enough overlapping Binance klines ({min_len}) for training")

    cycles: list[list[MarketSnapshot]] = []
    fee_rate = config.engine.fee_rate

    for idx in range(start_idx, end_idx):
        cycle_snaps: list[MarketSnapshot] = []
        for sym, klines in klines_by_sym.items():
            asset = binance_symbol_to_asset(sym)
            candle = klines[idx]
            ts = datetime.fromtimestamp(int(candle["close_time_ms"]) / 1000.0, tz=UTC)
            spot = float(candle["close"])
            hist_window = klines[max(0, idx - 30) : idx + 1]
            recent_returns = _klines_to_30s_returns(hist_window)

            vol_5m = _rms_vol_5m(recent_returns)
            total_vol = max(float(candle["volume"]), 1e-9)
            taker_buy = max(0.0, min(total_vol, float(candle["taker_buy_base"])))
            flow_imbalance = max(-0.95, min(0.95, (2.0 * taker_buy / total_vol) - 1.0))

            for dur_sec in durations:
                dur_min = max(1, dur_sec // 60)
                bucket_start_idx = (idx // dur_min) * dur_min
                bucket_end_idx = bucket_start_idx + dur_min
                if bucket_end_idx >= len(klines):
                    continue
                strike = float(klines[bucket_start_idx]["open"])
                settlement_close = float(klines[bucket_end_idx]["close"])
                true_outcome = Side.UP if settlement_close > strike else Side.DOWN

                elapsed_min = idx - bucket_start_idx
                time_rem_sec = max(10.0, float((dur_min - elapsed_min) * 60))
                close_time = datetime.fromtimestamp(
                    int(klines[bucket_end_idx]["close_time_ms"]) / 1000.0,
                    tz=UTC,
                )

                # Market implied probability (purely causal, slightly laggy vs order flow)
                mkt_p_up = _digital_fair_prob(spot, strike, vol_5m, time_rem_sec, drift_bias=0.0)
                half_spread = min(0.015, max(0.002, 0.003 + 2.0 * vol_5m))
                up_bid, up_ask, down_bid, down_ask = _quote_binary_sides(mkt_p_up, half_spread)

                quote_vol = max(100.0, float(candle["quote_volume"]))
                base_depth = max(250.0, min(15_000.0, quote_vol * 0.02))
                bid_vol_1 = max(1.0, base_depth * (1.0 + 0.4 * flow_imbalance) / max(up_ask, 0.05))
                ask_vol_1 = max(1.0, base_depth * (1.0 - 0.4 * flow_imbalance) / max(up_ask, 0.05))
                bid_vol_5 = bid_vol_1 * 3.8
                ask_vol_5 = ask_vol_1 * 3.8
                book_depth_bid = base_depth * (1.0 + 0.25 * flow_imbalance)
                book_depth_ask = base_depth * (1.0 - 0.25 * flow_imbalance)

                market_id = f"{sym}-{dur_sec}s-{int(klines[bucket_start_idx]['open_time_ms'])}"
                cycle_snaps.append(
                    MarketSnapshot(
                        market_id=market_id,
                        asset=asset,
                        timestamp=ts,
                        close_time=close_time,
                        strike_price=strike,
                        spot_price=spot,
                        duration_sec=float(dur_sec),
                        time_remaining_sec=time_rem_sec,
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
                        fee_rate=fee_rate,
                        payoff=1.0,
                        settlement_delay_sec=config.engine.settlement_delay_sec,
                        recent_returns=recent_returns,
                        true_outcome=true_outcome,
                    )
                )
        if cycle_snaps:
            cycles.append(cycle_snaps)

    return cycles


class BinanceSpotFeed:
    """Live MarketDataFeed polling Binance Spot order books (/depth) and 1m klines."""

    def __init__(
        self,
        config: AppConfig,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self.base_url = TESTNET_REST_URL if config.binance.testnet else MAINNET_REST_URL
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.base_url,
            timeout=config.binance.request_timeout_sec,
        )
        self._live_enabled = True
        self._symbols = [
            asset_to_binance_symbol(s) for s in (config.binance.symbols or config.data.assets)
        ]
        self._durations = sorted(set(config.data.market_durations_sec)) or [300, 900, 1800]
        # Track active window metadata for close-time outcome resolution
        self._market_meta: dict[str, tuple[str, float, datetime]] = {}
        self._last_spot: dict[str, float] = {}

    def close(self) -> None:
        """Close underlying httpx client if owned."""
        if self._owns_client:
            self._client.close()

    def _fetch_depth_and_klines(
        self, symbol: str
    ) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
        depth_resp = self._client.get(
            "/api/v3/depth",
            params={"symbol": symbol, "limit": 5},
        )
        depth_resp.raise_for_status()
        klines_resp = self._client.get(
            "/api/v3/klines",
            params={"symbol": symbol, "interval": "1m", "limit": 35},
        )
        klines_resp.raise_for_status()
        klines = [_parse_kline_row(row) for row in klines_resp.json()]
        return depth_resp.json(), klines

    def next_snapshots(self) -> list[MarketSnapshot]:
        """Fetch live Binance Spot L1/L5 order book and klines for all configured symbols."""
        now = datetime.now(UTC)
        now_sec = int(now.timestamp())
        snapshots: list[MarketSnapshot] = []

        for sym in self._symbols:
            try:
                depth, klines = self._fetch_depth_and_klines(sym)
            except (httpx.HTTPError, ValueError) as exc:
                logger.warning("Binance public feed error for %s: %s", sym, exc)
                continue

            bids = depth.get("bids") or []
            asks = depth.get("asks") or []
            if not bids or not asks or len(klines) < 2:
                continue

            best_bid = float(bids[0][0])
            best_ask = float(asks[0][0])
            spot = 0.5 * (best_bid + best_ask)
            self._last_spot[sym] = spot

            bid_vol_1 = float(bids[0][1])
            ask_vol_1 = float(asks[0][1])
            bid_vol_5 = sum(float(level[1]) for level in bids[:5])
            ask_vol_5 = sum(float(level[1]) for level in asks[:5])
            book_depth_bid = sum(float(level[0]) * float(level[1]) for level in bids[:5])
            book_depth_ask = sum(float(level[0]) * float(level[1]) for level in asks[:5])

            recent_returns = _klines_to_30s_returns(klines)
            vol_5m = _rms_vol_5m(recent_returns)
            spread_spot_bps = max(0.0, (best_ask - best_bid) / max(spot, 1e-9) * 10_000.0)
            half_spread = min(0.02, max(0.002, 0.0025 + spread_spot_bps * 0.0002 + vol_5m))
            asset = binance_symbol_to_asset(sym)

            for dur_sec in self._durations:
                bucket_start = (now_sec // dur_sec) * dur_sec
                bucket_end = bucket_start + dur_sec
                time_rem_sec = max(5.0, float(bucket_end - now_sec))
                close_time = datetime.fromtimestamp(bucket_end, tz=UTC)
                market_id = f"{sym}-{dur_sec}s-{bucket_start * 1000}"

                # Strike price = open price of the Binance candle aligned to bucket_start
                strike = float(klines[-1]["open"])
                target_ms = bucket_start * 1000
                for candle in klines:
                    if int(candle["open_time_ms"]) >= target_ms:
                        strike = float(candle["open"])
                        break

                self._market_meta[market_id] = (sym, strike, close_time)

                mkt_p_up = _digital_fair_prob(spot, strike, vol_5m, time_rem_sec)
                up_bid, up_ask, down_bid, down_ask = _quote_binary_sides(mkt_p_up, half_spread)

                snapshots.append(
                    MarketSnapshot(
                        market_id=market_id,
                        asset=asset,
                        timestamp=now,
                        close_time=close_time,
                        strike_price=strike,
                        spot_price=spot,
                        duration_sec=float(dur_sec),
                        time_remaining_sec=time_rem_sec,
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
                        recent_returns=recent_returns,
                        true_outcome=None,
                    )
                )

        return snapshots

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Resolve binary Up/Down outcome from latest Binance Spot price after close_time."""
        meta = self._market_meta.get(market_id)
        if meta is None:
            return None
        sym, strike, close_time = meta
        if datetime.now(UTC) < close_time:
            return None
        spot = self._last_spot.get(sym)
        if spot is None:
            return None
        return Side.UP if spot > strike else Side.DOWN
