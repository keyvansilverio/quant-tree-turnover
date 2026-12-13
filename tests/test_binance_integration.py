"""Unit and integration tests for Binance Spot feed, HMAC signing, risk caps, and broker."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from quant_tree_turnover.config import load_config
from quant_tree_turnover.data.binance_feed import (
    BinanceSpotFeed,
    build_binance_training_cycles,
)
from quant_tree_turnover.data.features import FeatureExtractor
from quant_tree_turnover.engine.binance_broker import (
    BinanceSpotBroker,
    BinanceSpotClient,
    round_step_size,
)
from quant_tree_turnover.engine.scoring import CapitalTurnoverScorer
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    AllocationDecision,
    MarketSnapshot,
    ModelPrediction,
    OpportunityScore,
    Side,
    VolatilityRegime,
)


def test_binance_hmac_sha256_official_vector() -> None:
    """Verify BinanceSpotClient.sign_params matches Binance official API HMAC-SHA256 vector."""
    # Official Binance API docs test vector for HMAC-SHA256 query signing:
    client = BinanceSpotClient(
        api_key="vmPUZE6mv9SD5VNHk4HlWFsOr6aKE2zvsw0MuIgwCIPy6utIco14y7Ju91duEh8A",
        api_secret="NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j",
    )
    try:
        qs, sig = client.sign_params(
            {
                "symbol": "LTCBTC",
                "side": "BUY",
                "type": "LIMIT",
                "timeInForce": "GTC",
                "quantity": 1,
                "price": 0.1,
                "recvWindow": 5000,
                "timestamp": 1499827319559,
            }
        )
        assert (
            qs == "symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC"
            "&quantity=1&price=0.1&recvWindow=5000&timestamp=1499827319559"
        )
        assert sig == "c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71"
    finally:
        client.close()


def test_round_step_size_floor() -> None:
    """Verify Decimal floor rounding never rounds up above available balance."""
    assert round_step_size(0.123459, 0.0001) == pytest.approx(0.1234)
    assert round_step_size(1.999, 0.01) == pytest.approx(1.99)
    assert round_step_size(0.0, 0.001) == 0.0


def test_spot_long_only_scorer_skips_down_side() -> None:
    """Verify spot_long_only=True rejects Side.DOWN with skip_reason='spot_long_only'."""
    cfg = load_config(mode="binance")
    scorer = CapitalTurnoverScorer(cfg.engine, cfg.regimes, spot_long_only=True)
    now = datetime.now(UTC)
    snap = MarketSnapshot(
        market_id="BTCUSDT-300s-1",
        asset="BTC-USD",
        timestamp=now,
        close_time=now + timedelta(seconds=300),
        strike_price=100_000.0,
        spot_price=99_800.0,
        duration_sec=300.0,
        time_remaining_sec=280.0,
        up_bid=0.35,
        up_ask=0.36,
        down_bid=0.63,
        down_ask=0.64,
        bid_vol_1=5.0,
        ask_vol_1=5.0,
        bid_vol_5=20.0,
        ask_vol_5=20.0,
        book_depth_bid=2000.0,
        book_depth_ask=2000.0,
        fee_rate=0.001,
        payoff=1.0,
        settlement_delay_sec=3.0,
    )
    pred = ModelPrediction(
        market_id="BTCUSDT-300s-1",
        timestamp=now,
        regime=VolatilityRegime.NORMAL_VOL,
        f0=0.0,
        eta=0.08,
        tree_sum=-1.0,
        raw_log_odds=-0.08,
        raw_p_up=0.48,
        p_up=0.25,
        p_down=0.75,
        calibration_method="platt",
    )
    opp_up, opp_down = scorer.score_market(snap, pred)
    assert opp_down.eligible is False
    assert opp_down.skip_reason == "spot_long_only"
    assert opp_up.skip_reason != "spot_long_only"


def _make_mock_klines(n: int = 80, base_price: float = 95_000.0) -> list[list[object]]:
    base_ms = 1_700_000_000_000
    rows: list[list[object]] = []
    price = base_price
    for i in range(n):
        open_ms = base_ms + i * 60_000
        close_ms = open_ms + 59_999
        o = price
        c = price * (1.0 + (0.0004 if i % 3 == 0 else -0.0001))
        rows.append(
            [
                open_ms,
                f"{o:.2f}",
                f"{max(o, c) * 1.0005:.2f}",
                f"{min(o, c) * 0.9995:.2f}",
                f"{c:.2f}",
                "12.5",
                close_ms,
                f"{12.5 * c:.2f}",
                120,
                "7.1",
                f"{7.1 * c:.2f}",
                "0",
            ]
        )
        price = c
    return rows


def test_binance_training_cycles_and_live_feed_mocked() -> None:
    """Verify kline-based training cycles and BinanceSpotFeed extract all 22 features cleanly."""
    klines_payload = _make_mock_klines(90)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v3/klines":
            return httpx.Response(200, json=klines_payload)
        if request.url.path == "/api/v3/depth":
            return httpx.Response(
                200,
                json={
                    "bids": [["95100.00", "0.50"], ["95095.00", "1.20"]],
                    "asks": [["95105.00", "0.40"], ["95110.00", "1.10"]],
                },
            )
        return httpx.Response(404)

    cfg = load_config(mode="binance")
    cfg.binance.symbols = ["BTCUSDT"]
    cfg.data.market_durations_sec = [300, 900]

    with httpx.Client(
        base_url="https://api.binance.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        cycles = build_binance_training_cycles(cfg, hours=2.0, client=http)
        assert len(cycles) > 10
        extractor = FeatureExtractor(cfg.regimes)
        fv = extractor.extract(cycles[0][0])
        assert tuple(fv.features.keys()) == FEATURE_NAMES
        assert all(abs(v) < 1e9 for v in fv.features.values())

        feed = BinanceSpotFeed(cfg, client=http)
        live_snaps = feed.next_snapshots()
        assert len(live_snaps) == 2
        assert live_snaps[0].book_depth_bid > 0.0
        assert live_snaps[0].true_outcome is None


def test_binance_spot_broker_risk_caps_and_settlement() -> None:
    """Verify dry-run vs live orders, max_order_usdt cap, and real USDT settlement."""
    called_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        called_paths.append(request.url.path)
        if request.url.path == "/api/v3/exchangeInfo":
            return httpx.Response(
                200,
                json={
                    "symbols": [
                        {
                            "symbol": "BTCUSDT",
                            "baseAsset": "BTC",
                            "quoteAsset": "USDT",
                            "filters": [
                                {
                                    "filterType": "LOT_SIZE",
                                    "minQty": "0.00001",
                                    "stepSize": "0.00001",
                                },
                                {"filterType": "MIN_NOTIONAL", "minNotional": "10.0"},
                            ],
                        }
                    ]
                },
            )
        if request.url.path == "/api/v3/account":
            return httpx.Response(
                200,
                json={
                    "canTrade": True,
                    "balances": [
                        {"asset": "USDT", "free": "200.00", "locked": "0.0"},
                        {"asset": "BTC", "free": "0.00025", "locked": "0.0"},
                    ],
                },
            )
        if request.url.path == "/api/v3/order":
            side = request.url.params.get("side")
            if side == "BUY":
                return httpx.Response(
                    200,
                    json={
                        "orderId": 1001,
                        "executedQty": "0.00025",
                        "cummulativeQuoteQty": "25.00",
                    },
                )
            return httpx.Response(
                200,
                json={
                    "orderId": 1002,
                    "executedQty": "0.00025",
                    "cummulativeQuoteQty": "26.50",
                },
            )
        if request.url.path == "/api/v3/order/test":
            return httpx.Response(200, json={})
        return httpx.Response(404, text=json.dumps({"code": -1, "msg": "not found"}))

    cfg = load_config(mode="binance")
    cfg.binance.live_trading = True
    cfg.binance.max_order_usdt = 25.0
    cfg.binance.max_total_exposure_usdt = 50.0

    with httpx.Client(
        base_url="https://api.binance.com",
        transport=httpx.MockTransport(handler),
    ) as http:
        client = BinanceSpotClient(api_key="test-key", api_secret="test-secret", client=http)
        broker = BinanceSpotBroker(cfg, client)
        now = datetime.now(UTC)
        snap = MarketSnapshot(
            market_id="BTCUSDT-300s-99",
            asset="BTC-USD",
            timestamp=now,
            close_time=now + timedelta(seconds=60),
            strike_price=100_000.0,
            spot_price=100_000.0,
            duration_sec=300.0,
            time_remaining_sec=60.0,
            up_bid=0.50,
            up_ask=0.51,
            down_bid=0.49,
            down_ask=0.50,
            bid_vol_1=1.0,
            ask_vol_1=1.0,
            bid_vol_5=5.0,
            ask_vol_5=5.0,
            book_depth_bid=5000.0,
            book_depth_ask=5000.0,
            fee_rate=0.001,
            settlement_delay_sec=3.0,
        )
        opp = OpportunityScore(
            market_id=snap.market_id,
            asset=snap.asset,
            side=Side.UP,
            p_win=0.65,
            payoff=1.0,
            entry_price=0.51,
            entry_cost=0.51051,
            tau_hours=0.02,
            edge=0.139,
            score=13.6,
            regime=VolatilityRegime.NORMAL_VOL,
            eligible=True,
        )
        # Engine proposes 80 USDT, BinanceSpotBroker MUST cap to max_order_usdt=25.0
        dec = AllocationDecision(
            opportunity=opp,
            allocated_usd=80.0,
            shares=156.7,
            kelly_fraction=0.10,
            status="TAKEN",
            reason="allocated",
        )
        pos = broker.open_position(dec, snap, now=now)
        assert pos.total_cost == pytest.approx(25.0)
        assert "/api/v3/order" in called_paths

        settled = broker.settle_matured(now + timedelta(seconds=70))
        assert len(settled) == 1
        assert settled[0].payout == pytest.approx(26.50)
        assert settled[0].realized_pnl == pytest.approx(1.50)
        assert settled[0].outcome == "WIN"
