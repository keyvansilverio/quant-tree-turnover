"""FastAPI dashboard endpoint, WebSocket, and OWASP API security tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from quant_tree_turnover.config import AppConfig, DashboardConfig, DataConfig
from quant_tree_turnover.dashboard.api import create_app
from quant_tree_turnover.data.storage import StateStore
from quant_tree_turnover.models.schemas import (
    FEATURE_NAMES,
    AllocationDecision,
    BacktestReport,
    CapitalState,
    DecisionTrace,
    ModelPrediction,
    OpportunityScore,
    RegimeMetrics,
    Side,
    TradeRecord,
    TrainingReport,
    VolatilityRegime,
)


def _seed_store(db_path: Path) -> StateStore:
    store = StateStore(db_path)
    now = datetime.now(UTC)
    cap = CapitalState(
        timestamp=now,
        initial_capital=10_000.0,
        free_capital=7_500.0,
        locked_capital=2_500.0,
        realized_pnl=125.0,
        total_equity=10_125.0,
        utilization_pct=24.69,
        cumulative_volume_deployed=15_000.0,
        turnover_multiple=1.5,
        open_positions_count=1,
    )
    store.record_equity(cap)

    trade = TradeRecord(
        trade_id="tr-1",
        market_id="mkt-1",
        asset="BTC-USD",
        side=Side.UP,
        entry_time=now - timedelta(minutes=3),
        close_time=now + timedelta(minutes=2),
        settlement_time=now + timedelta(minutes=2, seconds=5),
        entry_price=0.52,
        entry_cost_per_share=0.5278,
        shares=100.0,
        total_cost=52.78,
        payoff_per_share=1.0,
        predicted_prob=0.61,
        score_at_entry=2.15,
        regime=VolatilityRegime.NORMAL_VOL,
        status="OPEN",
    )
    store.upsert_trade(trade)

    opp_up = OpportunityScore(
        market_id="mkt-1",
        asset="BTC-USD",
        side=Side.UP,
        p_win=0.61,
        payoff=1.0,
        entry_price=0.52,
        entry_cost=0.5278,
        tau_hours=125.0 / 3600.0,
        edge=0.0822,
        score=4.49,
        regime=VolatilityRegime.NORMAL_VOL,
        eligible=True,
        available_depth_usd=2000.0,
        spread_bps=120.0,
        time_remaining_sec=120.0,
    )
    opp_down = OpportunityScore(
        market_id="mkt-1",
        asset="BTC-USD",
        side=Side.DOWN,
        p_win=0.39,
        payoff=1.0,
        entry_price=0.50,
        entry_cost=0.5075,
        tau_hours=125.0 / 3600.0,
        edge=-0.1175,
        score=-6.66,
        regime=VolatilityRegime.NORMAL_VOL,
        eligible=False,
        skip_reason="negative_edge",
        available_depth_usd=2000.0,
        spread_bps=120.0,
        time_remaining_sec=120.0,
    )
    pred = ModelPrediction(
        market_id="mkt-1",
        timestamp=now,
        regime=VolatilityRegime.NORMAL_VOL,
        f0=0.01,
        eta=0.08,
        tree_sum=5.4,
        raw_log_odds=0.442,
        raw_p_up=0.6087,
        p_up=0.61,
        p_down=0.39,
        calibration_method="platt",
        top_features={FEATURE_NAMES[0]: 0.12},
    )
    trace = DecisionTrace(
        cycle_id=1,
        timestamp=now,
        market_id="mkt-1",
        asset="BTC-USD",
        regime=VolatilityRegime.NORMAL_VOL,
        prediction=pred,
        opportunity_up=opp_up,
        opportunity_down=opp_down,
        selected_side=Side.UP,
        allocation=AllocationDecision(
            opportunity=opp_up,
            allocated_usd=52.78,
            shares=100.0,
            kelly_fraction=0.04,
            status="TAKEN",
            reason="allocated",
        ),
        capital_after=cap,
    )
    store.record_decisions([trace])

    store.save_training_report(
        TrainingReport(
            trained_at=now,
            total_samples=500,
            train_samples=300,
            cal_samples=100,
            test_samples=100,
            f0=0.01,
            eta=0.08,
            n_estimators=20,
            raw_brier=0.23,
            calibrated_brier=0.21,
            raw_log_loss=0.66,
            calibrated_log_loss=0.61,
            raw_ece=0.05,
            calibrated_ece=0.02,
            reliability_bins=[
                {"bin_center": 0.55, "mean_pred": 0.54, "emp_freq": 0.55, "count": 50}
            ],
            feature_importances={FEATURE_NAMES[0]: 0.35},
            regime_metrics={
                VolatilityRegime.NORMAL_VOL.value: RegimeMetrics(
                    regime=VolatilityRegime.NORMAL_VOL,
                    samples=100,
                    brier_score=0.21,
                    log_loss=0.61,
                    ece=0.02,
                )
            },
            artifact_path="artifacts/model.json",
        )
    )

    store.save_backtest_report(
        BacktestReport(
            run_id="bt-1",
            started_at=now - timedelta(hours=4),
            completed_at=now,
            hours_simulated=4.0,
            eval_cycles=480,
            evals_per_hour=120.0,
            initial_capital=10_000.0,
            final_equity=10_250.0,
            total_pnl=250.0,
            return_pct=2.5,
            total_trades=40,
            wins=25,
            losses=15,
            win_rate=0.625,
            avg_trade_pnl=6.25,
            sharpe_ratio=1.8,
            max_drawdown_pct=2.1,
            capital_turnover_multiple=3.2,
            avg_utilization_pct=42.0,
        )
    )
    return store


def test_dashboard_endpoints_empty_and_seeded(tmp_path: Path) -> None:
    """Verify all REST endpoints and /ws/live work on empty and seeded stores."""
    # Empty store first (must not 500)
    empty_cfg = AppConfig(data=DataConfig(db_path=str(tmp_path / "empty.db")))
    empty_app = create_app(config=empty_cfg, store=StateStore(tmp_path / "empty.db"))
    with TestClient(empty_app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 200
        assert client.get("/").status_code == 200
        assert client.get("/api/v1/summary").status_code == 200
        assert client.get("/api/v1/equity").status_code == 200
        assert client.get("/api/v1/opportunities").status_code == 200
        assert client.get("/api/v1/trades").status_code == 200
        assert client.get("/api/v1/decisions").status_code == 200
        assert client.get("/api/v1/model").status_code == 200
        assert client.get("/api/v1/backtest").status_code == 200

    # Seeded store
    db_path = tmp_path / "seeded.db"
    store = _seed_store(db_path)
    cfg = AppConfig(data=DataConfig(db_path=str(db_path)))
    app = create_app(config=cfg, store=store)

    with TestClient(app) as client:
        summary = client.get("/api/v1/summary")
        assert summary.status_code == 200
        s_json = summary.json()
        assert s_json["total_equity"] == 10_125.0
        assert s_json["turnover_multiple"] == 1.5

        assert len(client.get("/api/v1/equity").json()) >= 1
        assert len(client.get("/api/v1/opportunities").json()) >= 1
        assert len(client.get("/api/v1/trades").json()) == 1
        assert len(client.get("/api/v1/decisions").json()) == 1
        assert client.get("/api/v1/model").json()["calibrated_brier"] == 0.21
        assert client.get("/api/v1/backtest").json()["run_id"] == "bt-1"

        with client.websocket_connect("/ws/live") as ws:
            payload = ws.receive_json()
            assert "summary" in payload
            assert "opportunities" in payload
            assert "trades" in payload


def test_owasp_security_controls(tmp_path: Path) -> None:
    """Verify security headers, production docs disable, body size limit, and rate limit."""
    db_path = tmp_path / "sec.db"
    prod_cfg = AppConfig(
        data=DataConfig(db_path=str(db_path)),
        dashboard=DashboardConfig(
            app_env="production",
            enable_api_docs=False,
            rate_limit_per_minute=10,
            max_body_bytes=1024,
            trusted_hosts=["127.0.0.1", "localhost", "testserver"],
        ),
    )
    app = create_app(config=prod_cfg, store=StateStore(db_path))

    with TestClient(app) as client:
        # Docs disabled in production
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Security headers + CRLF sanitization on X-Request-ID
        resp = client.get("/api/v1/summary", headers={"X-Request-ID": "req-123\r\nEvil: true"})
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "DENY"
        assert resp.headers.get("Content-Security-Policy")
        assert "\r" not in resp.headers.get("X-Request-ID", "")
        assert "\n" not in resp.headers.get("X-Request-ID", "")

        # Oversized body -> 413
        big_payload = "{" + '"x":"' + ("a" * 2048) + '"}'
        r413 = client.post(
            "/api/v1/summary",
            content=big_payload,
            headers={"Content-Type": "application/json"},
        )
        assert r413.status_code == 413

        # Rate limit -> 429 + Retry-After (health endpoints exempt)
        for _ in range(15):
            r_health = client.get("/health/live")
            assert r_health.status_code == 200

        got_429 = False
        for _ in range(15):
            r_api = client.get("/api/v1/summary")
            if r_api.status_code == 429:
                assert "Retry-After" in r_api.headers
                got_429 = True
                break
        assert got_429
