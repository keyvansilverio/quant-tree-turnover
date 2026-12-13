"""FastAPI web dashboard, REST API, and WebSocket stream for Quant Tree Turnover."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from quant_tree_turnover.config import AppConfig, load_config
from quant_tree_turnover.dashboard.security import (
    BodySizeLimitMiddleware,
    CorrelationIdMiddleware,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    require_api_token,
    resolve_docs_urls,
    safe_cors_origins,
)
from quant_tree_turnover.data.storage import StateStore
from quant_tree_turnover.models.schemas import DecisionTrace, Side

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _build_summary(store: StateStore, config: AppConfig) -> dict[str, Any]:
    summary = store.get_summary_stats()
    if store.get_latest_backtest_report() is None:
        summary["evals_per_hour"] = float(config.engine.evals_per_hour)
    return summary


def _serialize_decision(trace: DecisionTrace) -> dict[str, Any]:
    payload = trace.model_dump(mode="json")
    if trace.selected_side == Side.UP:
        selected_score = trace.opportunity_up.score
    elif trace.selected_side == Side.DOWN:
        selected_score = trace.opportunity_down.score
    else:
        selected_score = max(trace.opportunity_up.score, trace.opportunity_down.score)

    payload.update(
        {
            "F0": trace.prediction.f0,
            "f0": trace.prediction.f0,
            "eta": trace.prediction.eta,
            "tree_sum": trace.prediction.tree_sum,
            "raw_log_odds": trace.prediction.raw_log_odds,
            "raw_p_up": trace.prediction.raw_p_up,
            "p_up": trace.prediction.p_up,
            "p_down": trace.prediction.p_down,
            "top_features": trace.prediction.top_features,
            "score": selected_score,
        }
    )
    return payload


def create_app(
    config: AppConfig | None = None,
    store: StateStore | None = None,
) -> FastAPI:
    """Construct the hardened FastAPI dashboard application."""
    app_config = config or load_config()
    owns_store = store is None
    state_store = store or StateStore(app_config.data.db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if owns_store:
                state_store.close()

    docs_kwargs = resolve_docs_urls(app_config)
    app = FastAPI(
        title="Quant Tree Turnover",
        version="0.1.0",
        lifespan=lifespan,
        **docs_kwargs,
    )
    app.state.config = app_config
    app.state.store = state_store

    # Middleware stack (added inner-to-outer; last added executes first).
    cors_origins = safe_cors_origins(app_config)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Token", "X-Request-ID"],
    )
    trusted_hosts = list(app_config.dashboard.trusted_hosts) or [
        "127.0.0.1",
        "localhost",
        "testserver",
    ]
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=trusted_hosts)
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=app_config.dashboard.rate_limit_per_minute,
    )
    app.add_middleware(
        BodySizeLimitMiddleware,
        max_bytes=app_config.dashboard.max_body_bytes,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(CorrelationIdMiddleware)

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            media_type="text/html; charset=utf-8",
        )

    @app.get("/health/live")
    async def health_live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def health_ready() -> JSONResponse:
        try:
            ok = state_store.health_check()
        except Exception:
            ok = False
        if not ok:
            return JSONResponse(
                {"status": "not_ready", "db": "error"},
                status_code=503,
            )
        return JSONResponse({"status": "ready", "db": "ok"}, status_code=200)

    @app.get("/api/v1/summary")
    async def get_summary() -> dict[str, Any]:
        return _build_summary(state_store, app_config)

    @app.get("/api/v1/equity")
    async def get_equity(limit: int = Query(default=300, ge=1, le=5000)) -> list[dict[str, Any]]:
        history = state_store.get_equity_history(limit=limit)
        return [item.model_dump(mode="json") for item in history]

    @app.get("/api/v1/opportunities")
    async def get_opportunities() -> list[dict[str, Any]]:
        opportunities = state_store.get_latest_opportunities()
        return [item.model_dump(mode="json") for item in opportunities]

    @app.get("/api/v1/trades")
    async def get_trades(
        status: str | None = Query(default=None),
        asset: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        status_filter = status.strip() if status and status.strip() else None
        asset_filter = asset.strip() if asset and asset.strip() else None
        trades = state_store.get_trades(
            status=status_filter,
            asset=asset_filter,
            limit=limit,
        )
        return [trade.model_dump(mode="json") for trade in trades]

    @app.get("/api/v1/decisions")
    async def get_decisions(limit: int = Query(default=50, ge=1, le=1000)) -> list[dict[str, Any]]:
        traces = state_store.get_recent_decisions(limit=limit)
        return [_serialize_decision(trace) for trace in traces]

    @app.get("/api/v1/model")
    async def get_model() -> dict[str, Any]:
        report = state_store.get_latest_training_report()
        if report is not None:
            return report.model_dump(mode="json")
        return {
            "available": False,
            "trained_at": None,
            "total_samples": 0,
            "train_samples": 0,
            "cal_samples": 0,
            "test_samples": 0,
            "f0": 0.0,
            "eta": app_config.model.learning_rate,
            "n_estimators": 0,
            "raw_brier": 0.0,
            "calibrated_brier": 0.0,
            "raw_log_loss": 0.0,
            "calibrated_log_loss": 0.0,
            "raw_ece": 0.0,
            "calibrated_ece": 0.0,
            "reliability_bins": [],
            "feature_importances": {},
            "regime_metrics": {},
            "artifact_path": app_config.model.artifact_path,
        }

    @app.get("/api/v1/backtest")
    async def get_backtest() -> dict[str, Any]:
        report = state_store.get_latest_backtest_report()
        if report is not None:
            return report.model_dump(mode="json")
        return {
            "available": False,
            "run_id": "",
            "started_at": None,
            "completed_at": None,
            "hours_simulated": 0.0,
            "eval_cycles": 0,
            "evals_per_hour": float(app_config.engine.evals_per_hour),
            "initial_capital": app_config.engine.initial_capital,
            "final_equity": app_config.engine.initial_capital,
            "total_pnl": 0.0,
            "return_pct": 0.0,
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "avg_trade_pnl": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "capital_turnover_multiple": 0.0,
            "avg_utilization_pct": 0.0,
            "regime_breakdown": {},
        }

    @app.post("/api/v1/admin/verify", dependencies=[Depends(require_api_token)])
    async def verify_admin_token() -> dict[str, str]:
        return {"status": "authorized"}

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                payload = {
                    "summary": _build_summary(state_store, app_config),
                    "opportunities": [
                        item.model_dump(mode="json")
                        for item in state_store.get_latest_opportunities()
                    ],
                    "trades": [
                        trade.model_dump(mode="json")
                        for trade in state_store.get_trades(limit=100)
                    ],
                }
                await websocket.send_json(payload)
                try:
                    await asyncio.wait_for(websocket.receive_text(), timeout=2.0)
                except TimeoutError:
                    continue
        except (WebSocketDisconnect, asyncio.CancelledError, RuntimeError):
            return

    return app
