"""YAML + environment configuration management for Quant Tree Turnover."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class EngineConfig(BaseModel):
    """Decision cycle, capital, fee, and risk parameters."""

    initial_capital: float = Field(default=10_000.0, gt=0.0)
    evals_per_hour: int = Field(default=120, ge=60, le=360)
    fee_rate: float = Field(default=0.015, ge=0.0, le=0.2)
    fixed_fee: float = Field(default=0.0, ge=0.0)
    settlement_delay_sec: float = Field(default=5.0, ge=0.0)
    min_tau_hours: float = Field(default=1.0 / 360.0, gt=0.0)
    min_edge: float = Field(default=0.015, ge=0.0)
    min_score: float = Field(default=0.10, ge=0.0)
    max_spread_bps: float = Field(default=450.0, gt=0.0)
    min_book_depth_usd: float = Field(default=50.0, ge=0.0)
    kelly_fraction: float = Field(default=0.25, gt=0.0, le=1.0)
    max_position_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    max_asset_exposure_pct: float = Field(default=0.40, gt=0.0, le=1.0)
    max_utilization_pct: float = Field(default=0.90, gt=0.0, le=1.0)
    max_book_depth_fraction: float = Field(default=0.35, gt=0.0, le=1.0)
    max_daily_drawdown_pct: float = Field(default=0.15, gt=0.0, le=1.0)
    min_order_usd: float = Field(default=25.0, gt=0.0)


class RegimeParamConfig(BaseModel):
    """Regime-specific thresholds and scaling multipliers."""

    low_vol_threshold: float = Field(default=0.0007, gt=0.0)
    high_vol_threshold: float = Field(default=0.0018, gt=0.0)
    low_vol_kelly_mult: float = Field(default=1.15, gt=0.0)
    normal_vol_kelly_mult: float = Field(default=1.00, gt=0.0)
    high_vol_kelly_mult: float = Field(default=0.60, gt=0.0)
    low_vol_min_edge_mult: float = Field(default=0.90, gt=0.0)
    normal_vol_min_edge_mult: float = Field(default=1.00, gt=0.0)
    high_vol_min_edge_mult: float = Field(default=1.35, gt=0.0)
    low_vol_temperature: float = Field(default=0.95, gt=0.0)
    normal_vol_temperature: float = Field(default=1.00, gt=0.0)
    high_vol_temperature: float = Field(default=1.30, gt=0.0)


class ModelConfig(BaseModel):
    """Gradient Tree Ensemble & calibration hyperparameters."""

    n_estimators: int = Field(default=60, ge=5, le=500)
    learning_rate: float = Field(default=0.08, gt=0.0, le=1.0)
    max_depth: int = Field(default=3, ge=1, le=8)
    min_samples_leaf: int = Field(default=25, ge=2)
    l2_reg: float = Field(default=2.0, ge=0.0)
    subsample: float = Field(default=0.85, gt=0.1, le=1.0)
    calibration_method: str = Field(default="platt")  # "platt" | "isotonic"
    regime_blend_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    min_regime_samples: int = Field(default=150, ge=30)
    artifact_path: str = Field(default="artifacts/model.json")


class DataConfig(BaseModel):
    """Simulator, asset universe, and storage configuration."""

    assets: list[str] = Field(default_factory=lambda: ["BTC-USD", "ETH-USD", "SOL-USD"])
    market_durations_sec: list[int] = Field(default_factory=lambda: [300, 900, 1800])
    seed: int = Field(default=42)
    train_hours: float = Field(default=48.0, gt=1.0)
    backtest_hours: float = Field(default=24.0, gt=1.0)
    db_path: str = Field(default="data/qtt_state.db")
    decision_trace_path: str = Field(default="logs/decision_trace.jsonl")
    feed_mode: str = Field(default="simulated")  # "simulated" | "paper_polymarket"


class DashboardConfig(BaseModel):
    """FastAPI dashboard server and security settings."""

    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    app_env: str = Field(default="development")  # "development" | "production"
    enable_api_docs: bool = Field(default=True)
    api_token: str = Field(default="")
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8000", "http://localhost:8000"]
    )
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["127.0.0.1", "localhost", "testserver", "dashboard"]
    )
    rate_limit_per_minute: int = Field(default=180, ge=10)
    max_body_bytes: int = Field(default=1_048_576, ge=1024)


class BinanceConfig(BaseModel):
    """Binance Spot execution, testnet toggle, and hard USDT safety limits."""

    enabled: bool = Field(default=False)
    testnet: bool = Field(default=False)
    live_trading: bool = Field(default=False)
    spot_long_only: bool = Field(default=True)
    quote_asset: str = Field(default="USDT")
    symbols: list[str] = Field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT"])
    max_order_usdt: float = Field(default=25.0, gt=0.0)
    min_order_usdt: float = Field(default=11.0, gt=0.0)
    max_total_exposure_usdt: float = Field(default=100.0, gt=0.0)
    max_daily_loss_usdt: float = Field(default=20.0, gt=0.0)
    recv_window_ms: int = Field(default=5000, ge=1000, le=60000)
    request_timeout_sec: float = Field(default=8.0, gt=0.5, le=30.0)


class AppConfig(BaseModel):
    """Top-level configuration container."""

    mode: str = Field(default="paper")
    engine: EngineConfig = Field(default_factory=EngineConfig)
    regimes: RegimeParamConfig = Field(default_factory=RegimeParamConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    binance: BinanceConfig = Field(default_factory=BinanceConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _apply_env_overrides(raw: dict[str, Any]) -> dict[str, Any]:
    env_map: dict[tuple[str, ...], tuple[str, Any]] = {
        ("QTT_MODE",): ("mode", str),
        ("QTT_INITIAL_CAPITAL",): ("engine.initial_capital", float),
        ("QTT_EVALS_PER_HOUR",): ("engine.evals_per_hour", int),
        ("QTT_FEE_RATE",): ("engine.fee_rate", float),
        ("QTT_MIN_EDGE",): ("engine.min_edge", float),
        ("QTT_MIN_SCORE",): ("engine.min_score", float),
        ("QTT_KELLY_FRACTION",): ("engine.kelly_fraction", float),
        ("QTT_MODEL_PATH",): ("model.artifact_path", str),
        ("QTT_DB_PATH",): ("data.db_path", str),
        ("QTT_DECISION_TRACE_PATH",): ("data.decision_trace_path", str),
        ("QTT_FEED_MODE",): ("data.feed_mode", str),
        ("QTT_DASHBOARD_HOST",): ("dashboard.host", str),
        ("QTT_DASHBOARD_PORT",): ("dashboard.port", int),
        ("APP_ENV", "QTT_APP_ENV"): ("dashboard.app_env", str),
        ("ENABLE_API_DOCS", "QTT_ENABLE_API_DOCS"): ("dashboard.enable_api_docs", _parse_bool),
        ("QTT_API_TOKEN",): ("dashboard.api_token", str),
        ("CORS_ALLOWED_ORIGINS",): (
            "dashboard.cors_allowed_origins",
            lambda v: [item.strip() for item in v.split(",") if item.strip()],
        ),
        ("TRUSTED_HOSTS",): (
            "dashboard.trusted_hosts",
            lambda v: [item.strip() for item in v.split(",") if item.strip()],
        ),
        ("BINANCE_ENABLED",): ("binance.enabled", _parse_bool),
        ("BINANCE_TESTNET",): ("binance.testnet", _parse_bool),
        ("BINANCE_LIVE_TRADING",): ("binance.live_trading", _parse_bool),
        ("BINANCE_MAX_ORDER_USDT",): ("binance.max_order_usdt", float),
        ("BINANCE_MIN_ORDER_USDT",): ("binance.min_order_usdt", float),
        ("BINANCE_MAX_TOTAL_EXPOSURE_USDT",): ("binance.max_total_exposure_usdt", float),
        ("BINANCE_MAX_DAILY_LOSS_USDT",): ("binance.max_daily_loss_usdt", float),
    }

    updated = dict(raw)
    for env_keys, (path, caster) in env_map.items():
        value = next((os.getenv(k) for k in env_keys if os.getenv(k) is not None), None)
        if value is None or value == "":
            continue
        parts = path.split(".")
        cursor = updated
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = caster(value)

    if updated.get("dashboard", {}).get("app_env") == "production" and (
        os.getenv("ENABLE_API_DOCS") is None and os.getenv("QTT_ENABLE_API_DOCS") is None
    ):
        updated.setdefault("dashboard", {})["enable_api_docs"] = False

    return updated


def load_config(config_path: str | Path | None = None, mode: str | None = None) -> AppConfig:
    """Load default YAML, optional mode/file YAML override, and environment variables."""
    project_root = Path(__file__).resolve().parents[2]
    default_yaml = project_root / "config" / "default.yaml"

    data: dict[str, Any] = {}
    if default_yaml.exists():
        data = yaml.safe_load(default_yaml.read_text(encoding="utf-8")) or {}

    if mode:
        mode_yaml = project_root / "config" / f"{mode}.yaml"
        if mode_yaml.exists():
            override = yaml.safe_load(mode_yaml.read_text(encoding="utf-8")) or {}
            data = _deep_merge(data, override)

    if config_path:
        custom_path = Path(config_path)
        if custom_path.exists():
            override = yaml.safe_load(custom_path.read_text(encoding="utf-8")) or {}
            data = _deep_merge(data, override)

    data = _apply_env_overrides(data)
    return AppConfig.model_validate(data)
