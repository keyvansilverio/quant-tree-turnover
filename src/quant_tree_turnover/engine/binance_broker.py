"""Authenticated Binance Spot REST client (HMAC-SHA256) and live ExecutionBroker."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from typing import Any
from urllib.parse import urlencode

import httpx

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.data.binance_feed import (
    MAINNET_REST_URL,
    TESTNET_REST_URL,
    asset_to_binance_symbol,
)
from quant_tree_turnover.models.schemas import (
    AllocationDecision,
    MarketSnapshot,
    Position,
    Side,
    TradeRecord,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SymbolFilters:
    """Binance exchangeInfo LOT_SIZE and NOTIONAL trading constraints."""

    symbol: str
    base_asset: str
    quote_asset: str
    step_size: float
    min_qty: float
    min_notional: float


def round_step_size(quantity: float, step_size: float) -> float:
    """Floor quantity cleanly to Binance LOT_SIZE step_size using Decimal."""
    if quantity <= 0.0:
        return 0.0
    if step_size <= 0.0:
        return quantity
    q_dec = Decimal(str(quantity))
    s_dec = Decimal(str(step_size))
    floored = (q_dec / s_dec).to_integral_value(rounding=ROUND_DOWN) * s_dec
    return float(floored)


def format_decimal(value: float, precision: int = 8) -> str:
    """Format positive float without scientific notation for Binance query params."""
    formatted = f"{value:.{precision}f}".rstrip("0").rstrip(".")
    return formatted or "0"


class BinanceAPIError(RuntimeError):
    """Raised when Binance returns a non-2xx HTTP status or API error payload."""

    def __init__(self, status_code: int, code: int | None, msg: str) -> None:
        self.status_code = status_code
        self.code = code
        self.msg = msg
        super().__init__(f"Binance HTTP {status_code} (code={code}): {msg}")


class BinanceSpotClient:
    """HMAC-SHA256 authenticated Binance Spot REST client."""

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        *,
        testnet: bool = False,
        recv_window_ms: int = 5000,
        timeout_sec: float = 8.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("BINANCE_API_KEY", "")
        ).strip()
        self.api_secret = (
            api_secret if api_secret is not None else os.getenv("BINANCE_API_SECRET", "")
        ).strip()
        self.base_url = TESTNET_REST_URL if testnet else MAINNET_REST_URL
        self.recv_window_ms = recv_window_ms
        self._owns_client = client is None
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout_sec)
        self._time_offset_ms = 0
        self._filters_cache: dict[str, SymbolFilters] = {}

    def close(self) -> None:
        """Close underlying httpx client if owned."""
        if self._owns_client:
            self._client.close()

    def has_credentials(self) -> bool:
        """Return True if both API key and secret are populated."""
        return bool(self.api_key and self.api_secret)

    def _require_credentials(self) -> None:
        if not self.has_credentials():
            raise ValueError(
                "BINANCE_API_KEY and BINANCE_API_SECRET must be set in .env or environment."
            )

    def sync_server_time(self) -> int:
        """Synchronize clock offset against Binance /api/v3/time."""
        resp = self._client.get("/api/v3/time")
        resp.raise_for_status()
        server_ms = int(resp.json()["serverTime"])
        local_ms = int(time.time() * 1000)
        self._time_offset_ms = server_ms - local_ms
        return self._time_offset_ms

    def sign_params(self, params: dict[str, Any]) -> tuple[str, str]:
        """Build URL-encoded query string and HMAC-SHA256 hex signature."""
        self._require_credentials()
        qs = urlencode(params)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            qs.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return qs, signature

    def _signed_request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self._require_credentials()
        payload = dict(params or {})
        payload["recvWindow"] = self.recv_window_ms
        payload["timestamp"] = int(time.time() * 1000) + self._time_offset_ms
        qs, signature = self.sign_params(payload)
        url = f"{path}?{qs}&signature={signature}"
        headers = {"X-MBX-APIKEY": self.api_key}
        resp = self._client.request(method, url, headers=headers)
        if resp.status_code >= 400:
            try:
                err_json = resp.json()
                code = err_json.get("code")
                msg = str(err_json.get("msg", resp.text))
            except ValueError:
                code = None
                msg = resp.text
            raise BinanceAPIError(resp.status_code, code, msg)
        return resp.json() if resp.text.strip() else {}

    def get_account(self) -> dict[str, Any]:
        """Fetch Binance Spot account info and balances."""
        return self._signed_request("GET", "/api/v3/account")

    def get_free_balance(self, asset: str) -> float:
        """Return free Spot balance for `asset` (e.g. 'USDT' or 'BTC')."""
        acct = self.get_account()
        target = asset.upper()
        for item in acct.get("balances", []):
            if str(item.get("asset", "")).upper() == target:
                return float(item.get("free", 0.0))
        return 0.0

    def get_symbol_price(self, symbol: str) -> float:
        """Fetch latest ticker price for `symbol`."""
        resp = self._client.get("/api/v3/ticker/price", params={"symbol": symbol.upper()})
        resp.raise_for_status()
        return float(resp.json()["price"])

    def get_symbol_filters(self, symbol: str) -> SymbolFilters:
        """Fetch and cache LOT_SIZE and MIN_NOTIONAL filters for `symbol`."""
        upper = symbol.upper()
        if upper in self._filters_cache:
            return self._filters_cache[upper]

        resp = self._client.get("/api/v3/exchangeInfo", params={"symbol": upper})
        resp.raise_for_status()
        symbols = resp.json().get("symbols", [])
        if not symbols:
            raise ValueError(f"Symbol {upper} not found in Binance exchangeInfo")
        info = symbols[0]
        step_size = 1e-6
        min_qty = 1e-6
        min_notional = 10.0
        for f in info.get("filters", []):
            ftype = f.get("filterType")
            if ftype == "LOT_SIZE":
                step_size = float(f.get("stepSize", step_size))
                min_qty = float(f.get("minQty", min_qty))
            elif ftype in {"MIN_NOTIONAL", "NOTIONAL"}:
                min_notional = float(f.get("minNotional", min_notional))

        filters = SymbolFilters(
            symbol=upper,
            base_asset=str(info.get("baseAsset", "")),
            quote_asset=str(info.get("quoteAsset", "USDT")),
            step_size=step_size,
            min_qty=min_qty,
            min_notional=min_notional,
        )
        self._filters_cache[upper] = filters
        return filters

    def place_market_buy_quote(
        self,
        symbol: str,
        quote_order_qty: float,
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Execute (or /order/test validate) a Spot MARKET BUY denominated in quote USDT."""
        path = "/api/v3/order/test" if dry_run else "/api/v3/order"
        params = {
            "symbol": symbol.upper(),
            "side": "BUY",
            "type": "MARKET",
            "quoteOrderQty": format_decimal(quote_order_qty, precision=2),
        }
        return self._signed_request("POST", path, params)

    def place_market_sell_qty(
        self,
        symbol: str,
        quantity: float,
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Execute (or /order/test validate) a Spot MARKET SELL rounded to LOT_SIZE."""
        filters = self.get_symbol_filters(symbol)
        qty_rounded = round_step_size(quantity, filters.step_size)
        if qty_rounded < filters.min_qty:
            raise ValueError(
                f"Rounded sell quantity {qty_rounded} < min_qty {filters.min_qty} for {symbol}"
            )
        path = "/api/v3/order/test" if dry_run else "/api/v3/order"
        params = {
            "symbol": symbol.upper(),
            "side": "SELL",
            "type": "MARKET",
            "quantity": format_decimal(qty_rounded, precision=8),
        }
        return self._signed_request("POST", path, params)


@dataclass(slots=True)
class _SpotFillMeta:
    symbol: str
    base_asset: str
    base_qty: float
    quote_spent: float
    buy_spot_price: float
    buy_order_id: str | None


class BinanceSpotBroker:
    """ExecutionBroker executing Spot LONG entries and close-time exits on Binance."""

    def __init__(
        self,
        config: AppConfig,
        client: BinanceSpotClient,
    ) -> None:
        self.config = config
        self.client = client
        self._seq = 0
        self._positions: dict[str, Position] = {}
        self._spot_meta: dict[str, _SpotFillMeta] = {}
        self._settled_trades: list[TradeRecord] = []
        self._daily_date = datetime.now(UTC).date()
        self._daily_realized_pnl = 0.0

    def _roll_daily_pnl_if_needed(self, now: datetime) -> None:
        if now.date() != self._daily_date:
            self._daily_date = now.date()
            self._daily_realized_pnl = 0.0

    def _current_open_exposure_usdt(self) -> float:
        return sum(meta.quote_spent for meta in self._spot_meta.values())

    def open_position(
        self,
        decision: AllocationDecision,
        snapshot: MarketSnapshot,
        now: datetime | None = None,
    ) -> Position:
        """Open a Spot LONG position after enforcing strict USDT risk & notional guardrails."""
        opp = decision.opportunity
        if decision.status != "TAKEN" or decision.allocated_usd <= 0.0:
            raise ValueError(f"Cannot open position for non-TAKEN decision: {decision.status}")
        if self.config.binance.spot_long_only and opp.side != Side.UP:
            raise ValueError("Binance Spot broker operates long-only (Side.UP).")

        entry_time = now or snapshot.timestamp
        self._roll_daily_pnl_if_needed(entry_time)

        if self._daily_realized_pnl <= -self.config.binance.max_daily_loss_usdt:
            raise RuntimeError(
                f"Daily Binance loss limit reached ({self._daily_realized_pnl:.2f} USDT)"
            )

        symbol = asset_to_binance_symbol(snapshot.asset)
        filters = self.client.get_symbol_filters(symbol)

        open_exposure = self._current_open_exposure_usdt()
        remaining_exposure = max(
            0.0,
            self.config.binance.max_total_exposure_usdt - open_exposure,
        )
        capped_usdt = min(
            decision.allocated_usd,
            self.config.binance.max_order_usdt,
            remaining_exposure,
        )

        if self.config.binance.live_trading or self.client.has_credentials():
            free_usdt = self.client.get_free_balance(self.config.binance.quote_asset)
            capped_usdt = min(capped_usdt, free_usdt)

        min_required = max(self.config.binance.min_order_usdt, filters.min_notional)
        if capped_usdt < min_required:
            raise ValueError(
                f"Capped order {capped_usdt:.2f} USDT below minimum {min_required:.2f} USDT"
            )

        dry_run = not self.config.binance.live_trading
        order_resp: dict[str, Any] = {}
        if self.client.has_credentials():
            order_resp = self.client.place_market_buy_quote(
                symbol,
                capped_usdt,
                dry_run=dry_run,
            )

        if not dry_run and float(order_resp.get("executedQty", 0.0)) > 0.0:
            base_qty = float(order_resp["executedQty"])
            quote_spent = float(order_resp.get("cummulativeQuoteQty", capped_usdt))
            buy_spot = quote_spent / max(base_qty, 1e-12)
            order_id = str(order_resp.get("orderId", "")) or None
        else:
            buy_spot = snapshot.spot_price
            quote_spent = capped_usdt
            fee_mult = 1.0 - self.config.engine.fee_rate
            base_qty = round_step_size(
                (quote_spent * fee_mult) / max(buy_spot, 1e-9),
                filters.step_size,
            )
            order_id = None

        self._seq += 1
        trade_id = f"bn-{'live' if not dry_run else 'dry'}-{self._seq:06d}"
        settlement_time = snapshot.close_time + timedelta(seconds=snapshot.settlement_delay_sec)
        shares = quote_spent / max(opp.entry_cost, 1e-9)

        position = Position(
            trade_id=trade_id,
            market_id=snapshot.market_id,
            asset=snapshot.asset,
            side=opp.side,
            entry_time=entry_time,
            close_time=snapshot.close_time,
            settlement_time=settlement_time,
            entry_price=opp.entry_price,
            entry_cost_per_share=opp.entry_cost,
            shares=shares,
            total_cost=quote_spent,
            payoff_per_share=opp.payoff,
            predicted_prob=opp.p_win,
            score_at_entry=opp.score,
            regime=opp.regime,
            true_outcome=snapshot.true_outcome,
        )
        self._positions[trade_id] = position
        self._spot_meta[trade_id] = _SpotFillMeta(
            symbol=symbol,
            base_asset=filters.base_asset or symbol.replace("USDT", ""),
            base_qty=base_qty,
            quote_spent=quote_spent,
            buy_spot_price=buy_spot,
            buy_order_id=order_id,
        )
        logger.info(
            "Binance BUY %s (%s): spent=%.2f USDT qty=%.8f @ %.2f (dry_run=%s)",
            symbol,
            trade_id,
            quote_spent,
            base_qty,
            buy_spot,
            dry_run,
        )
        return position

    def settle_matured(
        self,
        now: datetime,
        outcome_resolver: Callable[[str], Side | None] | None = None,
    ) -> list[TradeRecord]:
        """Exit matured Spot positions via MARKET SELL and return real realized USDT PnL."""
        self._roll_daily_pnl_if_needed(now)
        settled: list[TradeRecord] = []
        dry_run = not self.config.binance.live_trading

        for trade_id in list(self._positions.keys()):
            pos = self._positions[trade_id]
            if now < pos.settlement_time:
                continue

            meta = self._spot_meta[trade_id]
            sell_qty = meta.base_qty
            sell_resp: dict[str, Any] = {}

            if self.client.has_credentials():
                if not dry_run:
                    free_base = self.client.get_free_balance(meta.base_asset)
                    sell_qty = min(sell_qty, free_base)
                filters = self.client.get_symbol_filters(meta.symbol)
                sell_qty = round_step_size(sell_qty, filters.step_size)
                if sell_qty >= filters.min_qty:
                    sell_resp = self.client.place_market_sell_qty(
                        meta.symbol,
                        sell_qty,
                        dry_run=dry_run,
                    )

            if not dry_run and float(sell_resp.get("cummulativeQuoteQty", 0.0)) > 0.0:
                payout = float(sell_resp["cummulativeQuoteQty"])
            else:
                # Dry-run exit uses live ticker price (or deterministic fallback if offline)
                try:
                    exit_spot = self.client.get_symbol_price(meta.symbol)
                except (httpx.HTTPError, ValueError):
                    outcome = pos.true_outcome or (
                        outcome_resolver(pos.market_id) if outcome_resolver else None
                    )
                    delta = 0.002 if outcome == Side.UP else -0.002
                    exit_spot = meta.buy_spot_price * (1.0 + delta)
                gross_usdt = sell_qty * exit_spot
                payout = gross_usdt * (1.0 - self.config.engine.fee_rate)

            realized_pnl = payout - meta.quote_spent
            self._daily_realized_pnl += realized_pnl
            is_win = realized_pnl > 0.0

            del self._positions[trade_id]
            del self._spot_meta[trade_id]

            record = TradeRecord(
                trade_id=pos.trade_id,
                market_id=pos.market_id,
                asset=pos.asset,
                side=pos.side,
                entry_time=pos.entry_time,
                close_time=pos.close_time,
                settlement_time=pos.settlement_time,
                entry_price=pos.entry_price,
                entry_cost_per_share=pos.entry_cost_per_share,
                shares=pos.shares,
                total_cost=pos.total_cost,
                payoff_per_share=pos.payoff_per_share,
                predicted_prob=pos.predicted_prob,
                score_at_entry=pos.score_at_entry,
                regime=pos.regime,
                status="SETTLED",
                outcome="WIN" if is_win else "LOSS",
                payout=payout,
                realized_pnl=realized_pnl,
                settled_at=now,
            )
            self._settled_trades.append(record)
            settled.append(record)
            logger.info(
                "Binance SELL %s (%s): payout=%.2f USDT pnl=%+.2f USDT (dry_run=%s)",
                meta.symbol,
                trade_id,
                payout,
                realized_pnl,
                dry_run,
            )

        return settled

    def get_open_positions(self) -> list[Position]:
        """Return currently open Spot positions."""
        return list(self._positions.values())

    @property
    def settled_trades(self) -> list[TradeRecord]:
        """Return all settled Spot trade records."""
        return list(self._settled_trades)
