"""Market data feed abstractions: simulated, historical replay, and Polymarket CLOB stub."""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Protocol, runtime_checkable

import httpx

from quant_tree_turnover.config import AppConfig
from quant_tree_turnover.data.simulator import CryptoUpDownSimulator
from quant_tree_turnover.models.schemas import MarketSnapshot, Side

logger = logging.getLogger(__name__)


@runtime_checkable
class MarketDataFeed(Protocol):
    """Protocol implemented by all live, paper, and historical market data feeds."""

    def next_snapshots(self) -> list[MarketSnapshot]:
        """Return snapshots for the next evaluation cycle."""
        ...

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Return settled binary outcome for market_id if closed, else None."""
        ...


class SimulatedMarketFeed:
    """Real-time or stepped feed backed by CryptoUpDownSimulator."""

    def __init__(
        self,
        config: AppConfig,
        seed: int | None = None,
        dt_sec: float | None = None,
    ) -> None:
        self.config = config
        self.dt_sec = dt_sec if dt_sec is not None else 3600.0 / float(config.engine.evals_per_hour)
        self.simulator = CryptoUpDownSimulator(config=config, seed=seed)

    @property
    def current_time(self) -> datetime:
        """Current simulator timestamp."""
        return self.simulator.current_time

    def next_snapshots(self) -> list[MarketSnapshot]:
        """Advance simulator one cycle and return active snapshots."""
        return self.simulator.step(dt_sec=self.dt_sec)

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Return settled outcome from the underlying simulator."""
        return self.simulator.resolve_outcome(market_id)


class HistoricalFeed:
    """Chronological replay feed over pre-generated MarketSnapshot cycles."""

    def __init__(self, cycles: Sequence[list[MarketSnapshot]]) -> None:
        self._cycles = list(cycles)
        self._index = 0
        self._current_time: datetime | None = None
        self._outcomes: dict[str, Side] = {}
        self._close_times: dict[str, datetime] = {}

        for cycle in self._cycles:
            for snap in cycle:
                if snap.true_outcome is not None:
                    self._outcomes[snap.market_id] = snap.true_outcome
                self._close_times[snap.market_id] = snap.close_time

    def __len__(self) -> int:
        return len(self._cycles)

    def has_next(self) -> bool:
        """Return True if more historical cycles remain."""
        return self._index < len(self._cycles)

    @property
    def current_time(self) -> datetime | None:
        """Timestamp of the most recently yielded cycle."""
        return self._current_time

    def next_snapshots(self) -> list[MarketSnapshot]:
        """Return next chronological cycle or an empty list when exhausted."""
        if self._index >= len(self._cycles):
            return []
        cycle = self._cycles[self._index]
        self._index += 1
        if cycle:
            self._current_time = cycle[0].timestamp
        return cycle

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Return true outcome once replay time reaches close_time (or if known)."""
        outcome = self._outcomes.get(market_id)
        if outcome is None:
            return None
        close_time = self._close_times.get(market_id)
        if close_time is not None and self._current_time is not None:
            if self._current_time < close_time:
                return None
        return outcome


class PolymarketCLOBFeedStub:
    """Polymarket CLOB REST feed stub with automatic offline paper fallback."""

    def __init__(
        self,
        config: AppConfig,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 3.0,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.base_url = (
            base_url or os.getenv("POLYMARKET_CLOB_URL") or "https://clob.polymarket.com"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("POLYMARKET_API_KEY", "")
        self.timeout_sec = timeout_sec
        self._fallback = SimulatedMarketFeed(config=config, seed=seed)
        self._live_enabled = bool(self.api_key.strip())

    def _fetch_clob_payload(self) -> list[dict[str, object]]:
        """Query Polymarket CLOB REST endpoint using httpx when credentials are configured."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        with httpx.Client(base_url=self.base_url, timeout=self.timeout_sec) as client:
            response = client.get("/markets", headers=headers, params={"limit": 20})
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                return payload["data"]
            if isinstance(payload, list):
                return payload
            return []

    def next_snapshots(self) -> list[MarketSnapshot]:
        """Attempt live CLOB query if API key is set; otherwise safely serve paper snapshots."""
        if not self._live_enabled:
            return self._fallback.next_snapshots()

        try:
            _ = self._fetch_clob_payload()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning(
                "Polymarket CLOB unavailable (%s); falling back to SimulatedMarketFeed",
                type(exc).__name__,
            )
        # Paper-safe normalization falls back to simulator until live token mapping is wired
        return self._fallback.next_snapshots()

    def resolve_outcome(self, market_id: str) -> Side | None:
        """Resolve outcome via fallback simulator."""
        return self._fallback.resolve_outcome(market_id)

    @property
    def current_time(self) -> datetime:
        """Current timestamp from active feed."""
        return getattr(self._fallback, "current_time", datetime.now(UTC))
