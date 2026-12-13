"""Thread-safe SQLite WAL state store and JSONL decision trace logger."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quant_tree_turnover.models.schemas import (
    BacktestReport,
    CapitalState,
    DecisionTrace,
    OpportunityScore,
    Side,
    TradeRecord,
    TrainingReport,
    VolatilityRegime,
)


class StateStore:
    """Thread-safe SQLite WAL persistence for capital, trades, decisions, and reports."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._create_tables()

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS equity_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                total_equity REAL NOT NULL,
                free_capital REAL NOT NULL,
                locked_capital REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                utilization_pct REAL NOT NULL,
                turnover_multiple REAL NOT NULL,
                open_positions_count INTEGER NOT NULL,
                payload TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_equity_ts
                ON equity_snapshots(timestamp);

            CREATE TABLE IF NOT EXISTS trades (
                trade_id TEXT PRIMARY KEY,
                market_id TEXT NOT NULL,
                asset TEXT NOT NULL,
                side TEXT NOT NULL,
                status TEXT NOT NULL,
                entry_time TEXT NOT NULL,
                settled_at TEXT,
                outcome TEXT,
                realized_pnl REAL NOT NULL,
                payload TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_trades_status_asset
                ON trades(status, asset, entry_time);

            CREATE TABLE IF NOT EXISTS decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cycle_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                market_id TEXT NOT NULL,
                asset TEXT NOT NULL,
                regime TEXT NOT NULL,
                selected_side TEXT,
                payload TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_decisions_cycle
                ON decisions(cycle_id DESC, id DESC);

            CREATE TABLE IF NOT EXISTS backtest_runs (
                run_id TEXT PRIMARY KEY,
                completed_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                trained_at TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def health_check(self) -> bool:
        """Verify SQLite store connectivity."""
        with self._lock:
            row = self._conn.execute("SELECT 1").fetchone()
            return row is not None and row[0] == 1

    def close(self) -> None:
        """Close underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def record_equity(self, state: CapitalState) -> None:
        """Persist a CapitalState equity snapshot."""
        payload = state.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO equity_snapshots (
                    timestamp, total_equity, free_capital, locked_capital,
                    realized_pnl, utilization_pct, turnover_multiple,
                    open_positions_count, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.timestamp.isoformat(),
                    state.total_equity,
                    state.free_capital,
                    state.locked_capital,
                    state.realized_pnl,
                    state.utilization_pct,
                    state.turnover_multiple,
                    state.open_positions_count,
                    payload,
                ),
            )
            self._conn.commit()

    def upsert_trade(self, trade: TradeRecord) -> None:
        """Insert or update an open/settled TradeRecord."""
        payload = trade.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO trades (
                    trade_id, market_id, asset, side, status,
                    entry_time, settled_at, outcome, realized_pnl, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trade_id) DO UPDATE SET
                    status = excluded.status,
                    settled_at = excluded.settled_at,
                    outcome = excluded.outcome,
                    realized_pnl = excluded.realized_pnl,
                    payload = excluded.payload
                """,
                (
                    trade.trade_id,
                    trade.market_id,
                    trade.asset,
                    trade.side.value,
                    trade.status,
                    trade.entry_time.isoformat(),
                    trade.settled_at.isoformat() if trade.settled_at else None,
                    trade.outcome,
                    trade.realized_pnl,
                    payload,
                ),
            )
            self._conn.commit()

    def record_decisions(self, traces: list[DecisionTrace]) -> None:
        """Batch-insert DecisionTrace records for an evaluation cycle."""
        if not traces:
            return
        rows = [
            (
                trace.cycle_id,
                trace.timestamp.isoformat(),
                trace.market_id,
                trace.asset,
                trace.regime.value,
                trace.selected_side.value if trace.selected_side else None,
                trace.model_dump_json(),
            )
            for trace in traces
        ]
        with self._lock:
            self._conn.executemany(
                """
                INSERT INTO decisions (
                    cycle_id, timestamp, market_id, asset, regime, selected_side, payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def save_training_report(self, report: TrainingReport) -> None:
        """Persist a TrainingReport."""
        payload = report.model_dump_json()
        with self._lock:
            self._conn.execute(
                "INSERT INTO model_reports (trained_at, payload) VALUES (?, ?)",
                (report.trained_at.isoformat(), payload),
            )
            self._conn.commit()

    def save_backtest_report(self, report: BacktestReport) -> None:
        """Persist or update a BacktestReport."""
        payload = report.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO backtest_runs (run_id, completed_at, payload)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    completed_at = excluded.completed_at,
                    payload = excluded.payload
                """,
                (report.run_id, report.completed_at.isoformat(), payload),
            )
            self._conn.commit()

    def get_latest_capital_state(self) -> CapitalState | None:
        """Return most recent CapitalState or None if no snapshots exist."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM equity_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return CapitalState.model_validate_json(row["payload"])

    def get_equity_history(self, limit: int = 500) -> list[CapitalState]:
        """Return up to `limit` CapitalState snapshots ordered chronologically."""
        safe_limit = max(1, min(int(limit), 10_000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM equity_snapshots ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [CapitalState.model_validate_json(row["payload"]) for row in reversed(rows)]

    def get_trades(
        self,
        status: str | None = None,
        asset: str | None = None,
        limit: int = 200,
    ) -> list[TradeRecord]:
        """Query trades filtered optionally by status and/or asset, newest first."""
        safe_limit = max(1, min(int(limit), 5_000))
        with self._lock:
            if status and asset:
                rows = self._conn.execute(
                    "SELECT payload FROM trades WHERE status = ? AND asset = ? "
                    "ORDER BY entry_time DESC LIMIT ?",
                    (status, asset, safe_limit),
                ).fetchall()
            elif status:
                rows = self._conn.execute(
                    "SELECT payload FROM trades WHERE status = ? ORDER BY entry_time DESC LIMIT ?",
                    (status, safe_limit),
                ).fetchall()
            elif asset:
                rows = self._conn.execute(
                    "SELECT payload FROM trades WHERE asset = ? ORDER BY entry_time DESC LIMIT ?",
                    (asset, safe_limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload FROM trades ORDER BY entry_time DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
        return [TradeRecord.model_validate_json(row["payload"]) for row in rows]

    def get_recent_decisions(self, limit: int = 100) -> list[DecisionTrace]:
        """Return most recent DecisionTrace records, newest first."""
        safe_limit = max(1, min(int(limit), 2_000))
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload FROM decisions ORDER BY id DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [DecisionTrace.model_validate_json(row["payload"]) for row in rows]

    def get_latest_opportunities(self) -> list[OpportunityScore]:
        """Return ranked OpportunityScore items from the latest recorded cycle."""
        with self._lock:
            cycle_row = self._conn.execute(
                "SELECT cycle_id FROM decisions ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if cycle_row is None:
                return []
            latest_cycle_id = int(cycle_row["cycle_id"])
            rows = self._conn.execute(
                "SELECT payload FROM decisions WHERE cycle_id = ? ORDER BY id ASC",
                (latest_cycle_id,),
            ).fetchall()

        opportunities: list[OpportunityScore] = []
        for row in rows:
            trace = DecisionTrace.model_validate_json(row["payload"])
            if trace.selected_side == Side.UP:
                chosen = trace.opportunity_up
            elif trace.selected_side == Side.DOWN:
                chosen = trace.opportunity_down
            else:
                up = trace.opportunity_up
                down = trace.opportunity_down
                if up.eligible and not down.eligible:
                    chosen = up
                elif down.eligible and not up.eligible:
                    chosen = down
                else:
                    chosen = up if up.score >= down.score else down
            opportunities.append(chosen)

        opportunities.sort(key=lambda o: (o.eligible, o.score), reverse=True)
        return opportunities

    def get_latest_training_report(self) -> TrainingReport | None:
        """Return most recent TrainingReport or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM model_reports ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return TrainingReport.model_validate_json(row["payload"])

    def get_latest_backtest_report(self) -> BacktestReport | None:
        """Return most recent BacktestReport or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT payload FROM backtest_runs ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        if row is None:
            return None
        return BacktestReport.model_validate_json(row["payload"])

    def get_summary_stats(self) -> dict[str, Any]:
        """Aggregate live capital, trade performance, regime, and model metrics."""
        capital = self.get_latest_capital_state()
        training = self.get_latest_training_report()
        backtest = self.get_latest_backtest_report()
        recent_decisions = self.get_recent_decisions(limit=1)

        with self._lock:
            agg_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_trades,
                    SUM(CASE WHEN status = 'OPEN' THEN 1 ELSE 0 END) AS open_trades,
                    SUM(CASE WHEN status = 'SETTLED' THEN 1 ELSE 0 END) AS settled_trades,
                    SUM(CASE WHEN status = 'SETTLED' AND outcome = 'WIN' THEN 1 ELSE 0 END)
                        AS wins,
                    AVG(CASE WHEN status = 'SETTLED' THEN realized_pnl END) AS avg_trade_pnl,
                    SUM(CASE WHEN status = 'SETTLED' THEN realized_pnl ELSE 0.0 END)
                        AS settled_pnl
                FROM trades
                """
            ).fetchone()

        total_trades = int(agg_row["total_trades"] or 0) if agg_row else 0
        settled_trades = int(agg_row["settled_trades"] or 0) if agg_row else 0
        wins = int(agg_row["wins"] or 0) if agg_row else 0
        win_rate = float(wins / settled_trades) if settled_trades > 0 else 0.0
        avg_trade_pnl = (
            float(agg_row["avg_trade_pnl"])
            if agg_row and agg_row["avg_trade_pnl"] is not None
            else 0.0
        )

        active_regime = (
            recent_decisions[0].regime.value
            if recent_decisions
            else VolatilityRegime.NORMAL_VOL.value
        )

        return {
            "timestamp": (
                capital.timestamp.isoformat() if capital else datetime.now(UTC).isoformat()
            ),
            "initial_capital": capital.initial_capital if capital else 0.0,
            "total_equity": capital.total_equity if capital else 0.0,
            "free_capital": capital.free_capital if capital else 0.0,
            "locked_capital": capital.locked_capital if capital else 0.0,
            "realized_pnl": capital.realized_pnl if capital else 0.0,
            "utilization_pct": capital.utilization_pct if capital else 0.0,
            "cumulative_volume_deployed": capital.cumulative_volume_deployed if capital else 0.0,
            "turnover_multiple": capital.turnover_multiple if capital else 0.0,
            "open_positions_count": capital.open_positions_count if capital else 0,
            "total_trades": total_trades,
            "settled_trades": settled_trades,
            "wins": wins,
            "losses": max(0, settled_trades - wins),
            "win_rate": win_rate,
            "avg_trade_pnl": avg_trade_pnl,
            "evals_per_hour": backtest.evals_per_hour if backtest else 120.0,
            "active_regime": active_regime,
            "model_brier": training.calibrated_brier if training else None,
            "model_ece": training.calibrated_ece if training else None,
        }


class DecisionTraceLogger:
    """Thread-safe compact JSONL writer for DecisionTrace audit logs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, trace: DecisionTrace) -> None:
        """Append a single DecisionTrace as one compact JSON line."""
        line = json.dumps(trace.model_dump(mode="json"), separators=(",", ":"))
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def log_batch(self, traces: list[DecisionTrace]) -> None:
        """Append a batch of DecisionTrace records atomically under lock."""
        if not traces:
            return
        payload = "".join(
            json.dumps(trace.model_dump(mode="json"), separators=(",", ":")) + "\n"
            for trace in traces
        )
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(payload)

    def read_recent(self, limit: int = 100) -> list[DecisionTrace]:
        """Read up to the last `limit` traces from the JSONL file."""
        if not self.path.exists():
            return []
        with self._lock:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        selected = lines[-max(1, limit) :]
        return [DecisionTrace.model_validate_json(line) for line in selected if line.strip()]
