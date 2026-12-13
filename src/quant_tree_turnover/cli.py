"""Click CLI entrypoint (`qtt`) for training, backtesting, simulation, paper trading, and UI."""

from __future__ import annotations

import threading
from pathlib import Path

import click
import uvicorn
from rich.console import Console
from rich.table import Table

from quant_tree_turnover.config import AppConfig, load_config
from quant_tree_turnover.data.feeds import PolymarketCLOBFeedStub, SimulatedMarketFeed
from quant_tree_turnover.data.storage import DecisionTraceLogger, StateStore
from quant_tree_turnover.engine.backtest import Backtester
from quant_tree_turnover.engine.broker import PaperBroker, SimulatedBroker
from quant_tree_turnover.engine.loop import TradingEngine
from quant_tree_turnover.ml.regime_model import RegimeAwareEnsemble
from quant_tree_turnover.ml.trainer import train_model
from quant_tree_turnover.models.schemas import BacktestReport, TrainingReport

console = Console()


def _load_or_train_model(cfg: AppConfig, store: StateStore) -> RegimeAwareEnsemble:
    artifact_path = Path(cfg.model.artifact_path)
    if artifact_path.exists():
        return RegimeAwareEnsemble.load(artifact_path)
    console.print(f"[yellow]No model artifact at {artifact_path}; training model first...[/yellow]")
    ensemble, report = train_model(cfg)
    store.save_training_report(report)
    return ensemble


def _print_training_report(report: TrainingReport) -> None:
    table = Table(title="Quant Tree Turnover — Training Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total / Train / Cal / Test", (
        f"{report.total_samples} / {report.train_samples} / "
        f"{report.cal_samples} / {report.test_samples}"
    ))
    table.add_row("F0 / eta / Trees", f"{report.f0:.5f} / {report.eta:.3f} / {report.n_estimators}")
    table.add_row(
        "Brier (Raw -> Calibrated)",
        f"{report.raw_brier:.5f} -> {report.calibrated_brier:.5f}",
    )
    table.add_row(
        "Log-Loss (Raw -> Calibrated)",
        f"{report.raw_log_loss:.5f} -> {report.calibrated_log_loss:.5f}",
    )
    table.add_row("ECE (Raw -> Calibrated)", f"{report.raw_ece:.5f} -> {report.calibrated_ece:.5f}")
    table.add_row("Artifact", report.artifact_path)
    console.print(table)


def _print_backtest_report(title: str, report: BacktestReport) -> None:
    table = Table(title=title)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Run ID", report.run_id)
    table.add_row("Hours / Cycles / Cadence", (
        f"{report.hours_simulated:.2f}h / {report.eval_cycles} / {report.evals_per_hour:.0f}/hr"
    ))
    table.add_row(
        "Initial -> Final Equity",
        f"${report.initial_capital:,.2f} -> ${report.final_equity:,.2f}",
    )
    table.add_row("Total PnL / Return", f"${report.total_pnl:,.2f} ({report.return_pct:+.2f}%)")
    table.add_row("Trades (W/L) / Win Rate", (
        f"{report.total_trades} ({report.wins}/{report.losses}) / {report.win_rate * 100:.1f}%"
    ))
    table.add_row("Avg Trade PnL", f"${report.avg_trade_pnl:,.2f}")
    table.add_row("Sharpe Ratio", f"{report.sharpe_ratio:.2f}")
    table.add_row("Max Drawdown", f"{report.max_drawdown_pct:.2f}%")
    table.add_row("Capital Turnover Multiple", f"{report.capital_turnover_multiple:.2f}x")
    table.add_row("Avg Utilization", f"{report.avg_utilization_pct:.1f}%")
    console.print(table)


@click.group()
def main() -> None:
    """Quant Tree Turnover (`qtt`) CLI for GBDT training, backtesting, paper trading, and UI."""


@main.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config path.",
)
@click.option(
    "--hours",
    type=float,
    default=None,
    help="Historical hours to generate for training.",
)
def train(config_path: str | None, hours: float | None) -> None:
    """Train the chronological GBDT + calibration + regime ensemble."""
    cfg = load_config(config_path=config_path)
    if hours is not None:
        cfg.data.train_hours = hours
    ensemble, report = train_model(cfg)
    del ensemble
    store = StateStore(cfg.data.db_path)
    try:
        store.save_training_report(report)
    finally:
        store.close()
    _print_training_report(report)


@main.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config path.",
)
@click.option("--hours", type=float, default=None, help="Out-of-sample hours to backtest.")
def backtest(config_path: str | None, hours: float | None) -> None:
    """Run an out-of-sample chronological backtest and persist the report."""
    cfg = load_config(config_path=config_path, mode="backtest")
    store = StateStore(cfg.data.db_path)
    trace_logger = DecisionTraceLogger(cfg.data.decision_trace_path)
    try:
        runner = Backtester(cfg, store=store, trace_logger=trace_logger)
        report = runner.run(hours=hours)
    finally:
        store.close()
    _print_backtest_report("Quant Tree Turnover — Backtest Report", report)


@main.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config path.",
)
@click.option("--hours", type=float, default=6.0, show_default=True, help="Simulated hours.")
@click.option("--evals-per-hour", type=int, default=None, help="Decision cycles per hour (60-360).")
def simulate(config_path: str | None, hours: float, evals_per_hour: int | None) -> None:
    """Fast-forward a simulated trading session at high-frequency cadence."""
    cfg = load_config(config_path=config_path)
    if evals_per_hour is not None:
        cfg.engine.evals_per_hour = evals_per_hour

    store = StateStore(cfg.data.db_path)
    trace_logger = DecisionTraceLogger(cfg.data.decision_trace_path)
    try:
        model = _load_or_train_model(cfg, store)
        feed = SimulatedMarketFeed(cfg, seed=cfg.data.seed + 2000)
        broker = SimulatedBroker()
        engine = TradingEngine(
            config=cfg,
            model=model,
            feed=feed,
            broker=broker,
            store=store,
            trace_logger=trace_logger,
        )
        report = engine.run_simulation(hours=hours, evals_per_hour=cfg.engine.evals_per_hour)
    finally:
        store.close()
    _print_backtest_report("Quant Tree Turnover — Simulation Report", report)


@main.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config path.",
)
@click.option("--evals-per-hour", type=int, default=None, help="Decision cycles per hour (60-360).")
@click.option("--max-cycles", type=int, default=None, help="Stop after N evaluation cycles.")
@click.option(
    "--with-dashboard",
    is_flag=True,
    default=False,
    help="Launch FastAPI dashboard alongside bot.",
)
def paper(
    config_path: str | None,
    evals_per_hour: int | None,
    max_cycles: int | None,
    with_dashboard: bool,
) -> None:
    """Run real-time paper trading loop (optionally alongside the live dashboard)."""
    cfg = load_config(config_path=config_path, mode="paper")
    if evals_per_hour is not None:
        cfg.engine.evals_per_hour = evals_per_hour

    store = StateStore(cfg.data.db_path)
    trace_logger = DecisionTraceLogger(cfg.data.decision_trace_path)
    try:
        model = _load_or_train_model(cfg, store)
        if cfg.data.feed_mode == "paper_polymarket":
            feed = PolymarketCLOBFeedStub(cfg, seed=cfg.data.seed + 3000)
        else:
            feed = SimulatedMarketFeed(cfg, seed=cfg.data.seed + 3000)
        broker = PaperBroker()
        engine = TradingEngine(
            config=cfg,
            model=model,
            feed=feed,
            broker=broker,
            store=store,
            trace_logger=trace_logger,
        )

        if with_dashboard:
            from quant_tree_turnover.dashboard.api import create_app

            app = create_app(config=cfg, store=store)
            server = uvicorn.Server(
                uvicorn.Config(
                    app,
                    host=cfg.dashboard.host,
                    port=cfg.dashboard.port,
                    log_level="warning",
                )
            )
            dash_thread = threading.Thread(target=server.run, daemon=True)
            dash_thread.start()
            console.print(
                f"[green]Dashboard running at http://{cfg.dashboard.host}:{cfg.dashboard.port}[/green]"
            )

        console.print(
            f"[cyan]Starting paper trading loop ({cfg.engine.evals_per_hour} evals/hr)...[/cyan]"
        )
        engine.run_paper_loop(max_cycles=max_cycles)
    finally:
        store.close()


@main.command()
@click.option(
    "--config",
    "config_path",
    type=click.Path(dir_okay=False),
    default=None,
    help="YAML config path.",
)
@click.option("--host", type=str, default=None, help="Dashboard bind host.")
@click.option("--port", type=int, default=None, help="Dashboard bind port.")
def dashboard(config_path: str | None, host: str | None, port: int | None) -> None:
    """Serve the FastAPI Quant Tree Turnover monitoring dashboard."""
    from quant_tree_turnover.dashboard.api import create_app

    cfg = load_config(config_path=config_path)
    bind_host = host or cfg.dashboard.host
    bind_port = port or cfg.dashboard.port
    app = create_app(config=cfg)
    uvicorn.run(app, host=bind_host, port=bind_port)


if __name__ == "__main__":
    main()
