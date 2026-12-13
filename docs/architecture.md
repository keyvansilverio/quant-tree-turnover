# Quant Tree Turnover — System Architecture

## 1. Overview

Quant Tree Turnover (`quant-tree-turnover`) is a modular Python 3.12 trading research, simulation, and paper-execution system for short-horizon crypto Up/Down binary markets (`BTC-USD`, `ETH-USD`, `SOL-USD` across 300s, 900s, and 1800s durations). It combines:

1. **Correlated Multi-Asset Market Simulator & Feature Pipeline** (`src/quant_tree_turnover/data/`)
2. **Newton-Raphson Gradient Boosted Decision Trees + Regime-Aware Calibration** (`src/quant_tree_turnover/ml/`)
3. **Capital Turnover Scoring, Fractional Kelly Allocation & Settle-First Loop** (`src/quant_tree_turnover/engine/`)
4. **Hardened FastAPI Monitoring Dashboard & Live WebSocket Stream** (`src/quant_tree_turnover/dashboard/`)
5. **Containerized Runtime & 100% Oracle Cloud Always Free Infrastructure** (`Dockerfile`, `docker-compose.prod.yml`, and `quant-tree-turnover-infra/`)

---

## 2. High-Frequency Capital Turnover Loop

```mermaid
flowchart LR
    F["MarketDataFeed\n(Simulated / Historical / Paper Stub)"] -->|"1. Settle matured\npositions FIRST"| B["ExecutionBroker\n(SimulatedBroker / PaperBroker)"]
    B -->|"Immediate free_capital\n+ realized_pnl release"| A["CapitalAllocator"]
    F -->|"2. MarketSnapshot batch\n(120 evals/hr)"| X["FeatureExtractor\n(22 features + VolatilityRegime)"]
    X --> M["RegimeAwareEnsemble\n(Global + Regime GBDT & Calibrator)"]
    M -->|"ModelPrediction\n(F0, eta, tree_sum, p_up, p_down)"| S["CapitalTurnoverScorer\nScore_s = (p_s*payoff - C_s)/(C_s*tau_s)"]
    S -->|"Ranked descending\nby Score_s"| A
    A -->|"TAKEN AllocationDecision"| B
    B -->|"TradeRecord / DecisionTrace\n/ CapitalState"| DB["StateStore (SQLite WAL)\n+ DecisionTraceLogger (JSONL)"]
    DB --> UI["FastAPI Dashboard\n(REST + WS /ws/live)"]
```

### Zero-Cycle-Lag Settlement & Reuse

In `TradingEngine.run_cycle` (`src/quant_tree_turnover/engine/loop.py`), every cycle executes in strict order:
1. `_settle_and_release(cycle_time)` settles all open `Position` entries whose `settlement_time <= cycle_time` and immediately calls `CapitalAllocator.release_settled_position(trade_id, payout)`. Freed principal and realized PnL are added to `free_capital` before new opportunities in that exact cycle are scored or allocated.
2. `FeatureExtractor.extract_batch` computes all 22 canonical `FEATURE_NAMES` and classifies `VolatilityRegime` (`LOW_VOL`, `NORMAL_VOL`, `HIGH_VOL`).
3. `RegimeAwareEnsemble.predict_batch` produces calibrated probabilities and full log-odds traces.
4. `CapitalTurnoverScorer.rank_opportunities` evaluates both `Side.UP` and `Side.DOWN`, selects the highest-scoring eligible side per market, and sorts descending by `Score_s`.
5. `CapitalAllocator.allocate_batch` allocates capital in strict descending `Score_s` order subject to binary fractional Kelly sizing and risk/depth caps.

---

## 3. Core Mathematical Formulations

### 3.1 Binary Log-Odds Gradient Tree Ensemble (`ml/gbdt.py`)

Given training outcomes $y_i \in \{0, 1\}$ with empirical Up base rate $\bar{p}$, `GradientTreeEnsemble` initializes the baseline log-odds:

$$F_0 = \ln\left(\frac{\bar{p}}{1 - \bar{p}}\right)$$

Each boosting round $m \in \{1, \dots, M\}$ fits a `DecisionTreeRegressor` to pseudo-residuals $r_i = y_i - p_i$ (with optional row subsampling) and sets each leaf $j$ to the $L_2$-regularized Newton-Raphson step:

$$\gamma_{jm} = \frac{\sum_{i \in R_{jm}} (y_i - p_i)}{\sum_{i \in R_{jm}} p_i (1 - p_i) + \lambda}$$

Model inference preserves the exact additive log-odds identity:

$$F(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x), \qquad p_{\text{Up,raw}}(x) = \sigma(F(x)), \qquad p_{\text{Down,raw}}(x) = 1 - p_{\text{Up,raw}}(x)$$

Tree topology (`children_left`, `children_right`, `feature`, `threshold`, `value`) is serialized purely to JSON arrays (no `pickle`).

### 3.2 Probability Calibration & Regime Blending (`ml/calibration.py`, `ml/regime_model.py`)

`RegimeAwareEnsemble` blends the global GBDT/calibrator output with regime-specific GBDT/calibrator outputs (when sample count $\ge \text{min\_regime\_samples}$) using `regime_blend_weight`, and applies regime-specific inference temperatures (`low_vol_temperature`, `normal_vol_temperature`, `high_vol_temperature`). Supported calibrators are `PlattCalibrator` (logistic regression on raw log-odds with temperature scaling) and `IsotonicCalibrator` (piecewise-linear monotonic thresholds clipped to $[10^{-5}, 1 - 10^{-5}]$).

### 3.3 Capital Turnover Score & Fractional Kelly (`engine/scoring.py`, `engine/allocator.py`)

For side $s \in \{\text{UP}, \text{DOWN}\}$ on a `MarketSnapshot`:

$$C_s = \text{entry\_price}_s \cdot (1 + \text{fee\_rate}) + \text{fixed\_fee}$$

$$\tau_s = \max\left(\frac{\text{time\_remaining\_sec} + \text{settlement\_delay\_sec}}{3600}, \text{min\_tau\_hours}\right)$$

$$\text{edge}_s = p_s \cdot \text{payoff} - C_s, \qquad \text{Score}_s = \frac{\text{edge}_s}{C_s \cdot \tau_s}$$

Opportunities failing eligibility checks receive explicit `skip_reason` tags (`cost_exceeds_payoff`, `negative_edge`, `edge_below_threshold`, `score_below_threshold`, `spread_too_wide`, `insufficient_depth`). Eligible positions are sized via binary fractional Kelly scaled by regime multiplier (`low_vol_kelly_mult`, `normal_vol_kelly_mult`, `high_vol_kelly_mult`) and capped by `free_capital`, `max_utilization_pct`, `max_position_pct`, `max_asset_exposure_pct`, `max_book_depth_fraction`, and `max_daily_drawdown_pct`.

---

## 4. Module Inventory

| Layer | Module / Path | Responsibility |
| :--- | :--- | :--- |
| Schemas & Config | `models/schemas.py`, `config.py` | Pydantic v2 contracts (`FEATURE_NAMES`, `MarketSnapshot`, `DecisionTrace`, etc.) and YAML + env config loader (`load_config`) |
| Data & Storage | `data/{simulator,features,feeds,storage}.py` | Cholesky-correlated multi-asset Markov-regime simulator, 22-feature extractor, feed protocol/stubs, SQLite WAL `StateStore` (5 tables) + JSONL `DecisionTraceLogger` |
| ML Pipeline | `ml/{gbdt,calibration,regime_model,trainer}.py` | Newton-Raphson GBDT, Platt/Isotonic calibrators, `RegimeAwareEnsemble` JSON artifact persistence, strict 60/20/20 chronological `train_model` |
| Trading Engine | `engine/{scoring,allocator,broker,loop,backtest}.py`, `cli.py` | Turnover scorer, Kelly/risk allocator, simulated/paper brokers, settle-first loop, out-of-sample `Backtester`, `qtt` Click CLI |
| Web Dashboard | `dashboard/{api,security}.py`, `dashboard/static/` | FastAPI REST + `/ws/live` stream, OWASP middleware, zero-CDN dark terminal UI using pure SVG charts and `textContent` DOM rendering |
| Containers & CI | `Dockerfile`, `docker-compose*.yml`, `infra/docker/Caddyfile`, `.github/workflows/ci.yml` | Non-root `appuser` (UID `10001`), read-only containers, Caddy reverse proxy, SHA-pinned CI |
| Cloud IaC | `quant-tree-turnover-infra/{terraform,cloud-init,scripts}` | 100% OCI Always Free VCN + Service Gateway (zero NAT Gateway), `VM.Standard.A1.Flex`/`E2.1.Micro`, private backup bucket, hardened `bootstrap.yaml` |

---

## 5. Observed End-to-End Verification Run

Executed locally against the live codebase using `.venv/bin/qtt`:

- **`qtt train`** (`48h`, `120 evals/hr`):
  - Samples (Total / Train / Cal / Test): `51,840 / 31,104 / 10,368 / 10,368`
  - Model parameters: `F0 = -0.07243`, `eta = 0.080`, `n_estimators = 60`
  - Calibration (Raw -> Calibrated): Brier `0.15137 -> 0.15081`, Log-Loss `0.45740 -> 0.45937`, ECE `0.05402 -> 0.03406`
  - Output artifact: `artifacts/model.json`
- **`qtt backtest`** (`bt-38c8f735f9`, `24.00h`, `2,880` cycles @ `120/hr`):
  - Initial -> Final Equity: `$10,000.00 -> $15,752.29` (`+$5,752.29`, `+57.52%`)
  - Trades: `417` (`213 W / 204 L`, `51.1%` win rate, `$13.79` avg trade PnL)
  - Sharpe: `22.10`, Max Drawdown: `22.51%`, Capital Turnover Multiple: `8.22x`, Avg Utilization: `4.0%`
- **`qtt simulate --hours 6`** (`sim-c2b62c291b`, `6.00h`, `720` cycles @ `120/hr`):
  - Initial -> Final Equity: `$10,000.00 -> $9,817.18` (`-$182.82`, `-1.83%`)
  - Trades: `68` (`32 W / 36 L`, `47.1%` win rate, `-$2.69` avg trade PnL)
  - Capital Turnover Multiple: `1.12x`, Avg Utilization: `2.8%`
