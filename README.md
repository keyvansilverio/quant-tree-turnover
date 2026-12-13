# Quant Tree Turnover (`qtt`)

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Container: Multi-Arch arm64/amd64](https://img.shields.io/badge/docker-arm64%20%7C%20amd64-2496ED.svg)](Dockerfile)
[![Security: OWASP API + Hardened Compose](https://img.shields.io/badge/security-hardened-blueviolet.svg)](infra/docker/Caddyfile)
[![Cloud: OCI Always Free](https://img.shields.io/badge/OCI-Always%20Free%20%240%2Fmo-F80000.svg)](https://github.com/keyvansilverio/quant-tree-turnover-infra)

> **EN:** High-frequency Gradient Boosted Decision Tree (GBDT) + Capital Turnover trading engine for short-term crypto Up/Down binary markets (`BTC-USD`, `ETH-USD`, `SOL-USD` across 5m / 15m / 30m horizons), with regime-aware probability calibration, zero-lag capital reuse, and a real-time FastAPI quant terminal.
>
> **PT-BR:** Motor quantitativo de alta frequência baseado em Gradient Boosted Decision Trees (GBDT) e giro de capital (*Capital Turnover*) para mercados binários cripto de curto prazo (Up/Down), com calibração por regime de volatilidade, reaproveitamento imediato de capital e dashboard FastAPI em tempo real.

---

## Table of Contents

- [Architecture](#architecture)
- [Mathematical Formulation](#mathematical-formulation)
- [Local Setup](#local-setup)
- [CLI Commands](#cli-commands)
- [Docker & Production Stack](#docker--production-stack)
- [Security Controls](#security-controls)
- [Infrastructure (OCI Always Free)](#infrastructure-oci-always-free)

---

## Architecture

```text
  Market Feeds (Simulator / Paper Polymarket CLOB)
        │
        ▼  [120 evals/hr (~30s cycle)]
  FeatureExtractor (22 microstructure, moneyness & volatility features)
        │
        ▼
  RegimeAwareEnsemble (LOW_VOL / NORMAL_VOL / HIGH_VOL GBDT + Platt/Isotonic)
        │
        ▼
  TradingEngine.run_cycle():
    1. Settle matured positions & immediately release capital + PnL
    2. Score UP & DOWN sides via Capital Turnover Score_s
    3. Rank descending by Score_s & size via Fractional Kelly + risk caps
    4. Persist SQLite WAL state + JSONL decision traces
        │
        ▼
  FastAPI Dashboard (:8000) + WebSocket (/ws/live) ◄── Caddy Reverse Proxy (:80/:443)
```

Core modules under `src/quant_tree_turnover/`:

| Package | Responsibility |
| --- | --- |
| `models/schemas.py` | Canonical Pydantic v2 contracts (`MarketSnapshot`, `FeatureVector`, `ModelPrediction`, `OpportunityScore`, `DecisionTrace`, `CapitalState`, `BacktestReport`) |
| `data/` | Cholesky + Markov-switching simulator, 22-feature extractor, market feeds, thread-safe SQLite WAL `StateStore`, JSONL `DecisionTraceLogger` |
| `ml/` | Exact Newton-Raphson binary log-loss `GradientTreeEnsemble`, `PlattCalibrator`, `IsotonicCalibrator`, `RegimeAwareEnsemble` (JSON serialization, zero pickle), chronological `trainer` |
| `engine/` | `CapitalTurnoverScorer`, `CapitalAllocator`, `SimulatedBroker`/`PaperBroker`, `TradingEngine`, `Backtester`, and `qtt` CLI |
| `dashboard/` | OWASP-hardened FastAPI REST/WebSocket API and zero-CDN dark quant terminal UI |

---

## Mathematical Formulation

### 1. Binary Log-Odds Gradient Boosted Decision Trees

For binary target $y \in \{0, 1\}$ (Up vs Down), the ensemble initializes at base log-odds:

$$F_0 = \ln\left(\frac{\bar{p}}{1 - \bar{p}}\right)$$

At boosting step $m = 1, \dots, M$ with learning rate $\eta$, each tree fits negative gradient residuals $r_i = y_i - p_i$ and sets each leaf $R_{jm}$ to the Newton-Raphson step with $L_2$ regularization $\lambda$:

$$\gamma_{jm} = \frac{\sum_{i \in R_{jm}} (y_i - p_i)}{\sum_{i \in R_{jm}} p_i (1 - p_i) + \lambda}$$

The additive raw log-odds and uncalibrated probability satisfy:

$$F(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x), \qquad p_{\text{Up}}^{\text{raw}} = \sigma(F(x)), \qquad \ln\left(\frac{p_{\text{Up}}^{\text{raw}}}{p_{\text{Down}}^{\text{raw}}}\right) = F(x)$$

### 2. Regime-Aware Blending & Calibration

Realized 5-minute volatility classifies each snapshot into `LOW_VOL`, `NORMAL_VOL`, or `HIGH_VOL`. Global and regime-specific log-odds are blended with weight $w_{\text{regime}}$ and calibrated via temperature-scaled Platt scaling or monotonic Isotonic regression:

$$p_{\text{Up}} = \sigma\left(\frac{a \cdot z_{\text{blend}} + b}{T_{\text{regime}}}\right), \qquad p_{\text{Down}} = 1 - p_{\text{Up}}$$

### 3. Capital Turnover Scoring & Fractional Kelly Sizing

For each candidate side $s \in \{\text{UP}, \text{DOWN}\}$ with entry ask $P_s$, proportional fee $r_{\text{fee}}$, and fixed fee $c_{\text{fixed}}$:

$$C_s = P_s (1 + r_{\text{fee}}) + c_{\text{fixed}}$$

$$\tau_s = \max\left(\frac{t_{\text{remaining}} + t_{\text{settlement}}}{3600},\; \tau_{\min}\right)$$

$$\text{Edge}_s = p_s \cdot \text{Payoff} - C_s, \qquad \text{Score}_s = \frac{\text{Edge}_s}{C_s \cdot \tau_s}$$

Eligible opportunities are ranked in strict descending order of $\text{Score}_s$ (expected return per dollar locked per hour) and sized via regime-adjusted fractional Kelly:

$$f_s^* = \max\left(0,\; \frac{p_s \cdot \text{Payoff} - C_s}{\text{Payoff} - C_s}\right), \qquad f_s = f_s^* \cdot k_{\text{base}} \cdot k_{\text{regime}}$$

subject to `max_position_pct`, `max_asset_exposure_pct`, `max_utilization_pct`, `max_book_depth_fraction`, and `max_daily_drawdown_pct`. At the start of every cycle $t$, matured positions settle **before** new allocation so freed capital and realized profit redeploy with zero cycle lag.

---

## Local Setup

Requires **Python 3.12+**:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

Run tests and security/quality checks:

```bash
pytest -v
ruff check src tests
bandit -r src -ll
pip-audit
./scripts/security-audit.sh
```

---

## CLI Commands

```bash
# 1. Train chronological GBDT + calibration model (saves artifacts/model.json)
qtt train --config config/paper.yaml --hours 48

# 2. Run out-of-sample chronological backtest
qtt backtest --config config/backtest.yaml --hours 24

# 3. Run fast simulated turnover session (6h at 120 evals/hr)
qtt simulate --config config/paper.yaml --hours 6 --evals-per-hour 120

# 4. Run real-time paper trading loop (optionally with embedded dashboard)
qtt paper --config config/paper.yaml --evals-per-hour 120 --with-dashboard

# 5. Launch standalone FastAPI dashboard on 127.0.0.1:8000
qtt dashboard --config config/paper.yaml --host 127.0.0.1 --port 8000
```

---

## Docker & Production Stack

### Local Development Compose

Builds the multi-arch `python:3.12-slim-bookworm` image (UID `10001`), auto-trains if `artifacts/model.json` is absent, runs `qtt-bot` + `qtt-dashboard` bound strictly to `127.0.0.1:8000`:

```bash
docker compose up --build
```

### Hardened Production Compose (`qtt-bot` + `qtt-dashboard` + `caddy:2.11.9-alpine`)

```bash
cp .env.example .env
# Edit .env: set SITE_ADDRESS, TRUSTED_HOSTS, CORS_ALLOWED_ORIGINS, QTT_API_TOKEN
docker compose -f docker-compose.prod.yml up -d --build
```

Production container hardening:
- Multi-stage non-root `appuser` (`UID 10001`) with `read_only: true` root filesystem and bounded `tmpfs` (`noexec,nosuid`).
- `security_opt: ["no-new-privileges:true"]` and `cap_drop: ["ALL"]` (`NET_BIND_SERVICE` granted solely to Caddy).
- Resource limits sized to run cleanly on **Oracle Cloud Always Free** (`VM.Standard.A1.Flex` ARM64 or `VM.Standard.E2.1.Micro` x86_64).
- `APP_ENV=production` and `ENABLE_API_DOCS=false` (disables `/docs`, `/redoc`, `/openapi.json`).

---

## Security Controls

- **API Hardening:** `BodySizeLimitMiddleware` (`413` above `1 MiB`), sliding-window `RateLimitMiddleware` (`429` + `Retry-After`), `TrustedHostMiddleware`, strict `CORSMiddleware` (no `*`), anti-CRLF `CorrelationIdMiddleware`, `SecurityHeadersMiddleware`, and timing-safe `QTT_API_TOKEN` verification.
- **Edge Reverse Proxy (`infra/docker/Caddyfile`):** `1MB` request body cap, strips `Server` & `X-Powered-By`, enforces HSTS, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, strict `'self'` CSP with WebSocket support, `Permissions-Policy`, and active upstream `/health/ready` checks.
- **Model Serialization:** Safe JSON weight/tree export (`json.dump` / `json.load`) — zero `pickle` usage.
- **Supply Chain CI (`.github/workflows/ci.yml`):** Minimal `permissions: contents: read`, every GitHub Action pinned to a verified 40-char commit SHA, gated by `ruff`, `bandit`, `pip-audit`, `pytest`, `checkov`, and `trivy`.

---

## Infrastructure (OCI Always Free)

Oracle Cloud Infrastructure (**$0.00/month Always Free**) Terraform IaC, `cloud-init` host hardening, encrypted SQLite Object Storage backups, and CI security gates live in the companion repository:

- **[quant-tree-turnover-infra](https://github.com/keyvansilverio/quant-tree-turnover-infra)** (`../quant-tree-turnover-infra`)
