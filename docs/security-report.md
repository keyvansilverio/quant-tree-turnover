# Quant Tree Turnover — Security & Verification Report

## 1. Scope

This report records the security controls, static/dynamic verification checks, and observed post-final-edit scan results across both repositories:
- Application repository: `/Users/keyvan-mac-mini-m4/quant-tree-turnover`
- Infrastructure repository: `/Users/keyvan-mac-mini-m4/quant-tree-turnover-infra`

Only controls directly verified in source/IaC files and outputs directly observed from executed tools are reported.

---

## 2. Implemented Security Controls

### 2.1 Application & API Security (OWASP API Top 10 Alignment)
- **No unsafe deserialization (`pickle`)**: `RegimeAwareEnsemble` (`ml/regime_model.py`) and `GradientTreeEnsemble` (`ml/gbdt.py`) serialize tree arrays (`children_left`, `children_right`, `feature`, `threshold`, `value`) and calibrators purely as JSON (`json.dumps` / `json.loads`).
- **Request size & rate limiting (`dashboard/security.py`)**:
  - `BodySizeLimitMiddleware` rejects payloads over `max_body_bytes` (default `1_048_576`) with HTTP `413` JSON on both `Content-Length` and streamed body chunks.
  - `RateLimitMiddleware` enforces a per-IP sliding window (`requests_per_minute`, default `180`), returning HTTP `429` with `Retry-After` while exempting `/health/live`, `/health/ready`, `/favicon.ico`, and `/static/`.
- **Defensive headers & header-injection protection (`dashboard/security.py`, `infra/docker/Caddyfile`)**:
  - `SecurityHeadersMiddleware` sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: geolocation=(), camera=(), microphone=()`, strict `'self'` + `ws:`/`wss:` `Content-Security-Policy`, and `Cache-Control: no-store` on `/api/*`.
  - `CorrelationIdMiddleware` strips `\r`, `\n`, and control characters from `X-Request-ID`.
  - Caddy strips `Server` and `X-Powered-By`, enforces `request_body { max_size 1MB }`, and adds HSTS and security headers.
- **Production exposure & host/origin guards (`dashboard/security.py`, `dashboard/api.py`)**:
  - `resolve_docs_urls` sets `docs_url=None`, `redoc_url=None`, `openapi_url=None` when `app_env == "production"` or `enable_api_docs` is false (`/docs` and `/openapi.json` return `404`).
  - `TrustedHostMiddleware` validates `Host` against `config.dashboard.trusted_hosts`; `safe_cors_origins` strips wildcard `*` in production.
  - `require_api_token` uses constant-time `secrets.compare_digest` when `api_token` is configured.
- **XSS-safe UI (`dashboard/static/app.js`)**: Zero external CDN dependencies and DOM rendering via `createElement` / `textContent` without raw `innerHTML` on dynamic data.

### 2.2 Container & CI/CD Hardening
- **Multi-stage Docker (`Dockerfile`)**: `python:3.12-slim-bookworm` builder/runtime, non-root `appuser` (UID `10001`), native `HEALTHCHECK` on `http://127.0.0.1:8000/health/live`.
- **Production Compose (`docker-compose.prod.yml`)**: `security_opt: ["no-new-privileges:true"]`, `cap_drop: ["ALL"]`, `read_only: true`, bounded `noexec,nosuid` `/tmp` `tmpfs`, `APP_ENV=production`, `ENABLE_API_DOCS=false`, and resource limits sized for OCI Always Free shapes.
- **GitHub Actions (`.github/workflows/ci.yml`, `terraform-ci.yml`)**: Least-privilege `permissions: contents: read` and 40-char commit-SHA-pinned actions.

### 2.3 Oracle Cloud Always Free Infrastructure (`quant-tree-turnover-infra`)
- **Zero paid NAT Gateway**: Verified absence of `oci_core_nat_gateway`; private Object Storage access uses Always Free `oci_core_service_gateway`.
- **Always Free shape & budget validation (`terraform/variables.tf`)**: Restricts `compute_shape` to `VM.Standard.A1.Flex` (`a1_ocpus <= 4`, `a1_memory_gb <= 24`) or `VM.Standard.E2.1.Micro`, `boot_volume_size_gb` in `50..100`, `data_volume_size_gb` `0` or `50..100`, `lb_max_bandwidth_mbps <= 10`.
- **Network & compute hardening (`terraform/network.tf`, `terraform/compute.tf`, `cloud-init/bootstrap.yaml`)**:
  - `ssh_allowed_cidr` defaults to `"203.0.113.0/32"` and explicitly rejects `0.0.0.0/0` and `::/0`.
  - `is_pv_encryption_in_transit_enabled = true` and `are_legacy_imds_endpoints_disabled = true`.
  - `cloud-init/bootstrap.yaml` disables root SSH login and password authentication, enables `unattended-upgrades`, creates a `0600` 2 GB `/swapfile`, and inserts VCN-scoped `iptables` rules before OCI's default `REJECT`.
- **Encrypted backups (`terraform/storage.tf`, `scripts/backup-to-object-storage.sh`)**: Backup bucket enforces `access_type = "NoPublicAccess"`, `versioning = "Enabled"`, and 30-day lifecycle expiry; client-side backup script uses `sqlite3 .backup` + `openssl enc -aes-256-cbc -pbkdf2`.

---

## 3. Observed Post-Fix Verification Results

### 3.1 `quant-tree-turnover` Audit Gate (`./scripts/security-audit.sh --strict`)
- **Exit Code**: `0` (**PASS**)
- **Git secret hygiene**: No tracked `.env` (other than `.env.example`), key/state/db files, or hardcoded secret patterns.
- **Ruff lint (`.venv/bin/ruff check src tests`)**: `All checks passed!` (0 issues; `VolatilityRegime` and `Side` in `models/schemas.py` updated to `enum.StrEnum`).
- **Bandit SAST (`.venv/bin/bandit -r src -ll`)**: `No issues identified` across `3,956` lines scanned (`0` skipped).
- **Pip-audit (`.venv/bin/pip-audit --skip-editable`)**: `No known vulnerabilities found` (`pytest` upgraded to `9.2.0`, resolving `PYSEC-2026-1845`; editable `quant-tree-turnover` skipped as local package).
- **Pytest (`.venv/bin/pytest -v`, `pytest-9.2.0`)**: **12 passed, 0 failed** in `6.96s`:
  - `tests/test_ml_formulas.py` (3 passed): exact `ln(p_Up_raw / p_Down_raw) == F0 + eta * sum(f_m(x))` identity (`< 1e-10`), Platt & Isotonic calibrators in `(0, 1)` + metrics, `LOW_VOL` vs `HIGH_VOL` behavioral divergence & JSON save/load round-trip.
  - `tests/test_turnover_engine.py` (3 passed): exact `C_s`, `tau_s`, `Score_s` formulas and `skip_reason` guards, descending-score allocation & risk caps, and **same-cycle capital reuse on exact settlement cycle**.
  - `tests/test_pipeline_and_backtest.py` (2 passed): deterministic simulator, all 22 `FEATURE_NAMES` finite, chronological `train_model` + `Backtester` (`120 evals/hr`).
  - `tests/test_dashboard_and_security.py` (2 passed): all REST endpoints & `/ws/live` on empty/seeded DBs, security headers, CR/LF sanitization on `X-Request-ID`, `/docs` `404` in production, `413` body limit, `429` + `Retry-After` rate limit.
  - `tests/test_oci_always_free.py` (2 passed): Always Free shape/cap validations, no `oci_core_nat_gateway` resource, `NoPublicAccess`, encrypted transit, IMDSv2-only, non-`0.0.0.0/0` SSH CIDR default.
- **Trivy filesystem scan (`trivy fs --scanners misconfig,secret --skip-dirs .venv --skip-dirs .git --exit-code 1 .`)**: `0` misconfigurations, `0` secrets.
- **Checkov (`checkov -d . --framework dockerfile github_actions --quiet`)**: Dockerfile `9` passed / `0` failed / `0` skipped; GitHub Actions `63` passed / `0` failed / `0` skipped.

### 3.2 `quant-tree-turnover-infra` Audit Gate (`./scripts/security-audit.sh --strict`)
- **Exit Code**: `0` (**PASS**)
- **Git secret hygiene**: No tracked `.env` (other than `.env.example`), key/tfvars/tfstate files, or hardcoded secret patterns.
- **Terraform format (`terraform fmt -check -recursive terraform`)**: **PASS**.
- **Terraform validate (`terraform init -backend=false` + `terraform validate`)**: `Success! The configuration is valid.`
- **Checkov (`checkov -d terraform --quiet`)**: `17` passed, `0` failed, `7` documented Always-Free KMS skips (`CKV_OCI_3`, `CKV_OCI_9`).
- **Trivy config (`trivy config . --exit-code 1`)**: `0` misconfigurations.

### 3.3 Ephemeral Dashboard Smoke Check (`127.0.0.1:8088`)
Started `.venv/bin/qtt dashboard --host 127.0.0.1 --port 8088` ephemerally and verified before clean shutdown:
- `GET /health/live` -> `200` `{"status":"ok"}`
- `GET /health/ready` -> `200` `{"status":"ready","db":"ok"}`
- `GET /` -> `200` with `x-content-type-options: nosniff`, `x-frame-options: DENY`, `referrer-policy`, `permissions-policy`, `content-security-policy`
- `GET /api/v1/summary`, `/api/v1/model`, `/api/v1/backtest`, `/api/v1/equity?limit=50`, `/api/v1/opportunities`, `/api/v1/trades?limit=20`, `/api/v1/decisions?limit=10` -> all `200` returning live persisted training/backtest/simulation records (`50` equity points, `18` latest opportunities, `20` trades, `10` decisions).
