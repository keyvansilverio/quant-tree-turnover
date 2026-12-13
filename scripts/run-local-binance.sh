#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

BIN_DIR="${REPO_ROOT}/dashboard-go/bin"
DASH_BIN="${BIN_DIR}/qtt-dashboard-local"
mkdir -p "${BIN_DIR}" "${REPO_ROOT}/data" "${REPO_ROOT}/logs" "${REPO_ROOT}/artifacts"

if ! command -v go >/dev/null 2>&1; then
  echo "ERROR: 'go' is required to run the local Go dashboard." >&2
  exit 1
fi

echo "==> Building local Go dashboard binary..."
(cd "${REPO_ROOT}/dashboard-go" && go build -o "${DASH_BIN}" ./cmd/server)

export APP_ENV="development"
export ENABLE_API_DOCS="true"
export QTT_DB_PATH="${REPO_ROOT}/data/qtt_binance.db"
export QTT_DASHBOARD_HOST="127.0.0.1"
export QTT_DASHBOARD_PORT="${QTT_DASHBOARD_PORT:-8000}"
export TRUSTED_HOSTS="127.0.0.1,localhost"

"${DASH_BIN}" >/tmp/qtt-go-dashboard.log 2>&1 &
DASH_PID=$!

cleanup() {
  if kill -0 "${DASH_PID}" >/dev/null 2>&1; then
    kill "${DASH_PID}" >/dev/null 2>&1 || true
    wait "${DASH_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "==> Go Dashboard running at http://127.0.0.1:${QTT_DASHBOARD_PORT} (db=${QTT_DB_PATH})"
"${REPO_ROOT}/.venv/bin/qtt" binance "$@"
