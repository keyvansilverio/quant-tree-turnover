#!/usr/bin/env bash
set -euo pipefail

STRICT=0
for arg in "$@"; do
  case "$arg" in
    --strict) STRICT=1 ;;
    -h|--help)
      echo "Usage: $0 [--strict]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VENV_BIN="${ROOT_DIR}/.venv/bin"
resolve_bin() {
  local name="$1"
  if [[ -x "${VENV_BIN}/${name}" ]]; then
    echo "${VENV_BIN}/${name}"
  elif command -v "$name" >/dev/null 2>&1; then
    command -v "$name"
  else
    echo ""
  fi
}

echo "[1/7] Checking git tracked files for secret hygiene..."
TRACKED_FILES="$(git ls-files)"
if echo "$TRACKED_FILES" | grep -E '(^|/)\.env($|\.)' | grep -vE '\.env\.example$' >/dev/null 2>&1; then
  echo "ERROR: Environment secret file tracked in git!" >&2
  exit 1
fi
if echo "$TRACKED_FILES" | grep -E '\.(pem|key|p12|pfx|tfvars|tfstate|db|sqlite|sqlite3)$' >/dev/null 2>&1; then
  echo "ERROR: Sensitive key/state/db file tracked in git!" >&2
  exit 1
fi

SECRET_REGEX='(-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})'
while IFS= read -r file; do
  [[ -f "$file" ]] || continue
  [[ "$file" == "scripts/security-audit.sh" ]] && continue
  if grep -En "$SECRET_REGEX" "$file" >/dev/null 2>&1; then
    echo "ERROR: Potential hardcoded secret detected in tracked file: $file" >&2
    exit 1
  fi
done <<< "$TRACKED_FILES"
echo "  OK: No tracked secret files or secret patterns found."

RUFF_BIN="$(resolve_bin ruff)"
BANDIT_BIN="$(resolve_bin bandit)"
PIP_AUDIT_BIN="$(resolve_bin pip-audit)"
PYTEST_BIN="$(resolve_bin pytest)"
TRIVY_BIN="$(command -v trivy || true)"

require_or_skip() {
  local tool_name="$1"
  local bin_path="$2"
  if [[ -z "$bin_path" ]]; then
    if [[ "$STRICT" -eq 1 ]]; then
      echo "ERROR: Required tool '$tool_name' not found in --strict mode." >&2
      exit 1
    fi
    echo "WARN: '$tool_name' not found, skipping."
    return 1
  fi
  return 0
}

echo "[2/7] Running ruff lint..."
if require_or_skip "ruff" "$RUFF_BIN"; then
  "$RUFF_BIN" check src tests
fi

echo "[3/7] Running bandit SAST (-ll)..."
if require_or_skip "bandit" "$BANDIT_BIN"; then
  "$BANDIT_BIN" -r src -ll
fi

echo "[4/7] Running pip-audit..."
if require_or_skip "pip-audit" "$PIP_AUDIT_BIN"; then
  "$PIP_AUDIT_BIN" --skip-editable
fi

echo "[5/7] Running pytest suite..."
if require_or_skip "pytest" "$PYTEST_BIN"; then
  "$PYTEST_BIN" -v
fi

echo "[6/7] Running trivy filesystem scan (secrets & misconfig)..."
if require_or_skip "trivy" "$TRIVY_BIN"; then
  if [[ "$STRICT" -eq 1 ]]; then
    "$TRIVY_BIN" fs --scanners misconfig,secret --skip-dirs .venv --skip-dirs .git --exit-code 1 .
  else
    "$TRIVY_BIN" fs --scanners misconfig,secret --severity HIGH,CRITICAL --skip-dirs .venv --skip-dirs .git --exit-code 1 .
  fi
fi

CHECKOV_BIN="$(command -v checkov || true)"
echo "[7/7] Running checkov (Dockerfile & GitHub Actions)..."
if require_or_skip "checkov" "$CHECKOV_BIN"; then
  "$CHECKOV_BIN" -d . --framework dockerfile github_actions --quiet
fi

echo "PASS: quant-tree-turnover security audit completed cleanly."
