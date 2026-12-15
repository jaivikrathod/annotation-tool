#!/usr/bin/env bash
#
# Start the backend and frontend together for local development.
#
#   ./start.sh              # backend on :8000, frontend on :5173
#   PORT=8010 ./start.sh    # use a different backend port
#   ./start.sh --backend    # backend only
#
# On first run it installs whatever is missing (Python venv, npm packages),
# so this one command works on a fresh clone.
#
# Both services bind to 127.0.0.1. Nothing is exposed to your network.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

BACKEND_PORT="${PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
VENV="${VENV:-$REPO_ROOT/.venv}"
MODE="${1:-all}"

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "→ First run: installing backend dependencies into $VENV …"
  make install-backend VENV="$VENV" setup
fi

# Fail early with a clear message rather than a confusing bind error later.
if command -v ss >/dev/null 2>&1 && ss -tln 2>/dev/null | grep -q ":${BACKEND_PORT} "; then
  echo "✗ Port ${BACKEND_PORT} is already in use."
  echo "  Start on another port:  PORT=8010 ./start.sh"
  exit 1
fi

PIDS=()
cleanup() {
  echo ""
  echo "Shutting down…"
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting backend on http://127.0.0.1:${BACKEND_PORT}"
(
  cd "$REPO_ROOT/backend"
  PYTHONPATH=. exec "$VENV/bin/python" -m uvicorn app.main:app \
    --host 127.0.0.1 --port "${BACKEND_PORT}"
) &
PIDS+=($!)

# Wait for the API to answer before starting the frontend.
for _ in $(seq 1 40); do
  if curl -sf "http://127.0.0.1:${BACKEND_PORT}/api/system/health" >/dev/null 2>&1; then
    echo "✓ Backend is ready"
    break
  fi
  sleep 0.5
done

if [[ "$MODE" == "--backend" ]]; then
  echo "Backend only. API docs: http://127.0.0.1:${BACKEND_PORT}/docs"
  wait
  exit 0
fi

if [[ ! -d "$REPO_ROOT/frontend/node_modules" ]]; then
  echo "→ First run: installing frontend dependencies…"
  (cd "$REPO_ROOT/frontend" && npm install)
fi

echo "Starting frontend on http://127.0.0.1:${FRONTEND_PORT}"
(
  cd "$REPO_ROOT/frontend"
  VITE_API_TARGET="http://127.0.0.1:${BACKEND_PORT}" \
    exec npm run dev -- --port "${FRONTEND_PORT}" --strictPort
) &
PIDS+=($!)

echo ""
echo "  Application:  http://127.0.0.1:${FRONTEND_PORT}"
echo "  API docs:     http://127.0.0.1:${BACKEND_PORT}/docs"
echo ""
echo "  Everything runs locally. Press Ctrl+C to stop."
echo ""

wait
