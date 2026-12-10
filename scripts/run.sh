#!/usr/bin/env bash
set -euo pipefail

HOST="${HARNESS_HOST:-0.0.0.0}"
PORT="${HARNESS_PORT:-8000}"
# Use absolute paths for SSL certificates to avoid issues with CWD
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
SSL_KEY="${HARNESS_SSL_KEY:-$PROJECT_ROOT/key.pem}"
SSL_CERT="${HARNESS_SSL_CERT:-$PROJECT_ROOT/cert.pem}"

# Check if SSL files exist before adding them to gunicorn command
SSL_ARGS=""
if [[ -f "$SSL_KEY" && -f "$SSL_CERT" ]]; then
  SSL_ARGS="--keyfile $SSL_KEY --certfile $SSL_CERT"
fi

export PYTHONUNBUFFERED=1

exec python -m gunicorn \
  -w 4 \
  -k uvicorn.workers.UvicornWorker \
  --bind "$HOST:$PORT" \
  --log-level warning \
  $SSL_ARGS \
  local_ai_harness.app:app > harness.log 2>&1

