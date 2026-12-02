#!/usr/bin/env bash
# Restart Spelling Bee Studio the intended way (HTTPS via server.py, which
# auto-generates a self-signed cert so the microphone works).
set -e
cd "$(dirname "$0")"

PY="./venv/bin/python"
[ -f "$PY" ] || PY="./venv/Scripts/python"
[ -f "$PY" ] || PY="python3"

# Stop anything already listening on the port.
PORT="${PORT:-8000}"
echo "Stopping existing server on port $PORT (if any)..."
# Kill by the port's owning python process (best-effort across Windows/Linux).
if command -v tasklist >/dev/null 2>&1; then
  for pid in $(tasklist 2>/dev/null | grep -iE "python" | awk '{print $2}'); do
    taskkill //F //PID "$pid" >/dev/null 2>&1 || true
  done
else
  for pid in $(fuser "${PORT}/tcp" 2>/dev/null); do kill -9 "$pid" 2>/dev/null || true; done
fi
sleep 3

echo "Starting server.py (HTTPS on https://localhost:${PORT}) ..."
export PYTHONUNBUFFERED=1   # nohup > log: keep the [warmup] lines live
nohup "$PY" server.py > server.log 2>&1 &
disown 2>/dev/null || true
PID=$!
echo "started pid $PID (log: server.log)"

# Wait for it to be ready.
for i in $(seq 1 30); do
  if curl -sk -o /dev/null "https://localhost:${PORT}/api/health" 2>/dev/null; then
    echo "ready after ~$((i*2))s"
    break
  fi
  sleep 2
done
curl -sk "https://localhost:${PORT}/api/health" 2>/dev/null && echo
