#!/usr/bin/env bash
# Stop the Spelling Bee Studio server (the thing restart.sh started).
# Usage: ./kill.sh            (defaults to port 8000)
#        PORT=9000 ./kill.sh
set -e
cd "$(dirname "$0")"

PORT="${PORT:-8000}"

if command -v tasklist >/dev/null 2>&1; then
  # Windows: kill whatever python owns the port.
  for pid in $(tasklist 2>/dev/null | grep -iE "python" | awk '{print $2}'); do
    taskkill //F //PID "$pid" >/dev/null 2>&1 || true
  done
else
  # Linux/macOS: kill by the port's owning process.
  PIDS=$(fuser "${PORT}/tcp" 2>/dev/null || true)
  if [ -z "$PIDS" ]; then
    echo "nothing is listening on port $PORT - already stopped."
    exit 0
  fi
  echo "killing pid(s) $PIDS on port $PORT ..."
  for pid in $PIDS; do kill -9 "$pid" 2>/dev/null || true; done
fi

# Confirm.
sleep 2
if command -v fuser >/dev/null 2>&1 && fuser "${PORT}/tcp" >/dev/null 2>&1; then
  echo "WARNING: something is still on port $PORT:"
  fuser "${PORT}/tcp" 2>/dev/null
  exit 1
fi
echo "stopped."
