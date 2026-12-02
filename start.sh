#!/usr/bin/env bash
# Spelling Bee Studio launcher (macOS / Linux).
# Creates the venv on first run, installs deps + models, then starts the app.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f venv/bin/python ]; then
  echo "[setup] Creating virtualenv..."
  python3 -m venv venv
fi

PY=venv/bin/python

echo "[setup] Installing dependencies..."
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt

echo "[setup] Ensuring model files are present..."
"$PY" download_models.py

echo
echo "[run] Starting Spelling Bee Studio on http://localhost:8000"
"$PY" server.py
