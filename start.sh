#!/usr/bin/env bash
# Spelling Bee Studio launcher (macOS / Linux).
#
# A single command takes a fresh checkout from zero to a running, verified app:
#   1. creates the virtualenv
#   2. installs dependencies
#   3. downloads the TTS + STT model files
#   4. creates config.json from the template (if missing)
#   5. runs a self-check (TTS + STT required, LLM optional)
#   6. starts the server
#
# It is idempotent — safe to re-run on an already-set-up box.
set -euo pipefail
cd "$(dirname "$0")"

# kokoro-onnx supports Python 3.10-3.13, so prefer an explicit interpreter
# (on some systems `python3` is 3.14+, which breaks the install).
PYTHON_BIN=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    PYTHON_BIN=$(command -v "$cand")
    break
  fi
done
[ -n "$PYTHON_BIN" ] || { echo "[error] no python3 interpreter found. Install Python 3.10+ first."; exit 1; }
echo "[setup] Using interpreter: $PYTHON_BIN ($($PYTHON_BIN --version))"

# 1. virtualenv -----------------------------------------------------------
if [ ! -f venv/bin/python ]; then
  echo "[setup] Creating virtualenv..."
  "$PYTHON_BIN" -m venv venv
fi
PY=venv/bin/python

# 2. dependencies --------------------------------------------------------
echo "[setup] Installing dependencies (safe to re-run)..."
"$PY" -m pip install -q --upgrade pip
"$PY" -m pip install -q -r requirements.txt

# 3. model files ---------------------------------------------------------
echo "[setup] Ensuring model files are present..."
"$PY" download_models.py

# 3b. self-signed cert (enables the mic over HTTPS for remote users) ----
echo "[setup] Ensuring self-signed certificate is present (idempotent)..."
"$PY" make_cert.py

# 3c. whisper.cpp (optional GPU backend) ------------------------------------
#     Builds the whisper.cpp CLI with Vulkan (AMD/Intel) and downloads the
#     ggml model into models/whisper_cpp/. Used by STT provider 'whisper_cpp'.
#     BEST-EFFORT: on any failure we skip it and the app falls back to the
#     built-in faster-whisper on CPU, so startup never breaks.
echo "[setup] Building whisper.cpp (optional Vulkan/CUDA GPU backend)..."
WCPP=third_party/whisper.cpp
if command -v cmake >/dev/null 2>&1 && command -v git >/dev/null 2>&1 \
   && command -v g++ >/dev/null 2>&1 || command -v clang++ >/dev/null 2>&1; then
  if [ ! -d "$WCPP/.git" ]; then
    git clone --depth 1 https://github.com/ggerganov/whisper.cpp "$WCPP" 2>/dev/null || true
  fi
  # Vulkan works on AMD/Intel (and NVIDIA). Add -DGGML_CUDA=1 for an NVIDIA box.
  # The Vulkan backend needs SPIRV-Headers (+ glslc): if the distro package is
  # missing, build it into a local prefix and point CMake at it (no sudo needed).
  SPIRV_PREFIX="$PWD/third_party/spirv-prefix"
  if ! find "$SPIRV_PREFIX" -name "SPIRV-HeadersConfig.cmake" >/dev/null 2>&1; then
    [ -d third_party/SPIRV-Headers/.git ] || git clone --depth 1 https://github.com/KhronosGroup/SPIRV-Headers third_party/SPIRV-Headers 2>/dev/null || true
    cmake -S third_party/SPIRV-Headers -B third_party/spirv-build -DCMAKE_INSTALL_PREFIX="$SPIRV_PREFIX" >/dev/null 2>&1 || true
    cmake --install third_party/spirv-build >/dev/null 2>&1 || true
  fi
  cmake -S "$WCPP" -B "$WCPP/build" -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$SPIRV_PREFIX" >/dev/null 2>&1 || true
  cmake --build "$WCPP/build" -j"$(nproc 2>/dev/null || echo 4)" >/dev/null 2>&1 || true
  mkdir -p models/whisper_cpp
  bash "$WCPP/models/download-ggml-model.sh" medium.en >/dev/null 2>&1 \
    || python3 "$WCPP/models/download-ggml-model.py" medium.en >/dev/null 2>&1 || true
  [ -f "$WCPP/models/ggml-medium.en.bin" ] && cp -f "$WCPP/models/ggml-medium.en.bin" models/whisper_cpp/ 2>/dev/null || true
  if [ -f "$WCPP/build/bin/whisper-cli" ]; then
    cp -f "$WCPP/build/bin/whisper-cli" models/whisper_cpp/ 2>/dev/null
    echo "        whisper.cpp ready -> models/whisper_cpp/ (Vulkan)"
  else
    echo "        whisper.cpp build incomplete; the app will use faster-whisper (CPU)."
  fi
  # In-process bridge (preferred STT path: the model stays loaded, no per-request
  # process spawn). Built next to the whisper/ggml libs with RUNPATH=$ORIGIN.
  if [ -f native/whisper_bridge.c ] && [ -f "$WCPP/build/bin/libwhisper.so" ]; then
    g++ -O2 -shared -fPIC -I "$WCPP/include" -I "$WCPP/ggml/include" \
        native/whisper_bridge.c -o "$WCPP/build/bin/whisper_bridge.so" \
        -L "$WCPP/build/bin" -lwhisper -Wl,-rpath,'$ORIGIN' 2>/dev/null \
      && echo "        whisper bridge ready (in-process whisper.cpp)" \
      || echo "        bridge build failed; the app will use the whisper.cpp CLI"
  fi
else
  echo "        cmake/git/compiler not all present - skipping whisper.cpp (app uses faster-whisper CPU)."
fi

# 4. configuration -------------------------------------------------------
if [ ! -f config.json ]; then
  echo "[setup] Creating config.json from config.example.json"
  cp config.example.json config.json
  echo "        -> TTS (Kokoro) and STT (Whisper) are ready out of the box."
  echo "        -> To add the LLM, edit config.json OR use the in-app"
  echo "           Settings panel (gear icon). It is optional."
fi

# 5. self-check ----------------------------------------------------------
echo
echo "[check] Verifying the stack..."
set +e
"$PY" check.py
rc=$?
set -e
if [ "$rc" -ne 0 ]; then
  echo "[warn] The self-check reported a problem (see above)."
  echo "       TTS/STT are required; the LLM is optional. Re-run this script after fixing."
fi

# 6. run -----------------------------------------------------------------
echo
echo "[run] Starting Spelling Bee Studio"
echo "     -> the server picks https://localhost:8000 automatically (self-signed;"
echo "     -> browsers show a one-time 'not private' warning, then the mic works)"
"$PY" server.py
