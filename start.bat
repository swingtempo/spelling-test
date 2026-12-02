@echo off
REM Spelling Bee Studio launcher (Windows).
REM Takes a fresh checkout from zero to a running, verified app:
REM   venv -> deps -> models -> config.json -> self-check -> run.
REM Idempotent: safe to re-run.
setlocal

cd /d %~dp0

where python >nul 2>&1 || (
  echo [error] Python not found. Install Python 3.10+ first.
  pause & exit /b 1
)

if not exist venv\Scripts\python.exe (
    echo [setup] Creating virtualenv...
    python -m venv venv || goto :err
)

set PY=venv\Scripts\python.exe

echo [setup] Installing dependencies (safe to re-run)...
%PY% -m pip install -q --upgrade pip || goto :err
%PY% -m pip install -q -r requirements.txt || goto :err

echo [setup] Ensuring model files are present...
%PY% download_models.py || goto :err

echo [setup] Ensuring self-signed certificate is present (idempotent)...
%PY% make_cert.py || goto :err

echo [setup] Building whisper.cpp (optional Vulkan/CUDA GPU backend, best-effort)...
set WCPP=third_party\whisper.cpp
where cmake >nul 2>&1
if %errorlevel% neq 0 goto :skipwcpp
where cl >nul 2>&1
if %errorlevel% neq 0 (
    where g++ >nul 2>&1
    if %errorlevel% neq 0 goto :skipwcpp
)
if not exist %WCPP%\.git git clone --depth 1 https://github.com/ggerganov/whisper.cpp %WCPP% >nul 2>&1
cmake -S %WCPP% -B %WCPP%\build -DGGML_VULKAN=1 -DCMAKE_BUILD_TYPE=Release >nul 2>&1
cmake --build %WCPP%\build --config Release -j >nul 2>&1
if not exist models\whisper_cpp mkdir models\whisper_cpp
%WCPP%\models\download-ggml-model.cmd medium.en >nul 2>&1
if exist %WCPP%\models\ggml-medium.en.bin copy /y %WCPP%\models\ggml-medium.en.bin models\whisper_cpp\ >nul 2>&1
if exist %WCPP%\build\bin\whisper-cli.exe (
    copy /y %WCPP%\build\bin\whisper-cli.exe models\whisper_cpp\ >nul 2>&1
    echo        whisper.cpp ready -^> models\whisper_cpp\
) else (
    echo        whisper.cpp build incomplete; the app will use faster-whisper (CPU).
)
goto :afterwcpp
:skipwcpp
echo        cmake/compiler not all present - skipping whisper.cpp (app uses faster-whisper CPU).
:afterwcpp

if not exist config.json (
    echo [setup] Creating config.json from config.example.json
    copy config.example.json config.json >nul
    echo        -^> TTS (Kokoro) and STT (Whisper) are ready out of the box.
    echo        -^> To add the LLM, edit config.json or use the in-app Settings panel.
)

echo.
echo [check] Verifying the stack...
%PY% check.py

echo.
echo [run] Starting Spelling Bee Studio
echo       -^> the server picks HTTPS automatically (self-signed; one 'not private'
echo       -^> warning in the browser, then the mic works for remote users too)
%PY% server.py
goto :eof

:err
echo.
echo [error] Setup failed. See the messages above.
pause
exit /b 1
