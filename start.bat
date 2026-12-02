@echo off
REM Spelling Bee Studio launcher (Windows)
REM Creates the venv on first run, installs deps + models, then starts the app.
setlocal

cd /d %~dp0

if not exist venv\Scripts\python.exe (
    echo [setup] Creating virtualenv...
    python -m venv venv || goto :err
)

set PY=venv\Scripts\python.exe

echo [setup] Installing dependencies...
%PY% -m pip install -q --upgrade pip || goto :err
%PY% -m pip install -q -r requirements.txt || goto :err

echo [setup] Ensuring model files are present...
%PY% download_models.py || goto :err

echo.
echo [run] Starting Spelling Bee Studio on http://localhost:8000
%PY% server.py
goto :eof

:err
echo.
echo [error] Setup failed. See the messages above.
pause
exit /b 1
