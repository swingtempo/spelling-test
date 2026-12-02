@echo off
REM Restart Spelling Bee Studio the intended way (HTTPS via server.py).
cd /d %~dp0

set PY=venv\Scripts\python
if not exist "%PY%" set PY=python
set PORT=8000

echo Stopping existing server (if any)...
for /f "tokens=2" %%a in ('tasklist ^| findstr /i "python.exe"') do taskkill /F /PID %%a >nul 2>&1
timeout /t 3 /nobreak >nul

echo Starting server.py (HTTPS on https://localhost:%PORT%) ...
start /min pythonw %PY% server.py
echo started (log: server.log)

REM Wait for it to be ready.
for /l %%i in (1,1,30) do (
  curl -sk -o nul https://localhost:%PORT%/api/health 2>nul
  if not errorlevel 1 (
    echo ready
    curl -sk https://localhost:%PORT%/api/health 2>nul
    echo.
    goto :eof
  )
  timeout /t 2 /nobreak >nul
)
echo could not confirm startup - check server.log
