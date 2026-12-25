@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto failed
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Open http://127.0.0.1:8000 after startup. Press Ctrl+C to stop.
.venv\Scripts\python.exe -m uvicorn fraudpulse.service:app --no-access-log
if errorlevel 1 goto failed
exit /b
:failed
echo Check Python 3.12, your network connection and the error above.
pause
exit /b 1
