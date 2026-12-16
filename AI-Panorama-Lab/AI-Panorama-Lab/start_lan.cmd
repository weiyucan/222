@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo The local .venv is missing. See README_LAN.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u app.py --host 0.0.0.0 %*
if errorlevel 1 pause
