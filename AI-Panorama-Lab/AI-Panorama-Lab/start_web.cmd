@echo off
setlocal
cd /d "%~dp0"
set "PANORAMA_PORT=8765"
if not "%~1"=="" set "PANORAMA_PORT=%~1"
if not exist ".venv\Scripts\python.exe" (
  echo The local .venv is missing. See README_WEB.md.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -u app.py "%PANORAMA_PORT%"
if errorlevel 1 pause
