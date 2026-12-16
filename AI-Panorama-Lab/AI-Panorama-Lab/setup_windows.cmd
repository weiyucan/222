@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=py"
set "PYTHON_ARGS=-3.13"
set "CHECK_PY=import sys, sysconfig; sys.exit(not (sys.version_info[:2] == (3, 13) and sysconfig.get_platform() == 'win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED')))"

%PYTHON_EXE% %PYTHON_ARGS% -c "%CHECK_PY%" >nul 2>&1
if errorlevel 1 (
    set "PYTHON_EXE=python"
    set "PYTHON_ARGS="
)
%PYTHON_EXE% %PYTHON_ARGS% -c "%CHECK_PY%" >nul 2>&1
if errorlevel 1 (
    echo Install standard 64-bit Python 3.13 for Windows and enable "Add python.exe to PATH".
    echo https://www.python.org/downloads/windows/
    goto :failed
)

if not exist ".venv\Scripts\python.exe" (
    %PYTHON_EXE% %PYTHON_ARGS% -m venv .venv
    if errorlevel 1 goto :failed
)
".venv\Scripts\python.exe" -c "%CHECK_PY%"
if errorlevel 1 (
    echo The .venv in this folder needs standard 64-bit Python 3.13.
    goto :failed
)
".venv\Scripts\python.exe" -m pip --isolated --disable-pip-version-check --no-cache-dir install --no-index --find-links=wheelhouse -r requirements-experiment.windows-py313.txt -r requirements-web-lan.txt
if errorlevel 1 goto :failed
".venv\Scripts\python.exe" -m pip --disable-pip-version-check check
if errorlevel 1 goto :failed

echo Setup complete. Run start_web.cmd, then open http://127.0.0.1:8765/
if /I not "%~1"=="--no-pause" pause
exit /b 0

:failed
echo Setup did not complete.
if /I not "%~1"=="--no-pause" pause
exit /b 1
