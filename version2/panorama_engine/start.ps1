param([int]$Port=8771)
$ErrorActionPreference="Stop"
Set-Location (Resolve-Path "$PSScriptRoot/../..")
$env:PYTHONPATH="$(Resolve-Path outputs/stage6/deps/lightglue-src);$(Resolve-Path outputs/stage6/deps/venv/Lib/site-packages)"
$env:TORCH_HOME=(Resolve-Path outputs/stage6b/deps/torch).Path
& outputs/stage7/deps/venv/Scripts/python.exe -B -X utf8 -u AI-Panorama-Lab/AI-Panorama-Lab/app.py --host 127.0.0.1 --port $Port
