param([int]$Port = 8783, [switch]$NoBrowser, [switch]$ReadOnly, [switch]$CheckStartup)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "3"
$env:TORCH_HOME = Join-Path $PSScriptRoot "outputs/stage6b/deps/torch"
$python = Join-Path $PSScriptRoot "outputs/stage7/deps/venv/Scripts/python.exe"
if (!(Test-Path -LiteralPath $python)) { $python = (Get-Command python.exe).Source }
$serverArgs = @("-B", "-u", "vision_demo/serve.py", "--port", $Port)
if ($NoBrowser) { $serverArgs += "--no-browser" }
if ($ReadOnly) { $serverArgs += "--readonly" }
if ($CheckStartup) { $serverArgs += "--check-startup" }
& $python @serverArgs
exit $LASTEXITCODE
