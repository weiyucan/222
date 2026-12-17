param([switch]$SkipEdge)
$ErrorActionPreference = "Stop"
Push-Location (Resolve-Path "$PSScriptRoot/../../..")
$oldPath = $env:PYTHONPATH
$oldTorch = $env:TORCH_HOME
try {
    $py = (Resolve-Path outputs/stage7/deps/venv/Scripts/python.exe).Path
    $env:PYTHONPATH = "$(Resolve-Path outputs/stage6/deps/lightglue-src);$(Resolve-Path outputs/stage6/deps/venv/Lib/site-packages)"
    $env:TORCH_HOME = (Resolve-Path outputs/stage6b/deps/torch).Path
    $bench = (Resolve-Path outputs/stage7b/bench).Path
    $out = (New-Item -ItemType Directory -Path "outputs/stage7c/replay-$(Get-Date -Format yyyyMMdd-HHmmss)").FullName
    function Invoke-Stage7CAudit {
        & $py -B -X utf8 -u @args
        if ($LASTEXITCODE -ne 0) { throw "Failed to run $args" }
    }
    if (Test-Path Stage7C/audit_graph.py) {
        Invoke-Stage7CAudit Stage7C/audit_graph.py $bench "$out/graph_check.csv"
    }
    Invoke-Stage7CAudit -m version2.experiments.stage7c.replay $bench "$out/replay"
    Invoke-Stage7CAudit -m version2.experiments.stage7c.bridge $bench "$out/replay" "$out/ab"
    Invoke-Stage7CAudit -m version2.experiments.stage7c.report $bench $out "$out/final"
    if (!$SkipEdge) {
        Invoke-Stage7CAudit -m version2.experiments.stage7c.browser $bench "$out/browser"
    }
    Write-Output $out
} finally {
    $env:PYTHONPATH = $oldPath
    $env:TORCH_HOME = $oldTorch
    Pop-Location
}
