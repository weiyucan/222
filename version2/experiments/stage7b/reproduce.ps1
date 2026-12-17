param([string]$Output="",[int]$Port=8785,[switch]$SkipEdge)
$ErrorActionPreference="Stop"
Set-Location (Resolve-Path "$PSScriptRoot/../../..")
if (!$Output) { $Output="outputs/stage7b/replay-$(Get-Date -Format yyyyMMdd-HHmmss)" }
if (Test-Path -LiteralPath $Output) { throw "Choose a fresh output directory" }
$dir=(New-Item -ItemType Directory -Path $Output).FullName
$py=(Resolve-Path outputs/stage7/deps/venv/Scripts/python.exe).Path
$env:PYTHONPATH="$(Resolve-Path outputs/stage6/deps/lightglue-src);$(Resolve-Path outputs/stage6/deps/venv/Lib/site-packages)"
$env:TORCH_HOME=(Resolve-Path outputs/stage6b/deps/torch).Path
$env:OMP_NUM_THREADS="4"
$src="outputs/stage4/supplemented/input"
function Invoke-Stage7BCommand {
    & $py -B -X utf8 -u @args
    if ($LASTEXITCODE -ne 0) { throw "Failed: $args" }
}
function Invoke-PanoramaExperiment {
    Invoke-Stage7BCommand -m version2.experiments.stage7b.compare @args
}
foreach ($arm in 'B','C','D','E') {
    $folder=if ($arm -eq 'E') { 'E2' } else { $arm }
    Invoke-PanoramaExperiment $src "$dir/$folder" $arm
}
foreach ($set in 'raw1','raw14') {
    Invoke-PanoramaExperiment "version2/$set" "$dir/sets/$set" auto --width 2048
}
foreach ($set in 'raw5','raw6') {
    Invoke-PanoramaExperiment "version2/$set" "$dir/sets/$($set)_level" auto --width 2048 --fast
}
Invoke-PanoramaExperiment "$src/horizontal" "$dir/sets/ring2" auto --width 2048
Invoke-PanoramaExperiment $src "$dir/sets/quick39" auto --width 2048 --fast
Invoke-Stage7BCommand -m version2.experiments.stage7b.variants version2/raw1 AI-Panorama-Lab/AI-Panorama-Lab/images/Clock/sol1.jpg $dir
Invoke-Stage7BCommand -m version2.experiments.stage7b.evaluate $dir
Invoke-Stage7BCommand -m unittest discover -s version2/tests
node version2/tests/test_panorama360_viewer.cjs
if ($LASTEXITCODE) { throw "Viewer regression failed" }
if (!$SkipEdge) {
    $env:PANORAMA_PROJECTS="$dir/projects"
    $base="http://127.0.0.1:$Port"
    $server=Start-Process -FilePath $py -WindowStyle Hidden -PassThru -ArgumentList @("-B","-X","utf8","-u","AI-Panorama-Lab/AI-Panorama-Lab/app.py","--host","127.0.0.1","--port",$Port) -RedirectStandardError "$dir/server.log"
    Start-Sleep -Seconds 3
    if ($server.HasExited) { throw "Choose a free loopback port" }
    Invoke-Stage7BCommand version2/tests/stage7b_edge.py $base "$dir/browser"
    Invoke-Stage7BCommand version2/tests/stage7b_retry.py $base $dir
    Write-Output "Spaces: $base/spaces"
}
Write-Output $dir
