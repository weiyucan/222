param([string]$HuginBin="$env:ProgramFiles/Hugin/bin",[string]$Out="outputs/stage7-replay-$(Get-Date -Format yyyyMMdd-HHmmss)",[string]$Py="outputs/stage7/deps/venv/Scripts/python.exe")
$ErrorActionPreference="Stop"
Set-Location (Resolve-Path "$PSScriptRoot/../../..")
if(Test-Path $Out){throw "Choose a fresh destination"}
function Invoke-StageTool([string]$Tool,[string[]]$Params){
    & $Tool @Params
    if($LASTEXITCODE -ne 0){throw "$Tool failed"}
}
foreach($section in "baseline","chair_repair","final","comparison","inpainting","logs"){
    New-Item -ItemType Directory -Path "$Out/$section" -Force | Out-Null
}
foreach($name in "baseline","chair_masked"){
    $dir=if($name -eq "baseline"){"$Out/baseline"}else{"$Out/chair_repair"}
    $dest=if($name -eq "baseline"){"hugin_4096.png"}else{"hugin_masked_4096.png"}
    $pto="$dir/$($name)_4096.pto"
    New-Item -ItemType Directory -Path "$dir/remap" | Out-Null
    Invoke-StageTool "$HuginBin/pano_modify.exe" @("--projection=2","--fov=360x180","--canvas=4096x2048","--crop=0,4096,0,2048","--output-type=NORMAL","--ldr-file=PNG","--output=$pto","outputs/stage6c/$name.pto")
    Invoke-StageTool "$HuginBin/nona.exe" @("-m","TIFF_m","-o","$dir/remap/layer_",$pto)
    $layers=@(Get-ChildItem "$dir/remap/layer_*.tif" | Sort-Object Name | Select-Object -ExpandProperty FullName)
    Invoke-StageTool "$HuginBin/enblend.exe" (@("--wrap=horizontal","--fine-mask","--primary-seam-generator=nearest-feature-transform","-o","$dir/$dest")+$layers)
}
Invoke-StageTool $Py @("-B","-X","utf8","-m","version2.experiments.stage7.scene","--input","outputs/stage4/supplemented/input","--config","version2/experiments/stage7/raw14_scene.json","--output",$Out)
Invoke-StageTool $Py @("-B","-m","version2.experiments.stage7.inpaint","--input","outputs/stage6c/preview_2048.png","--output","$Out/inpainting/2k")
Invoke-StageTool $Py @("-B","-m","version2.experiments.stage7.inpaint","--input","$Out/final/panorama_original_4096.png","--output","$Out/inpainting/4k","--refine")
Invoke-StageTool $Py @("-B","-m","version2.experiments.stage7.deliver","--output",$Out)
Write-Output "$Out/final/panorama_repaired_4096.png"
