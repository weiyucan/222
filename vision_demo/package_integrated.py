"""Copy only display resources. Do not include live jobs, upload folders or other backups."""
import argparse
import json
from pathlib import Path
from shutil import copy2,copytree
from scenes import catalogue,digest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DATA=ROOT/"outputs/demo_release"
MODELS=ROOT/"outputs/visionspace_3d"

def package(dest):
    scenes,_,issues=catalogue(MODELS)
    if not scenes or issues:
        raise ValueError(issues or "Missing 3D resources")
    dest.mkdir(parents=True,exist_ok=False)
    for name in ("serve.py","scenes.py"):
        copy2(HERE/name,dest)
    copy2(DATA/"demo_manifest.json",dest)
    copytree(ROOT/"AI-Panorama-Lab/AI-Panorama-Lab/static/demo",dest/"ui")
    copytree(DATA/"assets",dest/"assets")
    copytree(MODELS,dest/"space3d")
    (dest/"Start-Backup.cmd").write_text(
        '@echo off\nsetlocal\ncd /d "%~dp0"\nwhere python.exe >nul 2>nul\n'
        'if errorlevel 1 (\n py -3 -I -S -X utf8 -B -u serve.py --port 8786 %*\n'
        ') else (\n python.exe -I -S -X utf8 -B -u serve.py --port 8786 %*\n)\n'
        'if errorlevel 1 pause\n',encoding="ascii")
    (dest/"README.txt").write_text("VisionSpace 本地只读版。复制整个目录，双击 Start-Backup.cmd。"
        "需要 Python 3.10+ 和支持 WebGL 2 的浏览器。没有计算和上传功能。"
        "如三维加载失败，请查看 space3d/scenes 下的真实静态截图。",encoding="utf-8-sig")
    hashes={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob("*") if p.is_file()}
    (dest/"checksums.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    print(dest,len(hashes),"files")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    package(parser.parse_args().destination)
