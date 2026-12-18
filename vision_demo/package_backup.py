"""Build the local read-only release without importing the panorama engine."""
from pathlib import Path
from shutil import copy2, copytree
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "outputs/demo_release"
DEST = DATA / "backup"


def package():
    DEST.mkdir(exist_ok=True)
    copytree(DATA / "assets", DEST / "assets", dirs_exist_ok=True)
    copytree(ROOT / "AI-Panorama-Lab/AI-Panorama-Lab/static/demo", DEST / "ui", dirs_exist_ok=True)
    copy2(HERE / "serve.py", DEST)
    for source in [DATA / "demo_manifest.json", DATA / "asset_inventory.json", *DATA.glob("*.csv")]:
        copy2(source, DEST)
    (DEST / "Start-Backup.cmd").write_text(
        '@echo off\nsetlocal\ncd /d "%~dp0"\nset "PYTHONUTF8=1"\n'
        'where python.exe >nul 2>nul\nif errorlevel 1 (\n'
        '  py -3 -I -S -X utf8 -B -u serve.py --port 8784 %*\n'
        ') else (\n  python.exe -I -S -X utf8 -B -u serve.py --port 8784 %*\n)\n'
        'if errorlevel 1 pause\n', encoding="ascii")
    for file in (DATA / "screens/desktop").glob("*"):
        if file.suffix in {".png", ".jpg"}:
            (DEST / "screens").mkdir(exist_ok=True)
            copy2(file, DEST / "screens")
    for name in ["VisionSpace.webm", "DEMO_GUIDE.md", "metrics.json"]:
        if (DATA / name).is_file():
            copy2(DATA / name, DEST)
    (DEST / "clock_evidence").mkdir(exist_ok=True)
    copy2(DATA / "clock_evidence/metrics.json", DEST / "clock_evidence")
    (DEST / "README.txt").write_text(
        "VisionSpace 离线备用版\n双击 Start-Backup.cmd。需要 Windows、Python 3.10+ 和本机浏览器。\n"
        "默认地址 http://127.0.0.1:8784/demo ，端口冲突时使用控制台地址。按 Ctrl+C 停止。\n"
        "本目录可独立复制。仅提供案例浏览与算法实验室。没有 Python 时用 Edge 打开 VisionSpace.webm，"
        "或直接打开 screens 中的截图和 assets 中的原图。\n", encoding="utf-8-sig")
    files = {p.relative_to(DEST).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in DEST.rglob("*") if p.is_file() and p.name not in {"server.log","backup_url.txt","checksums.json"}}
    (DEST / "checksums.json").write_text(json.dumps(files,indent=2),encoding="utf8")
    print(len(files), "files", DEST)


if __name__ == "__main__":
    package()
