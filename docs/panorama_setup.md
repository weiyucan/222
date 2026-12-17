# 全景 MVP 本机运行说明

从仓库根目录执行以下 PowerShell 命令。需要 Python 3.11 或更新版本，建议使用独立环境。Stage 7B 评测使用 Python 3.13.7、OpenCV 5.0.0、NumPy 2.5.1、Pillow 12.3.0、SciPy 1.18.0、ONNX Runtime 1.32.0 和 PyTorch 2.13.0 CPU。以下基础安装命令用于本地启动，历史评测的环境与原始日志保存在本地输出目录。

```powershell
python -m venv .venv
$panoramaPython = (Resolve-Path '.venv/Scripts/python.exe').Path
& $panoramaPython -m pip install -r 'AI-Panorama-Lab/AI-Panorama-Lab/requirements.txt' Pillow SciPy psutil
& $panoramaPython -B -X utf8 'AI-Panorama-Lab/AI-Panorama-Lab/app.py' --host 127.0.0.1 --port 18772
```

浏览器打开 [本机项目页](http://127.0.0.1:18772/spaces)。上传同一场景下有交叠的照片，先选自动模式和 2K 预览。上传数据和计算结果保存于各自项目目录。`PANORAMA_PROJECTS` 可指定另一个本地项目根目录。已有的 `version2/panorama_engine/start.ps1` 用于复用阶段实验环境，需要先在本机准备脚本中的相对依赖目录。

| 组件 | 准备和配置 |
| --- | --- |
| Hugin | 安装 Windows 版。保持标准安装位置，或设置 `HUGIN_BIN` 指向有 `pto_gen`、`cpfind`、`cpclean`、`autooptimiser`、`pano_modify`、`pano_trafo`、`nona`、`enblend`、`hugin_executor` 的目录。CLI 也支持 `--hugin-bin`。 |
| LightGlue | 可选。安装 PyTorch CPU 与 LightGlue，准备 ALIKED 和 LightGlue 权重。使用已有源码目录时将其加到 `PYTHONPATH`，并以 `TORCH_HOME` 指定缓存位置。 |
| LaMa | 可选。在同一环境安装 `onnxruntime`。将本地兼容 ONNX 文件放在 `models/lama/lama_fp32.onnx`，网页可通过 `LAMA_WEIGHTS` 指定路径。CLI 用 `--ai-repair --lama-weights <文件路径>` 开启。 |
| 测试 | Python 单元测试使用 `unittest`。查看器测试需要 Node.js。真实网页测试需要 Python Playwright 与本机 Edge，依赖和测试项目由运行者准备。 |

已有素材的单组 CLI 测试可使用以下命令，替换输入目录并为每次运行指定一个新输出目录。

```powershell
& $panoramaPython -B -X utf8 -m version2.panorama_engine '<输入目录>' 'outputs/my-preview' --mode auto --resolution 2048
& $panoramaPython -B -X utf8 -m unittest discover -s version2/tests
node version2/tests/test_panorama360_viewer.cjs
```

`version2/experiments/stage7b/compare.py` 提供单组分进程计时。 `version2/experiments/stage7b/reproduce.ps1` 是本机已有输入、Stage 6/7 依赖和中间产物时的项目内对照入口。历史数据、外部盲测照片、人工参考图、模型权重和输出归档需在本地另行准备。统计口径参见 [Stage 7B 评测](stage7b_evaluation.md)，三维联调参见 [集成协议](panorama_integration.md)。

## Stage 7C.1 分层验收

只读原件无需安装上述依赖。创建项目和上传可按[三维快速上手](QUICKSTART_3D.md)使用精简环境。先检查端口未占用，每个项目根只启动一个服务。真实拼接请另行准备 Hugin，基础导入测试不要求权重。

Web 子项目的旧 pytest 用例直接调用 cv2.imread / imwrite。在 Windows 上请使用纯英文仓库和测试临时路径，中文目录下可能无法生成或读取测试文件。下面从仓库根目录运行，使用独立的新临时目录，pytest 会清空指定的 basetemp，不要指向已有目录。

```powershell
$web = 'AI-Panorama-Lab/AI-Panorama-Lab'
& $panoramaPython -m pip install -r "$web/requirements-dev.txt" qrcode
Push-Location $web
try {
    $scratch = Join-Path $PWD ("web_outputs/pytest-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force web_outputs | Out-Null
    & $panoramaPython -m pytest -o addopts= -q -ra tests "--basetemp=$scratch"
} finally { Pop-Location }
```

Stage 7C 的 [reproduce.ps1](../version2/experiments/stage7c/reproduce.ps1) 依赖原 Stage 7B bench、输入和缓存、历史阶段环境、Hugin 以及可选 Playwright 和 Edge。其 replay 重建逐边证据，bridge 在固定姿态下验证跨分量图对，report 汇总，browser 只挂载历史副本。未随仓库提供归档，也不要求队友运行。独立测试 `python -m unittest version2.tests.test_stage7c` 覆盖图、极区缺口、快照和旧版兼容。
