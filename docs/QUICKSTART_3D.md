# 三维接入第一步 · 读取原始 RGB

只验证读取时需要 **Python 3.11+ 标准库**。不需要 GPU、Hugin、PyTorch、LaMa、LightGlue 或历史项目。以下命令均在 Windows PowerShell 执行。

## 1. 选择一种获取方式

首次克隆并建立自己的分支。

```powershell
git clone --branch feat/panorama360 https://github.com/weiyucan/222.git 222-3d
Set-Location 222-3d
git switch -c feat/reconstruction-integration
```

已有仓库时，在原仓库根目录先查看状态和 origin。确认指向 weiyucan/222 后创建独立工作树，原分支、暂存区和未提交修改保留原处。若分支或目录已存在，请使用新的名称。已有三维提交请在自己的分支审查差异后再集成。

```powershell
git status --short --branch
git remote get-url origin
git fetch origin
git worktree add -b feat/reconstruction-integration ../222-3d origin/feat/panorama360
Set-Location ../222-3d
```

## 2. 先执行零依赖自检

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m unittest -v version2.tests.test_reconstruction_consumer
```

预期显示 `Ran 5 tests` 和 `OK`，以及一条 `Example only: 1 verified original(s)`。测试将 Clock 下两张原片复制到系统临时目录，检查多分组、无 depth、旧 v1、篡改、非法路径、展示隔离、空组和示例结构，结束后清理副本。已有项目可直接跳到第 4 步的导出命令。`docs/project_stage7c.example.json` 只有占位 ID，不能当真实项目使用。

## 3. 创建项目并上传原件

在终端 A 安装项目服务依赖并启动。此处只安装 OpenCV、NumPy 和 Pillow。可选拼接、模型、浏览器测试依赖见[全景安装](panorama_setup.md)。

```powershell
if (Get-NetTCPConnection -State Listen -LocalPort 18772 -ErrorAction SilentlyContinue) { throw "Port 18772 is in use" }
$env:PANORAMA_PROJECTS = $null
.\.venv\Scripts\python.exe -m pip install -r AI-Panorama-Lab/AI-Panorama-Lab/requirements.txt Pillow
.\.venv\Scripts\python.exe AI-Panorama-Lab/AI-Panorama-Lab/app.py --host 127.0.0.1 --port 18772
```

终端 B 也切到新仓库根目录。以下示例创建一个新项目，先上传三维原图，再复用到全景组并测试重复上传。没有提交拼接任务。要改用相机原片，请同步调整文件和 X-Name。

```powershell
$ErrorActionPreference = 'Stop'
$base = 'http://127.0.0.1:18772/api/projects'
$headers = @{'X-Panorama'='1'}
$project = Invoke-RestMethod -Method Post -Uri $base -Headers $headers -Body '{}' -ContentType 'application/json'
$id = $project.project_id
$photo = (Resolve-Path 'AI-Panorama-Lab/AI-Panorama-Lab/images/Clock/sol1.jpg').Path
foreach ($group in 'reconstruction','panorama','reconstruction') {
    $headers['X-Group'] = $group
    $headers['X-Name'] = 'sol1.jpg'
    Invoke-RestMethod -Method Post -Uri "$base/$id/images" -Headers $headers -InFile $photo -ContentType 'application/octet-stream' |
        Select-Object image_id,groups,duplicate
}
$manifest = (Resolve-Path "outputs/stage7a/projects/$id/manifest.json").Path
(Get-Content -Raw -Encoding UTF8 $manifest | ConvertFrom-Json).images
$out = Join-Path (Split-Path $manifest) 'reconstruction/demo01'
.\.venv\Scripts\python.exe examples/reconstruction_consumer.py --manifest $manifest --output $out
Get-Content -Raw -Encoding UTF8 "$out/inputs.example.json"
```

预期只有一条图片记录，后两次响应 `duplicate=True`。示例输出 `inputs.example.json` 包含同一个 64 位 image_id、绝对路径、尺寸 [1300,867] 和 EXIF 方向 1。该文件仅为输入索引，不含三维结果。可打开 `http://127.0.0.1:18772/spaces?project=项目ID` 查看全景组。终端 A 按 Ctrl+C 停止。

## 4. 在自己的代码中读取

设 `$manifest` 为项目 manifest.json 的实际路径。服务使用自定义 PANORAMA_PROJECTS 时从对应项目目录选择。跨机器需安全复制清单及同级 images 目录并保留相对结构，或在本机重新上传。Git 不携带用户项目，HTTP 也没有原件下载接口。

```powershell
@'
from pathlib import Path
import sys
from version2.experiments.stage7.integration import project_views
for view in project_views(Path(sys.argv[1]), "reconstruction"):
    print(view.image_id, view.path, view.upright_size, view.exif_orientation)
'@ | .\.venv\Scripts\python.exe - $manifest

$out = Join-Path (Split-Path $manifest) 'reconstruction/demo02'
.\.venv\Scripts\python.exe examples/reconstruction_consumer.py --manifest $manifest --output $out
```

将来把自己的相机解和模型保存到 `reconstruction/<独立运行ID>/` 或项目外独立目录，记录原件 ID、尺度和变换方向。不要改共享清单。输出索引使用本机绝对路径，搬迁后重新导出。另见[联调验收](TEAM_INTEGRATION.md)。

| 问题 | 处理 |
|---|---|
| 找不到 version2、hashlib.file_digest 或 cv2/PIL | 回仓库根目录，检查解释器版本。只有运行 Web 才需第 3 步安装 |
| 连接失败、400 或 404 | 核对服务窗口、端口、磁盘、项目根、请求头、文件大小及任务忙碌状态。修改端口时两端同步 |
| No reconstruction originals | 页面只上传 panorama。对同一项目用 reconstruction 头重传原始字节 |
| Missing、changed、非项目原件 | 暂停消费，检查 images 和可信备份。不要手改哈希或拿成图替换 |
| File exists | 更换输出目录，示例拒绝覆盖。空组和校验失败也返回非零退出码 |

进一步验证真实 HTTP 去重和全景失败隔离可在安装[全景基础依赖](panorama_setup.md)后运行 `python -m unittest -v version2.tests.test_project_upload`，请使用相同虚拟环境的解释器。
