# AI Panorama Lab 本地 Web 使用说明

首次使用先双击 `setup_windows.cmd`。请先安装标准 Windows x64 Python 3.13。安装脚本使用包内的 wheel，无需联网下载依赖。

同一 Wi‑Fi 的手机可使用 [局域网扫码启动方式](README_LAN.md)。

在 Windows 中双击 `start_web.cmd`，保持窗口打开，然后访问 [http://127.0.0.1:8765/](http://127.0.0.1:8765/)。也可在 PowerShell 输入 `./start_web.cmd 8768` 指定端口。脚本复用现有 `.venv`，服务在本机回环地址启动。

打开网页，上传 2–6 张照片或选择仓库示例，在「拼接流程」中选择以下方式。相邻照片建议重叠 30%–50%。原文件由当前本地服务接收。

| 拼接流程 | 操作 |
| --- | --- |
| 特征匹配与自动排序 | 选择连边评分与平面、柱面或自动投影。点击「对比实验」可并排查看原始内点数与综合置信度方法。 |
| OpenCV 全景与接缝优化 | 选择标准拼接或队友开发的局部接缝优化。点击「对比标准与局部接缝」可对照两种球面拼接结果。 |
| 跨流程对比 | 选择一组评分、投影和一种 OpenCV 拼接方法。两项运行共用同一批照片、输入顺序及最长边上限。 |

全景可放大和下载。特征匹配流程还提供匹配图、RANSAC 内点和恢复顺序。OpenCV 全景与接缝流程由本地 Python 服务提供。跨流程对比涉及投影、配准和融合等多项变化，单独评价接缝时请选同一 OpenCV 流程的两种方法。局部接缝规则作用于球面画布的下方 48%，适合用有明显近景视差的图组检验。[队友提供的拼接脚本](image_stitching.py)

集成时适配了 Windows 中文路径，使用 GraphCut 返回的接缝掩膜，并把相机参数与 OpenCV 保留的图片索引对应。网页任务要求提交的全部照片参与，避免把部分照片的结果显示为整组成功。每次 OpenCV 网页运行独立设置相同的随机种子。球面输出在分配全景画布前检查尺寸，原有独立运行命令仍可用。

```powershell
.\.venv\Scripts\python.exe -X utf8 image_stitching.py --input images/Clock/sol1.jpg images/Clock/sag1.jpg --method local-seam --output results/local-seam.jpg
```

## HTTP 接口

| 请求 | 用法 |
| --- | --- |
| `GET /api/health` | 返回 `ok`、服务状态和活动任务数。 |
| `GET /api/examples` | 返回原项目示例列表和示例图 URL。 |
| `POST /api/stitch` | `multipart/form-data`。文件字段 `images` 可重复。示例使用 `mode=example` 和 `example=clock` 等 ID。 |
| `GET /generated/<jobId>/...` | 从提交任务的浏览器下载图片，或在 API 客户端携带同一次响应设置的 Cookie。 |

| multipart 字段 | 值 |
| --- | --- |
| `images` | 2–6 个静态图片文件。JPEG、PNG、WebP、BMP，或安装了 `pillow-heif` 后可以解码的 HEIF。 |
| `workflow` | `matching`（缺省）或 `opencv`。 |
| `opencv_method` | `baseline` 或 `local-seam`（缺省）。用于 OpenCV 或跨流程请求。 |
| `scoring` | `original`、`improved`、`overlap_grid`、`spatial_entropy`。API 缺省 `original`，普通网页显式发送 `improved`。 |
| `projection` | `auto`、`planar`、`cylindrical`。缺省 `auto`。 |
| `compare` | `1` 对比当前流程内的两种方法，`workflows` 对比请求中指定的两套流程，`0` 运行一次。 |

单独请求 OpenCV 流程时省略 `scoring` 和 `projection`。返回的 `workflow` 和 `method` 标记实际运行方法，成功时 `actualProjection` 为 `spherical`。两套方法在对比响应中各自记录成功、失败、耗时和 JPG 地址。

例如在实验目录用 Windows curl 调用。

```powershell
curl.exe -sS -c cookies.txt -F "scoring=improved" -F "projection=auto" -F "images=@images/Clock/sol1.jpg" -F "images=@images/Clock/sag1.jpg" http://127.0.0.1:8765/api/stitch
```

读取 JSON 中 `files.panorama` 路径，用同一服务地址及 `curl.exe -b cookies.txt` 下载。Cookie 用来验证当前客户端的任务归属。

单次运行保持 `ok`、`jobId`、`source`、`metrics` 和 `files` 的原结构。新字段包括 `requestedProjection`、`resolvedProjection`、`actualProjection`、`fallbackCode`、`elapsedSeconds` 和 `status`。例如，两张照片的 `auto` 可直接解析为平面，`fallbackCode` 仍为空。显式柱面失败并成功回退时，`actualProjection` 为 `planar`，`status` 为 `fallback`。对比请求额外返回 `comparison: true` 和 `runs`，每项独立标记成功或失败。

客户端可发送 `Accept: application/x-ndjson` 获取真实阶段记录及末尾结果。流已开始时以末尾事件的 `ok` 为准。普通 JSON 失败返回 `ok: false`、`code`、`error` 和适用的 `details`。请求体缺失或长度不有效返回 400，超出字节上限返回 413，图像或配准失败通常为 422，已有任务时为 503，计算超时为 504。

## 本地资源与任务隔离

每次任务使用独立 UUID 目录。服务不按上传文件名建文件，也不以客户端声称的 MIME 或扩展名判断格式。Pillow 按支持的实际格式读取头，检查像素上限后解码，应用 EXIF 旋转。上传原始副本在任务结束时清除。服务端按统一比例将整组图片缩到最长边不超过 2400 px，诊断图和工作图由该任务单独保存。

默认请求体上限为 40 MiB，整组解码像素不超过 8400 万，单张不超过 3600 万。画布另限 1800 万像素和最长边 12000 px。服务同时接纳一个拼接任务，计算进程使用一个 OpenCV 线程，120 秒到时终止进程。读取上传请求体有 30 秒总时限。

任务图片只可用对应任务的 HttpOnly Cookie 读取。直接复制图片 URL 到另一个浏览器会返回 404。工作图和结果默认保留 24 小时，服务运行时每 10 分钟清理，活动任务跳过。服务支持本机及局域网使用。

## 验证命令

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_upstream_windows pytest -ra --basetemp .venv/stage5b_final
node --check static/app.js
node --check tests/web_stage5b.cjs
```

在本地服务已启动时，使用 `node tests/web_stage5b.cjs` 复跑真实浏览器回归。脚本可通过 `PLAYWRIGHT_MODULE`、`PANORAMA_EDGE`、`PANORAMA_WEB_URL` 指定 Playwright、Edge 和测试 URL。图像来自仓库示例。

运行 `./start_web.cmd 8793`，再执行 `node tests/web_merged.cjs` 可复现双流程浏览器验收。浏览器测试需另备 Node.js、Playwright 和 Edge。[集成验证截图与样例](results/merged_web/)

| 实际上传 | 请求 | 实际投影 | 输出尺寸 |
| --- | --- | --- | ---: |
| 钟楼 2 张 | `original + planar` | 平面 | 1944 × 867 |
| 钟楼 2 张 | `original + cylindrical` | 柱面 | 1388 × 748 |
| 阳台 6 张乱序 | `improved + auto` | 柱面 | 3217 × 1522 |
| 阳台 6 张乱序 | `overlap_grid + auto` | 柱面 | 3217 × 1522 |
| 阳台 6 张乱序 | `spatial_entropy + auto` | 柱面 | 3217 × 1522 |

