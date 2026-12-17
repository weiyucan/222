# 全景引擎与本地网页

## Stage 7B

参数、轮询与错误处理参见 [HTTP 合同](api_contract.md)，图像和相机参数见 [坐标约定](camera_convention.md)。同一项目目录只启动一个写入服务。Stage 7B 验收目录可在 PowerShell 中设置 `$env:PANORAMA_PROJECTS=(Resolve-Path outputs/stage7b/projects).Path` 后用下方启动脚本并指定 `-Port 8772`。

Python 入口默认 strategy=adaptive。至少 6 张且非强制普通模式时，从本次输入生成 Hugin 控制点，比较原生图、空间均衡补边图或水平图。按注册比例、留出误差、通过比例、水平环与方位跨度排序。未通过独立验证的结果仅供诊断。strategy=classic 可复查旧流程。full_search=False 与 exposure=False 可减少 CPU 搜索和曝光求解成本，可能丢掉弱重叠照片。

使用同次任务的预览生成高清图时，传入 config={"reuse_preview": preview_dir}。输入目录、原件字节、项目、请求模式和相机快照必须一致。使用新的输出目录，保留预览目录及其 EXIF 转正文件。只允许可信程序选择本地复用目录，HTTP 不接受外部 PTO 或路径。高清阶段重用显示参数不会改变几何验收结论。跨任务仅复用特征缓存。

从仓库根目录运行以下命令。启动脚本复用项目的 Stage 6 CPU 模型缓存和 Stage 7 隔离环境。普通 CLI 使用带 Pillow、NumPy、OpenCV、SciPy 的 Python 3.11+。Hugin CLI 需要在 PATH、HUGIN_BIN 或 Windows 标准安装位置。

```powershell
powershell -ExecutionPolicy Bypass -File version2/panorama_engine/start.ps1
python -B -X utf8 -m version2.panorama_engine version2/raw1 outputs/my-run --resolution 2048 --mode auto
```

打开 http://127.0.0.1:8771/spaces 。使用新输出目录，输入目录只放原片。AI 需 ONNX Runtime CPU 及 --ai-repair --lama-weights models/lama/lama_fp32.onnx 。LightGlue 依赖本地模型及 Python 包，缺失时保留传统匹配并记录警告。

```python
from version2.panorama_engine import generate_panorama
result = generate_panorama(input_dir, output_dir, mode="auto", resolution=2048,
                           ai_repair=False, config={"lightglue_limit": 2})
```

可配置 hugin_bin、feature_cache、feature_side、neighbors、lama_weights、cpu_threads、progress(stage)、checkpoint()。local_mesh 尚无通用自动实现，开启时明确报错。自动选择按匹配连通分量、方位空隙和俯仰跨度估计。水平模式检查相邻和闭环，证据不足退回局部。普通图优先 OpenCV，长边为上限。Hugin 为每组有重叠的输入单独估计相机、生成 PTO 并做留出检查。球面使用完整 2:1 ERP。自动模式无法保证选择正确，尤其是重复纹理、近景视差和缺层。保留 4 px 工作尺度对照，局部通过不代表全局几何通过。仅在极区覆盖条件满足时运行 LaMa。

## HTTP 协议

所有 POST 需 X-Panorama: 1，非空请求体，使用同源请求。每个任务只读取 panorama 分组。项目最多 80 张、9 亿像素，每张最多 24 MiB、3600 万像素，磁盘至少剩余 3 GiB。单工作线程，最多四个活动或排队任务。取消在阶段、图对或外部命令的检查点生效，正在执行的原生运算不会被强杀。

| 方法与路径 | 传输 |
|---|---|
| POST /api/projects | 空 JSON 对象，返回 project_id |
| POST /api/projects/{id}/images | 每次一张原始二进制，X-Name 为 URL 编码名称，X-Group 指定用途 |
| GET /api/projects/{id} | 清单和缩略图相对地址 |
| POST /api/projects/{id}/remove | JSON 含 image_id |
| POST /api/projects/{id}/panorama | JSON 含 mode、resolution、ai_repair，返回 job_id |
| GET /api/jobs/{id} | 阶段、进度、参与与排除 ID、实拍覆盖、AI 面积、几何和展示状态、耗时、下载地址 |
| POST /api/jobs/{id}/cancel | 空 JSON 对象。重试创建新任务 |
| GET /api/projects/{id}/results | 所有任务记录 |
| GET /panorama360?job={id} | 柱面和球面动态查看器，普通图在空间页缩放 |

completed 表示计算完成，partial 表示子集、缺口或降级。先读取 status，再检查 geometry_status、visual_status、warnings。几何尚未全局重验时保持 rejected。进度为阶段估算。资源字段为输出字节与可选的工作进程内存采样，不包含子进程峰值。

共享数据见 project_schema.md。使用 version2.experiments.stage7.integration 的 project_views 和 RGBConsumer 为深度及重建工具提供独立适配入口。调用方自行提供实现，向项目对应子目录写结果。三维代码保持独立。
