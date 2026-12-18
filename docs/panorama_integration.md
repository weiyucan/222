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

## HTTP 与共享协议

请求头、任务状态、限额与地址统一见 [HTTP 合同](api_contract.md)。三维接入从[双人联调手册](TEAM_INTEGRATION.md)开始。新环境使用[安装说明](panorama_setup.md)，上面的阶段启动脚本仅用于已准备历史依赖的机器。

## Stage 7C 只读联调

读取 [项目样例](project_stage7c.example.json) 和 [数据协议](project_schema.md)。`GET /api/projects/{id}` 提供清单，`GET /api/projects/{id}/results` 和 `GET /api/jobs/{job_id}` 提供任务。旧清单可按 jobs 查询，已有任务可从本地结果和真实蒙版只读补算证据，服务不改写旧文件。

```python
from pathlib import Path
from version2.experiments.stage7.integration import project_summary, project_views

manifest = Path(project_dir) / "manifest.json"
display = project_summary(manifest)
originals = project_views(manifest, "reconstruction")
```

三维侧只消费明确分到 reconstruction 组、原图目录和哈希都通过检查的 original_rgb。未分组时返回空序列。独立运行 SfM 并估计内参、外参、尺度。全景参数只服务于展示，无法提供相机平移或尺度真值。禁止递归扫描全景输出、AI 展示图或蒙版作为 3DGS 训练输入。

任务状态、展示复核、几何证据、实拍覆盖、AI 面积分别读取。validation.state 为 unverified 时仅浏览，not_applicable 表示无注册成图。scope 为 hugin_camera_edges 时只有逐边证据，pre_render_pto 表示前序工程与最终 OpenCV 成图参数不同。logged 和 passing 各含边数、分量大小、孤立点和桥边数量。没有项目级签发规则。零通过边只提示复核。Stage 7C 的跨分量追加验证为独立离线实验，不写回原任务。

## Stage 7D.1 · 在线补充验证

公开入口 `generate_panorama(..., config={"adaptive_validation": True, "validation_pair_budget": 12, "validation_time_budget_seconds": 30})`。这些是默认值。关闭开关仅保留原基础验证。预算应为非负整数图对数和非负有限秒数。零图对不计算足迹。时间从补充验证入口开始计，不含拼接和序列化。原生匹配调用采取检查点式取消，单次调用可略超预算。外部投影命令还受剩余秒数限制。任务级取消和任务级超时保持原机制。

只处理最终 Hugin 球面任务。每批最多 3 对，优先记录孤立帧、跨记录分量、跨通过分量、桥边替代路径。补充点始终与已拟合相机分离，评估结果不反馈姿态、选型、渲染和补全。详见[字段字典](api_contract.md)。HD 复用依赖原有项目、输入字节、预览 PTO 和清单核验，并额外检查有序的图像 ID、相机参数、控制点、特征尺寸、配置、基础日志和证据文件指纹。若不匹配则只保留基础记录。要求受信的本地项目目录，不接收用户指定的预览文件。
