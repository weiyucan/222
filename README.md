# 基于普通 RGB 相机与多视觉算法融合的低成本空间数字化系统

用普通相机拍摄一次，为全景浏览和独立三维重建保留同一批可追溯的原件。当前交付为 **Stage 7C.1**，协作入口是 [三维快速上手](docs/QUICKSTART_3D.md) 和 [双人联调手册](docs/TEAM_INTEGRATION.md)。

| 进度 | 能力与责任 |
|---|---|
| 已实现 · 全景侧 | 本机项目、按内容去重与多用途分组、普通拼接、水平环拍、球面 ERP、自动选型、2K/4K 任务、遮罩、质量证据与 WebGL 浏览 |
| 实验性 · 全景侧 | Hugin 多候选比较、LightGlue 弱匹配重试、LaMa 极区补全、Stage 7C 固定姿态跨分量验证。效果依赖数据和外部组件 |
| 已实现 · 共享边界 | Python 按组校验和读取原件，示例输出输入清单。读取与拼接是否完成无关 |
| planned · 三维侧 | 队友独立负责 SfM 位姿、重建、3DGS 训练和渲染。深度仅预留分组和目录，尚无统一训练、尺度恢复或结果发布服务 |

```mermaid
flowchart LR
    A[相机原始 RGB] --> B[本机项目 API]
    B --> C[manifest.json 和 images]
    C -->|panorama| D[任务副本]
    D --> E[OpenCV 与 Hugin]
    E --> F[实拍拼接和有效蒙版]
    F --> G[WebGL 浏览]
    F --> H[可选 AI 补全]
    H --> G
    C -->|reconstruction| I[project_views 校验]
    I --> J[示例输入清单]
    J -.-> K[计划中的 SfM 与 3DGS]
    C -.->|depth| L[深度预留]
```

## 快速开始

在仓库根目录用 Windows PowerShell 和 Python 3.11+ 执行。第一条测试只用标准库和已跟踪的两张样片。启动项目服务还需 NumPy、OpenCV、Pillow，项目盘至少有 3 GiB 空间。

```powershell
python -m unittest -v version2.tests.test_reconstruction_consumer
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r AI-Panorama-Lab/AI-Panorama-Lab/requirements.txt Pillow
.\.venv\Scripts\python.exe AI-Panorama-Lab/AI-Panorama-Lab/app.py --host 127.0.0.1 --port 18772
```

打开 [项目页](http://127.0.0.1:18772/spaces)。页面默认上传到 panorama。要读三维原图，按[上传示例](docs/QUICKSTART_3D.md)指定 reconstruction。不要将服务暴露到公网。

运行全景引擎前按[安装说明](docs/panorama_setup.md)准备 SciPy 和 Hugin CLI 等依赖。以下示例假定 `photos` 仅含原件，输出目录尚未使用。

```python
from pathlib import Path
from version2.panorama_engine import generate_panorama

result = generate_panorama(Path("photos"), Path("outputs/preview01"),
                           mode="auto", resolution=2048, ai_repair=False)
print(result["status"], result["issues"])
```

## 代码与文档

| 路径 | 用途 |
|---|---|
| [version2/panorama_engine](version2/panorama_engine) | 公开引擎、候选、投影和验证证据 |
| [version2/experiments](version2/experiments) | stage7 管线与原件接口，stage7b 基线，stage7c 离线验证 |
| [AI-Panorama-Lab/AI-Panorama-Lab](AI-Panorama-Lab/AI-Panorama-Lab) | app.py、space_projects.py、static、Web 测试及子项目说明 |
| [examples](examples/reconstruction_consumer.py) · [version2/tests](version2/tests) | 消费者、自检、全景回归和查看器测试 |
| version1、version2/source_code | 历史实现，保留供参考 |
| [项目协议](docs/project_schema.md) · [HTTP 接口](docs/api_contract.md) · [相机与尺度](docs/camera_convention.md) | 字段、请求和坐标的规范来源 |
| [全景集成](docs/panorama_integration.md) · [示例 JSON](docs/project_stage7c.example.json) · [Stage 7B 评测](docs/stage7b_evaluation.md) | 调用、示例与历史评测口径 |

## 限制和授权

弱重叠、近景视差、重复纹理和缺层会影响自动模式与几何。可能回退到局部图。任务完成并不代表几何验收通过。AI 只供展示，全景旋转无法给出三维平移或绝对尺度。哈希验证文件一致性，原始拍摄来源由上传者保证。

Web 子项目附 [MIT 许可及版权声明](AI-Panorama-Lab/AI-Panorama-Lab/LICENSE)。根目录未另行声明全库许可证。NumPy、SciPy、Pillow、OpenCV、Hugin、LightGlue、PyTorch、LaMa、ONNX Runtime 及模型、样片各自遵循其发布方许可。分发前分别核实来源、署名、再分发和商用条件。本次交付不附模型权重或私有实验数据。
