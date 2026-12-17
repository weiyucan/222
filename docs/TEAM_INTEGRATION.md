# 双人联调手册 · Stage 7C.1

首次运行按[三维快速上手](QUICKSTART_3D.md)操作。字段以[项目协议](project_schema.md)、[HTTP 合同](api_contract.md)和[相机约定](camera_convention.md)为准。

## 职责、所有权与生命周期

全景侧维护上传服务、共享清单、分组、拼接引擎、质量证据和展示。三维侧只读指定原件，独立负责相机估计、SfM、尺度、3DGS 与渲染。深度算法与三维结果回写 API 均为 **planned**。

1. [app.py](../AI-Panorama-Lab/AI-Panorama-Lab/app.py) 的 PanoramaHandler 处理本机请求。[space_projects.py](../AI-Panorama-Lab/AI-Panorama-Lab/space_projects.py) 的 dispatch / route 分发，create() 生成项目和 v1 清单。项目没有全局完成状态。
2. upload(folder, data, body, headers) 以原始请求体 SHA-256 小写十六进制为 image_id。文件名、分组和转正不参与摘要。相同项目内再次上传校验已有原件并合并 X-Group，返回原记录并带 duplicate。跨项目不共享文件。remove 解除整条记录和全部分组关联，保留文件与历史任务。
3. 服务保存清单后即可调用 project_views。panorama、reconstruction、depth 可以交叠。没有分组授权的原件不外推用途。不得将展示图重新上传成原件，来源需由采集人员确认。
4. POST panorama 创建 job_id，work 仅复制通过校验的 panorama 原件。2048 预览先发布，4096 可复用同任务预览。record_panorama 保存最近成功发布的快照。失败时读取任务错误，别把以前的快照当作本次成功结果。
5. 三维侧将运行清单和产物写到自己的目录。结果结构 **proposed**，建议至少记录 project_id、输入 image_id 列表、位姿变换方向、尺度和算法版本。尚无自动登记或渲染路由。depth 同样独立。示例不会更新 reconstruction.status。

```text
PANORAMA_PROJECTS/                    默认 outputs/stage7a/projects/
  _jobs/<job_id>.json                服务维护
  <project_id>/
    manifest.json                    服务唯一写入者
    images/<image_id>.<ext>          原始字节，消费者只读
    thumbnails/                      仅供显示
    cache/  logs/                    全景服务私有
    panorama/<job_id>/
      input/                         新任务独立副本
      2048/  4096/                   result.json、images.json、拼接图、蒙版等
    reconstruction/<run_id>/         三维侧独占写入
    depth/<run_id>/                  预留
```

路径相对项目根解析。合作方在不同机器时应在受信渠道另行交付原件或重建项目。只读是接口约定与文件完整性检查，未设置操作系统 ACL。不得自行替换项目内的文件或链接。

## 已实现的 Python 接口

[version2/experiments/stage7/integration.py](../version2/experiments/stage7/integration.py) 仍是正式适配层，Stage 7C 增加 project_summary 和原件一致性检查。仅依赖 Python 3.11+ 标准库。

| 签名 | 输入与返回 |
|---|---|
| `OriginalView(project_id: str, image_id: str, path: Path, upright_size: tuple[int, int], exif_orientation: int)` | 冻结数据类。项目及文件标识、原件路径、转正宽高、原始 EXIF 方向。冻结实例不锁定磁盘文件 |
| `project_views(manifest: Path, group: str) -> tuple[OriginalView, ...]` | 传项目 manifest.json 和一个合法组名。按清单顺序返回绝对路径。无匹配返回 ()。检查来源、相对路径、文件及摘要，无需 jobs 或成图 |
| `project_summary(manifest: Path) -> dict` | 同一清单，返回 project_id、jobs、panorama 和 reconstruction。无快照为 None。强制展示资源 eligible_for_sfm=False |
| `original_views(manifest: Path) -> tuple[OriginalView, ...]` | 历史引擎 **images.json** 适配器，只筛 original_rgb 且 validity 为 candidate 或 stitched，沿用记录路径。没有项目分组授权与文件复验，不作为共享项目训练入口 |
| `RGBConsumer.run(self, views: Sequence[OriginalView], output_dir: Path) -> Path` | 仅为 Protocol，由接入方实现。输入为已校验的视图和独立目录，约定返回下游清单路径。仓库没有训练实现 |

```python
from pathlib import Path
from version2.experiments.stage7.integration import (
    OriginalView, RGBConsumer, project_summary, project_views, original_views,
)

def handoff(manifest: Path, consumer: RGBConsumer, run_dir: Path) -> Path:
    print(project_summary(manifest)["project_id"])
    views: tuple[OriginalView, ...] = project_views(manifest, "reconstruction")
    if not views:
        raise ValueError("No reconstruction originals")
    return consumer.run(views, run_dir)

# 仅在有旧版引擎输出时用于诊断
def inspect_old_job(job_dir: Path):
    return original_views(job_dir / "images.json")
```

直接运行的[消费者示例](../examples/reconstruction_consumer.py)中 `export(manifest: Path, output: Path) -> Path` 仅写 inputs.example.json，拒绝覆盖。全景入口 [engine.py](../version2/panorama_engine/engine.py) 的 `generate_panorama(input_dir, output_dir, mode="auto", resolution=2048, ai_repair=False, config=None)` 接受独立输入与新输出目录、请求模式、输出尺寸、补全开关和可选配置字典，返回含 status、files、issues 的结果字典。[调用示例](panorama_integration.md)。HTTP 参数和响应见[请求表](api_contract.md)。

## 相机、错误与并发

- 使用 EXIF 转正后的像素中心坐标。原件仍保留 EXIF，解码器已转正时勿重复旋转。下游建议右手相机 x 右、y 下、z 前，`Xc = R Xw + t`。默认尺度 unknown。无实测基准时仅报告 relative，metric 需记录基准和单位。PTO 和 render_camera 只描述展示，不能充当位姿、平移或尺度真值。
- 每个项目根只运行一个服务。进程内 RLock 保护清单更新，临时文件 replace 发布。同项目任务活跃时拒绝增删图片。读取一次清单得到一次视图，开始训练前再次核验并记录输入 ID。跨进程没有事务锁，消费者不可改项目顶层清单，各运行使用不同目录。
- 未知分组、版本、路径或哈希异常须停止消费，保留错误及 ID。缺文件应从可信原件恢复。空组先补传。HTTP 400 先看 error，404 核对根目录和 ID。进程重启后中断任务可重新提交，使用新 job_id。计算、视觉、几何和覆盖分开判断。
- 旧 v1 可缺 sha256、panorama、reconstruction、验证摘要。始终校验 image_id。历史任务按 jobs 查询，public_job 可从已有结果只读补算。缺失深度分组返回空元组。勿把旧任务 input 目录当原件库，旧快照可能为硬链接。

## Git 协作与联调验收

全景侧推 feat/panorama360。三维侧按[安全拉取流程](QUICKSTART_3D.md)建立自己的功能分支。共享字段先协商增量、保留旧清单测试，再分别提交和发起评审。合并由双方确认。不要提交项目、私照、模型、缓存和运行结果。

- [ ] 新目录零依赖自检成功。可核对 HTTP 项目 ID、清单和原始文件 SHA-256。
- [ ] 三维先读，后加 panorama 用途。重复上传只保留一个 ID，纯全景图片和派生图被排除，无 depth 返回空。
- [ ] 无成图及全景失败时仍能读取。非法路径或篡改被拒，旧 v1 可用。
- [ ] 仅在独立目录得到示例输入清单，原件未变，未声称完成重建。
- [ ] 双方确认 EXIF、尺度、变换方向及状态含义，运行 Python 与查看器回归后再评审。
