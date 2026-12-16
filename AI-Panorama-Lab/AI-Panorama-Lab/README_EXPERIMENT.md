# 全景拼接正式实验使用说明

正式入口为 `scripts.run_all_experiments`。在当前仓库和 `.venv` 中运行。每组照片放在独立平级目录，支持 2–6 张 JPG、JPEG、PNG。将模板复制为该数据集自己的 CSV，并按原始拍摄顺序填写。几何标注可以在实验后另存并独立复评。[照片元数据模板](data/metadata/photo_manifest_template.csv) · [照片说明](docs/photo_capture_guide.md)

## 检查照片并运行

```powershell
$photos = 'data/raw/我的场景'
$manifest = 'data/metadata/我的场景.csv'
.\.venv\Scripts\python.exe -X utf8 -m scripts.check_photos --input-dir $photos --metadata $manifest --report 'results/我的场景检查.json'
.\.venv\Scripts\python.exe -X utf8 -m scripts.run_all_experiments --input-dir $photos --metadata $manifest --source self_captured --all --seed 13 --max-side 800 --out 'results/我的场景实验'
```

对每个新实验指定一个新的输出目录。工具按 EXIF 方向生成工作 PNG，并用字节方式进行 OpenCV 读写。输入照片和 CSV 保持原样。当前验证覆盖 Windows 中文及空格目录、文件名和元数据路径。

| 选项 | 用法 |
| --- | --- |
| `--all` | 四种评分分别搭配平面、柱面，共八组。保留完整核心结果与补充结果。 |
| `--core` | `original/improved × planar/cylindrical` 共四组。 |
| `--scoring`、`--projection` | 显式列表做笛卡尔组合，例如 `--scoring original overlap_grid --projection planar cylindrical`。省略列表默认 `original + auto`。 |
| `--seed`、`--no-shuffle` | 改变文件名稳定排序后用于乱序的种子，或保留文件名序。上游 FLANN/RANSAC 固定种子 0。 |
| `--max-side` | 整组等比例缩小的最长边上限，默认 800。对照组共享同一个限制。 |
| `--details` / `--no-details` | 默认保留关键点、连线、内点及有效掩膜。紧凑模式保留指标、日志、几何和全景。 |
| `--metadata`、`--truth` | 元数据 CSV 可选。提供独立标注 JSON 才会评估连接几何正确率。 |
| `--source` | 标记 `repository_example`、`synthetic` 或 `self_captured`。 |

先看 `summary.json` 和 `comparison.csv`，再查 `candidate_edges.csv` 和每组的 `runs/<配置>/run.json`、`run.log`。参见 [评价方法](docs/experiment_protocol.md) 和 [证据索引](docs/report_evidence_map.md)。命令返回 0 表示至少一组写出全景，返回 2 表示无输出或无法启动，评估单组时读取逐组状态。不成功的配置保留在表和对照图里。

## 复评和局部放大

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.evaluate_results --run-dir 'results/我的场景实验' --truth 'data/metadata/独立对应点.json' --out 'results/我的场景几何复评.json'
.\.venv\Scripts\python.exe -X utf8 -m scripts.generate_figures --run-dir 'results/我的场景实验' --zoom-spec 'data/metadata/局部区域.json' --out 'results/我的场景局部对照.png'
```

真实实拍标注与区域 JSON 格式见 [正式对照协议](docs/experiment_protocol.md)。转发包从源项目工作区快照生成，正式实验工具使用文件哈希记录当前代码。[版本清单](release_manifest.json) · [冻结依赖](requirements-experiment.windows-py313.txt)
