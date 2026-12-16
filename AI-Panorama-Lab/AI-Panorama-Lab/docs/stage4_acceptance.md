# 阶段 4 验收报告

阶段 4 已通过。继续使用 `experiment/panorama-stitching` 分支和原虚拟环境。新增统一运行、预检、评价和绘图工具，保留四种评分和三个投影请求值。原始计数仍为默认，现有综合公式文件校验与阶段 2 一致。Git HEAD 是 `eb1f625f95873eca549c8684793f979dc9daf148`，本地工作区指纹为 `162d1ad53e1dd5f7099f1bc6ba9aa4898c6b60854f800e8af414bbc2b2ec0e1f`。上游提交与本地工作区指纹同时保存。阶段 4 新增代码、文档和验证由 AI 辅助完成。[版本冻结](stage4_algorithm_freeze.md) · [机器可读汇总](../results/stage4/stage4_summary.json)

## 端到端结果

| 验证数据 | 实际配置 | 写出全景 | 排序 | 几何 |
| --- | ---: | ---: | --- | --- |
| 仓库六张阳台图 | 8 | 4 | 八组横向排序均与标注一致，其中四组用预融合矩阵排序 | 留空，未标注独立几何真值 |
| 合成高重复纹理 30% 重叠，种子 7 | 8 | 8 | 2/8 完整排序正确 | 原始和重叠网格两投影均为 3/3，现有综合和空间熵均为 1/3 |
| 同一合成数据，核心紧凑复跑 | 4 | 4 | 四组与详细模式一致 | 四组评价与全景 SHA-256 均与详细模式一致 |

主验证共 16 种配置，写出 12 张全景。阳台四种平面配置在 `_canvas_from_points` 触发画布保护，逐项保留失败记录。四种柱面配置都输出 1604×757，全景有效区域率约 99.3%，无回退。合成图中八组均无回退，只有原始平面与重叠网格平面同时满足完整排序与 3/3 几何边正确。合成几何指标评价第一次配准，资源未用于学生自摄结论。[仓库逐组表](../results/stage4/example_validation/comparison.csv) · [合成逐组表](../results/stage4/synthetic_validation/comparison.csv) · [仓库四组对照](../results/stage4/figures/example_core.png) · [合成四组对照](../results/stage4/figures/synthetic_core.png) · [合成连接图](../results/stage4/figures/synthetic_tree_comparison.png)

两组真实运行均以种子 13 自动乱序，最长边上限 800，使用相同线程和内部配准种子。阳台和合成的实际拍摄编号输入分别为 `[4,1,5,2,6,3]` 和 `[4,1,2,3]`。检查过程证实照片文件名、目录名、CSV 路径及 Windows 工作区路径包含中文或空格，所有原文件哈希一致。[仓库预检](../results/stage4/example_validation/photo_check.json) · [合成预检](../results/stage4/synthetic_validation/photo_check.json) · [产物核验](../results/stage4/logs/artifacts-verified.log)

## 测试和修复

- 全量 **170 项通过**，包含原有 151 项和新增 19 项。新增测试覆盖数量限制、缺失路径、损坏图片、EXIF、空格和中文名称、低纹理、断连、RANSAC 失败、画布保护、柱面回退成功及回退后失败、写入失败、局部框、评价与预览开关。断连、柱面回退和写入失败均检查逐配置记录。故障注入记录标明了注入来源，回退测试不计入主验证的投影成功率。[完整测试](../results/stage4/logs/pytest-full.log) · [新增测试](../results/stage4/logs/pytest-stage4-initial.log) · [失败记录索引](../results/stage4/logs/failure_cases/index.json)
- 初次运行在外层日志命令的 PowerShell 管道把中文脚本参数转成 `?`。相同命令在按 UTF-8 传参后通过，正常使用说明采用 PowerShell 直接传递路径参数。保留初次拒绝的命令日志与状态。[首次启动诊断](../results/stage4/initial_launch_diagnostics/example-e2e.log) · [正式复跑](../results/stage4/logs/example-e2e.log)
- 旧 RANSAC 预览写入函数在强制 `imwrite=False` 时仍返回单应矩阵。修复后，同一匹配触发 `output_write_failed`。Ruff 代码与格式、Worker 语法均通过。浏览器端 Pyodide 未作本阶段端到端验证，正式复现使用本地命令行。[修复前后](../results/stage4/logs/ransac-write-before-after.log) · [Git diff](../results/stage4/logs/pipeline-git.diff) · [Ruff](../results/stage4/logs/ruff.log) · [Worker 语法](../results/stage4/logs/worker-syntax.log)

## 实际执行命令

完整参数及退出码保存在每个日志的开头和末尾。

| 工具 | 执行证据 |
| --- | --- |
| `scripts.check_photos` | [6 张照片独立检查](../results/stage4/logs/photo-check.log) |
| `scripts.run_all_experiments --all` | [示例](../results/stage4/logs/example-e2e.log) · [合成](../results/stage4/logs/synthetic-e2e.log) |
| `scripts.run_all_experiments --core --no-details` | [合成紧凑复跑](../results/stage4/logs/synthetic-core-compact.log) |
| `scripts.evaluate_results` 和 `scripts.generate_figures --zoom-spec` | [合成复评](../results/stage4/logs/reevaluation.log) · [局部图命令](../results/stage4/logs/example-zoom.log) · [局部图](../results/stage4/figures/example_zoom.png) |

正式输入入口、固定配准条件和报告证据均准备就绪。后续导入自摄图时，由学生核对拍摄元数据、按需要独立标注重叠与对应点、标记对应局部区域、记录学生采纳和修改过的 AI 辅助内容。没有严格几何标注也可以运行，相关指标按缺失处理。课程报告现仅有提纲，实拍结果、失败分析和结论待实际实验后填写。[最终使用说明](../README_EXPERIMENT.md) · [报告提纲](report_outline.md) · [证据索引](report_evidence_map.md)
