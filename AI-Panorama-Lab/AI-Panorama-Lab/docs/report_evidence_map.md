# 课程实验报告证据索引

将下表的 `<run>` 替换成后续实际自摄输出目录。阶段 4 的示例和合成验证可用于说明程序与指标定义。

| 报告证据 | 正式数据对应产物 |
| --- | --- |
| 原图、图片身份、EXIF 和质量 | 用户原图目录、元数据 CSV、`<run>/photo_check.json`。每张原图 SHA-256 在检查结果。 |
| 输入图、拍摄顺序、乱序 | `<run>/figures/01_inputs.png`、`<run>/figures/index.json`、`<run>/experiment.json`。 |
| 排序、参考图、图连接 | `<run>/comparison.csv`、逐配置 `run.json`、`<run>/figures/04_trees.png`。 |
| 候选边、评分项、内点统计和真假判断 | `<run>/candidate_edges.csv`、独立标注 JSON、另存的几何复评 JSON。候选缺失或未知时如实保留。 |
| 选中边的匹配与 RANSAC 内点图 | `<run>/runs/<配置>/matches_i_j.jpg`、`ransac_i_j.jpg`、`<run>/figures/06_matches_<配置>.png`。 |
| 基础、改进与投影对照 | 四组原始 `panorama.jpg`、`<run>/figures/02_core.png`、`03_all_configurations.png`。 |
| 几何形变、局部和有效区域 | `<run>/figures/07_footprints.png`、`run.json` 的轮廓和有效率、`valid_mask.png`、配套局部框 JSON 及局部图。 |
| 成功率、具体耗时和失败 | `<run>/summary.json`、`comparison.csv`、配置 `run.log`、`<run>/figures/08_failures.png`。 |
| 复现与代码归属 | `experiment.json` 中的环境、程序哈希与输入；冻结参数、依赖；阶段 2–4 改动文档和实际学生修改记录。 |

阶段 4 各自保留了示例与合成目录。[示例源记录](../results/stage4/example_validation/experiment.json) · [合成源记录](../results/stage4/synthetic_validation/experiment.json) · [合成图对证据](../results/stage4/synthetic_validation/candidate_edges.csv)
