# 图像匹配置信度算法设计

## 上游自动排序流程

1. `stitch_set()` 读取 2–6 张图像，需要缩小时对整组用同一缩放系数。逐张提取 SIFT 后，`_evaluate_pairs()` 按 `i < j` 评估所有图对。每对用 FLANN KD-tree 查找两个描述子近邻，以 `d₁ < 0.7d₂` 保留匹配，每对只做一次定向匹配。[集合流程](../panorama_stitching/pipeline.py#L719) · [FLANN 和 Lowe 检验](../panorama_stitching/matching.py#L16)
2. `estimate_homography()` 以 Lowe 匹配点估计 `Hᵢ→ⱼ` 和内点掩膜。RANSAC 重投影阈值为 5 像素，至少需要 10 个 Lowe 匹配。上游的边准入还要求矩阵通过有效性检查、至少 10 个 RANSAC 内点。[单应性估计](../panorama_stitching/homography.py#L24) · [候选边评估](../panorama_stitching/pipeline.py#L406)
3. 原始模式令边权等于内点数。Kruskal 按内点数降序处理，用并查集跳过环，同权按输入索引 `(i,j)` 升序。若树未连通全部图片，返回 `image_not_connected`。[生成树](../panorama_stitching/pipeline.py#L448) · [连通性](../panorama_stitching/pipeline.py#L518)
4. `_tree_centre()` 选到其他节点的最大跳数最小的节点作参考，同分选输入索引较后的节点。`_compose_to_reference()` 从参考节点 BFS，逆向边取逆，再按 `H(子→参考) = H(父→参考) @ H(子→父)` 链乘。BFS 顺序供融合使用。`_left_to_right()` 将每张图的中心投到最终参考坐标，按中心 x 排序，返回从左到右的 1 基输入索引。[参考图](../panorama_stitching/pipeline.py#L544) · [矩阵链](../panorama_stitching/pipeline.py#L568) · [横向顺序](../panorama_stitching/pipeline.py#L601)
5. 柱面模式用原图树边估计焦距，再逐图投影，重匹配选中的树边并组成柱面参考矩阵。柱面链失败时按上游逻辑回退到平面，结果记录实际投影。自动排序、柱面投影和融合都是上游能力。[柱面链](../panorama_stitching/pipeline.py#L662) · [焦距估计](../panorama_stitching/projection.py#L118)

窗格或栏杆等重复纹理可能产生大量集中对应，让错误图对拥有更多 RANSAC 内点。一个错误模型可能同时满足高内点率和低局部误差，但估计的单应矩阵在该区域以外缺少约束。视差、运动主体和弱纹理也可能让局部模型压过真实重叠关系。错误树边参与链乘后会影响沿路径对齐的其他图像。

## 综合边权初始版本

```text
W_original = N
W_improved = log1p(N) * R * sqrt(C1 * C2) * exp(-E / 3.0)
R = N / M
E = sqrt(mean(||project(Hᵢ→ⱼ, pᵢ) - pⱼ||²))
```

| 量 | 实现 |
| --- | --- |
| `M` 与 `N` | `M` 是 Lowe 匹配总数。`N` 是对应 RANSAC 掩膜中标为 1 的个数。`log1p(N)` 压缩数量对边权的影响。 |
| `C1` 与 `C2` | 分别用两张图当前尺寸划分 4×4 网格，统计各自内点占据的不同格数并除以 16。同格的多条匹配只算一次。覆盖度取几何平均。 |
| `E` | 用 RANSAC 单应矩阵将第一张图的内点投到第二张，计算与对应目标点的欧氏距离 RMSE。先归一化矩阵整体尺度，再按最大残差缩放后求平方均值，减少溢出。 |
| `tau` | 初始值固定为 3.0 像素，使用实际参与匹配的图像坐标。两模式固定输入尺寸、匹配方向、RANSAC 参数和投影设置。 |

评分模块复用 RANSAC 的 query/train 点顺序和掩膜。零匹配、缺失或无效掩膜返回零权。无法投影、非有限误差或无效矩阵返回空 RMSE 与零综合权。极大但有限的误差可以使指数项下溢到零。原先的 RANSAC 与矩阵准入仍决定候选边能否进入图。覆盖度没有单独阈值，符合准入的窄重叠边若对连通是必需的，仍可被选中。[评分模块](../panorama_stitching/confidence.py) · [评分接入](../panorama_stitching/pipeline.py#L406)

两模式共用候选图。选择完成后，把选中边统一按上游内点权重和索引顺序交给下游，使边集合相同时保持相同的融合遍历。对照单独记录树边、参考图和横向顺序。树边改变可能影响参考图、焦距和变换矩阵，横向顺序取决于变换后的中心位置。

## 设计边界

- 真重叠可能只占各图一列网格。覆盖因子会压低这类可信边，有替代路径时可能让高覆盖的假边取胜。本阶段保留指定公式，反例可用于后续检验按重叠区域归一或弱化覆盖项是否有帮助。[窄重叠反例图](../results/stage2/validation/graphs/narrow_counterexample.png)
- 覆盖网格只能粗略度量空间分布。格数无法单独衡量近共线、局部密度或整个画面的配准质量。重复纹理若广泛分布且能由同一个错误模型拟合，综合评分也可能较高。
- RMS 使用第一张到第二张方向。交换输入次序可能改变匹配方向和误差。固定像素 `tau` 的误差惩罚也随缩放比例而变。本阶段固定 3.0 像素和 4×4 网格。
