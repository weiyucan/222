# VisionSpace 全景拼接与质量验证｜个人技术贡献

**职责**　全景拼接、质量评估、视觉增强与浏览平台开发　·　**版本**　[feat/panorama360 · caa2b25](https://github.com/weiyucan/222/commit/caa2b2500b57668f888b303cc31c9ec17bf0b982)　·　2026-12-18

## 01　全景拼接与质量验证

我负责把普通 RGB 照片拼成可交互浏览的空间，并让使用者看清哪些区域有原片支持、哪些图像关系经过验证、哪些内容来自补全。

### 我解决的三个问题

| 实际问题 | 我的实现 | 可检查的结果 |
| --- | --- | --- |
| 照片拍法不同，难以预选模式 | 比较相机姿态候选，结合方位缺口和俯仰跨度选择普通、水平或球面拼接。 | 模拟正例 9 组中，8 组最终模式与预期一致。 |
| 画布填满，局部仍有错位 | 分别计算球面覆盖与图对验证结果，主动补查可能遗漏的跨组图对。 | 4 组模拟配置的最大验证连通分量平均占比由 62.39% 升至 94.49%。 |
| 手持近景重影、极区缺图 | 对接缝和局部形变做保护性处理，保留原始图像、有效蒙版及单独的补全版本。 | 实验室 4K 展示版中，原始投影占球面积 91.07%，AI 补全占 8.93%。 |

### 我如何划分技术贡献

**已有基础。** 初始仓库已具备普通、水平、球面拼接和部分 Web 功能。我复用了 OpenCV、Hugin、LightGlue 与 LaMa 等工具。SIFT、RANSAC、图割和多频段融合均为已有算法。

**个人实现。** 我修正了球面采样方向，设计了候选方案比较、模式回退与补充验证流程，组织了多组对照实验，并把上传、预览、高清浏览和离线展示接入 VisionSpace。

### 这份文档的核对范围

我以公共基线 f40c751 和全景分支 caa2b25 为界。两版本之间有 9 次提交、90 个差异文件。最新提交新增 Stage 8 演示代码。各节链接指向固定版本的源码。本机路径相对仓库根目录，运行数据取自已有阶段报告，本次整理未重新运行实验。

> **版本差异**　GitHub 可查到 Stage 7C 离线验证和 Stage 8 展示逻辑。Stage 7D.1 在线调度及 7D.3 通用网格增强的完整实现未随最新提交发布，展示页读取的是已生成的实验结果。

**仓库证据**　[基线差异](https://github.com/weiyucan/222/compare/f40c751bedda1c16749eb8830bb73a5d95dc46e4...caa2b2500b57668f888b303cc31c9ec17bf0b982) · [项目说明](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/README.md) · [外部评测](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/docs/stage7b_evaluation.md) · [Stage 8 提交](https://github.com/weiyucan/222/commit/caa2b2500b57668f888b303cc31c9ec17bf0b982) · [展示数据来源](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/vision_demo/build_assets.py#L58-L129)

## 02　让程序判断照片能拼成什么

我先处理成像坐标和匹配可靠性，再比较多个相机姿态方案。即使输入图片很多，只要首尾证据不足，程序也会保留局部结果。

### 01　修正球面方向，并用合成图验证

历史球面渲染器把正纬度方向和相机 Y 轴方向混用。我将世界射线的竖直分量写成 −sin φ，并修正行向量的旋转方向。这里 R 将相机列向量旋转到世界坐标，λ 为经度，φ 为纬度。

> d = (cos φ sin λ, −sin φ, cos φ cos λ)　　　d_camera = d R

我用六个方向的合成图片检查朝向和局部上下标记，同时测试有效纯黑像素与缺图拒绝。早期 raw6 的 ERP 覆盖率从 86.90% 降到 49.75%，暴露了错误投影曾掩盖的缺口。该修复针对历史渲染器，当前球面主流程由 Hugin 求解与渲染。

### 02　让匹配点覆盖更多画面区域

我用 HSV 直方图相似度和可用的拍摄顺序缩小候选范围。SIFT 提取特征，BFMatcher 双向近邻比率检验保留一致对应，阈值为 0.75。训练点用 RANSAC 筛选。图连接不足时，可对少量困难图对尝试 ALIKED + LightGlue，尚无稳定增益结论。

### 03　比较姿态候选，确认水平闭环

对满足条件的输入，我比较 Hugin 原生控制点图、由 12×12 网格均衡抽样补边的候选图，或水平环拍候选。下面是代码中的启发式评分，权重未证明最优。

> S = R + 0.35P + 0.20L + 0.15(1 − G/360) − 0.18 ln(1 + E/4)

此处 R 表示注册比例，P 是通过图对比例，L 表示候选是否闭环，G 是最大方位缺口（度），E 是图对误差汇总中位数（像素）。内部评分使用的数据不充当外部盲测证据。

| 自动选择条件 | 输出与回退 |
| --- | --- |
| 相机少于 5 张，或 G 大于 95° | 普通拼接 |
| 其余情况，俯仰跨度达到 55° | 球面 360° |
| 其余情况，俯仰跨度小于 55° | 尝试水平 360°。未闭环或首尾匹配少于 8 个时退回普通拼接。 |

**仓库证据**　[反向采样](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/source_code/spherical360.py#L68-L113) · [方向测试](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/tests/test_spherical360.py#L32-L65) · [特征与筛选](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/pipeline.py#L140-L231) · [候选评分](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/panorama_engine/candidates.py#L62-L126) · [选型](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/pipeline.py#L252-L259) · [回退](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/pipeline.py#L439-L452)

**本机记录**　球面坐标修正报告，outputs/spherical_optimized/report.txt。

## 03　补查相机之间漏掉的连接

我把注册照片当作节点，将通过双向留出验证的图对连成边。最大连通分量占比衡量有多少注册图片能通过这些边彼此连接。

### 问题定位与补查方法

模拟工厂 S06 已覆盖整个球面，但原先 86 条留出边中只有 63 条通过，32 张照片分成 21 张和 11 张两组。我分别分析“检查过的图”和“通过的图”，定位跨组图对未被安排验证的问题。

**固定姿态补查。** Stage 7C 在球面上等面积采样，估计视场重叠，用控制点凸包的空间分布辅助排序，最多补查 12 对。剔除任一端距控制点不超过 12 原图像素的候选，双向各至少保留 9 点。误差换算到目标宽 1500 像素，超过 4 像素或无效的比例均不得高于 25%。

### 同一套姿态下，哪些照片获得了验证支持？

| 模拟取景配置 | 基础验证 A | 自适应 E |
|---|---:|---:|
| S06　完整工厂 | 21/32 | 32/32 |
| S07　工厂缺极 | 20/30 | 30/30 |
| S08　展厅 | 19/32 | 30/32 |
| S11　房间 | 22/38 | 32/38 |

**平均占比从 62.39% 升至 94.49%，增加 32.10 个百分点。** 以上按 4 组配置等权平均。两组工厂来自同一地点。实验室实拍仍为 5.41%，现有证据只支持这些模拟配置的改善。

| Stage 7D.1 本机对照 | 平均尝试 | 平均新增通过边 | 平均最大分量占比 |
| --- | --- | --- | --- |
| D　仅按投影重叠率排序 | 12 对 | 7.25 条 | 94.49% |
| E　自适应，允许提前停止 | 9 对 | 2.75 条 | 94.49% |
| E12　自适应，补足预算 | 12 对 | 4.75 条 | 94.49% |

> **演示口径**　Stage 8 网页展示 A 与 E12。平均少尝试 25% 来自 E 与 D 的比较，提前停止也会影响结果。没有证据表明 E 的排序更优，不能将连通性提升解释为画质或几何精度提升。

**仓库证据**　[留出验证](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/panorama_engine/geometry.py#L40-L79) · [补查算法](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7c/bridge.py#L14-L110) · [图结构](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/panorama_engine/evidence.py#L8-L41) · [展示页 A 与 E12](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/AI-Panorama-Lab/AI-Panorama-Lab/static/demo/demo.js#L181-L185)

**本机记录**　outputs/stage7d/run01/ 下的 stage7d1_report.md、strategy_summary.csv。

## 04　保留真实投影，单独标记修复区域

我分别处理三类问题。颜色不连续时调整曝光与融合，位置错开时尝试局部配准，完全没有原图支持的极区才考虑生成式补全。

### 接缝与局部形变

**普通拼接的 OpenCV 后端。** 我先做增益补偿，在缩小的投影图上按颜色和梯度代价用 Graph Cut 找接缝，再把掩码映回原始投影，用四频带融合平滑过渡。此配置适用于该后端，球面 Hugin 管线有独立的渲染路径。

**实验室实拍。** 早期方案用场景配置和参考点辅助局部重映射。后续在本机尝试自动网格校正，候选引起轮廓断裂或结构退化时保留基线。固定 37 张注册图的实验保持有效区域不变，接受的网格未出现翻折。椅子左侧翼及中下部仍有可见错位。

受控合成场景中，前景混合图的平均绝对误差由 15.42 降至 3.09。该数值只衡量这次合成实验。实拍改善较小，不能据此声称实拍误差降低约 80%。

### 为什么天顶缺口看起来很大？

ERP 等距柱状投影会拉伸极区。我依据有效蒙版 M，按像素所在纬度 φ 的余弦加权，并把跨左右边界的缺口连接起来。纯黑且有效的像素仍计入覆盖。

> 球面覆盖率 = Σ [ M(x,y) × cos φ(y) ]  /  Σ cos φ(y)　　（对全画布求和）

工厂缺极组中，ERP 像素缺失 15.193%，实际球面积估计缺失 2.8348%。测得覆盖 97.1652%，与 0.25° 网格采样参考值 97.164% 相差 0.0012 个百分点。这个差值受离散采样影响。

### 同为 39 张实验室输入，需分开报告

| 运行配置 | 注册 | 原始球面覆盖 | 如何解释 |
| --- | --- | --- | --- |
| 7B 自动配置，4K | 38 张 | 89.79% | 自动处理的对照结果 |
| 历史人工辅助版，4K | 38 张 | 91.07% | 另有 8.93% 使用 LaMa 补全 |
| 7D.3 在线任务 | 36 张 | 89.43% | 与固定 37 张实验分开记录 |

我将南北极缺口分别映射到局部投影，在 LaMa 推理后只向原始缺失像素回填，并校验可观测像素未变。此校验仅针对补全步骤，人工辅助的局部修复另行记录。

**仓库证据**　[接缝与融合](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/panorama_engine/opencv_backend.py#L52-L77) · [局部映射](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/scene.py#L77-L137) · [极区补全](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/inpaint.py#L105-L141) · [缺口检测](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/panorama_engine/evidence.py#L42-L93) · [实拍对照](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/docs/stage7b_evaluation.md#L22-L28)

**本机记录**　outputs/stage7/metrics.json 和 outputs/stage7d3/run01/stage7d3_report.md。

## 05　从照片上传到可交互的全景

我把算法封装成可重复调用的项目流程，并为课堂演示分别准备了现场计算入口、预生成案例和离线只读版本。

### 真实计算与预生成案例走不同的路径

| 模块 | 我完成的工作 |
| --- | --- |
| 照片与项目管理 | 用原始字节的 SHA-256 识别重复照片，合并用途分组。读取前校验路径与文件内容。任务使用独立副本，避免修改原件。 |
| 快速拼接 | 普通快速模式在数量和文件大小满足条件时走 /api/stitch，读取实际阶段消息。其他模式提交后台项目任务并轮询结果。 |
| 2K 预览与 4K 浏览 | 同一任务复用相机快照。查看器按需加载高清资源，支持拖动、缩放、复位、全屏与修复前后切换。 |
| Stage 8 演示交付 | 制作 6 组精选案例、7 个技术展示模块、本地启动脚本和只读备用包。离线只读版不提交新计算任务。 |

### 效果与限制

**现场计算。** 本机 Edge 记录中，Clock 两张照片快速拼接用时 3.46–3.60 秒，raw1 四张用时 12.11–12.43 秒。这些是特定电脑与输入的实测耗时。4K 实验室全景为提前生成的展示资产。

**外部评测。** Stage 7B 在关闭 AI、预览最长边 2048 像素的条件下测试。9 组模拟正例中 7 组可展示、2 组部分成功。8 组外部实拍全部出图，人工复核为 5 组可展示、2 组局部可用、1 组失败。实拍输出为普通与水平各 4 组，不能用 5/8 推断完整实拍球面的成功率。

### 课堂口述参考　·　约一分钟

> **我的贡献**　我负责把普通照片做成可以交互浏览的全景。第一个难点是照片的拍法不同，所以我让程序比较几套相机姿态方案，自动判断适合普通、水平还是球面拼接。第二个难点是全景看起来铺满了，但不同照片可能仍然错位。我把照片之间通过验证的关系画成一张图，主动补查漏掉的连接。四组模拟配置中，最大连通分量平均占比从约 62% 提高到约 94%，但实拍实验室仍有近景错位。最后，我把原始投影、局部修复和 AI 补全分开保存，让使用者能在网页里比较真实拍到的内容和展示修复效果。

**仓库证据**　[原件校验](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/version2/experiments/stage7/integration.py#L48-L85) · [任务管理](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/AI-Panorama-Lab/AI-Panorama-Lab/space_projects.py#L150-L216) · [实时拼接](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/AI-Panorama-Lab/AI-Panorama-Lab/static/demo/demo.js#L120-L163) · [查看器](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/AI-Panorama-Lab/AI-Panorama-Lab/static/demo/viewer.js) · [备份打包](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/vision_demo/package_backup.py) · [评测](https://github.com/weiyucan/222/blob/caa2b2500b57668f888b303cc31c9ec17bf0b982/docs/stage7b_evaluation.md)

**本机记录**　outputs/demo_release/demo_report.md。Web 展示代码已发布，运行所需的历史产物需另备。

---

**资料范围**　仓库链接固定到全景分支提交 caa2b25。本机记录路径相对仓库根目录。实验数值按已提供的阶段报告整理，本文未重新运行全景计算。
