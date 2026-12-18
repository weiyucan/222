# 相机坐标与三维交接

原图只读。稳定 ID 是原始文件字节 SHA-256。encoded_size 是文件像素宽高，dimensions 是 EXIF 校正后宽高。所有图像点均以左上角像素中心为 (0,0)，右为 x 正，下为 y 正。缩放采用 (u+0.5)·sx−0.5，纵向同理。裁剪先扣左上角偏移，再按新分辨率变换 K。旋转图像必须同步更新坐标和宽高。

Hugin 的 PTO 是显示投影依据。panorama_orientation 为 Hugin 的 yaw、pitch、roll，单位度，参数按图像投向全景使用。正向由 pano_trafo 把原图点投到全景，反向使用 -r。不可将三个数直接代入其他库的任意欧拉角顺序。2:1 ERP 中心方位和俯仰为 0，水平向右增大，顶部 +90°，底部 −90°。方位范围按本次全景局部参考系解释。柱面纵坐标与俯仰的正切成比例，不具有完整球面面积。

针孔情况下 nominal_pinhole_K 的名义焦距为 w/(2 tan(hfov/2))，主点包含 Hugin 偏移，畸变是 Panotools 径向参数，模型与剪切单独记录。它是估计值。OpenCV 普通图使用 render_camera.K、render_camera.R，后者是 camera_to_panorama 旋转，不能与另一个 PTO 的留出结果混用。

双向验证按目标图宽度换算为 1500 像素宽的误差。4000 像素宽原片的 4 px 门槛约等于 10.67 原图像素。每方向至少 9 点，超过 4 px 或投影无效的比例不高于 25%。两方向都满足才计一条通过边。匹配图闭环、局部通过和全局通过分别解释。候选排序用的验证集不作外部盲测结论。

## 三维适配

未经独立重建时 R、t、pose_transform_direction 为空，pose_valid、translation_valid 为 false，scale_state 为 unknown。下游以自己的清单保存真实外参，推荐右手相机坐标 x 右、y 下、z 前，T_camera_from_world 定义为 Xc = R Xw + t，相机中心 Cw = −Rᵀt。尺度标 relative，或有实测基准时标 metric 并给单位。不要填零平移或把全景旋转写成真值。

只通过 project_views(manifest, group) 读取指定用途的 original_rgb。深度估计、SfM、3DGS 各自维护相机解和输出目录。全景、插值、网格变形、AI 修补及其蒙版都不能进入训练原图集合。

## 引擎 images.json 字段

[管线写入点](../version2/experiments/stage7/pipeline.py) 中 estimated_camera、generate_panorama 生成以下记录。下表除特别注明外均在 images[]。必需性针对新写出的引擎记录，“空”指 null。旧记录缺失参数一律按未知处理，严禁补造位姿。原件 ID、来源和转正尺寸语义见[项目协议](project_schema.md)。引擎 original_path 可能指本机任务副本，不能代替项目相对路径。

|字段|类型|必需 / 可空|默认|意义与所属模块|示例|兼容要求|
|---|---|---|---|---|---|---|
|encoded_size|整数对|解码成功必 / 否|实测|扫描原编码宽高|[867,1300]|EXIF 转正前|
|validity|字符串|必 / 否|按处理结果|管线记录状态|stitched|不授权共享用途|
|intrinsics|对象|可 / 是|null|Hugin 投影、hfov_degrees、shift_and_shear|{"projection_id":0,…}|估计值，非标定|
|intrinsics.nominal_pinhole_K / K|3×3 数组|前者可、后者必 / 后者是|缺失 / null|Hugin 名义内参|[[800,0,639.5],[0,800,359.5],[0,0,1]]|仅受支持的针孔模型|
|distortion|对象|可 / 是|null|Hugin 径向参数|{"model":"hugin_panotools_radial",…}|不得直接按 Brown 解读|
|parameter_source|字符串|必 / 是|null|内参来源|hugin_estimate|缺失不视为实测|
|panorama_orientation|对象|可 / 否|缺失|Hugin 展示角|{"yaw":15,"pitch":0,"roll":0,…}|度，display_only_rotation|
|render_camera.K / render_camera.R|3×3 数组|可 / 否|缺失|OpenCV 展示内参和旋转|单位旋转矩阵等|direction 为 camera_to_panorama|
|R / t|预留矩阵 / 向量|必 / 是|null|独立三维真值未提供|null|不能套用展示旋转|
|pose_valid / translation_valid|布尔|必 / 否|false|三维位姿 / 平移有效标志|false|未验不得使用|
|scale_state|字符串|必 / 否|unknown|三维尺度状态|unknown|relative 和 metric 属下游约定|
|顶层 pose_transform_direction|预留字符串|必 / 是|null|三维变换方向|null|T_camera_from_world 仅为下游建议|

## Stage 7D.1 固定相机诊断

图节点按 image_id 标识。无向边按两个 ID 的字典序规范化，再映射到最终 PTO 的图像行索引。将每张图全部 t0 控制点建树，任一端在该图任意求解点 12 原图像素以内（含边界）就排除该留出对应。与基础批量验证一致，剩余点按目标图宽归一至 1500，投影无效计入超差。每方向样本数至少 9，误差大于 4 的比例不超过 25%。保留原有 sample_count 口径，无效投影不会从分母中删除。旧 classic 基础检查没有全局控制点邻域排除，补充边仍执行该排除。

球面足迹由最终 PTO 在 96×48 等球面积格中心反投影得到。验证调度使用图结构和已有测量结果，属于内部诊断。不能将其当作独立盲测、三维位姿真值或项目级验收。OpenCV 渲染的前序 PTO 证据不进入此流程。
