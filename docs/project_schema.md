# 空间项目数据协议 v1

## Stage 7B 增量字段

任务的 profile 为 fast 或 quality，旧任务可能缺失。preview_timings、timings 均以秒计。feature_cache_hit 指扫描时命中，高清阶段的实际复用以 cache.pose、cache.controls 与 skipped_extraction 为准。PTO 和 images.json 的 SHA-256 存在各分辨率 result.json 的 pto_sha256、manifest_sha256 中。高清目录保存独立画布、原始投影和有效蒙版，匹配过程的中间文件保存在预览目录。重建接口只消费原件 ID 和元数据。

selected_candidate 表示实际采用的姿态方案。graph_edges 统计拟合边，verified_edges 统计本流程留出点通过的边，loop_closed 代表估计方位下相邻图的图连接。以上字段不代表全局几何通过。全景修补占比记录在 ai_area_sphere，对外字段为 ai_repaired_ratio。接口见 [API 合同](api_contract.md) 与 [相机约定](camera_convention.md)。

项目根目录由 PANORAMA_PROJECTS 控制，默认在 outputs/stage7a/projects。项目 ID 和任务 ID 为随机 32 位十六进制字符串。服务只接受回环访问，项目 URL 可恢复任务。它没有多用户账户或身份认证，不能直接暴露到公网。

每个项目的 manifest.json 保存 project_id、schema_version、images、jobs。images 下保存未经改写的原始字节，文件名由 SHA-256 和解码格式构成。image_id 是内容摘要，重命名或改变扫描顺序不改变 ID，重新编码会生成新 ID。原文件名仅作显示。dimensions 为 EXIF 转正后宽高，exif_orientation 为文件原值。groups 可包含 panorama、reconstruction 和 depth。不同用途可以独立上传，重复上传同一原件会合并用途。移除操作更新项目清单，原件和旧任务快照保留，非物理擦除。thumbnails、cache、logs、depth、reconstruction 互相独立。

panorama/{job_id}/input 固化该任务的全景原件。2048 与 4096 子目录各有 result.json、images.json、控制点 PTO、姿态 PTO、heldout.json、有效区域 valid.png 及 panorama.png。成功补全后额外提供 presentation.png 和 ai_mask.png。失败时只使用 result.json 所列的已有产物。_jobs/{job_id}.json 为可轮询状态。重启后中断任务需要重试。

## 相机数据

images.json 的图像坐标是 EXIF 转正后的像素中心，向右、向下为正。encoded_size 是原文件宽高。K 为 Hugin 估计的名义针孔内参，含主点偏移，非针孔或未知时为 null。intrinsics 带投影类型、视场、偏移和剪切。distortion 使用 Hugin/Panotools 的 a、b、c，不能直接传给 OpenCV 的 Brown 模型。parameter_source 标明估计来源。panorama_orientation 使用 Hugin 的 yaw、pitch、roll 角度，仅供投影。普通 OpenCV 渲染另存 render_camera.K 和 render_camera.R，R 的方向为相机到全景参考系。留出误差针对 Hugin 工程，不能用来验收另一渲染器的相机。

真实三维位姿字段 R、t 和 pose_transform_direction 未测时均为 null，pose_valid 与 translation_valid 为 false，scale_state 为 unknown。下游独立估计后应在自己的清单中注明 T_camera_from_world，使用右手坐标，x 向右、y 向下、z 向前，X_camera = R X_world + t。尺度另标 relative 或 metric 并附单位。禁止用零平移冒充已定位相机。

## 数据边界

只有 manifest.json 中 source 等于 original_rgb 且 groups 包含对应用途的原件可送入三维或深度模块。不要递归扫描 panorama 目录收集训练图片。AI 图、局部网格修复和重映射图不得用于 SfM、3DGS、真值或几何验收。上传者自行混入的生成图无法凭像素可靠识别，导入时须保证原件来源。
