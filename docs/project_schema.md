# 空间项目数据协议 v1

## 项目 manifest.json 字段字典

由 [space_projects.py](../AI-Panorama-Lab/AI-Panorama-Lab/space_projects.py) 写入。表中“必”指当前服务写出的对应对象，“可”表示可缺省。“空”指 JSON null，空数组另行说明。— 表示没有默认值。示例中的省略号代表截短的 ID。

|字段|类型|必需 / 可空|默认|含义与所属模块|示例|兼容要求|
|---|---|---|---|---|---|---|
|schema_version|整数|必 / 否|1|项目协议版本|1|其他版本拒读|
|project_id|字符串|必 / 否|UUID4.hex|服务项目标识|aaaa…|Web 为 32 位小写 hex，独立 CLI 的 images.json 可为 24 位|
|images|对象数组|必 / 否|[]|项目原件行|见样例|可空数组，不代表任务输入历史|
|jobs|字符串数组|必 / 否|[]|项目提交顺序|["bbbb…"]|摘要读取缺失回退 []|
|panorama|对象|可 / 否|缺失|全景发布快照|见下表|旧项目按 jobs 查|
|reconstruction|对象|可 / 否|含 status|三维占位|{"status":"not_generated"}|缺失由摘要补默认|
|reconstruction.status|字符串|有占位时必 / 否|not_generated|服务展示状态|not_generated|没有自动回写机制|
|depth|未定义|否 / 不适用|无|预留目录与用途|depth/|v1 没有顶层结果对象|

### images[] 原件行

|字段|类型|必需 / 可空|默认|含义与所属模块|示例|兼容要求|
|---|---|---|---|---|---|---|
|image_id|字符串|必 / 否|计算|上传体 SHA-256|1111…|64 位小写 hex，校验文件字节|
|sha256|字符串|新写必 / 否|同 image_id|上传冗余校验|1111…|旧版可缺，冲突拒绝|
|source|字符串|必 / 否|original_rgb|上传来源声明|original_rgb|其他来源不选取|
|groups|字符串数组|必 / 否|[“panorama”]|上传用途集合|["panorama","reconstruction"]|缺失按未授权，非数组拒绝，允许 depth|
|original_path|字符串|必 / 否|生成|项目内原件|images/1111….jpg|仅 images/摘要.jpg、.png 或 .webp，拒绝绝对、越界和重定向路径|
|dimensions|正整数对|必 / 否|计算|上传转正宽高|[1300,867]|不按原编码方向解释|
|exif_orientation|整数|必 / 否|1|原件 EXIF 标签 274|6|保留原值，应用一次|
|name|字符串|新写必 / 否|image|上传显示名|sol1.jpg|限 180 字符，不用于寻址|
|thumbnail|字符串|新写必 / 否|生成|Web 缩略图|thumbnails/1111….jpg|只读消费者不依赖|
|pixels|整数|新写必 / 否|宽×高|上传配额|1127100|简化示例省略，服务追加上传需完整行|

## Stage 7C 可选字段

[最小示例](project_stage7c.example.json) 中的 ID 和哈希是占位符，示例不包含原件。旧项目无需迁移。原件的 `image_id` 始终是 SHA-256，新上传的 `sha256` 与之相同。两者冲突时拒绝交给三维侧。

项目清单的 `panorama` 保存最近一次成功发布的预览或高清结果。按 `job_id` 和 `used_images` 对应当时的任务快照，不能假定项目当前照片集合一直不变。任务失败时可保留上一次成图，任务列表中仍显示失败记录。`width_request` 是请求宽度，实际尺寸以任务的 `dimensions` 为准。

快照出现时以下字段随当前版本一同发布。旧任务缺字段时保持未知，任务质量字段的详细语义见 [HTTP 合同](api_contract.md)。

|panorama 字段|类型|必需 / 可空|默认|含义与所属模块|示例|兼容要求|
|---|---|---|---|---|---|---|
|job_id|字符串|必 / 否|生成|全景任务标识|bbbb…|对应 jobs 中一项|
|width_request|整数|必 / 否|当前发布档|全景发布宽度请求|2048|4K 任务可暂为 2K|
|projection|字符串|必 / 是|null|显示投影|equirectangular|也可为 cylindrical、rectilinear、spherical_crop，不猜未知值|
|used_images|字符串数组|必 / 否|—|全景参与者|["1111…"]|历史快照不等于当前分组|
|original_url / output_url|字符串|必 / 否|生成|补全前拼接 / 展示图|/api/jobs/…/2048/panorama.png|都不是原件|
|valid_mask_url / ai_mask_url|字符串|必 / 后者是|生成 / null|全景实拍有效 / AI 修改正值蒙版|…/valid.png|旧版可缺，无 AI 时后者 null|
|validation|对象|必 / 否|按证据计算|全景几何证据|{"state":"unverified",…}|不签发全局合格|
|geometry_status / visual_status|字符串|必 / 否|引擎原值|全景历史几何 / 视觉复核|rejected / pending_review|分别判断|
|eligible_for_sfm|布尔|必 / 否|false|展示隔离标识|false|摘要始终强制 false|

任务 `real_gaps` 只针对完整 2:1 ERP 画布计算。球面积比例为 0 到 1，使用像素中心纬度余弦加权。yaw 与 pitch 取像素边界角度，向右、向上递增。wraps 表示经度区间跨越 ±180°。极区提示只由接触首行或末行的有效缺口触发。小于 max(5, round(像素总数 × 0.00001)) 像素的连通域单列 noise_pixels，仍计入 sphere_missing。旧任务缺少原始有效蒙版时保持未知。

## Stage 7B 增量字段

任务的 profile 为 fast 或 quality，旧任务可能缺失。preview_timings、timings 均以秒计。feature_cache_hit 指扫描时命中，高清阶段的实际复用以 cache.pose、cache.controls 与 skipped_extraction 为准。PTO 和 images.json 的 SHA-256 存在各分辨率 result.json 的 pto_sha256、manifest_sha256 中。高清目录保存独立画布、原始投影和有效蒙版，匹配过程的中间文件保存在预览目录。重建接口只消费原件 ID 和元数据。

selected_candidate 表示实际采用的姿态方案。graph_edges 统计拟合边，verified_edges 统计本流程留出点通过的边，loop_closed 代表估计方位下相邻图的图连接。以上字段不代表全局几何通过。全景修补占比记录在 ai_area_sphere，对外字段为 ai_repaired_ratio。接口见 [API 合同](api_contract.md) 与 [相机约定](camera_convention.md)。

项目根目录由 PANORAMA_PROJECTS 控制，默认在 outputs/stage7a/projects。项目 ID 和任务 ID 为随机 32 位十六进制字符串。服务只接受回环访问，项目 URL 可恢复任务。它没有多用户账户或身份认证，不能直接暴露到公网。

每个项目的 manifest.json 保存 project_id、schema_version、images、jobs。images 下保存未经改写的原始字节，文件名由 SHA-256 和解码格式构成。image_id 是内容摘要，重命名或改变扫描顺序不改变 ID，重新编码会生成新 ID。原文件名仅作显示。dimensions 为 EXIF 转正后宽高，exif_orientation 为文件原值。groups 可包含 panorama、reconstruction 和 depth。不同用途可以独立上传，重复上传同一原件会合并用途。移除操作更新项目清单，原件和旧任务快照保留，非物理擦除。thumbnails、cache、logs、depth、reconstruction 互相独立。

panorama/{job_id}/input 固化该任务的全景原件。按请求和实际阶段生成 2048 或 4096 子目录，可能包含 result.json、images.json、控制点 PTO、姿态 PTO、heldout.json、有效区域 valid.png 及 panorama.png。成功补全后额外提供 presentation.png 和 ai_mask.png。失败时只使用 result.json 所列的已有产物。项目根的同级索引 PANORAMA_PROJECTS/_jobs/{job_id}.json 为可轮询状态。重启后中断任务需要重试。

## 相机数据

images.json 的图像坐标是 EXIF 转正后的像素中心，向右、向下为正。encoded_size 是原文件宽高。K 为 Hugin 估计的名义针孔内参，含主点偏移，非针孔或未知时为 null。intrinsics 带投影类型、视场、偏移和剪切。distortion 使用 Hugin/Panotools 的 a、b、c，不能直接传给 OpenCV 的 Brown 模型。parameter_source 标明估计来源。panorama_orientation 使用 Hugin 的 yaw、pitch、roll 角度，仅供投影。普通 OpenCV 渲染另存 render_camera.K 和 render_camera.R，R 的方向为相机到全景参考系。留出误差针对 Hugin 工程，不能用来验收另一渲染器的相机。

真实三维位姿字段 R、t 和 pose_transform_direction 未测时均为 null，pose_valid 与 translation_valid 为 false，scale_state 为 unknown。下游独立估计后应在自己的清单中注明 T_camera_from_world，使用右手坐标，x 向右、y 向下、z 向前，X_camera = R X_world + t。尺度另标 relative 或 metric 并附单位。禁止用零平移冒充已定位相机。

## 数据边界

只有 manifest.json 中 source 等于 original_rgb 且 groups 包含对应用途的原件可送入三维或深度模块。不要递归扫描 panorama 目录收集训练图片。AI 图、局部网格修复和重映射图不得用于 SfM、3DGS、真值或几何验收。上传者自行混入的生成图无法凭像素可靠识别，导入时须保证原件来源。

## Stage 7D.1 · v1 兼容扩展

`manifest.json` 的 panorama 可带 [adaptive_validation 摘要](api_contract.md)。共享原件、分组、三维与深度目录无变更。任务目录 `heldout.json` 始终保存基础记录。若补充取证成功写盘，result.json 的 files.adaptive_validation 指向 `adaptive_validation.json`，adaptive_sha256 为该文件字节摘要。详情包含相机与基础日志绑定信息、已调度 ID 对、候选分项、每轮排名、尝试理由、双向统计、执行时间及图结构。失败前未生成的字段可缺失。拒绝跨模型或不匹配快照继承补充证据。旧结果缺少新文件时继续使用基础记录，不补写旧目录。
