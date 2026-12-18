# 空间项目 HTTP 接口 v1

本机 HTTP 服务的项目页面为 `/spaces`。只接受回环请求。项目 ID 和任务 ID 是不同的 32 位小写十六进制随机值。服务没有登录和租户权限管理，请勿代理到公网。已有普通拼接表单继续使用 `POST /api/stitch`。

## 调用顺序

所有项目 POST 携带 `X-Panorama: 1` 和准确的 Content-Length。除原片外使用 JSON 对象，空请求发送 `{}`。浏览器使用同源请求。GET 无需自定义头。

| 请求 | 输入及响应 |
|---|---|
| POST /api/projects | 空对象，返回含 project_id、images、jobs 的项目清单 |
| GET /api/projects/{pid} | 读取清单和各照片 thumbnail 相对路径 |
| POST /api/projects/{pid}/images | 每次一张原始二进制，X-Name 为 URL 编码的文件名，X-Group 为 panorama、depth 或 reconstruction，默认 panorama。可分批调用，相同字节复用 ID |
| POST /api/projects/{pid}/remove | 传 image_id，从项目清单移除，旧任务输入不变 |
| POST /api/projects/{pid}/panorama | 提交异步任务，立即返回 job_id 及状态。示例见下文 |
| GET /api/jobs/{jid} | 建议每秒轮询。preview_url 可用后即可展示，高清可能仍在计算 |
| POST /api/jobs/{jid}/cancel | 空对象，在下一个检查点取消。外部 Hugin 命令可能需要执行完才响应 |
| GET /api/projects/{pid}/results | results 数组，按提交顺序。重试重新 POST panorama，使用新任务 ID |

```json
{"mode":"auto","resolution":4096,"ai_repair":false,"profile":"quality"}
```

mode 支持 auto、normal、horizontal360、spherical360。resolution 仅 2048 或 4096，普通拼接为最长边上限。profile 可省略。超过 12 张的独立 2K 任务默认 fast，其他默认 quality。fast 限制 cpfind 特征搜索，略过联合曝光求解。4K 任务的两阶段共享同一配置和相机快照。预览独立提交后再创建的另一任务仅共享特征缓存。AI 只在最终输出时按需启用。

## 状态与数据边界

queued → running → completed、partial、failed 或 cancelled。progress 为阶段估算。stage 取 scan、match、solve、render、repair、done 或终止状态，排队时可缺省。current_width 是当前画布宽度。elapsed_seconds 在发布进度时更新。preview_timings 为第一阶段，timings 为最近一版，单位秒。cache.pose 和 cache.controls 为真表示复用了同任务预览，features 为读取的缓存条数，skipped_extraction 为直接复用的已注册相机数。

结果含 project_id、job_id、requested_mode、mode、input_count、used_images、excluded_images、backend、dimensions、warnings、missing_sectors、geometry_status、visual_status、verified_edges。real_coverage.pixel 是画布有效比例，只有球面模式才有 real_coverage.sphere。ai_repaired_ratio 独立记录球面占比。original_url 指当前分辨率未补全拼接，output_url 指可下载展示图，ai_mask_url 可为空。直接使用响应中的 URL，不推测路径。球面或柱面使用 `/panorama360?job={jid}`，普通图由项目页直接展示。

completed 仅代表计算完成。partial 可有有效局部图，也可能为高清失败后保留的预览。检查 error、warnings 和实际 dimensions。failed 或 cancelled 不得假定存在输出。客户端应显式显示几何未验收提示。不能将 pending_review 当作视觉验收通过。

上限为每张 24 MiB、3600 万像素、项目 80 张和 9 亿像素，磁盘至少剩余 3 GiB。单工作线程，最多四个活动及排队任务。30 分钟为检查点限时，不保证立即终止外部程序。非法请求及忙碌项目返回 400，未找到返回 404，外层上传限制可返回 413，普通拼接资源忙返回 503。项目被占用时等待原任务终止再更改图片。

## v1 字段与兼容性

项目响应及原件行以[项目协议](project_schema.md)为准。GET /api/projects/{pid}/thumbnails/{image_id}.jpg 返回缩略图。GET /api/jobs/{jid}/{2048或4096}/{文件名} 仅支持 panorama.png、presentation.png、valid.png 和 ai_mask.png，资源必须实际存在。没有任意文件下载、三维训练或深度 HTTP 接口。

“必”指当前版本在相应阶段发布，“可空”指允许 JSON null。旧任务缺少新证据时不得推断为通过或零缺口。— 表示没有默认值。

|字段|类型|必需 / 可空|默认|含义与所属模块|示例|兼容要求|
|---|---|---|---|---|---|---|
|X-Group / X-Name|请求头字符串|可 / 否|panorama / image|项目上传用途 / URL 编码名称|reconstruction / sol1.jpg|每次一个组|
|duplicate|布尔|可 / 否|缺失|上传响应复用标记|true|不写入清单|
|mode → requested_mode|字符串|请求可、任务必 / 否|auto|全景请求模式|horizontal360|任务 mode 为实际模式，可降级|
|resolution|整数|请求可、任务必 / 否|2048|全景目标档|4096|预览可先到|
|ai_repair|布尔|请求可、任务必 / 否|false|全景补全请求|true|不保证执行|
|profile|字符串|请求可、任务必 / 否|按张数和尺寸|全景搜索配置|quality|旧任务可缺|
|project_id / job_id|字符串|任务必 / 否|UUID4.hex|项目 / 全景任务|aaaa… / bbbb…|不同的 32 位 hex|
|status|字符串|任务必 / 否|queued|调度生命周期|completed|不表示视觉或几何通过|
|progress / stage|整数 / 字符串|前必后可 / 否|0 / 缺失|调度百分比与阶段|60 / render|排队可无 stage|
|input_count|整数|任务必 / 否|统计|任务全景输入数|2|不含仅三维原件|
|error / warnings|字符串 / 字符串数组|可 / 否|缺失|调度错误 / 引擎提示|服务中断，请重试 / []|保留已有预览时也可有错误|
|result_status / mode / backend|字符串|发布图时必 / 否|—|引擎结果、模式与后端|partial / normal / opencv|可与最终调度状态不同|
|dimensions|整数对|发布图时必 / 否|—|全景输出宽高|[1491,815]|非原图尺寸|
|used_images / excluded_images|字符串数组 / 对象数组|发布图时必 / 否|—|参与 ID / 排除行|["1111…"] / []|排除行含 image_id 和 reason|
|preview_url|字符串|预览发布必 / 否|生成|全景预览|…/2048/panorama.png|可与 output_url 一致|
|visual_status|字符串|有质量记录必 / 否|unavailable|引擎视觉复核|pending_review|有图仍待人工复核|
|geometry_status|字符串|有质量记录必 / 否|rejected|历史几何标志|rejected|可能只表示未签发，不能统一判定失败|
|validation.state / scope|字符串|有证据必 / 否|按结果|全景几何结论和范围|unverified / pre_render_pto|无注册输出为 not_applicable / none，hugin_camera_edges 仅逐边|
|validation.reasons|字符串数组|有证据必 / 否|按证据|诊断原因|["no_project_signoff"]|无项目签发规则|
|validation.logged / passing|对象|可 / 否|缺失|有记录图 / 通过图|{"edges":1,"sizes":[2],"isolates":0,"bridges":1}|无日志不补零|
|verified_edges|整数|发布图时必 / 否|统计|引擎通过边数|0|非全局验收|
|real_coverage.pixel / sphere|数值|发布图时必 / 后者是|实测 / null|全景有效画布 / 实拍球面比例|0.85 / 0.92|均为 0–1，仅球面有 sphere|
|ai_repaired_ratio|数值|发布图时必 / 否|0|AI 修改球面积比|0.02|对应 ai_area_sphere，不加到实拍覆盖|
|real_gaps|对象|可 / 是|null|ERP 原有效蒙版缺口|{"zenith":true,"nadir":false,…}|无蒙版或非完整 ERP 保持未知|
|results|对象数组|结果列表必 / 否|[]|项目任务序列|[]|按 jobs 顺序，非最新成图指针|

projection、original_url、output_url、valid_mask_url 和 ai_mask_url 与项目快照同义。旧 job 查询可按本地 result.json 和蒙版补算显示字段，不改写存档。项目没有单独的 status。reconstruction.status 仅表示三维占位，不反映任务或项目整体进度。

## Stage 7D.1 · 可选的固定姿态补充验证

GET 任务响应和成功发布的项目 panorama 快照可以带 `adaptive_validation`。旧版可缺，非 Hugin 球面任务可为 null。Python 配置见[全景集成](panorama_integration.md)，HTTP 请求体不新增必填参数。读取方应先判断对象和字段是否存在。

|字段|类型|含义|
|---|---|---|
|enabled / status|布尔 / 字符串|开关及这一步的执行状态，completed、disabled、timeout 或 degraded。与任务状态、几何状态无关|
|termination_reason|字符串|zero_budget、already_redundant、no_candidates、no_remaining_cut、pair_budget、time_budget、disabled 或错误说明|
|validation_scope|字符串|fixed_hugin_erp，只验证当前 Hugin 球面投影|
|candidate_count|整数|去除基础候选后有重叠或控制点的无向对数。跳过建池时为 0|
|attempted_pairs / logged_pairs / passed_pairs|整数|补充尝试、产生双向记录、通过的图对数。中断或匹配失败可能只计尝试|
|before / after|对象|各含 logged 与 passing 两张图的摘要。未取得图时可缺|
|elapsed_seconds / cpu_seconds|数值|调度和补充验证墙钟秒数 / 当前 Python 进程 CPU 秒数，不含外部工具 CPU。高清复用时为 0|
|reused|布尔|是否沿用已核对快照的预览证据。复用时计数表示同一批证据，不应累加|

图摘要包含 nodes、edges、component_count、largest、largest_ratio、isolated（ID 数组）、bridges（ID 对数组）、articulation_points（ID 数组）、cycle_rank（独立环数）。未执行或取证失败时仅保证 enabled、status、termination_reason，已完成的批次可以保留。补充记录只计有双向结果的边。`verified_edges` 与 `validation.passing.edges` 表示合并去重后的通过边总数。基础值见 before。`validation.state` 仍为 unverified 或 not_applicable，不能由连通、无桥或任务完成自动判为合格。
