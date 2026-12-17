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
