# 展示场景注册协议 1.0

保留原全景清单和正式项目 manifest。三维按 `outputs/visionspace_3d/scenes/<id>/` 注册。每个目录独立，不要求全景与三维共享同一坐标或项目编号。目录名限定 1 到 48 个小写英文字母、数字、下划线或连字符。当前适配器只接受已校验的 Graphdeco 二进制 PLY。增加第二个场景时按以下步骤准备。

1. 新建独立目录，放入同一训练快照的 `point_cloud.ply` 和 `cameras.json`。模型要求 little endian、逐顶点 62 个 float32，属性顺序见 `vision_demo/scenes.py` 的 FIELDS。相机必须有唯一 img_name、三维 position、正交右手 rotation、正值 fx、fy、width、height。
2. 复制现有 `scene.json` 的字段结构。填写 schema_version、title、iteration、revision 和 hashes。hashes 用文件名作键，值为文件字节的 SHA-256 小写十六进制。可使用 `(Get-FileHash -Algorithm SHA256 -LiteralPath 文件名).Hash.ToLowerInvariant()`。不要沿用 Room 2 的摘要、迭代数和来源。
3. presets 是按 img_name 排序后的零基索引数组，首个为默认。先用一个真实视角试渲染，再选择其它视角。tour 可为空，非空时要求连续且不能跨越分段阈值。使用真实渲染生成 cover.jpg 和 ref-序号.jpg，缺失时不使用其他场景图片。
4. 重启服务，确认 `/demo/config` 中出现新 id。检查 `/demo#three/<id>`，真实渲染、切换、复位、退出均正常后再制作新的备用包。validated 只表示文件校验通过。页面进入 ready 还要求渲染器返回可见首帧。
5. 更新模型时先复制整个旧目录到注册树外留存，再使用新 id 试运行。模型和相机按各自摘要寻址，改动后重算哈希并重启。检查 presets、漫游及封面是否仍对应当前内容。扩展 SPLAT 等格式需要单独验证解析、资源路径和截图，不直接复用 PLY 校验。
