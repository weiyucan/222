# VisionSpace 站内三维接入

双击仓库根目录的 Start-VisionSpace.cmd，按控制台地址进入“三维空间”。打开 Room 2 后左键旋转、右键平移、滚轮缩放，可复位、选择参考相机或播放短段漫游。顶部可直接返回之前浏览的全景。两边独立保存相机状态。

内置三维与全景使用同一个回环服务。资源来自 outputs/visionspace_3d，启动时核验 PLY、相机和依赖。预览图来自真实高斯渲染。缺少三维资源不影响全景，日志位于 outputs/demo_release/server.log。可选环境变量 VISIONSPACE_3D 仍支持单独的本机 HTTP 服务，仅在配置且端口可用时提供兼容入口。无需为内置模型配置该变量。

- [完整系统、独立全景和回退](../docs/system_integration.md)
- [三维依赖安装、相机与渲染](../docs/gaussian_viewer.md)
- [新增场景、替换模型与校验](../docs/scene_schema.md)

只读包用 package_integrated.py 和空目标目录创建。原有离线备用包独立保留。系统不上传原片或模型，不启动训练，不提供物理测量。
