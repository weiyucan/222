# VisionSpace 本机集成

双击仓库根目录 `Start-VisionSpace.cmd`。优先使用 `outputs/stage7/deps/venv/Scripts/python.exe`，缺失时查找系统 Python。主站需要原有全景环境、OpenCV、Pillow、NumPy 及 `outputs/demo_release` 展示资产。默认地址 `http://127.0.0.1:8783/demo`。端口冲突时以控制台和 `outputs/demo_release/demo_url.txt` 为准。浏览器推荐启用图形加速的 Edge。按 Ctrl+C 停止当前控制台服务。

## 服务与资源边界

- `vision_demo/serve.py` 在普通模式继承原有 PanoramaHandler，继续使用本机 `/api/stitch`、`/api/projects`、`/api/jobs`、`/spaces`，只读模式使用标准库 HTTP 服务。正式项目在 `outputs/demo_release/live/projects`。快速任务位于 `integrated/jobs` 与 `integrated/uploads`，沿用原服务的会话 cookie 和过期检查，避免旧任务被清理。最近生成只列出可访问的持久项目结果。
- 原有 `demo_manifest.json` 保留。`scenes.py` 启动时校验本地资源，生成只读目录。`/demo/config` 只返回展示字段和同源资源 URL。静态文件按路径白名单提供，模型分块传输，文件内容摘要用于 URL 失效。镜像更新后重启。浏览器可能不缓存大文件。
- 原生前端 `demo.js` 管路由，`spaces.js` 管总览、筛选和实验室，`shell.js` 提供统一外壳，`viewer.js` 管全景，`gaussian.js` 管理同源渲染帧。三维模块在进入后才导入。全景保存方向和画质，三维保存位姿和控制目标，按会话分开恢复。两个场景没有公共标定。
- 原始 RGB 仍通过 `version2.experiments.stage7.integration.project_views(manifest, "reconstruction")` 读取，按分组、SHA-256 和路径检查。展示图、补全图和未验证姿态不能作为训练真值。没有三维训练请求。外部兼容地址仅接受显式配置且端口可连接的本机 HTTP 服务。
- 只需全景时可不安装 `outputs/visionspace_3d`。缺少或损坏的三维资产会在日志及三维页提示。若需完全恢复旧站，可直接运行原来的 `outputs/demo_release/backup/Start-Backup.cmd`，或在独立目录导出集成前 HEAD 并配备 Stage 8 的 demo_release 与运行环境。开发前差异和文件摘要在本次输出的 before 下。不要在当前工作树中重置或覆盖用户文件。

## 启动和检查

~~~powershell
.\Start-VisionSpace.cmd -NoBrowser -CheckStartup
.\Start-VisionSpace.cmd -NoBrowser -Port 8788
~~~

另开 PowerShell，在仓库根目录执行以下命令。检查脚本使用已安装的 Edge 和 Playwright，读取运行中服务记录的地址。请为每次运行选择新的输出目录。

~~~powershell
$py = "outputs/stage7/deps/venv/Scripts/python.exe"
& $py -B -m unittest vision_demo.test_scenes
& $py -B vision_demo/check_integration.py outputs/stage9/new-check
& $py -B vision_demo/package_integrated.py outputs/stage9/new-backup
~~~

只读包复制整个目录，运行其中的 `Start-Backup.cmd`，需要 Python 3.10+，不导入算法依赖。不要用旧版打包脚本重建历史备用包。三维恢复见 [渲染说明](gaussian_viewer.md)，新增场景见 [资源协议](scene_schema.md)。
