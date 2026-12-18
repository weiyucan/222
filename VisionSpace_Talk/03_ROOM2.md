# Room 2｜本机集成技术单

## 1　确认交付内容与来源

已检查 GitHub 的 `weiyucan/222`。三维成果在 `main` 的 `15ea1f577726920663cca3b98ca574f3ae7d710e`，全景侧远程基线为 `feat/panorama360` 的 `4a202b7baf602b336257b613f92a41d3f85de8de`。二者共同祖先为 `f40c751`。检查当时 main 独有 1 个提交，全景分支独有 8 个提交。本地 Stage 8 可能还有未提交成果。课堂交付只读提取三维子目录，避免跨分支合并。

[固定版本目录](https://github.com/weiyucan/222/tree/15ea1f577726920663cca3b98ca574f3ae7d710e/3D_shared) 内有 6 个文件。

| 文件 | 用途 |
|---|---|
| README.md | Room 2 的模型参数与交接范围 |
| gaussians/cameras.json | 80 条参考相机记录，包含 position、rotation、fx、fy、width、height、img_name |
| gaussians/point_cloud/iteration_7000/point_cloud.ply | 85,847,971 字节，Git blob ID `0039013be76d4874b8bf0e5145377b298348b56c`，README 标注 346,155 个高斯 |
| index.html | importmap 中的 Three.js 0.160.0 当前指向 jsDelivr |
| viewer.mjs | 动态载入 GaussianSplats3D 0.4.7 和本地相机记录与 PLY，启动后设置 window.roomViewer 并在子页面派发 room-ready |
| tour.py | 使用外部 CUDA、PyTorch、Graphdeco 和 FFmpeg 的可选离线脚本，仓库内不包含其完整运行依赖 |

目前可证实模型快照、相机和浏览器查看逻辑已上传。Git 目录没有提供训练全流程、训练用原始照片或现成 tour.mp4。80 条相机记录不等于已验证的 80 张训练图片。本次不对训练设备、用时、损失、PSNR、帧率、真实尺度等做无依据陈述。PLY 高斯数要用文件头二次核验。

## 2　避免覆盖用户本地工作

先检查本地是否已有相同的完整模型。有则复用只读副本。没有时在 D:\222 执行下列 PowerShell 逻辑。这里假设第一次创建 `outputs/class_talk`，若已存在则选择新目录，保持后续路径一致。Git fetch 更新远端跟踪引用，不切换当前分支。远端若发生更新仍以已核对的固定版本作为演示候选。网络失败时先检查 git cat-file 与队友提供的本地副本。

```powershell
$ErrorActionPreference = 'Stop'
$rev = '15ea1f577726920663cca3b98ca574f3ae7d710e'
$remote = git remote get-url origin
if ($LASTEXITCODE -ne 0 -or $remote -notmatch 'github\.com[:/]weiyucan/222(\.git)?/?$') { throw 'Check repository origin.' }
git cat-file -e "$rev^{commit}" 2>$null
if ($LASTEXITCODE -ne 0) {
    git fetch origin main
    if ($LASTEXITCODE -ne 0) { throw 'Fetch failed. Check local Room 2 copy.' }
}
git cat-file -e "$rev^{commit}"
if ($LASTEXITCODE -ne 0) { throw 'Missing pinned commit.' }
$root = Join-Path (Get-Location) 'outputs\class_talk'
$src = Join-Path $root 'source_room2'
if (Test-Path $src) { throw 'Pick an unused directory. Never overwrite an existing extraction.' }
New-Item -ItemType Directory -Path $src -Force | Out-Null
$zip = Join-Path $src 'room2.zip'
git archive --format=zip "--output=$zip" $rev -- 3D_shared
if ($LASTEXITCODE -ne 0) { throw 'Archive failed.' }
Expand-Archive -LiteralPath $zip -DestinationPath $src
$ply = Join-Path $src '3D_shared\gaussians\point_cloud\iteration_7000\point_cloud.ply'
if ((Get-Item $ply).Length -ne 85847971) { throw 'Model length mismatch.' }
$blob = git hash-object --no-filters -- $ply
if ($LASTEXITCODE -ne 0 -or $blob -ne '0039013be76d4874b8bf0e5145377b298348b56c') { throw 'Model identity mismatch.' }
```

只复制所需模型和查看器到演示站的 `room2/`。保留干净提取本作为参考，禁止直接改原件。不要把整个归档作为可公开下载资源。读取 PLY 时以二进制模式逐行读头部至 end_header，确认 vertex 数和实际高斯属性，避免把 86 MB 二进制按普通文本读取。禁止用普通点云渲染器替代 3DGS。

## 3　演示依赖离线化

- 沿用原版 Three.js 0.160.0 和 @mkkellogg/gaussian-splats-3d 0.4.7。优先从本机缓存、官方包或原文件指向的相同版本获取所需模块，放到演示站本地 vendor 目录，保留许可。只改演示副本的 importmap、动态 import 与必要相对引用。检查所有递归依赖与 Worker，不能只替换一处 CDN 链接。
- 保持原有 sharedMemoryForWorkers=false 与 sphericalHarmonicsDegree=2，作为初始兼容配置。不要在讲稿里把二阶渲染设置说成模型训练的最高阶。检查 .mjs 用 JS MIME、.json 正常响应、.ply 为真实二进制。先用 Edge WebGL2 真实渲染。运行不依赖 NVIDIA 训练栈。若渲染性能低，可先降低展示画布像素比与分辨率，使用真实截图或录屏替代实时移动，不替换原模型。
- 不运行 `tour.py`。它依赖独立训练工程，还可能覆盖同名文件。可在成功加载的真实浏览器内用 Playwright 录制一段 12–18 秒的真实本机漫游，静音且不含调试 UI。与全景演示视频分开。不对已经录好的全景 webm 误标为 Room 2。
- 使用同源 iframe 时先绑定消息监听。原来的 room-ready 仅在子窗口派发。可在副本里显式 postMessage 到准确父 origin，父页校验 event.origin 和 event.source，另查 contentWindow.roomViewer 兜底。需等待模型有可见像素再解除海报。父页置于讲者模式或打印模式时禁用模型实例。用户第一次点击前按需预取，不在开场启动多个 WebGL 上下文。通过本机浏览器实测后选择预热时机，避免与第 4 页全景同时占满显存。
- 不可用时按“实际模型预录 → 实际 A/B 静帧 → cameras.json 的视角分布图与明确的未加载说明”降级。若一张真实图都没渲染出来，请排查离线模块、路径、MIME、WebGL2、加载及控制台。不得拿全景实验室图充当 Room 2。

## 4　镜头与真实相机轨迹

文件 position 是相机中心。rotation 第一、二、三列分别指向右、下、前。沿用原查看器约定，Three.js 初始位置为 position，向上为第二列的负值，目标为 position 加第三列。不要把 position 误当成世界到相机的平移项。

已按原脚本对 img_name 排序，计算相邻位置距离与相对旋转角。距离大于中位数五倍或旋转大于 0.65 弧度时分段，至少 4 个相机才保留。可先试以下片段。索引以排序后 0 起算，含首尾。

| 排序索引 | img_name 范围 | 参考视角数 |
|---|---|---:|
| 47–65 | 000134.png 到 000152.png | 19 |
| 66–79 | 000153.png 到 000167.png | 14 |
| 34–43 | 000121.png 到 000130.png | 10 |

它们是几何上连续的候选，尚未通过肉眼画面验收。第 65 与 66 号之间存在位置跳跃，禁止将两段直接平滑串联。img_name 仅用作相机记录标识，勿尝试把它当作本仓库中的图片 URL。不要让摄像机沿整个 80 帧数组飞越场景。

**课堂最稳的镜头**　先在本机保存这些候选片段的起中末帧缩略图与首相机视图。选择结构清晰、前后景边缘可辨、漂浮伪影少的一处。尽量固定观察方向与视场，尝试沿局部右向做小幅平移，同时移动观察目标，控制器同步更新。位移按邻近相机基线的合理比例试探，不能描述为米。若横移超出安全范围，改用实际相邻参考视点。定下 2–3 个可复位镜头，避免课堂上靠手感找角度。若视角变换涉及插值，采用旋转四元数最短弧插值，避免直接逐元素插值旋转矩阵。不要对静帧做伪三维运动。

**第 7 页视角图**　从 80 个真实相机中心取主平面投影或直观的三维轴测投影，标注“相对坐标投影”，保持横纵等比例。根据参考文件的相邻距离与相对转角断开跳跃处；不确定的顺序只画点，不画连续轨迹。检查点数和方向，使用与第 10 页同一镜头配色高亮选中视角。额外计算若不可靠就只保留相机中心分布。严禁绘制虚构的房间平面图。

**答辩来源**　模型与相机来源见本页固定提交。3DGS 原理可引用 https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/ 。reveal.js 官方仓库 https://github.com/hakimel/reveal.js 。
