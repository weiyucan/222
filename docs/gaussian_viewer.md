# 三维高斯浏览与恢复

## 可复现来源

Room 2 来自 main 的 `15ea1f577726920663cca3b98ca574f3ae7d710e`。读取 `3D_shared/gaussians/point_cloud/iteration_7000/point_cloud.ply` 和同版 `gaussians/cameras.json`。项目内运行位置是 `outputs/visionspace_3d/scenes/room2`。只读包中的 `space3d` 是完整可恢复副本，包含封面、参考缩略图、模型、相机、许可证和预览资产。恢复时先复制到空目录，对照包内 checksums.json，保留旧目录再切换。

如需从头准备，在独立临时目录执行以下示例。Git archive 只读取指定提交。准备官方 npm 发布包的解压目录，不需全局安装。现有机器已有两份本地 package，可直接复用。

~~~powershell
git archive --format=zip --output=room-export.zip 15ea1f577726920663cca3b98ca574f3ae7d710e 3D_shared
Expand-Archive room-export.zip room-export
python vision_demo/install_scene.py room-export/3D_shared outputs/class_talk/packages --dest outputs/room-recovery
~~~

第二个参数也可指向其他离线目录，其中必须包含 `three-0.160.0/package` 和 `gaussian-splats-3d-0.4.7/package`。缺失时可在有网的准备机用 `npm pack three@0.160.0` 和 `npm pack @mkkellogg/gaussian-splats-3d@0.4.7`，分别解压到上述目录。安装器只复制 build 中的两个 ES 模块和许可证，将裸模块 three 改为相对路径，校验 package 名称、版本和 Room 2 固定 SHA-256。原依赖目录与模型原件均不修改。封面和参考图另从已验证备用包恢复，或从本机真实渲染器重拍。准备完成再使用 `outputs/visionspace_3d` 作为运行目录。

## 相机与渲染

`/demo#three/room2` 通过 `render.html?scene=room2` 打开无导航同源帧。模型使用原始高斯尺度、旋转、不透明度、颜色，按原版配置显示二阶球谐，禁用共享内存。PLY 载入器的透明度剔除阈值设为 0。本机实测加载 346155 个高斯。渲染页单独许可本机模块、Blob Worker 和 WebAssembly 编译。主页面没有开放外部脚本源。

按 img_name 排序，position 是中心，rotation 三列为右、下、前。Three.js 上方向取负第二列，目标为中心加第三列。完整复现首条相机后选序号 37，垂直视场角 46°。其余预设为 36、39、40、35。每次切换重建轻量 OrbitControls，更新目标及世界矩阵后强制深度排序，共用同一模型。按相邻距离超过中位数 5 倍或旋转角大于 0.65 弧度切段，漫游仅用 36 至 40 的连续片段往返。位置平滑插值，朝向用四元数 SLERP。拖动或滚轮会停止漫游。

下载百分比来自库回调，首帧以实际像素抽样判断。超时或 WebGL 丢失时可重试或查看带标记的静态图。退出时停止动画、销毁控制器、调用库的 dispose 并移除帧。观察位置偏离训练覆盖时可能出现模糊或空洞，使用复位或参考视角恢复。场景未标定物理尺度。
