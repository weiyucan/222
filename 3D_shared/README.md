# Room 2 交互展示

这是 version1/view_room2.cmd 指向的 room2_gpu 场景。只保留第 7000 步的完整 3D Gaussian Splatting 模型，共 346,155 个高斯。场景没有标定真实尺度，请勿用于尺寸测量。

## 快速预览

在本目录打开终端，使用 Python 3 启动静态服务器。

    python -m http.server 8000 --bind 127.0.0.1

用支持 WebGL 2 的浏览器访问 http://127.0.0.1:8000/ 。请勿直接双击 HTML。页面从 jsDelivr 加载 Three.js 和 GaussianSplats3D，模型从本地读取。首次加载需读取约 86 MB，请等待加载完成。左键拖动旋转，右键拖动平移，滚轮缩放。按 Ctrl+C 停止服务器。

## 接入已有界面

将整个目录放在应用的静态资源目录下，保持目录层级。例如挂载到 /3D_shared/ 后可嵌入以下组件。

    <iframe title="房间漫游" src="/3D_shared/index.html"
            style="width:100%;height:70vh;border:0"></iframe>

- index.html 定义依赖版本，viewer.mjs 初始化相机并加载模型。离线部署时将两个 CDN 模块保存到本地，分别替换 importmap 和动态 import 的地址。服务器应以 JavaScript 类型提供 .mjs。
- 同源父页面可通过 iframe 元素的 contentWindow.roomViewer 访问实例。子窗口初始化完成后在自身 window 上触发 room-ready。需要可靠通知父页面时，在 viewer.mjs 触发事件处调用 parent.postMessage 并指定父页面的实际 origin。
- 如已有 3DGS 渲染器，直接读取 gaussians/point_cloud/iteration_7000/point_cloud.ply。普通点云查看器无法还原高斯外观。网页示例使用二阶球谐，模型文件保留全部参数。
- gaussians/cameras.json 包含 80 个参考视角。position 为相机中心，rotation 的三列依次朝右、下、前。Three.js 的上方向取第二列的负值，观察目标取中心加第三列。fx、fy 单位为像素。img_name 只用于排序，无需照片。

## 可选的 Python 漫游脚本

tour.py 从原工程复制，供参考轨迹分段、平滑和插值。网页无需运行它。若要生成 tour.mp4，需另备 NVIDIA CUDA、匹配的 PyTorch、NumPy、SciPy、FFmpeg，以及放在 third_party/gaussian-splatting 的 Graphdeco 源码和已安装的对应扩展。在本目录执行 python tour.py . 会覆盖同名视频。依赖和训练代码均未打包。

模型可呈现室内细节，公开部署前请确认场景分享范围。
