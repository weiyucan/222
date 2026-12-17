# 相机坐标与三维交接

原图只读。稳定 ID 是原始文件字节 SHA-256。encoded_size 是文件像素宽高，dimensions 是 EXIF 校正后宽高。所有图像点均以左上角像素中心为 (0,0)，右为 x 正，下为 y 正。缩放采用 (u+0.5)·sx−0.5，纵向同理。裁剪先扣左上角偏移，再按新分辨率变换 K。旋转图像必须同步更新坐标和宽高。

Hugin 的 PTO 是显示投影依据。panorama_orientation 为 Hugin 的 yaw、pitch、roll，单位度，参数按图像投向全景使用。正向由 pano_trafo 把原图点投到全景，反向使用 -r。不可将三个数直接代入其他库的任意欧拉角顺序。2:1 ERP 中心方位和俯仰为 0，水平向右增大，顶部 +90°，底部 −90°。方位范围按本次全景局部参考系解释。柱面纵坐标与俯仰的正切成比例，不具有完整球面面积。

针孔情况下 nominal_pinhole_K 的名义焦距为 w/(2 tan(hfov/2))，主点包含 Hugin 偏移，畸变是 Panotools 径向参数，模型与剪切单独记录。它是估计值。OpenCV 普通图使用 render_camera.K、render_camera.R，后者是 camera_to_panorama 旋转，不能与另一个 PTO 的留出结果混用。

双向验证按目标图宽度换算为 1500 像素宽的误差。4000 像素宽原片的 4 px 门槛约等于 10.67 原图像素。每方向至少 9 点，超过 4 px 或投影无效的比例不高于 25%。两方向都满足才计一条通过边。匹配图闭环、局部通过和全局通过分别解释。候选排序用的验证集不作外部盲测结论。

## 三维适配

未经独立重建时 R、t、pose_transform_direction 为空，pose_valid、translation_valid 为 false，scale_state 为 unknown。下游以自己的清单保存真实外参，推荐右手相机坐标 x 右、y 下、z 前，T_camera_from_world 定义为 Xc = R Xw + t，相机中心 Cw = −Rᵀt。尺度标 relative，或有实测基准时标 metric 并给单位。不要填零平移或把全景旋转写成真值。

只通过 project_views(manifest, group) 读取指定用途的 original_rgb。深度估计、SfM、3DGS 各自维护相机解和输出目录。全景、插值、网格变形、AI 修补及其蒙版都不能进入训练原图集合。
