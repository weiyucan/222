// The page works against two back ends:
//  - the Python server in app.py (POST api/stitch), when it is running;
//  - the same Python modules executed inside a Web Worker through Pyodide
//    (CPython + OpenCV compiled to WebAssembly) when there is no server,
//    which is how the GitHub Pages deployment runs. The worker (static/
//    worker.js) keeps Pyodide off the main thread so the page never freezes;
//    see that file for the runtime/package/module loading it owns.
// Both return the same shape: { metrics, files: { panorama, keypoints, ... } }.
// On failure both return { ok: false, error: "<English message>", code: "<code>", details }
// the UI maps the code onto a localized message and falls back to the raw
// English text when a code is not recognized.

// Longest input side used in the browser; SIFT in WebAssembly is a few times
// slower than native, and this keeps a run reasonably fast.
const BROWSER_MAX_SIDE = 1400;
// "Your photos" accepts this many images, in any order; the pipeline itself
// recovers the left-to-right arrangement.
// Photos larger than this on the long side are shrunk in the browser before
// they are sent anywhere: the pipeline downscales to this size anyway, and a
// 24-megapixel phone photo would otherwise cost 70 MB of memory per image to
// decode in the worker (or a 40 MB upload to the server). Decoding through
// createImageBitmap also applies the EXIF orientation.
const UPLOAD_MAX_SIDE = 2400;
const MIN_PHOTOS = 2;
const MAX_PHOTOS = 6;
const MAX_SELECTED_BYTES = 39 * 1024 * 1024;
// Mirror of panorama_stitching.pipeline.EXAMPLES for the server-less mode (a
// test keeps the two lists in sync). Keep this one entry per line: a test
// regex-parses these fields.
const STATIC_EXAMPLES = [
  { id: "clock", title: "Clock tower", folder: "images/Clock", files: ["sol1.jpg", "sag1.jpg"] },
  { id: "school", title: "School yard", folder: "images/SchoolImage", files: ["sol2.jpg", "sag2.jpg"] },
  { id: "street", title: "Pont du Gard", folder: "images/test1", files: ["s1.jpg", "s2.jpg"] },
  { id: "balcony", title: "Balcony sweep", folder: "images/BalconySweep", files: ["photo_1.jpg", "photo_2.jpg", "photo_3.jpg", "photo_4.jpg", "photo_5.jpg", "photo_6.jpg"] },
];

const LANG_STORAGE_KEY = "panorama-lang";

// ------------------------------------------------------------------ i18n ---

// Flat, dot-namespaced keys (no nested lookup) so t() stays a single object
// access. Error-code messages live in the same table under "error.<code>".
const STRINGS = {
  en: {
    "hero.eyebrow": "Computer Vision",
    "hero.intro": "A visual interface that runs SIFT, FLANN, RANSAC and feather blending on a single screen.",
    "hero.langAriaLabel": "Language",

    "controls.heading": "Input",
    "controls.modeAriaLabel": "Input mode",
    "mode.upload": "Your photos",
    "mode.example": "Demo sets",

    "upload.zoneTitle": "Add photos",
    "upload.zoneCta": "Click or drag photos here",
    "upload.hint": "Add 2 to 6 overlapping photos in any order; the arrangement is detected automatically.",
    "upload.counter": "{count} / {max} photos",
    "upload.removeAriaLabel": "Remove photo {index}",
    "upload.invalidFile": "Please choose image files.",

    "example.datasetLabel": "Dataset",
    "example.photoCaption": "Photo {index}",
    "example.photoAlt": "Demo photo {index}",

    "actions.run": "Create panorama",
    "actions.running": "Running…",
    "actions.cancel": "Cancel",

    "status.ready": "Ready",
    "status.browserReady": 'No server detected: the computation runs in your browser. Click "Create panorama" to start.',
    "status.needPhotos": "Please add between 2 and 6 photos.",
    "status.preparingPhotos": "Preparing the photos…",
    "status.projectionNote": " · cylindrical projection",
    "status.computingServer": "Computing SIFT points, matches and homography…",
    "status.done": "Panorama ready: {width} x {height}px",
    "status.downscaleNote": " (inputs downscaled to {percent}%)",
    "status.browserNote": " · computed in your browser",
    "status.cancelled": "Cancelled.",
    "status.exampleMissing": "The selected demo pair was not found.",
    "status.examplesFailed": "Could not fetch the demo pairs.",
    "status.stitchFailed": "Could not complete the operation.",

    // Reported while the in-browser (Web Worker + Pyodide) pipeline runs, in
    // the fixed order runtime -> packages -> modules -> inputs -> features ->
    // matching -> homography -> blending -> saving. The first four are the
    // worker's own setup steps (1-4 of 4); the last five report the step and
    // total the Python pipeline computed for the whole photo set (see
    // static/worker.js). The first stages are skipped once the runtime is
    // already warm.
    "stage.runtime": "Loading the Python runtime ({step}/{total})…",
    "stage.packages": "Loading NumPy and OpenCV ({step}/{total})…",
    "stage.modules": "Loading the panorama pipeline ({step}/{total})…",
    "stage.inputs": "Preparing the input photos ({step}/{total})…",
    "stage.features": "Detecting SIFT features ({step}/{total})…",
    "stage.matching": "Matching photos ({step}/{total})…",
    "stage.homography": "Estimating homography with RANSAC ({step}/{total})…",
    "stage.blending": "Blending the panorama ({step}/{total})…",
    "stage.saving": "Saving the results ({step}/{total})…",

    "results.eyebrow": "Result",
    "results.heading": "Stitched panorama",
    "results.download": "Download panorama",
    "results.empty": "Your panorama will appear here",
    "results.detailsHeading": "Pipeline details",
    "results.tabsAriaLabel": "Intermediate images",
    "results.panoramaAlt": "Stitched panorama result",
    "results.detailAlt": "Intermediate pipeline image",

    "metrics.keypoints": "Total keypoints",
    "metrics.pairs": "Pairs used",
    "metrics.pairsValue": "{used} of {evaluated} evaluated",
    "metrics.inliers": "RANSAC inliers",
    "metrics.order": "Detected order",

    "tabs.matchesPair": "Matches {i}+{j}",
    "tabs.ransacPair": "RANSAC {i}+{j}",
    "tabs.keypointsImage": "Keypoints {i}",

    "error.image_unreadable": "The image could not be read.",
    "error.not_enough_features": "Not enough distinctive points were found in one of the photos.",
    "error.not_enough_matches": "Not enough matching points were found between the photos.",
    "error.homography_failed": "Could not compute a valid transform between the photos.",
    "error.degenerate_homography": "The computed transform was degenerate; try photos with more overlap.",
    "error.output_write_failed": "The result could not be saved.",
    "error.example_not_found": "The selected demo pair was not found.",
    "error.form_invalid": "The submitted form was invalid.",
    "error.upload_missing": "Please add at least 2 photos.",
    "error.upload_not_image": "The uploaded file is not a readable image.",
    "error.upload_too_large": "The uploaded file is too large.",
    "error.too_few_images": "Please add at least 2 photos.",
    "error.too_many_images": "You can add at most 6 photos.",
    "error.image_not_connected": "One of the photos does not overlap with the others.",
    "error.pyodide_failed": "Could not load Python and OpenCV in your browser; check your connection.",
    "error.fetch_failed": "Could not fetch one of the required files; check your connection.",
    "error.unexpected": "An unexpected error occurred.",
    "error.heic_unsupported":
      "HEIC photos could not be decoded here. Export them as JPEG (iPhone: Settings > Camera > Formats > Most Compatible), use Safari, or install the optional HEIC support on the server.",
    "error.pairSuffix": " (photos {i} and {j})",
    "error.imageSuffix": " (photo {i})",
  },
  tr: {
    "hero.eyebrow": "Bilgisayarlı Görü",
    "hero.intro": "SIFT, FLANN, RANSAC ve feather blending adımlarını tek ekranda çalıştıran görsel bir arayüz.",
    "hero.langAriaLabel": "Dil",

    "controls.heading": "Girdi",
    "controls.modeAriaLabel": "Girdi modu",
    "mode.upload": "Fotoğraflarınız",
    "mode.example": "Örnek setler",

    "upload.zoneTitle": "Fotoğraf ekleyin",
    "upload.zoneCta": "Tıklayın veya fotoğrafları buraya sürükleyin",
    "upload.hint": "Herhangi bir sırada, 2 ile 6 arasında örtüşen fotoğraf ekleyin; düzen otomatik olarak tespit edilir.",
    "upload.counter": "{count} / {max} fotoğraf",
    "upload.removeAriaLabel": "{index}. fotoğrafı kaldır",
    "upload.invalidFile": "Lütfen görsel dosyaları seçin.",

    "example.datasetLabel": "Veri seti",
    "example.photoCaption": "Fotoğraf {index}",
    "example.photoAlt": "Örnek fotoğraf {index}",

    "actions.run": "Panorama Oluştur",
    "actions.running": "Çalışıyor…",
    "actions.cancel": "İptal",

    "status.ready": "Hazır",
    "status.browserReady": 'Sunucu bulunamadı: işlem tarayıcınızda yapılır. Başlamak için "Panorama Oluştur"a tıklayın.',
    "status.needPhotos": "Lütfen 2 ile 6 arasında fotoğraf ekleyin.",
    "status.preparingPhotos": "Fotoğraflar hazırlanıyor…",
    "status.projectionNote": " · silindirik projeksiyon",
    "status.computingServer": "SIFT noktaları, eşleşmeler ve homografi hesaplanıyor…",
    "status.done": "Panorama hazır: {width} x {height}px",
    "status.downscaleNote": " (girdiler %{percent} boyuta küçültüldü)",
    "status.browserNote": " · tarayıcıda hesaplandı",
    "status.cancelled": "İptal edildi.",
    "status.exampleMissing": "Seçilen örnek çift bulunamadı.",
    "status.examplesFailed": "Örnek çiftler alınamadı.",
    "status.stitchFailed": "İşlem tamamlanamadı.",

    "stage.runtime": "Python çalışma zamanı yükleniyor ({step}/{total})…",
    "stage.packages": "NumPy ve OpenCV yükleniyor ({step}/{total})…",
    "stage.modules": "Panorama işlem hattı yükleniyor ({step}/{total})…",
    "stage.inputs": "Girdi fotoğrafları hazırlanıyor ({step}/{total})…",
    "stage.features": "SIFT özellikleri tespit ediliyor ({step}/{total})…",
    "stage.matching": "Fotoğraflar eşleştiriliyor ({step}/{total})…",
    "stage.homography": "RANSAC ile homografi hesaplanıyor ({step}/{total})…",
    "stage.blending": "Panorama birleştiriliyor ({step}/{total})…",
    "stage.saving": "Sonuçlar kaydediliyor ({step}/{total})…",

    "results.eyebrow": "Sonuç",
    "results.heading": "Birleştirilmiş panorama",
    "results.download": "Panoramayı indir",
    "results.empty": "Panoramanız burada görünecek",
    "results.detailsHeading": "İşlem hattı ayrıntıları",
    "results.tabsAriaLabel": "Ara görseller",
    "results.panoramaAlt": "Birleştirilmiş panorama sonucu",
    "results.detailAlt": "Ara işlem görseli",

    "metrics.keypoints": "Toplam anahtar nokta",
    "metrics.pairs": "Kullanılan çift",
    "metrics.pairsValue": "{evaluated} çiftten {used} tanesi kullanıldı",
    "metrics.inliers": "RANSAC iç nokta",
    "metrics.order": "Tespit edilen sıra",

    "tabs.matchesPair": "Eşleşmeler {i}+{j}",
    "tabs.ransacPair": "RANSAC {i}+{j}",
    "tabs.keypointsImage": "Anahtar noktalar {i}",

    "error.image_unreadable": "Görsel okunamadı.",
    "error.not_enough_features": "Fotoğraflardan birinde yeterli sayıda belirgin nokta bulunamadı.",
    "error.not_enough_matches": "Fotoğraflar arasında yeterli eşleşme bulunamadı.",
    "error.homography_failed": "Fotoğraflar arasında geçerli bir dönüşüm hesaplanamadı.",
    "error.degenerate_homography": "Hesaplanan dönüşüm geçersiz (dejenere); daha fazla örtüşen fotoğraflar deneyin.",
    "error.output_write_failed": "Sonuç kaydedilemedi.",
    "error.example_not_found": "Seçilen örnek çift bulunamadı.",
    "error.form_invalid": "Gönderilen form geçersiz.",
    "error.upload_missing": "Lütfen en az 2 fotoğraf ekleyin.",
    "error.upload_not_image": "Yüklenen dosya okunabilir bir görsel değil.",
    "error.upload_too_large": "Yüklenen dosya çok büyük.",
    "error.too_few_images": "Lütfen en az 2 fotoğraf ekleyin.",
    "error.too_many_images": "En fazla 6 fotoğraf ekleyebilirsiniz.",
    "error.image_not_connected": "Fotoğraflardan biri diğerleriyle örtüşmüyor.",
    "error.pyodide_failed": "Python ve OpenCV tarayıcınıza yüklenemedi; bağlantınızı kontrol edin.",
    "error.fetch_failed": "Gerekli dosyalardan biri alınamadı; bağlantınızı kontrol edin.",
    "error.unexpected": "Beklenmeyen bir hata oluştu.",
    "error.heic_unsupported":
      "HEIC fotoğraflar burada çözülemedi. JPEG olarak dışa aktarın (iPhone: Ayarlar > Kamera > Biçimler > En Uyumlu), Safari kullanın veya sunucuya isteğe bağlı HEIC desteğini kurun.",
    "error.pairSuffix": " (fotoğraf {i} ve {j})",
    "error.imageSuffix": " (fotoğraf {i})",
  },
};

// Localized display titles for the fixed demo-pair ids; falls back to the
// backend-provided title (see STATIC_EXAMPLES / server) for unknown ids.
Object.assign(STRINGS.en, {
  "hero.subtitle": "Intelligent panorama stitching laboratory",
  "hero.credit": "Repository balcony example",
  "upload.formats": "JPG, PNG, WebP, BMP, HEIC",
  "upload.clear": "Clear",
  "upload.tooLarge": "Selected files exceed 39 MiB in total. Select fewer or smaller photos.",
  "upload.checking": "Checking photo files…",
  "example.notice": "These images are bundled repository examples for demonstration.",
  "settings.heading": "Stitch settings",
  "settings.workflow": "Stitching workflow",
  "settings.opencvMethod": "OpenCV method",
  "workflow.matching": "Feature matching and automatic ordering",
  "workflow.opencv": "OpenCV panorama and seam optimization",
  "workflow.both": "Compare workflows",
  "workflow.matching.help": "Choose how to score image connections and project the panorama.",
  "workflow.opencv.help": "OpenCV estimates camera alignment with spherical projection.",
  "workflow.both.help": "Apply the two selected methods to the same photos in the same input order.",
  "workflow.serverOnly": "OpenCV seam methods and cross-workflow comparison require the Python server.",
  "opencv.baseline": "OpenCV standard stitching",
  "opencv.baseline.help": "Uses OpenCV Stitcher's standard panorama composition.",
  "opencv.local-seam": "Local seam optimization",
  "opencv.local-seam.help": "Uses a single source in the lower part of overlaps to address foreground ghosting.",
  "projection.spherical": "Spherical projection",
  "actions.compareSeams": "Compare standard and local seam",
  "actions.compareWorkflows": "Run workflow comparison",
  "stage.opencv": "OpenCV is aligning and stitching the photos…",
  "results.opencvNote": "OpenCV stitching does not provide match counts or horizontal image order here.",
  "metrics.size": "Output size",
  "metrics.elapsed": "Processing time",
  "metrics.seconds": "{seconds} s",
  "error.opencv_stitch_failed": "OpenCV could not align all photos. Check that adjacent photos overlap sufficiently.",
  "error.opencv_canvas_limit": "The spherical output exceeded the canvas limit. Try a narrower sweep.",
  "settings.scoring": "Scoring algorithm",
  "settings.projection": "Projection",
  "settings.advanced": "Advanced experiment mode",
  "score.original": "Original inlier count",
  "score.improved": "Composite match confidence",
  "score.overlap_grid": "Overlap grid",
  "score.spatial_entropy": "Spatial entropy",
  "score.original.help": "Ranks image connections by the number of RANSAC inliers.",
  "score.improved.help": "Combines inlier count, inlier ratio, coverage and reprojection error.",
  "score.overlap_grid.help": "Measures feature coverage within the estimated overlap.",
  "score.spatial_entropy.help": "Uses the evenness of inlier distribution across the image grid.",
  "projection.auto": "Automatic",
  "projection.planar": "Planar",
  "projection.cylindrical": "Cylindrical",
  "projection.auto.help": "Uses planar for two images and cylindrical for three or more.",
  "projection.planar.help": "Projects all photos onto a shared plane. Suitable for narrower views.",
  "projection.cylindrical.help": "Projects photos onto a cylinder for wider sweeps.",
  "actions.compare": "Compare original and improved",
  "actions.retry": "Choose photos again",
  "status.uploading": "Uploading to the current server…",
  "status.requesting": "Requesting the repository example…",
  "status.comparing": "Comparison finished. {count}/2 panoramas generated.",
  "status.comparisonProgress": "{mode} ({current}/2) · {message}",
  "results.zoom": "View full size",
  "results.close": "Close image",
  "results.emptyHint": "Choose photos or an example, then start stitching.",
  "results.method": "SIFT features · FLANN matching · RANSAC filtering",
  "results.config": "{mode} · {projection}",
  "results.fallback": "Cylindrical projection could not complete. This result uses planar projection.",
  "results.inspect": "View match evidence",
  "results.success": "Panorama ready",
  "results.failure": "Stitching failed",
  "metrics.matches": "Good matches",
  "metrics.orderSource": "Input {index}: {name}",
  "error.network": "The local service could not be reached or the request was interrupted.",
  "backend.server": "Processing on the computer with Python and OpenCV",
  "backend.browser": "Processing on this device with Pyodide",
  "backend.unavailable": "Computer service unavailable. Reconnect to Wi-Fi and refresh this page.",
  "results.openOriginal": "Open original JPG",
  "error.response": "The service did not return a complete stitching result.",
  "error.upload_pixel_limit": "The decoded photos exceed the pixel limit. Choose smaller images.",
  "error.upload_timeout": "Uploading took too long. Try smaller images.",
  "error.job_timeout": "Stitching reached the time limit. Try fewer or smaller images.",
  "error.server_busy": "A stitch is already running. Try again when it finishes.",
});

STRINGS.zh = {
  "hero.eyebrow": "计算机视觉课程实验",
  "hero.subtitle": "智能全景图像拼接实验平台",
  "hero.intro": "上传 2–6 张有重叠的照片，选择评分与投影方式。系统会恢复图像排列、生成全景，并保留匹配证据。",
  "hero.langAriaLabel": "界面语言",
  "hero.credit": "背景图来自仓库阳台示例",
  "controls.heading": "实验设置",
  "controls.modeAriaLabel": "照片来源",
  "mode.upload": "上传照片",
  "mode.example": "体验示例",
  "upload.zoneCta": "点击选择或拖入照片",
  "upload.formats": "JPG、PNG、WebP、BMP、HEIC",
  "upload.counter": "已选 {count} / {max} 张",
  "upload.hint": "相邻照片建议重叠 30%–50%。过大的图片可能缩小后处理。",
  "upload.removeAriaLabel": "移除第 {index} 张照片",
  "upload.invalidFile": "请选择可用的 JPG、PNG、WebP、BMP 或 HEIC 图片。",
  "upload.tooLarge": "所选文件总大小超过 39 MiB，请减少照片或选用较小的文件。",
  "upload.clear": "清空",
  "upload.checking": "正在检查照片文件…",
  "example.datasetLabel": "选择示例",
  "example.photoCaption": "照片 {index}",
  "example.photoAlt": "示例照片 {index}",
  "example.notice": "图片来自开源仓库示例，仅用于演示。",
  "settings.heading": "拼接设置",
  "settings.workflow": "拼接流程",
  "settings.opencvMethod": "OpenCV 拼接方法",
  "workflow.matching": "特征匹配与自动排序",
  "workflow.opencv": "OpenCV 全景与接缝优化",
  "workflow.both": "跨流程对比",
  "workflow.matching.help": "可选择图像连边评分和全景投影方式。",
  "workflow.opencv.help": "由 OpenCV 估计相机位置关系，并使用球面投影。",
  "workflow.both.help": "对同一组照片按相同输入顺序运行下方选中的两种方法。",
  "workflow.serverOnly": "OpenCV 接缝方案和跨流程对比由电脑端 Python 服务提供。",
  "opencv.baseline": "OpenCV 标准拼接",
  "opencv.baseline.help": "采用 OpenCV Stitcher 的标准全景合成。",
  "opencv.local-seam": "局部接缝优化",
  "opencv.local-seam.help": "在画面下方的重叠区域优先使用单张照片，尝试减少近景重影。",
  "projection.spherical": "球面投影",
  "actions.compareSeams": "对比标准与局部接缝",
  "actions.compareWorkflows": "开始对比两套流程",
  "stage.opencv": "OpenCV 正在估计相机关系并拼接全景…",
  "results.opencvNote": "此流程提供全景图与耗时，匹配统计和恢复顺序可在特征匹配流程中查看。",
  "metrics.size": "输出尺寸",
  "metrics.elapsed": "处理耗时",
  "metrics.seconds": "{seconds} 秒",
  "error.opencv_stitch_failed": "OpenCV 无法对齐整组照片，请检查相邻照片是否有足够重叠。",
  "error.opencv_canvas_limit": "球面全景画布超出大小限制，请尝试视角范围更小的照片组。",
  "settings.scoring": "评分算法",
  "settings.projection": "投影方式",
  "settings.advanced": "高级实验模式",
  "score.original": "原始内点数排序",
  "score.improved": "综合匹配置信度排序",
  "score.overlap_grid": "重叠区域网格评分",
  "score.spatial_entropy": "空间熵评分",
  "score.original.help": "用 RANSAC 内点数为图像连接评分。",
  "score.improved.help": "结合内点数、内点率、空间覆盖和重投影误差。",
  "score.overlap_grid.help": "在估计的重叠区域内衡量匹配点覆盖。",
  "score.spatial_entropy.help": "用全图网格中的内点分布均匀程度计算覆盖。",
  "projection.auto": "自动选择",
  "projection.planar": "平面投影",
  "projection.cylindrical": "柱面投影",
  "projection.auto.help": "两张照片用平面，三张及以上优先尝试柱面。",
  "projection.planar.help": "将照片对齐到同一平面，适用于较窄的视角。",
  "projection.cylindrical.help": "将照片投影到柱面，适用于宽视角扫拍。",
  "actions.run": "开始智能拼接",
  "actions.running": "正在处理…",
  "actions.cancel": "取消任务",
  "actions.compare": "对比实验",
  "actions.retry": "重新选择照片",
  "status.ready": "可以开始选择照片",
  "status.browserReady": "在浏览器中处理，照片留在本机。",
  "status.needPhotos": "请添加 2–6 张照片。",
  "status.preparingPhotos": "正在准备照片…",
  "status.uploading": "正在上传到当前服务…",
  "status.requesting": "正在请求仓库示例…",
  "status.computingServer": "正在等待服务端处理结果…",
  "status.done": "拼接完成 · {width} × {height} 像素",
  "status.downscaleNote": " · 输入缩放至 {percent}%",
  "status.preparedDownscale": " · 已在上传前缩小部分照片",
  "status.projectionNote": "",
  "status.browserNote": " · 浏览器本机计算",
  "status.cancelled": "已取消拼接。",
  "status.exampleMissing": "所选示例不存在。",
  "status.examplesFailed": "无法加载示例列表。",
  "status.stitchFailed": "拼接未完成。",
  "status.comparing": "对比完成，生成 {count}/2 张全景。",
  "status.comparisonProgress": "{mode}（{current}/2） · {message}",
  "stage.runtime": "正在加载浏览器 Python 运行时…",
  "stage.packages": "正在加载 NumPy 与 OpenCV…",
  "stage.modules": "正在加载拼接模块…",
  "stage.inputs": "正在读取输入照片…",
  "stage.features": "正在分析 SIFT 特征…",
  "stage.matching": "正在匹配特征并评估图像连接…",
  "stage.homography": "正在计算几何变换…",
  "stage.blending": "正在拼接和融合全景…",
  "stage.saving": "正在保存全景结果…",
  "results.eyebrow": "全景预览",
  "results.heading": "拼接结果",
  "results.download": "下载 JPG",
  "results.zoom": "查看大图",
  "results.close": "关闭大图",
  "results.empty": "等待生成全景图",
  "results.emptyHint": "选择照片或仓库示例，然后开始拼接。",
  "results.detailsHeading": "匹配证据",
  "results.tabsAriaLabel": "查看不同配准证据",
  "results.panoramaAlt": "拼接生成的完整全景图",
  "results.detailAlt": "图像特征或匹配连线",
  "results.config": "{mode} · {projection}",
  "results.fallback": "柱面投影未完成，本次已回退到平面投影。",
  "results.inspect": "查看匹配证据",
  "results.success": "已生成全景",
  "results.failure": "拼接失败",
  "results.method": "SIFT 特征 · FLANN 匹配 · RANSAC 几何筛选",
  "metrics.keypoints": "特征点",
  "metrics.matches": "有效匹配",
  "metrics.inliers": "RANSAC 内点",
  "metrics.order": "恢复顺序",
  "metrics.orderSource": "输入照片 {index}：{name}",
  "tabs.matchesPair": "匹配 {i}–{j}",
  "tabs.ransacPair": "RANSAC 内点 {i}–{j}",
  "tabs.keypointsImage": "特征点 {i}",
  "error.image_unreadable": "照片无法读取，请确认能正常打开后重选。",
  "error.not_enough_features": "照片缺少可识别的细节，请尝试更清晰且有纹理的照片。",
  "error.not_enough_matches": "匹配点不足，请检查相邻照片的重叠范围。",
  "error.homography_failed": "无法对齐照片，请确认拍摄场景一致且相机移动较小。",
  "error.degenerate_homography": "图像变换超出安全范围。宽视角照片可尝试柱面投影。",
  "error.output_write_failed": "保存结果失败，请检查本地服务的写入权限或磁盘空间。",
  "error.example_not_found": "找不到所选的示例。",
  "error.form_invalid": "提交的参数无效，请刷新页面后重试。",
  "error.upload_missing": "请至少添加 2 张照片。",
  "error.upload_not_image": "上传文件不是可读取的照片。",
  "error.upload_too_large": "上传超过服务的 40 MiB 限制，请减少文件大小。",
  "error.too_few_images": "请至少添加 2 张照片。",
  "error.too_many_images": "一次最多选择 6 张照片。",
  "error.image_not_connected": "有照片无法与其他照片连接，请确认相邻画面有足够重叠。",
  "error.pyodide_failed": "浏览器计算组件未加载，请检查网络或使用本地服务。",
  "error.fetch_failed": "无法读取所需的文件，请检查连接。",
  "error.unexpected": "拼接过程中遇到错误，请重新尝试。",
  "error.heic_unsupported": "此环境无法读取 HEIC，请先导出 JPG 或 PNG。",
  "error.network": "连接电脑服务中断。请检查同一 Wi-Fi 和电脑服务，再点击拼接重试。",
  "backend.server": "由电脑端 Python / OpenCV 处理",
  "backend.browser": "由当前浏览器处理（Pyodide）",
  "backend.unavailable": "电脑服务未连接。请检查 Wi‑Fi 和电脑服务后刷新页面。",
  "results.openOriginal": "打开原始 JPG",
  "error.response": "未收到完整的拼接结果，请重试。",
  "error.upload_pixel_limit": "解码后的照片超过像素限制，请缩小图片后重试。",
  "error.upload_timeout": "上传超时，请选用较小的照片后重试。",
  "error.job_timeout": "拼接已达到时限，请减少照片数量或使用较小的图片。",
  "error.server_busy": "当前已有拼接任务，请在任务结束后重试。",
  "error.pairSuffix": "（照片 {i}、{j}）",
  "error.imageSuffix": "（照片 {i}）",
};

const EXAMPLE_TITLES = {
  zh: { clock: "钟楼（2 张）", school: "校园（2 张）", street: "加尔桥（2 张）", balcony: "阳台扫拍（6 张）" },
  en: { clock: "Clock tower", school: "School yard", street: "Pont du Gard", balcony: "Balcony sweep (6 photos)" },
  tr: { clock: "Saat Kulesi", school: "Okul Bahçesi", street: "Pont du Gard", balcony: "Balkon taraması (6 fotoğraf)" },
};

function detectInitialLang() {
  try {
    const stored = localStorage.getItem(LANG_STORAGE_KEY);
    if (stored && Object.hasOwn(STRINGS, stored)) return stored;
  } catch (error) {
    // Storage unavailable (private mode, disabled cookies, ...): ignore.
  }
  return "zh";
}

function t(key, params) {
  const template = STRINGS[state.lang][key] ?? STRINGS.en[key] ?? key;
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (match, name) => (name in params ? String(params[name]) : match));
}

// An Error whose message is derived from an i18n key, so the status line can
// re-render it after a language switch instead of keeping a frozen string.
function localizedError(key, params) {
  const error = new Error(t(key, params));
  error.i18nKey = key;
  error.params = params;
  return error;
}

function localizedExampleTitle(example) {
  return EXAMPLE_TITLES[state.lang]?.[example.id] || example.title;
}

// ----------------------------------------------------------------- state ---

const state = {
  lang: detectInitialLang(),
  mode: "upload",
  examples: [],
  resultFiles: {},
  activeDetailTarget: null,
  lastMetrics: null,
  backend: null,
  running: false,
  checking: false,
  comparison: [],
  selectedComparison: null,
  cancelled: false,
  photos: [], // ordered list of { file, previewUrl }; order is just the
  // upload order shown in the grid, not a left-to-right claim - the
  // pipeline figures the arrangement out on its own.
  statusRenderer: () => t("status.ready"),
  statusIsError: false,
};

const els = {
  langButtons: document.querySelectorAll(".lang-btn"),
  modes: document.querySelectorAll(".mode"),
  examplePanel: document.querySelector("#examplePanel"),
  uploadPanel: document.querySelector("#uploadPanel"),
  exampleSelect: document.querySelector("#exampleSelect"),
  examplePreview: document.querySelector("#examplePreview"),
  dropZone: document.querySelector("#dropZone"),
  photosInput: document.querySelector("#photosInput"),
  photoCounter: document.querySelector("#photoCounter"),
  photoGrid: document.querySelector("#photoGrid"),
  clearPhotos: document.querySelector("#clearPhotos"),
  workflow: document.querySelector("#workflowSelect"),
  workflowHelp: document.querySelector("#workflowHelp"),
  matchingSettings: document.querySelector("#matchingSettings"),
  opencvSettings: document.querySelector("#opencvSettings"),
  opencvMethod: document.querySelector("#opencvMethod"),
  opencvHelp: document.querySelector("#opencvHelp"),
  scoring: document.querySelector("#scoringSelect"),
  projection: document.querySelector("#projectionSelect"),
  scoreHelp: document.querySelector("#scoreHelp"),
  projectionHelp: document.querySelector("#projectionHelp"),
  compareButton: document.querySelector("#compareButton"),
  retryButton: document.querySelector("#retryButton"),
  runButton: document.querySelector("#runButton"),
  runButtonLabel: document.querySelector("#runButtonLabel"),
  cancelButton: document.querySelector("#cancelButton"),
  progressBar: document.querySelector("#progressBar"),
  status: document.querySelector("#status"),
  backendMode: document.querySelector("#backendMode"),
  panoramaEmpty: document.querySelector("#panoramaEmpty"),
  panoramaImage: document.querySelector("#panoramaImage"),
  detailTabs: document.querySelector("#detailTabs"),
  detailImage: document.querySelector("#detailImage"),
  downloadButton: document.querySelector("#downloadButton"),
  mKeypoints: document.querySelector("#mKeypoints"),
  mMatches: document.querySelector("#mMatches"),
  mInliers: document.querySelector("#mInliers"),
  mOrder: document.querySelector("#mOrder"),
  resultConfig: document.querySelector("#resultConfig"),
  resultMethod: document.querySelector("#resultMethod"),
  fallbackNotice: document.querySelector("#fallbackNotice"),
  resultDetails: document.querySelector("#resultDetails"),
  detailConfig: document.querySelector("#detailConfig"),
  singlePreview: document.querySelector("#singlePreview"),
  singleMetrics: document.querySelector("#singleMetrics"),
  comparisonResults: document.querySelector("#comparisonResults"),
  zoomButton: document.querySelector("#zoomButton"),
  imageDialog: document.querySelector("#imageDialog"),
  zoomImage: document.querySelector("#zoomImage"),
  openOriginal: document.querySelector("#openOriginal"),
};

// A status renderer is a zero-arg function that calls t() itself, so it can
// be re-evaluated after a language switch instead of showing frozen text.
function setStatus(renderer, isError = false) {
  state.statusRenderer = renderer;
  state.statusIsError = isError;
  renderStatus();
}

function renderStatus() {
  els.status.textContent = state.statusRenderer();
  els.status.classList.toggle("error", state.statusIsError);
  els.retryButton.hidden = !state.statusIsError || state.running || state.checking;
}

function resolveErrorMessage(error) {
  let message;
  if (error && error.i18nKey) {
    message = t(error.i18nKey, error.params);
  } else if (error && error.code && STRINGS.en[`error.${error.code}`]) {
    message = t(`error.${error.code}`);
  } else {
    message = (error && error.message) || t("status.stitchFailed");
  }
  const details = error && error.details;
  if (details && Array.isArray(details.pair)) {
    message += t("error.pairSuffix", { i: details.pair[0], j: details.pair[1] });
  } else if (details && details.image != null) {
    message += t("error.imageSuffix", { i: details.image });
  }
  return message;
}

function withCacheBuster(url) {
  return url.startsWith("blob:") ? url : `${url}?t=${Date.now()}`;
}

function buildDoneMessage(metrics, backendName) {
  let message = t("status.done", { width: metrics.panoramaWidth, height: metrics.panoramaHeight });
  if (metrics.inputScale && metrics.inputScale < 1) {
    message += t("status.downscaleNote", { percent: Math.round(metrics.inputScale * 100) });
  }
  if (metrics.projection === "cylindrical") {
    message += t("status.projectionNote");
  }
  if (backendName === "browser") {
    message += t("status.browserNote");
  }
  return message;
}

// Shrinks a photo to UPLOAD_MAX_SIDE on its long side (JPEG, EXIF orientation
// applied). Anything the browser cannot decode (for example HEIC outside
// Safari) is passed through unchanged and left to the pipeline to reject.
function looksLikeHeic(file) {
  const type = (file.type || "").toLowerCase();
  return type === "image/heic" || type === "image/heif" || /\.(heic|heif|hif)$/i.test(file.name || "");
}

async function isSupportedPhoto(file) {
  const bytes = new Uint8Array(await file.slice(0, 32).arrayBuffer());
  const ascii = (start, end) => String.fromCharCode(...bytes.slice(start, end));
  return (bytes[0] === 0xff && bytes[1] === 0xd8 && bytes[2] === 0xff)
    || (bytes[0] === 0x89 && ascii(1, 8) === "PNG\r\n\x1a\n")
    || (ascii(0, 4) === "RIFF" && ascii(8, 12) === "WEBP")
    || (ascii(0, 2) === "BM" && bytes.length >= 14)
    || (ascii(4, 8) === "ftyp" && ["heic", "heix", "hevc", "hevx", "heis", "heim", "mif1", "msf1"]
      .some((brand) => ascii(8, 32).includes(brand)));
}

// canDefer: whether an undecodable file may be passed through untouched. The
// server may still decode HEIC with its optional decoder; the in-browser
// pipeline never can, so there the failure is reported right away.
async function shrinkForUpload(file, canDefer) {
  let bitmap;
  try {
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  } catch (error) {
    if (!canDefer && looksLikeHeic(file)) {
      const failure = new Error("HEIC photo cannot be decoded in this browser.");
      failure.code = "heic_unsupported";
      throw failure;
    }
    return file;
  }
  try {
    const longest = Math.max(bitmap.width, bitmap.height);
    if (longest <= UPLOAD_MAX_SIDE && (canDefer || !looksLikeHeic(file))) return file;
    const scale = Math.min(1, UPLOAD_MAX_SIDE / longest);
    const width = Math.round(bitmap.width * scale);
    const height = Math.round(bitmap.height * scale);
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    canvas.getContext("2d").drawImage(bitmap, 0, 0, width, height);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.92));
    if (!blob) return file;
    const name = file.name.replace(/\.[^.]+$/, "") + ".jpg";
    return new File([blob], name, { type: "image/jpeg" });
  } finally {
    bitmap.close?.();
  }
}

// ---------------------------------------------------------------- server ---

const serverBackend = {
  name: "server",

  async listExamples() {
    const response = await fetch("api/examples");
    if (!response.ok) throw localizedError("status.examplesFailed");
    return (await response.json()).examples;
  },

  async stitch(input, onProgress, compare = false) {
    const formData = new FormData();
    formData.append("mode", input.mode);
    formData.append("workflow", input.workflow);
    if (input.workflow === "matching" || compare === "workflows") {
      formData.append("scoring", input.scoring);
      formData.append("projection", input.projection);
    }
    if (input.workflow === "opencv" || compare === "workflows") {
      formData.append("opencv_method", input.opencvMethod);
    }
    if (compare) formData.append("compare", compare);
    if (input.mode === "example") {
      formData.append("example", input.exampleId);
    } else {
      input.files.forEach((file) => formData.append("images", file));
    }
    let response;
    try {
      response = await fetch("api/stitch", {
        method: "POST", body: formData, headers: { Accept: "application/x-ndjson" },
        credentials: "same-origin",
      });
    } catch (error) {
      throw localizedError("error.network");
    }
    const data = await readStitchResponse(response, onProgress);
    if (!data.ok) throw stitchError(data);
    if (compare) return data.runs.map((run) => run.ok
      ? { method: run.method || run.scoring, data: run }
      : { method: run.method || run.scoring, error: stitchError(run) });
    return data;
  },
};

function stitchError(data) {
  const error = new Error(data.error || "Stitching failed.");
  error.code = data.code || "unexpected";
  error.details = data.details || null;
  return error;
}

async function readStitchResponse(response, onProgress) {
  const type = response.headers.get("content-type") || "";
  let result;
  let pending = "";
  const readLines = (chunk, finished = false) => {
    pending += chunk;
    const lines = pending.split("\n");
    pending = finished ? "" : lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const message = JSON.parse(line);
      if (message.type === "stage") onProgress(message);
      else if (typeof message.ok === "boolean") result = message;
    }
  };
  try {
    if (!type.includes("application/x-ndjson")) {
      onProgress({ stage: "waiting" });
      result = await response.json();
    } else if (response.body?.getReader) {
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          readLines(decoder.decode(value, { stream: true }));
        }
        readLines(decoder.decode(), true);
      } finally {
        reader.releaseLock();
      }
    } else {
      readLines(await response.text(), true);
    }
  } catch (error) {
    throw localizedError(error instanceof SyntaxError ? "error.response" : "error.network");
  }
  if (!result && type.includes("application/x-ndjson")) throw localizedError("error.network");
  if (typeof result?.ok !== "boolean" || (result.ok && !result.files?.panorama
    && !(result.comparison && Array.isArray(result.runs) && result.runs.length === 2))) {
    throw localizedError("error.response");
  }
  return result;
}

// --------------------------------------------------------------- browser ---

// Runs the same panorama_stitching pipeline off the main thread, inside
// static/worker.js, so a several-second SIFT/RANSAC/blend pass never freezes
// the page. The worker owns Pyodide entirely (loading it is what the
// "runtime"/"packages"/"modules" status stages refer to); this object just
// starts the worker lazily, keeps it alive across runs, and turns its
// message protocol into the same { metrics, files } / thrown-Error(code)
// shape serverBackend uses.
const browserBackend = {
  name: "browser",
  worker: null,
  workerReady: null,
  workerResolveReady: null,
  workerRejectReady: null,
  pending: null,
  onProgress: null,
  jobCounter: 0,

  async listExamples() {
    return STATIC_EXAMPLES.map((example) => ({
      id: example.id,
      title: example.title,
      files: example.files.map((name) => `${example.folder}/${name}`),
    }));
  },

  createWorker() {
    const worker = new Worker("static/worker.js");
    worker.onmessage = (event) => this.handleMessage(event.data);
    worker.onerror = () => {
      const error = new Error("The browser worker failed unexpectedly.");
      error.code = "unexpected";
      this.failPending(error);
    };
    return worker;
  },

  failPending(error) {
    if (this.workerRejectReady) {
      const reject = this.workerRejectReady;
      this.workerResolveReady = null;
      this.workerRejectReady = null;
      reject(error);
    }
    if (this.pending) {
      const { reject } = this.pending;
      this.pending = null;
      reject(error);
    }
  },

  handleMessage(msg) {
    switch (msg.type) {
      case "ready":
        if (this.workerResolveReady) {
          this.workerResolveReady();
          this.workerResolveReady = null;
          this.workerRejectReady = null;
        }
        return;
      case "status":
        if (this.onProgress) this.onProgress(msg);
        return;
      case "result":
        if (this.pending && this.pending.id === msg.id) {
          const { resolve } = this.pending;
          this.pending = null;
          resolve({ metrics: msg.metrics, files: msg.files });
        }
        return;
      case "error": {
        const error = new Error(msg.message || "Stitching failed.");
        error.code = msg.code || "unexpected";
        error.details = msg.details || null;
        if (msg.id == null && this.workerRejectReady) {
          const reject = this.workerRejectReady;
          this.workerResolveReady = null;
          this.workerRejectReady = null;
          reject(error);
        } else if (this.pending && this.pending.id === msg.id) {
          const { reject } = this.pending;
          this.pending = null;
          reject(error);
        }
        return;
      }
      default:
        return;
    }
  },

  // Creates the worker on the very first call and reuses it afterwards, so a
  // second run skips straight to the "inputs" stage instead of reloading
  // Pyodide. A failed init discards the worker so the next run starts clean.
  async ensureWorker() {
    if (this.worker && this.workerReady) {
      await this.workerReady;
      return this.worker;
    }
    this.worker = this.createWorker();
    this.workerReady = new Promise((resolve, reject) => {
      this.workerResolveReady = resolve;
      this.workerRejectReady = reject;
    }).catch((error) => {
      this.worker = null;
      this.workerReady = null;
      throw error;
    });
    // The worker's own location (static/worker.js) is not the page's
    // location, so it needs the page's base URL to resolve
    // "panorama_stitching/*.py" and the demo-pair images the same way this
    // script does (both relative to the page, which also works one level
    // deep under a GitHub Pages project sub-path).
    const baseUrl = new URL(".", location.href).href;
    this.worker.postMessage({ type: "init", baseUrl });
    await this.workerReady;
    return this.worker;
  },

  // Terminates the worker outright (there is no cooperative-cancel message
  // in the protocol) and rejects whatever run was in flight; the next run
  // creates a fresh worker via ensureWorker().
  cancel() {
    if (this.worker) this.worker.terminate();
    this.worker = null;
    this.workerReady = null;
    this.failPending(localizedError("status.cancelled"));
    this.onProgress = null;
  },

  async stitch(input, onProgress) {
    let inputs;
    const transfer = [];

    if (input.mode === "example") {
      const example = STATIC_EXAMPLES.find((item) => item.id === input.exampleId);
      if (!example) throw localizedError("status.exampleMissing");
      inputs = example.files.map((name) => ({ url: `${example.folder}/${name}` }));
    } else {
      const buffers = await Promise.all(input.files.map((file) => file.arrayBuffer()));
      inputs = input.files.map((file, index) => ({ name: file.name, bytes: buffers[index] }));
      transfer.push(...buffers);
    }

    this.onProgress = onProgress;
    try {
      const worker = await this.ensureWorker();
      if (state.cancelled) throw localizedError("status.cancelled");
      const id = `job-${++this.jobCounter}`;
      const data = await new Promise((resolve, reject) => {
        this.pending = { id, resolve, reject };
        worker.postMessage({
          type: "stitch", id, inputs, maxSide: BROWSER_MAX_SIDE,
          scoring: input.scoring, projection: input.projection,
        }, transfer);
      });

      const toUrl = (buffer) => URL.createObjectURL(new Blob([buffer], { type: "image/jpeg" }));
      const files = {
        panorama: toUrl(data.files.panorama),
        keypoints: data.files.keypoints.map(toUrl),
        matches: data.files.matches.map(toUrl),
        ransac: data.files.ransac.map(toUrl),
        pairs: data.files.pairs,
      };
      return { metrics: data.metrics, files };
    } finally {
      this.onProgress = null;
    }
  },
};

async function pickBackend() {
  const expectedServer = document.querySelector('meta[name="panorama-backend"]')?.content === "server";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 4500);
  try {
    const response = await fetch(expectedServer ? "api/health" : "api/examples", {
      cache: "no-store", signal: controller.signal,
    });
    if (response.ok && (response.headers.get("content-type") || "").includes("json")) {
      const data = await response.json();
      if (expectedServer ? data.ok === true : Array.isArray(data.examples)) return serverBackend;
    }
  } catch (error) {
    // Static hosting can run the complete Python pipeline in the Worker.
  } finally {
    clearTimeout(timer);
  }
  if (expectedServer) throw localizedError("backend.unavailable");
  return browserBackend;
}

function renderBackendMode() {
  if (!state.backend) return;
  els.backendMode.textContent = t(`backend.${state.backend.name}`);
  els.backendMode.hidden = false;
}

// -------------------------------------------------------------------- UI ---

function setLang(lang) {
  if (!Object.hasOwn(STRINGS, lang)) return;
  state.lang = lang;
  try {
    localStorage.setItem(LANG_STORAGE_KEY, lang);
  } catch (error) {
    // Storage unavailable: the choice just won't persist across reloads.
  }
  renderAll();
}

function applyStaticTranslations() {
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-aria-label]").forEach((el) => {
    el.setAttribute("aria-label", t(el.dataset.i18nAriaLabel));
  });
  document.querySelectorAll("[data-i18n-alt]").forEach((el) => {
    el.alt = t(el.dataset.i18nAlt);
  });
}

function renderLangToggle() {
  els.langButtons.forEach((button) => {
    const active = button.dataset.lang === state.lang;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
}

function renderRunButton() {
  const workflow = els.workflow.value;
  const action = workflow === "both" ? "actions.compareWorkflows" : "actions.run";
  els.runButtonLabel.textContent = t(state.running ? "actions.running" : action);
  const uploadReady = state.mode !== "upload" || (state.photos.length >= MIN_PHOTOS && state.photos.length <= MAX_PHOTOS);
  const ready = state.backend && uploadReady && (state.mode === "upload" || Boolean(els.exampleSelect.value));
  const locked = state.running || state.checking;
  els.compareButton.hidden = workflow === "both";
  els.compareButton.textContent = t(workflow === "opencv" ? "actions.compareSeams" : "actions.compare");
  els.runButton.disabled = locked || !ready;
  els.compareButton.disabled = locked || !ready;
  [els.photosInput, els.clearPhotos, els.exampleSelect, els.workflow, els.scoring,
    els.projection, els.opencvMethod, ...els.modes].forEach((el) => {
    el.disabled = locked;
  });
  els.workflow.disabled = locked || state.backend?.name !== "server";
  els.photoGrid.querySelectorAll(".photo-remove").forEach((el) => { el.disabled = locked; });
  els.dropZone.setAttribute("aria-disabled", String(locked));
  els.progressBar.hidden = !state.running;
  els.cancelButton.hidden = !(state.running && state.backend && state.backend.name === "browser");
  renderStatus();
}

// The <progress> element is indeterminate whenever it has no value/max, which
// is what a fresh run should show until the first staged status arrives.
function resetProgress() {
  els.progressBar.removeAttribute("value");
  els.progressBar.removeAttribute("max");
}

function setProgress(step, total) {
  if (!step || !total) return;
  els.progressBar.max = total;
  els.progressBar.value = step;
}

function renderExampleOptions() {
  const previousValue = els.exampleSelect.value;
  els.exampleSelect.replaceChildren(...state.examples.map((example) => {
    const option = document.createElement("option");
    option.value = example.id;
    option.textContent = localizedExampleTitle(example);
    return option;
  }));
  const hasPrevious = state.examples.some((example) => example.id === previousValue);
  els.exampleSelect.value = hasPrevious ? previousValue : state.examples[0]?.id || "";
  refreshExamplePreview();
}

function renderAll() {
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : state.lang;
  applyStaticTranslations();
  renderLangToggle();
  renderPhotoGrid();
  renderExampleOptions();
  renderDetailTabs();
  renderSettingHelp();
  renderBackendMode();
  if (state.lastMetrics) {
    setMetrics(state.lastMetrics);
    renderResultNote(state.lastMetrics);
  }
  if (state.comparison.length) renderComparison();
  renderRunButton();
  renderStatus();
}

function setMode(mode) {
  state.mode = mode;
  els.modes.forEach((button) => {
    const active = button.dataset.mode === mode;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  els.uploadPanel.classList.toggle("hidden", mode !== "upload");
  els.examplePanel.classList.toggle("hidden", mode !== "example");
  renderRunButton();
}

function renderSettingHelp() {
  const workflow = els.workflow.value;
  els.matchingSettings.hidden = workflow === "opencv";
  els.opencvSettings.hidden = workflow === "matching";
  els.workflowHelp.textContent = t(state.backend?.name === "browser"
    ? "workflow.serverOnly"
    : `workflow.${workflow}.help`);
  els.scoreHelp.textContent = t(`score.${els.scoring.value}.help`);
  els.projectionHelp.textContent = t(`projection.${els.projection.value}.help`);
  els.opencvHelp.textContent = t(`opencv.${els.opencvMethod.value}.help`);
}

function refreshExamplePreview() {
  const example = state.examples.find((item) => item.id === els.exampleSelect.value);
  if (!example) return;
  els.examplePreview.replaceChildren();
  example.files.forEach((url, index) => {
    const figure = document.createElement("figure");
    const image = document.createElement("img");
    image.src = url;
    image.alt = t("example.photoAlt", { index: index + 1 });
    const caption = document.createElement("figcaption");
    caption.textContent = t("example.photoCaption", { index: index + 1 });
    figure.append(image, caption);
    els.examplePreview.appendChild(figure);
  });
}

// ------------------------------------------------------------- photo grid --

async function addPhotos(fileList) {
  if (state.running || state.checking) return;
  const incoming = Array.from(fileList || []);
  if (incoming.length === 0) return;
  state.checking = true;
  setStatus(() => t("upload.checking"));
  renderRunButton();
  try {
    let total = state.photos.reduce((size, photo) => size + photo.file.size, 0);
    let warning;
    for (const file of incoming) {
      if (state.photos.length >= MAX_PHOTOS) { warning = "error.too_many_images"; break; }
      if (total + file.size > MAX_SELECTED_BYTES) { warning = "upload.tooLarge"; continue; }
      if (!(await isSupportedPhoto(file))) { warning = "upload.invalidFile"; continue; }
      state.photos.push({ file, previewUrl: URL.createObjectURL(file) });
      total += file.size;
    }
    setStatus(() => t(warning || "status.ready"), Boolean(warning));
  } catch (error) {
    setStatus(() => t("error.image_unreadable"), true);
  } finally {
    state.checking = false;
    renderPhotoGrid();
  }
}

function removePhoto(index) {
  if (state.running || state.checking) return;
  const [removed] = state.photos.splice(index, 1);
  if (removed) URL.revokeObjectURL(removed.previewUrl);
  renderPhotoGrid();
}

function renderPhotoGrid() {
  els.photoGrid.replaceChildren(...state.photos.map((photo, index) => {
    const item = document.createElement("div");
    item.className = "photo-item";
    const number = document.createElement("span");
    number.className = "photo-index";
    number.textContent = index + 1;
    const image = document.createElement("img");
    image.className = "photo-thumb";
    image.src = photo.previewUrl;
    image.alt = "";
    const button = document.createElement("button");
    button.type = "button";
    button.className = "photo-remove";
    button.dataset.index = index;
    button.textContent = "×";
    button.setAttribute("aria-label", t("upload.removeAriaLabel", { index: index + 1 }));
    const filename = document.createElement("span");
    filename.className = "photo-filename";
    filename.textContent = photo.file.name;
    filename.title = photo.file.name;
    item.append(number, image, button, filename);
    return item;
  }));
  // Browsers other than Safari cannot render HEIC previews; show the format instead.
  els.photoGrid.querySelectorAll(".photo-thumb").forEach((image, index) => {
    image.addEventListener("error", () => {
      const fallback = document.createElement("div");
      fallback.className = "photo-thumb photo-thumb-fallback";
      const name = state.photos[index]?.file.name || "";
      fallback.textContent = (name.split(".").pop() || "?").toUpperCase().slice(0, 5);
      image.replaceWith(fallback);
    });
  });
  els.photoCounter.textContent = t("upload.counter", { count: state.photos.length, max: MAX_PHOTOS });
  els.clearPhotos.hidden = !state.photos.length;
  renderRunButton();
}

function wireDropZone(zoneEl) {
  ["dragenter", "dragover"].forEach((eventName) => {
    zoneEl.addEventListener(eventName, (event) => {
      event.preventDefault();
      zoneEl.classList.add("drag-over");
    });
  });
  ["dragleave", "dragend"].forEach((eventName) => {
    zoneEl.addEventListener(eventName, () => zoneEl.classList.remove("drag-over"));
  });
  zoneEl.addEventListener("drop", (event) => {
    event.preventDefault();
    zoneEl.classList.remove("drag-over");
    addPhotos(event.dataTransfer && event.dataTransfer.files);
  });
}

// ------------------------------------------------------------- results ui --

function setMetrics(metrics) {
  els.mKeypoints.textContent = formatNumber(metrics.totalKeypoints);
  els.mMatches.textContent = formatNumber(metrics.totalGoodMatches);
  els.mInliers.textContent = formatNumber(metrics.totalInliers);
  els.mOrder.textContent = metrics.order?.join(" → ") || "—";
  els.resultConfig.textContent = describeResult(metrics);
  els.detailConfig.textContent = describeResult(metrics);
  els.fallbackNotice.textContent = t("results.fallback");
  els.fallbackNotice.hidden = !metrics.projectionFallbackCode || state.comparison.length > 0;
}

function formatNumber(value) {
  return Number.isFinite(value) ? value.toLocaleString(document.documentElement.lang) : "—";
}

function describeResult(metrics) {
  return t("results.config", {
    mode: methodLabel(metrics.method || metrics.scoring), projection: t(`projection.${metrics.projection}`),
  });
}

function methodLabel(method) {
  return t(`${method === "baseline" || method === "local-seam" ? "opencv" : "score"}.${method}`);
}

function orderTooltip(data) {
  return (data.metrics.order || []).map((index) => t("metrics.orderSource", {
    index, name: data.inputNames[index - 1] || index,
  })).join("\n");
}

// Builds the chip list from the current result files: a "Matches i+j" and
// "RANSAC i+j" chip per stitched pair (in files.pairs order), then a
// "Keypoints k" chip per input photo.
function buildDetailTabs(files) {
  const tabs = [];
  (files.pairs || []).forEach(([i, j], index) => {
    tabs.push({ target: `matches:${index}`, label: t("tabs.matchesPair", { i, j }) });
    tabs.push({ target: `ransac:${index}`, label: t("tabs.ransacPair", { i, j }) });
  });
  (files.keypoints || []).forEach((_, index) => {
    tabs.push({ target: `keypoints:${index}`, label: t("tabs.keypointsImage", { i: index + 1 }) });
  });
  return tabs;
}

function detailUrl(target) {
  if (!target) return null;
  const [kind, indexText] = target.split(":");
  const index = Number(indexText);
  const files = state.resultFiles;
  if (kind === "matches") return files.matches && files.matches[index];
  if (kind === "ransac") return files.ransac && files.ransac[index];
  if (kind === "keypoints") return files.keypoints && files.keypoints[index];
  return null;
}

// Rebuilds the chip strip, re-localizing every label; keeps whatever chip
// was already selected (used on a language switch) or defaults to the first
// one (used right after a run).
function renderDetailTabs() {
  const tabs = buildDetailTabs(state.resultFiles);
  const activeTarget = tabs.some((tab) => tab.target === state.activeDetailTarget) ? state.activeDetailTarget : tabs[0]?.target || null;
  els.detailTabs.innerHTML = tabs
    .map((tab) => {
      const active = tab.target === activeTarget;
      return `<button class="tab${active ? " active" : ""}" type="button" role="tab" aria-selected="${active}" data-target="${tab.target}">${tab.label}</button>`;
    })
    .join("");
  state.activeDetailTarget = activeTarget;
}

function selectDetail(target) {
  const src = detailUrl(target);
  if (!src) return;
  state.activeDetailTarget = target;
  els.detailTabs.querySelectorAll(".tab").forEach((tab) => {
    const active = tab.dataset.target === target;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  els.detailImage.src = withCacheBuster(src);
  els.detailImage.hidden = false;
}

function releaseFiles(files) {
  Object.values(files)
    .flat()
    .filter((value) => typeof value === "string" && value.startsWith("blob:"))
    .forEach((url) => URL.revokeObjectURL(url));
}

function clearResults() {
  const files = new Set([state.resultFiles, ...state.comparison.filter((item) => item.data).map((item) => item.data.files)]);
  files.forEach(releaseFiles);
  state.comparison = [];
  state.selectedComparison = null;
  state.lastMetrics = null;
  state.resultFiles = {};
  state.activeDetailTarget = null;
  els.comparisonResults.hidden = true;
  els.comparisonResults.replaceChildren();
  els.panoramaImage.removeAttribute("src");
  els.panoramaImage.hidden = true;
  els.panoramaEmpty.hidden = false;
  els.singlePreview.hidden = false;
  els.singleMetrics.hidden = false;
  els.detailImage.hidden = true;
  els.detailImage.removeAttribute("src");
  els.resultDetails.hidden = true;
  els.resultConfig.hidden = true;
  els.resultMethod.hidden = true;
  els.fallbackNotice.hidden = true;
  els.downloadButton.hidden = true;
  els.downloadButton.removeAttribute("href");
  els.zoomButton.hidden = true;
  els.mOrder.removeAttribute("title");
  [els.mKeypoints, els.mMatches, els.mInliers, els.mOrder].forEach((el) => { el.textContent = "—"; });
}

function selectEvidence(data) {
  state.resultFiles = data.files;
  state.lastMetrics = data.metrics;
  state.activeDetailTarget = null;
  setMetrics(data.metrics);
  els.mOrder.title = orderTooltip(data);
  renderDetailTabs();
  els.resultDetails.hidden = !state.activeDetailTarget;
  if (state.activeDetailTarget) selectDetail(state.activeDetailTarget);
}

function setResult(data) {
  selectEvidence(data);
  els.panoramaEmpty.hidden = true;
  els.panoramaImage.hidden = false;
  els.panoramaImage.src = withCacheBuster(data.files.panorama);
  els.downloadButton.href = downloadUrl(data.files.panorama);
  els.downloadButton.hidden = false;
  els.zoomButton.hidden = false;
  els.resultConfig.hidden = false;
  renderResultNote(data.metrics);
}

function renderResultNote(metrics) {
  const opencv = metrics.workflow === "opencv";
  els.resultMethod.textContent = t(opencv ? "results.opencvNote" : "results.method");
  els.resultMethod.hidden = state.comparison.length > 0;
  els.singleMetrics.hidden = opencv || state.comparison.length > 0;
}

function showLarge(url) {
  if (!url) return;
  if (typeof els.imageDialog.showModal !== "function") {
    window.open(url, "_blank", "noopener");
    return;
  }
  els.zoomImage.src = url;
  els.openOriginal.href = url;
  els.imageDialog.showModal();
}

function downloadUrl(url) {
  if (!url.startsWith("/generated/")) return url;
  const target = new URL(url, location.href);
  target.searchParams.set("download", "1");
  return target.href;
}

function renderComparison() {
  els.singlePreview.hidden = true;
  els.singleMetrics.hidden = true;
  els.comparisonResults.hidden = false;
  els.comparisonResults.replaceChildren(...state.comparison.map((item) => {
    const card = document.createElement("article");
    card.className = "comparison-card";
    const heading = document.createElement("h3");
    heading.textContent = methodLabel(item.method);
    const status = document.createElement("p");
    status.className = item.data ? "comparison-success" : "comparison-error";
    card.append(heading, status);
    if (!item.data) {
      status.textContent = `${t("results.failure")} · ${resolveErrorMessage(item.error)}`;
      return card;
    }
    const { metrics, files } = item.data;
    status.textContent = `${t("results.success")} · ${t(`projection.${metrics.projection}`)}`;
    if (metrics.projectionFallbackCode) {
      const note = document.createElement("p");
      note.className = "fallback-notice";
      note.textContent = t("results.fallback");
      card.append(note);
    }
    const image = document.createElement("img");
    image.src = files.panorama;
    image.alt = t("results.panoramaAlt");
    card.append(image);
    const list = document.createElement("dl");
    const rows = [["size", `${metrics.panoramaWidth} × ${metrics.panoramaHeight}`]];
    if (Number.isFinite(item.data.elapsedSeconds)) {
      rows.push(["elapsed", t("metrics.seconds", { seconds: item.data.elapsedSeconds.toFixed(2) })]);
    }
    if (metrics.workflow !== "opencv") {
      rows.push(
        ["keypoints", formatNumber(metrics.totalKeypoints)], ["matches", formatNumber(metrics.totalGoodMatches)],
        ["inliers", formatNumber(metrics.totalInliers)], ["order", (metrics.order || []).join(" → ")],
      );
    }
    for (const [label, value] of rows) {
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = t(`metrics.${label}`);
      dd.textContent = value;
      if (label === "order") dd.title = orderTooltip(item.data);
      list.append(dt, dd);
    }
    const actions = document.createElement("div");
    actions.className = "comparison-actions";
    for (const [label, callback] of [
      ["zoom", () => showLarge(files.panorama)],
      ["inspect", () => {
        state.selectedComparison = item.method;
        selectEvidence(item.data);
        els.comparisonResults.querySelectorAll("[data-evidence]").forEach((button) => {
          button.setAttribute("aria-pressed", String(button.dataset.evidence === item.method));
        });
        els.resultDetails.scrollIntoView({ block: "nearest" });
      }],
    ]) {
      if (label === "inspect" && !files.pairs?.length && !files.keypoints?.length) continue;
      const button = document.createElement("button");
      button.className = "secondary-button";
      button.type = "button";
      button.textContent = t(`results.${label}`);
      if (label === "inspect") {
        button.dataset.evidence = item.method;
        button.setAttribute("aria-pressed", String(state.selectedComparison === item.method));
      }
      button.addEventListener("click", callback);
      actions.append(button);
    }
    const download = document.createElement("a");
    download.className = "download";
    download.href = downloadUrl(files.panorama);
    download.download = `panorama-${item.method}.jpg`;
    download.textContent = t("results.download");
    actions.append(download);
    card.append(list, actions);
    return card;
  }));
}

async function loadExamples() {
  state.examples = await state.backend.listExamples();
  renderExampleOptions();
}

async function runStitching(compare = false) {
  if (state.running || state.checking || !state.backend) return;

  const workflow = els.workflow.value;
  const comparison = workflow === "both" ? "workflows" : compare ? "1" : "";
  const input = {
    mode: state.mode,
    workflow: workflow === "opencv" ? "opencv" : "matching",
    opencvMethod: els.opencvMethod.value,
    projection: els.projection.value,
    scoring: els.scoring.value,
  };
  let inputNames;
  if (state.mode === "example") {
    input.exampleId = els.exampleSelect.value;
    const example = state.examples.find((item) => item.id === input.exampleId);
    inputNames = example?.files.map((url) => url.split("/").pop()) || [];
  } else {
    if (state.photos.length < MIN_PHOTOS || state.photos.length > MAX_PHOTOS) {
      setStatus(() => t("status.needPhotos"), true);
      return;
    }
    inputNames = state.photos.map((photo) => photo.file.name);
  }

  state.running = true;
  state.cancelled = false;
  clearResults();
  resetProgress();
  renderRunButton();

  try {
    let prepared = false;
    if (input.mode === "upload") {
      setStatus(() => t("status.preparingPhotos"));
      const canDefer = state.backend.name === "server";
      input.files = [];
      for (const photo of state.photos) {
        if (state.cancelled) break;
        const file = canDefer ? photo.file : await shrinkForUpload(photo.file, false);
        prepared ||= photo.file !== file && !looksLikeHeic(photo.file);
        input.files.push(file);
      }
    }
    const outputs = [];
    if (comparison && state.backend.name === "server") {
      setStatus(() => t(input.mode === "upload" ? "status.uploading" : "status.requesting"));
      const runs = await state.backend.stitch(input, (entry) => {
        const key = entry.stage === "waiting" ? "status.computingServer" : `stage.${entry.stage}`;
        setStatus(() => entry.run
          ? t("status.comparisonProgress", {
            mode: methodLabel(entry.method || entry.scoring), current: entry.run, message: t(key, entry),
          })
          : t(key, entry));
      }, comparison);
      for (const item of runs) {
        if (item.data) item.data.inputNames = inputNames;
        outputs.push(item);
      }
    } else for (const [index, scoring] of (compare ? ["original", "improved"] : [els.scoring.value]).entries()) {
      if (state.cancelled) break;
      resetProgress();
      const describe = (key, args) => setStatus(() => {
        const message = t(key, args);
        return compare ? t("status.comparisonProgress", { mode: t(`score.${scoring}`), current: index + 1, message }) : message;
      });
      if (state.backend.name === "server") describe(input.mode === "upload" ? "status.uploading" : "status.requesting");
      try {
        const data = await state.backend.stitch({ ...input, scoring }, (entry) => {
          const key = entry.stage === "waiting" ? "status.computingServer" : `stage.${entry.stage}`;
          describe(key, { step: entry.step, total: entry.total });
          setProgress(entry.barStep, entry.barTotal);
        });
        data.inputNames = inputNames;
        outputs.push({ method: data.method || scoring, data });
      } catch (error) {
        if (!compare) throw error;
        outputs.push({ method: scoring, error });
      }
    }
    if (state.cancelled) {
      outputs.forEach((item) => { if (item.data) releaseFiles(item.data.files); });
      setStatus(() => t("status.cancelled"));
    } else if (comparison) {
      state.comparison = outputs;
      const successful = outputs.filter((item) => item.data);
      const first = successful.find((item) => item.data.files.pairs?.length || item.data.files.keypoints?.length);
      if (first) {
        state.selectedComparison = first.method;
        selectEvidence(first.data);
      }
      renderComparison();
      setStatus(() => t("status.comparing", { count: successful.length }), successful.length < 2);
    } else {
      const data = outputs[0].data;
      setResult(data);
      setStatus(() => buildDoneMessage(data.metrics, state.backend.name)
        + (prepared ? t("status.preparedDownscale") : ""));
    }
  } catch (error) {
    setStatus(() => state.cancelled ? t("status.cancelled") : resolveErrorMessage(error), !state.cancelled);
  } finally {
    state.running = false;
    resetProgress();
    renderRunButton();
  }
}

function cancelStitching() {
  if (!state.running || !state.backend || state.backend.name !== "browser") return;
  state.cancelled = true;
  state.backend.cancel();
}

els.langButtons.forEach((button) => {
  button.addEventListener("click", () => setLang(button.dataset.lang));
});

els.modes.forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});

els.exampleSelect.addEventListener("change", refreshExamplePreview);
els.runButton.addEventListener("click", () => runStitching());
els.compareButton.addEventListener("click", () => runStitching(true));
els.cancelButton.addEventListener("click", cancelStitching);
els.workflow.addEventListener("change", () => {
  renderSettingHelp();
  renderRunButton();
});
els.opencvMethod.addEventListener("change", renderSettingHelp);
els.scoring.addEventListener("change", renderSettingHelp);
els.projection.addEventListener("change", renderSettingHelp);
els.clearPhotos.addEventListener("click", () => {
  state.photos.forEach((photo) => URL.revokeObjectURL(photo.previewUrl));
  state.photos = [];
  renderPhotoGrid();
  setStatus(() => t("status.ready"));
});
els.retryButton.addEventListener("click", () => {
  setMode("upload");
  els.photosInput.click();
});
els.zoomButton.addEventListener("click", () => showLarge(state.resultFiles.panorama));
els.panoramaImage.addEventListener("click", () => showLarge(state.resultFiles.panorama));
els.imageDialog.addEventListener("close", () => {
  els.zoomImage.removeAttribute("src");
  els.openOriginal.removeAttribute("href");
});

els.detailTabs.addEventListener("click", (event) => {
  const tab = event.target.closest(".tab");
  if (tab) selectDetail(tab.dataset.target);
});

els.photosInput.addEventListener("change", () => {
  addPhotos(els.photosInput.files);
  els.photosInput.value = "";
});
els.photoGrid.addEventListener("click", (event) => {
  const button = event.target.closest(".photo-remove");
  if (button) removePhoto(Number(button.dataset.index));
});
wireDropZone(els.dropZone);

async function boot() {
  renderAll();
  setMode(state.mode);
  state.backend = await pickBackend();
  renderSettingHelp();
  renderBackendMode();
  await loadExamples();
  renderRunButton();
  if (state.backend.name === "server") {
    setStatus(() => t("status.ready"));
  } else {
    setStatus(() => t("status.browserReady"));
  }
}

boot().catch((error) => setStatus(() => resolveErrorMessage(error), true));
