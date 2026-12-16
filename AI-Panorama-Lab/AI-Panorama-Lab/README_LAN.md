# AI Panorama Lab 局域网扫码使用说明

## 电脑启动

1. 将 Windows 电脑和手机接入同一个可信 Wi‑Fi。双击 `start_lan.cmd` 并保留窗口。首次配置可在当前虚拟环境安装二维码依赖。

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-web-lan.txt
   .\start_lan.cmd --port 8000
   ```

2. 等启动窗口显示 `LAN homepage verified on this computer`。在电脑打开 `http://127.0.0.1:8000/lan`，页面显示当前地址、二维码及 PNG 下载按钮。指定了其他端口时使用相应端口。二维码编码的是私有 IPv4 首页，生成前会从电脑请求该地址的首页和健康接口。
3. 手机用相机扫码，在 Safari 或 Chrome 打开网页。页面显示「由电脑端 Python / OpenCV 处理」。选择「上传照片」，从相册选 2–6 张重叠照片，再选特征匹配与自动排序、OpenCV 全景与接缝优化或跨流程对比。[流程说明](README_WEB.md)
4. 点「下载 JPG」保存该结果，或从「查看大图」进入「打开原始 JPG」，使用浏览器的长按、下载或分享菜单。iPhone 上可根据系统菜单将结果存到“文件”或相册。

普通本机运行仍使用 `start_web.cmd`。也可显式指定监听方式。

```powershell
.\.venv\Scripts\python.exe -X utf8 -u app.py --host 127.0.0.1 --port 8000
.\start_lan.cmd --port 8000 --lan-ip 192.168.1.5
```

`--lan-ip` 示例要换成 `ipconfig` 显示的 WLAN IPv4。它选择告知手机的地址，监听由 `--host` 决定。网络地址变更时，重启局域网服务以更新电脑扫码页面。若服务继续监听且新地址可从电脑访问，也可直接重生成 PNG。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.lan_qr 'http://192.168.1.5:8000/' --out 'web_access/phone-qr.png'
```

## 扫码或上传失败

| 现象 | 排查方法 |
| --- | --- |
| 电脑打不开或未生成 PNG | 查看启动窗口是否有端口占用或依赖错误。先在电脑用 WLAN IPv4 打开首页，再运行二维码脚本。 |
| 电脑能打开，手机打不开 | 确认两端位于同一 Wi‑Fi，手机允许浏览器访问本地网络。在手机中手动输入电脑显示的完整 `http://` 地址。校网、访客 Wi‑Fi 或路由器可能隔离设备。 |
| Windows 防火墙提示或拦截 | 按需要允许当前虚拟环境的 Python，范围限于专用网络和本地子网。受管理网络按管理员规定操作。 |
| 自动选中了 VPN 或其他网卡 | 用 `ipconfig` 查找手机所在 WLAN 的 IPv4，重新启动并传 `--lan-ip`。地址变化后使用新生成的码。 |
| 上传中断 | 检查同一 Wi‑Fi 和电脑服务后再次点拼接。网页保留已选照片，刷新会清空未保存的页面状态。 |
| HEIC 无法读取 | 当前环境可选 HEIF 解码。解码失败时从相册另行导出 JPG/PNG，保留原文件。 |

局域网服务使用 HTTP，适用于可信网络。保留 40 MiB 请求上限、像素与画布限制、单个活动拼接任务、上传与计算时限、任务 Cookie 隔离和 24 小时临时文件清理。局域网监听只接受回环或 RFC 1918 私有 IPv4 来源，扫码管理页面限电脑回环访问。勿在路由器上转发端口，体验结束后关闭启动窗口。

通过本地 Python 服务交付的页面会检查电脑端健康状态，断线时提示重连。原仓库的静态托管仍可使用浏览器 Pyodide，页面明确标示模式，Worker 加载完整模块清单。[Web API 说明](README_WEB.md)

## 实体手机待验收

- [ ] iPhone 与 Android 各扫码一次，确认在 Safari 和 Chrome 打开同一个局域网页。
- [ ] 在系统相册中多选 2–6 张照片，检查中文和缩略图。
- [ ] 选择 `improved + auto`，观察上传、SIFT 和融合状态，再查看全景及其大图。
- [ ] 下载原始 JPG 并在系统中打开。记录 iPhone 实际保存目的地，检查 Android 下载文件。
- [ ] 刷新后再次上传。断开 Wi‑Fi 时观察错误提示，恢复后确认可以重试。

本阶段未连接实体手机。自动化使用模拟设备和仓库示例。[移动端测试记录](docs/stage5c_validation.md)
