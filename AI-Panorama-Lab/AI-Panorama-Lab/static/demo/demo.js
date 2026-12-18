let openModel,closeModel,overview,collection3,lesson3,drawMap,comparison,openViewer,closeViewer;
const $=id=>document.getElementById(id), page=$("page");
const paths={
 home:"M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z",
 plus:"M12 5v14M5 12h14",minus:"M5 12h14",back:"M20 12H4m7-7-7 7 7 7",
 add:"M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M7 12h10m-5-5v10",
 panos:"M2 5q10 4 20 0v14q-10-4-20 0zM2 16l6-5 5 4 4-3 5 4M15 9h.1",
 cube:"M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10",
 lab:"M9 3h6M10 3v7l-6 9q-1 2 2 2h12q3 0 2-2l-6-9V3M7 15h10",
 info:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v6m0-10v.5",
 arrow:"M4 12h16m-6-6 6 6-6 6",go:"M5 19 19 5M6 5h13v13",right:"M9 5l7 7-7 7",left:"M15 5l-7 7 7 7",
 rotate:"M3 12c0-7 18-7 18 0 0 4-6 6-13 5M3 12l4-3M3 12l-1-4M11 14l-4 3 4 3",
 reset:"M3 11a9 9 0 1 1 2 7M3 5v6h6",full:"M3 9V3h6m6 0h6v6M3 15v6h6m6 0h6v-6",
 hd:"M2 5h20v14H2zM6 9v6m4-6v6m-4-3h4m4-3h2q3 0 3 3t-3 3h-2z",
 layers:"M12 2 2 7l10 5 10-5zM2 12l10 5 10-5M2 17l10 5 10-5",
 upload:"M12 16V3M6 9l6-6 6 6M3 16v5h18v-5",download:"M12 3v12M6 9l6 6 6-6M3 16v5h18v-5",
 star:"M12 2l2.4 7.6L22 12l-7.6 2.4L12 22l-2.4-7.6L2 12l7.6-2.4z",photo:"M3 4h18v16H3zM3 16l6-6 5 5 3-3 4 4M15 8h.1",
 compass:"M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M16 8l-3 6-5 2 3-6z"
};
const icon=k=>`<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[k]}"/></svg>`;
const esc=s=>String(s).replace(/[&<>"']/g,c=>"&#"+c.charCodeAt(0)+";");
let data,cfg,items,files=[],urls=[],running=false,lastJob,labIndex=0,toastTimer;
const menu={home:["home","空间总览"],create:["add","创建空间"],panos:["panos","全景空间"],three:["cube","三维空间"],labs:["lab","算法实验室"],about:["info","关于项目"]};
function toast(text){clearTimeout(toastTimer);$("toast").hidden=false;$("toast").textContent=text;toastTimer=setTimeout(()=>$("toast").hidden=true,4200)}
const heading=(title,sub)=>`<div class="pagehead"><h1>${title}</h1><p>${sub}</p></div>`;
function card(s){
  return `<a class="card" href="/demo#view/${s.id}" aria-label="进入空间 · ${s.title}"><div class="photo"><img src="${s.thumbnail_path}" alt="${s.title}"><span class="type">${icon(s.projection==="flat"?"photo":"rotate")}${s.category}</span></div>
  <div class="cardfoot"><div><h3>${s.title}<span class="origin ${s.source_type==="实拍"?"real":""}">${s.source_type}${s.before?" · AI 辅助":""}</span></h3><p>${s.input_count} 张照片　·　${s.width} × ${s.height}</p></div><span class="arrow">${icon("go")}</span></div></a>`;
}
function home(){overview(items,cfg,icon,card)}
function three(){collection3(cfg,icon,heading,esc)}
function collection(){
  page.innerHTML=heading("全景空间","按投影方式浏览，进入案例后可切换高清原图。")+`<div class="tabs" id="filters"></div><div class="cards" id="cards"></div>`;
  const filters=["全部","球面 360°","水平 360°","普通宽幅"];
  $("filters").innerHTML=filters.map(k=>`<button>${k}</button>`).join("");
  for(const b of $("filters").children)b.onclick=()=>{
    for(const q of $("filters").children)q.classList.toggle("active",q===b);
    $("cards").innerHTML=items.filter(s=>b.textContent==="全部"||b.textContent===s.category).map(card).join("");
  };
  $("filters").firstChild.click();
}
function about(){
  page.innerHTML=heading("关于 VisionSpace","基于普通 RGB 相机与多视觉算法融合的低成本空间数字化系统")+
    `<div class="unit"><h2>从一组照片开始</h2><p>使用普通相机采集有重叠的照片。系统提取并匹配特征，估计相机方向，将照片重映射到统一画布，再进行接缝选择与融合。全景浏览支持改变观察方向，不提供自由移动的三维视点。</p>
    <div class="stats">${stat("01","相机采集与原件留存")}${stat("02","图像配准与融合")}${stat("03","空间浏览与覆盖分析")}</div></div>
    <div class="grid2"><div class="unit"><h2>数据边界</h2><p>实拍与模拟取景分开标记。人工修复和 AI 补全仅供展示，不计入真实覆盖。案例未通过项目级几何验收，不用于测量或三维训练。</p></div>
    <div class="unit"><h2>三维高斯重建</h2><p>多视角照片形成可移动观察位置的高斯场景。本机加载已有模型和参考相机，支持新视角浏览。模型未标定尺度，暂不支持尺寸测量或在线训练。</p></div></div>
    <div class="unit"><h2>平台与分工</h2><p>为降低空间记录成本，平台共用一个本机服务和场景目录，分别加载平面、柱面、球面或高斯查看器。原件独立存储。后续可在完成标定后探索同场景联动。</p>
    <p>成员 A　全景拼接、视觉优化、几何验证、全景交互与平台开发。<br>成员 B　三维重建、高斯训练、相机位姿与三维渲染。</p></div>
    <a href="/demo#labs" class="btn primary">打开算法实验室 ${icon("arrow")}</a>`;
}
function thumbs(){
  urls.forEach(u=>URL.revokeObjectURL(u));urls=files.map(f=>URL.createObjectURL(f));
  $("thumbs").innerHTML=urls.map((u,i)=>`<figure><img src="${u}" alt="照片 ${i+1}"><button data-remove="${i}" aria-label="移除照片">×</button></figure>`).join("");
  $("start").disabled=running||files.length<2;
  $("fileCount").textContent=files.length?"已选 "+files.length+" 张":"选择或拖入照片";
}
function create(){
  page.innerHTML=heading("创建全景空间",`用重叠的 RGB 照片在本机生成宽幅、水平或球面全景。　<a class="accent" href="/demo#three">浏览已重建的三维空间 →</a>`)+
    `<div class="create"><section class="panel"><h3>01　导入照片</h3><div class="tabs">
    <button id="clock" class="active">载入示例照片 · Clock</button><button id="raw1">raw1 · 4 张</button></div>
    <label class="drop" id="drop">${icon("upload")}<b id="fileCount"></b><small>JPG、PNG、WebP · 至少 2 张</small><input hidden id="pick" type="file" multiple accept="image/jpeg,image/png,image/webp"></label>
    <div id="thumbs" class="mini"></div>
    <label class="formline">02　拼接类型<select id="mode"><option value="auto">智能识别</option><option value="normal" selected>普通拼接</option><option value="horizontal360">水平 360°</option><option value="spherical360">球面 360°</option></select></label>
    <label class="formline">03　输出质量<select id="quality"><option value="fast">快速预览</option><option value="standard">标准质量</option><option value="hd">高清 4K · 最长边上限</option></select></label>
    <button class="primary full" id="start">${icon("layers")} 开始拼接</button><p class="notice">普通快速模式支持 2–6 张，合计不超过 40 MB。较大任务使用空间项目引擎。</p></section>
    <section class="panel" id="output"></section></div>`;
  thumbs();
  for(const k of ["clock","raw1"])$(k).onclick=async()=>{
    try{
      const sample=await Promise.all(data.samples[k].map(async p=>{
        const r=await fetch(p);if(!r.ok)throw Error("示例原片不可读");
        return new File([await r.blob()],p.split("/").pop(),{type:"image/jpeg"});
      }));
      if(!$("pick")||running)return;
      for(const id of ["clock","raw1"])$(id).classList.toggle("active",k===id);
      files=sample;$("mode").value="normal";$("quality").value="fast";lastJob=null;thumbs();output();
    }catch(e){toast(e.message)}
  };
  const choose=async list=>{
    if(running)return;
    const store=files;
    for(const f of [...list]){
      if(!/^image\/(jpeg|png|webp)$/.test(f.type))continue;
      const hash=async file=>file.digest??=String(new Uint8Array(await crypto.subtle.digest("SHA-256",await file.arrayBuffer())));
      const id=await hash(f);
      if((await Promise.all(store.map(hash))).includes(id)){toast("已跳过重复照片");continue}
      if(running||files!==store||!$("pick"))return;
      store.push(f);
    }
    if($("pick")&&!running&&files===store){lastJob=null;thumbs();output()}
  };
  $("pick").onchange=e=>{choose([...e.target.files]);e.target.value=""};
  $("thumbs").onclick=e=>{if(!running&&e.target.dataset.remove!=null){files.splice(+e.target.dataset.remove,1);lastJob=null;thumbs();output()}};
  const drop=$("drop");
  for(const name of ["dragover","dragleave","drop"])drop.addEventListener(name,e=>{e.preventDefault();drop.classList.toggle("over",name==="dragover");if(name==="drop")choose(e.dataTransfer.files)});
  $("start").onclick=submit;output();
}
const labels={inputs:"读取原始照片",features:"提取图像特征",matching:"匹配重叠区域",homography:"求解几何变换",blending:"接缝与图像融合",saving:"编码输出",done:"输出完成",queued:"等待处理",scan:"读取照片与提取特征",match:"匹配重叠区域",solve:"求解相机姿态",render:"投影与融合",repair:"极区补全"};
function output(){
  const el=$("output");if(!el)return;
  for(const control of document.querySelectorAll(".create button,.create input,.create select"))control.disabled=running;
  $("start").disabled=running||files.length<2;
  if(!lastJob){el.innerHTML=`<h2>拼接预览</h2><div class="empty">${icon("panos")}<h3>${files.length?"照片已就绪":"等待导入照片"}</h3><p>${files.length?"点击开始拼接，查看实际处理阶段和结果。":"可使用 Clock 两张校园原片体验现场拼接。"}</p></div>`;return}
  const j=lastJob;
  if(j.error){el.innerHTML=`<h2>本次未完成</h2><p>${esc(j.error)}</p><a class="btn full" href="/demo#view/clock">查看已保存的钟楼案例</a>`;return}
  if(!j.url){
    el.innerHTML=`<div class="row"><h2>正在拼接</h2><span class="accent">${j.width?j.width+" px":""}</span></div><ol class="steps">${j.events.map((s,i)=>`<li class="${i===j.events.length-1?"current":"done"}"><span>${i+1}</span>${labels[s]||esc(s)}</li>`).join("")}</ol><p>进度由本机引擎实时返回</p>`;
    return;
  }
  el.innerHTML=`<div class="row"><h2>${j.partial?"已生成部分结果":"拼接完成"}</h2><span class="accent">${j.time.toFixed(2)} 秒</span></div>
    <img alt="实际拼接结果" id="result" class="shot" src="${esc(j.url)}">
    <p class="notice">${j.used} / ${files.length} 张参与　·　${j.dims.join(" × ")}　·　本机计算</p>
    <div class="tabs"><a class="btn primary" download="VisionSpace.${j.url.endsWith(".png")?"png":"jpg"}" href="${esc(j.url)}">${icon("download")}下载结果</a><button id="again">重新创建</button>${j.pid?`<a class="btn" href="/spaces?project=${j.pid}">项目详情</a>`:""}</div>`;
  $("again").onclick=()=>{files=[];lastJob=null;create()};
}
async function api(path,body,headers={}){
  const r=await fetch(path,body===undefined?{cache:"no-store"}:{method:"POST",headers:{"X-Panorama":"1",...headers},body:body instanceof File?body:JSON.stringify(body)});
  const obj=await r.json();if(!r.ok)throw Error(obj.error||"任务请求失败");return obj;
}
async function submit(){
  if(running||files.length<2)return;
  running=true;
  const mode=$("mode").value,quality=$("quality").value,t=performance.now();
  lastJob={events:[]};output();
  const stage=s=>{if(lastJob.events.at(-1)!==s){lastJob.events.push(s);output()}};
  try{
    if(mode==="normal"&&quality==="fast"&&files.length<=6&&files.reduce((n,f)=>n+f.size,0)<40*1024**2-4096){
      const form=new FormData();form.set("mode","upload");form.set("workflow","matching");form.set("projection","auto");
      files.forEach(f=>form.append("images",f));
      const response=await fetch("/api/stitch",{method:"POST",body:form,headers:{Accept:"application/x-ndjson"}});
      const reader=response.body.pipeThrough(new TextDecoderStream()).getReader();
      let buffer="",result;
      while(true){
        const {done,value}=await reader.read();buffer+=value||"";
        const lines=buffer.split("\n");buffer=done?"":lines.pop();
        for(const line of lines)if(line.trim()){
          const msg=JSON.parse(line);if(msg.type==="stage")stage(msg.stage);else result=msg;
        }
        if(done)break;
      }
      if(!result?.ok)throw Error(result?.error||"未能拼接，请检查照片重叠。");
      const m=result.metrics;
      Object.assign(lastJob,{url:result.files.panorama,used:m.imageCount||result.source.length,dims:[m.panoramaWidth,m.panoramaHeight]});
    }else{
      const pid=(await api("/api/projects",{})).project_id,base="/api/projects/"+pid;
      for(const f of files)await api(base+"/images",f,{"X-Name":encodeURIComponent(f.name)});
      const task=await api(base+"/panorama",{mode,resolution:quality==="hd"?4096:2048,profile:quality==="fast"?"fast":"quality",ai_repair:false});
      while(true){
        const j=await api("/api/jobs/"+task.job_id);
        lastJob.width=j.current_width;stage(j.stage||j.status);
        if(!["running","queued"].includes(j.status)){
          if(!j.output_url)throw Error(j.error||"未生成可用结果");
          Object.assign(lastJob,{pid,url:j.output_url,used:j.used_images.length,dims:j.dimensions,partial:j.status==="partial"});break;
        }
        await new Promise(r=>setTimeout(r,550));
      }
    }
    lastJob.time=(performance.now()-t)/1000;
  }catch(e){lastJob.error=e.message}
  finally{running=false;output()}
}

const pic=(name,label)=>`<figure><img class="shot" src="assets/${name}" alt="${label}"><figcaption>${label}</figcaption></figure>`;
const stat=(num,label)=>`<div class="stat"><strong>${num}</strong>${label}</div>`;
function compare(a,b,desc){
  return `<div class="compare"><img src="assets/${a}" alt="处理前"><img src="assets/${b}" alt="处理后"><i></i><input type="range" aria-label="左右拖动比较" min="0" max="100" value="50"></div><p>${desc}</p>`;
}
function labs(){
  const titles=["拼接原理","三种模式","球面覆盖","AI 补全","几何验证","实拍优化","外部评测","三维高斯","空间表达对比"];
  page.innerHTML=heading("算法实验室","查看原始影像、处理过程与实验记录。点击图片可放大。")+`<div class="tabs" id="modules">${titles.map((t,i)=>`<button data-i="${i}" class="${labIndex===i?"active":""}">${t}</button>`).join("")}</div><section class="unit" id="lesson"></section>`;
  for(const b of $("modules").children)b.onclick=()=>{labIndex=+b.dataset.i;labs()};
  const avg=k=>(100*data.graph[k].reduce((n,r)=>n+r.ratio,0)/data.graph[k].length).toFixed(2)+"%";
  const bench=data.bench,sim=bench["模拟"],real=bench["实拍"];
  const html=[
    `<h2>两张照片如何拼成一幅宽景</h2><p>Clock 原片经过 SIFT 特征提取和匹配，RANSAC 保留几何一致的对应点，再完成投影变换与融合。</p><div class="grid3">${[["clock0.jpg","01　左侧原片"],["clock1.jpg","02　右侧原片"],["sift-keypoints_1.jpg","03　局部特征点"],["sift-matches_1_2.jpg","04　特征匹配"],["sift-ransac_1_2.jpg","05　几何一致的内点"],["sift-panorama.jpg","06　融合输出"]].map(a=>pic(...a)).join("")}</div><p class="notice">来源　Clock 原片与本机 stitch_set 输出 · clock_evidence/metrics.json</p>`,
    `<h2>画面范围决定投影方式</h2><p>普通宽幅保留平面边界。柱面支持水平环视，不能查看两极。球面以 2:1 等距柱状图记录完整方向。</p><div class="cards" style="margin-top:20px">${[5,4,1].map(i=>card(items[i])).join("")}</div>`,
    `<h2>有效像素与球面覆盖</h2><p>同一工厂的两次模拟取景。白色表示有效覆盖，黑色表示缺口。等距柱状投影放大了高纬区域，计算球面积时需按纬度加权。</p><div class="grid2">${data.coverage.map((r,i)=>`<div>${pic((i?"07":"06")+"-panorama.png",i?"S07　缺少天顶与地底 · 30 张":"S06　完整覆盖 · 32 张")}<div class="stats">${stat(Number(r["ERP像素百分比"]).toFixed(2)+"%","画布像素")}${stat(Number(r["掩码球面百分比"]).toFixed(2)+"%","球面面积")}</div>${pic((i?"07":"06")+"-valid.png","有效区域蒙版")}</div>`).join("")}</div><p class="notice">Stage 7B · coverage_comparison.csv</p>`,
    `<div class="row"><h2>LaMa 极区补全</h2><a class="btn" href="/demo#view/lab">进入实验室 ${icon("arrow")}</a></div><p>左右拖动对比。左侧为原始拼接，右侧仅加入 AI 补全。生成区域仅供观看，不计入实拍覆盖。</p>
    ${compare("lab-before.png","ai-only.png","实拍球面覆盖 91.07%　·　AI 补全 8.93%　·　Stage 7 / metrics.json")}
    <div class="grid3">${pic("lab-before.png","原始拼接")}${pic("ai-mask.png","AI 补全区域")}${pic("ai-only.png","仅 LaMa 补全")}</div>`,
    `<h2>固定相机下补充验证证据</h2><p>在原有图像连接之间寻找可能遗漏的验证对。以下统计衡量通过验证的图像能连接多大范围，不能解释为拼接精度提升。</p>
    <div class="stats">${stat(avg("A"),"基础最大分量平均占比")}${stat(avg("E12"),"补充验证后平均占比")}${stat("4 组","模拟取景 · 每组最多 12 对")}</div>
    <div class="grid2">${pic("01_connectivity.png","S06　基础验证与补充验证图")}${pic("02_largest.png","主要模拟场景对照")}</div>
    <p class="notice">通过图的连通分量数　${data.graph.A.map((r,i)=>r.group+"　"+r.components+" → "+data.graph.E12[i].components).join("　　")}<br>Stage 7D.1 · strategy_summary.csv · A 与 E12</p>`,
    `<h2>实拍视差与局部保护</h2><p>固定 37 张注册照片的相机参数，左侧为原图，右侧为受保护增强。全图改善幅度较小，椅子侧翼仍有错位。</p>
    ${compare("baseline.png","optimized.png","Stage 7D.3 · visual_metrics.csv　实拍有效区域保持一致。点击下方局部对照放大复核。")}
    <div class="grid3">${pic("desk.jpg","桌面与屏幕 · 左原右增强")}${pic("chair.jpg","座椅 · 仍存在断裂")}${pic("window.jpg","窗框与窗帘")}${pic("layer.png","独立投影图层")}${pic("parallax_map.png","局部差异风险")}${pic("seam_map.png","候选接缝")}</div>`,
    `<h2>外部评测与失败样例</h2><div class="stats">${stat("21 组","命令行实验 · 含两组指定模式")}${stat(data.browser_runs+" 组","真实浏览器上传 · 模拟照片")}${stat("8 / 9","模拟正例模式识别 · 去乱序")}</div>
    <div class="grid2"><div>${pic("outcomes.png","Stage 7B　自动模式识别与人工复核")}</div><div style="padding-top:22px"><h3>模拟取景 · 13 组</h3><p>${sim["成功"]} 组成功，${sim["部分成功"]} 组部分成功，1 组合理拒绝。S07 缺少两极，S10 照片无有效重叠。</p><br><h3>外部实拍 · 8 组</h3><p>${real["成功"]} 组成功，${real["部分成功"]} 组部分成功，${real["失败"]} 组失败。CMU1 成功，CMU0 部分成功，uav 复核失败。实拍没有模式参考真值。</p><p class="notice">group_results.csv · browser_results.csv · mode_accuracy.csv</p></div></div><div class="grid2">${pic("timing.png","运行时间")}${pic("pose.png","姿态对照")}</div>`
  ];
  const g=cfg.scenes[0];
  $("lesson").innerHTML=labIndex===7?lesson3(g,stat):labIndex===8?comparison(items,g,data):html[labIndex];
  if(labIndex===7&&g)drawMap(g);
  const slider=document.querySelector(".compare input");
  if(slider)slider.oninput=()=>slider.parentElement.style.setProperty("--cut",slider.value+"%");
}
function route(){
  let [key,id]=location.hash.slice(1).split("/");
  const s=(key==="three"?cfg.scenes:items).find(i=>i.id===id);
  closeViewer();closeModel();
  if(s&&(key==="view"||key==="three")){
    (key==="view"?openViewer:openModel)(s,[...items,...cfg.scenes],icon);return;
  }
  if(!Object.hasOwn(menu,key)||(cfg.readonly&&key==="create"))key="home";
  $("crumb").textContent=menu[key][1];
  document.querySelectorAll("nav a").forEach(a=>a.classList.toggle("active",a.dataset.route===key));
  window.scrollTo(0,0);
  ({home,create,panos:collection,three,labs,about})[key]();
}
async function boot(){
  [data,cfg]=await Promise.all(["demo_manifest.json","config"].map(p=>fetch(p).then(r=>r.json())));
  // Servers already running the old launcher only map the original four /demo files.
  cfg.legacy=!Array.isArray(cfg.scenes);
  const folder=cfg.legacy?"/static/demo/":"./";
  const style=document.createElement("link");
  style.rel="stylesheet";style.href=folder+"integration.css";document.head.append(style);
  [{openModel,closeModel},{overview,collection3,lesson3,drawMap,comparison},{openViewer,closeViewer}]=
    await Promise.all(["gaussian","spaces","viewer"].map(name=>import(folder+name+".js")));
  items=data.cases;
  if(cfg.labPreview){
    const lab=items.find(i=>i.id==="lab");
    if(lab)lab.preview_path=cfg.labPreview;
  }
  cfg.scenes??=[];
  $("capacity").textContent=items.length+" 个全景 · "+cfg.scenes.length+" 个三维";
  $("nav").innerHTML=Object.entries(menu).filter(([k])=>!(k==="create"&&cfg.readonly)).map(([k,[g,t]])=>
    (k==="labs"?'<div class="group">技术与系统</div>':k==="home"?'<div class="group">工作空间</div>':"")+`<a data-route="${k}" href="/demo#${k}">${icon(g)}${t}</a>`).join("");
  $("actions").innerHTML=cfg.readonly?'<span class="badge">离线只读</span>':`<a href="/demo#create" class="btn primary">${icon("plus")}创建空间</a>`;
  $("local").textContent=cfg.readonly?"离线备用":"本机运行";
  window.onhashchange=route;route();
}
page.onclick=e=>{if(e.target.classList.contains("shot")){
  $("light").classList.remove("zoom");$("light").querySelector("img").src=e.target.src;$("light").showModal();
}};
$("light").onclick=e=>{if(e.target.tagName==="IMG")$("light").classList.toggle("zoom");else $("light").close()};
boot().catch(e=>{page.textContent="加载失败，请检查本地资源。"+e.message});
