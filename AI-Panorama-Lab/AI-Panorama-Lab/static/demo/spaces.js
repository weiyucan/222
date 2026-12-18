const $=id=>document.getElementById(id);
const number=n=>n.toLocaleString("en-US");
const route=s=>"/demo#"+(s.projection==="gaussian"?"three":"view")+"/"+s.id;

function modelCard(s,icon){
  return `<a class="card blue" href="${route(s)}"><div class="photo">
    ${s.thumbnail_path?`<img src="${s.thumbnail_path}" alt="${s.title}">`:""}
    <span class="type">${icon("cube")}三维重建</span></div>
    <div class="cardfoot"><div><h3>${s.title}<span class="origin">预训练模型</span></h3>
    <p>${number(s.count)} 个高斯　·　${s.views} 个参考视角</p></div><span class="arrow">${icon("go")}</span></div></a>`;
}

export function overview(items,cfg,icon,card){
  const s=items.find(i=>i.id==="lab")||items[0], g=cfg.scenes[0];
  function portal(scene,src,sub,desc,label){
    const blue=scene?.projection==="gaussian";
    return `<a class="portal ${blue?"blue":""}" id="${blue?'enter3':'enter'}" href="${route(scene)}">
    ${src?`<img src="${src}" alt="">`:""}<span class="kind">${icon(blue?"cube":"rotate")} ${sub}</span>
    <div><h1>${scene.title}</h1><p>${desc}</p></div><span class="btn primary">${label} ${icon("arrow")}</span></a>`;
  }
  $("page").innerHTML=`<div class="portals">${portal(s,cfg.labCover||s.banner,"360° 全景空间","4K 实拍 · 人工修复与 AI 补全","进入全景")}
    ${g?portal(g,g.thumbnail_path,"三维重建 · 3DGS",number(g.count)+" 个高斯 · "+g.views+" 个参考视角","进入三维"):
    '<div class="unit"><h2>三维空间</h2><p>三维资源未就绪，全景仍可使用。</p><a href="/demo#three" class="btn">检查资源</a></div>'}</div>
    <div class="bar filterbar"><h2>精选空间</h2><div id="filters" class="tabs"></div></div><div id="cards" class="cards"></div><div id="recent"></div>`;
  const all=[...items,...cfg.scenes];
  const filters={all:"全部空间",flat:"普通拼接",cylinder:"水平全景",sphere:"球面全景",gaussian:"三维重建"};
  $("filters").innerHTML=Object.entries(filters).map(([k,t])=>`<button data-kind="${k}">${t}</button>`).join("");
  for(const b of $("filters").children)b.onclick=()=>{
    for(const btn of $("filters").children)btn.classList.toggle("active",btn===b);
    const kind=b.dataset.kind;
    $("cards").innerHTML=all.filter(i=>kind==="all"||i.projection===kind).map(i=>i.projection==="gaussian"?modelCard(i,icon):card(i)).join("")||"<p>尚无已安装的三维模型。</p>";
  };
  $("filters").firstChild.click();
  if(!cfg.readonly&&!cfg.legacy)recent($("recent"));
}

async function recent(host){
  try{
    const results=await fetch("recent").then(r=>r.json());
    if(!results.length||!host.isConnected)return;
    host.innerHTML=`<div class="bar"><h2>最近生成</h2></div><div class="cards">${results.map(r=>`<div class="card">
      <div class="cardfoot"><div><h3>${r.type}</h3><p>${r.date} · ${r.id.slice(0,8)}</p></div>
      <button data-src="${r.url}">查看</button><a class="accent" download href="${r.url}">下载</a></div></div>`).join("")}</div>`;
    for(const b of host.querySelectorAll("button"))b.onclick=()=>{
      $("light").classList.remove("zoom");$("light").querySelector("img").src=b.dataset.src;$("light").showModal();
    };
  }catch{/* Recent results are optional. */}
}

export function collection3(cfg,icon,heading,esc){
  $("page").innerHTML=heading("三维空间","浏览本机已完成重建的高斯模型。进入场景后再加载模型，支持改变观察位置。")+
    `<div class="cards">${cfg.scenes.map(s=>modelCard(s,icon)).join("")}</div>
    ${!cfg.scenes.length?'<div class="unit"><h2>暂无可浏览的三维资源</h2><p>请检查场景目录、相机参数与本地依赖，重启服务后重试。</p><a class="btn" href="/demo#panos">浏览全景空间</a></div>':""}
    ${(cfg.warnings||[]).map(w=>`<p>${esc(w)}</p>`).join("")}
    ${cfg.three?`<a class="btn" rel="noreferrer" href="${esc(cfg.three)}">兼容入口 · 本机独立服务</a>`:""}`;
}

export function lesson3(g,stat){
  if(!g)return "<h2>三维高斯重建</h2><p>暂无可核验的本地模型。</p>";
  return `<div class="row"><h2>高斯如何生成新视角</h2><a class="btn" href="${route(g)}">进入 ${g.title}</a></div>
  <p>多视角 RGB 照片提供不同方向的观察，相机位姿描述观察位置和朝向。每个高斯以中心、尺度和旋转描述空间范围，颜色随观察方向变化。渲染器把高斯投影到屏幕，按深度排序，再根据不透明度合成像素。</p>
  <div class="stats">${stat(number(g.count),"高斯数量") + stat(g.views,"参考相机记录") + stat(g.iteration,"迭代次数")}</div>
  <div class="grid2">${g.presets.filter(i=>g.previews[i]).slice(0,2).map(i=>`<figure><img class="shot" src="${g.previews[i]}" alt="参考相机"><figcaption>${g.title} 实时渲染截图 · 相机序号 ${i}</figcaption></figure>`).join("")}</div>
  <h3>参考相机位置</h3><canvas id="map" width="1080" height="320"></canvas><p>相机中心在模型 X–Z 平面上的正投影。短线表示观察方向，蓝色标出可选视角。坐标无物理尺度。</p>`;
}

export async function drawMap(g){
  const canvas=$("map");if(!canvas)return;
  try{
    const cameras=await fetch(g.assets.cameras).then(r=>r.json());
    cameras.sort((a,b)=>a.img_name.localeCompare(b.img_name));
    const c=canvas.getContext("2d"),range=k=>cameras.map(a=>a.position[k]);
    const limits=k=>[Math.min(...range(k)),Math.max(...range(k))];
    const [x,X]=limits(0),[z,Z]=limits(2),s=Math.min(1000/(X-x||1),260/(Z-z||1));
    c.fillStyle="#0b111c";c.fillRect(0,0,1080,320);
    cameras.forEach(({position:p,rotation:r},i)=>{
      const a=540+(p[0]-(x+X)/2)*s,b=160-(p[2]-(z+Z)/2)*s,ref=g.presets.includes(i);
      c.strokeStyle=c.fillStyle=ref?"#528cff":"#61e1d1";c.lineWidth=1.6;
      c.beginPath();c.moveTo(a,b);c.lineTo(a+17*r[0][2],b-17*r[2][2]);c.stroke();
      c.beginPath();c.arc(a,b,ref?5:3,0,2*Math.PI);c.fill();
    });
  }catch{canvas.replaceWith("相机记录暂不可用")}
}

export function comparison(items,g,data){
  const rows=[["flat","重叠照片","平面画布 · 平移与缩放","图像解码","文档与宽幅场景，画面有边界"],
    ["cylinder","水平环拍","柱面 · 固定位置环视","WebGL 纹理","横向巡览，缺少两极"],
    ["sphere","多排环拍","球面 · 固定位置转向","WebGL 纹理","沉浸式环视，缺口需标记"],
    ["gaussian","多视角照片重建","高斯 · 可移动，有视差","WebGL 2 与深度排序","室内漫游，训练视域外可能模糊"]];
  return `<h2>转动视线，还是移动观察位置？</h2><p>前三种表达都从固定图像取样，移动画面不会产生新的视差。高斯场景可以在重建范围内改变观察位置。下列大小仅统计示例成图或 PLY 原件。</p>`+
    rows.map(([kind,input,mode,render,use])=>{
      const s=kind==="gaussian"?g:items.find(i=>i.projection===kind);
      if(!s)return "";
      const bytes=s.size||data.assets[s.full_path.split("/").pop()];
      return `<a class="compareRow" href="${route(s)}"><b>${s.category} · ${s.title}</b><span>${input}<br>${mode}</span><span>${render}<br>${(bytes/1e6).toFixed(2)} MB</span><span>${use}</span></a>`;
    }).join("");
}
