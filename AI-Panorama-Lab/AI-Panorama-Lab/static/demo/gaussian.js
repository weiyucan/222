import {mount,unmount} from "./shell.js";
const $=id=>document.getElementById(id);
let cleanup;
export function closeModel(){cleanup?.();cleanup=null}
export function openModel(item,items,icon){
  const button=mount(item,items,icon),root=$("viewer"),loading=$("loading");
  $("sphere").hidden=$("flat").hidden=true;
  const cover=item.thumbnail_path;
  for(const src of Object.values(item.previews))new Image().src=src;
  if(cover)root.style.backgroundImage="linear-gradient(#0713245e,#071324a8),url("+cover+")";
  $("controls").innerHTML=button("reset","reset","复位视角")+
    (item.presets.length>1?button("refs","photo","参考视角"):"")+
    (item.tour.length>1?button("tour","rotate","自动漫游")+'<button hidden id="stopTour">停止</button>':"")+
    button("help","compass","操作说明");
  const tray=document.createElement("div");
  tray.id="tray";tray.hidden=true;root.append(tray);
  const frame=document.createElement("iframe");
  frame.title=item.title+" 实时三维场景";frame.id="model";frame.style.opacity=0;
  const api=()=>frame.contentWindow?.sceneAPI;
  function details(state){
    $("vinfo").innerHTML=`<h3>${item.title} · 3DGS</h3>预训练模型 · 二进制 PLY<br>
      ${item.count.toLocaleString()} 个高斯 · ${item.iteration} 次迭代<br>
      ${item.views} 个参考相机 · ${(item.size/1e6).toFixed(2)} MB<br>
      WebGL 2 · 二阶球谐 · ${state}<p>真实尺度未标定，无法可靠测量尺寸。与全景案例没有空间配准关系。</p>`;
  }
  details("加载中");
  function toggle(key,html){
    const hide=!tray.hidden&&tray.dataset.mode===key;
    tray.dataset.mode=key;tray.innerHTML=html;tray.hidden=hide;
  }
  if($("refs"))$("refs").onclick=()=>{
    toggle("views",item.presets.map((i,j)=>`<button data-id="${i}">${item.previews[i]?`<img src="${item.previews[i]}" alt="">`:""}${j?"参考视角 0"+j:"默认视角"}</button>`).join(""));
    for(const b of tray.children)b.onclick=()=>{api()?.preset(+b.dataset.id);tray.hidden=true};
  };
  $("help").onclick=()=>toggle("help","左键拖动旋转　·　右键拖动平移　·　滚轮缩放　·　触摸双指缩放与平移");
  $("reset").onclick=()=>{tray.hidden=true;api()?.reset()};
  if($("tour")){
    $("tour").onclick=()=>{tray.hidden=true;api()?.play()};
    $("stopTour").onclick=()=>api()?.stop();
  }
  function lock(v){for(const b of $("controls").children)b.disabled=v}
  lock(true);loading.textContent="正在读取场景信息…";
  let timer,failed=false;
  function release(){
    clearTimeout(timer);window.removeEventListener("message",receive);
    frame.contentWindow?.sceneAPI?.save();frame.contentWindow?.disposeScene?.();frame.remove();
  }
  function error(message){
    if(failed)return;
    failed=true;release();details("不可用");lock(true);tray.hidden=true;
    root.dataset.scene="";loading.innerHTML='<b>无法打开实时三维场景</b><details><summary>错误详情</summary><p></p></details><button id="retry">重新加载</button> <a class="btn" href="/demo#home">返回总览</a>';
    loading.querySelector("p").textContent=message;
    $("retry").onclick=()=>{closeModel();openModel(item,items,icon)};
    if(cover){
      const b=document.createElement("button");b.textContent="查看静态预览";
      b.onclick=()=>{root.style.backgroundImage="url("+cover+")";loading.querySelector("b").textContent="静态预览 · 无法交互";b.remove();loading.classList.add("static")};
      loading.append(b);
    }
  }
  function receive(e){
    if(e.origin!==location.origin||e.source!==frame.contentWindow)return;
    const d=e.data;
    if(d.kind==="error")return error(d.message);
    if(d.kind==="phase")loading.textContent=d.message;
    if(d.kind==="ready"){
      clearTimeout(timer);frame.style.opacity=1;loading.replaceChildren();root.dataset.scene=item.id;
      details("实时渲染");lock(false);
    }
    if(d.kind==="tour"&&$("tour")){
      $("tour").lastElementChild.textContent=({playing:"暂停漫游",paused:"继续漫游",stopped:"自动漫游"})[d.state];
      $("stopTour").hidden=d.state==="stopped";
    }
  }
  window.addEventListener("message",receive);
  frame.src="render.html?scene="+item.id;root.prepend(frame);
  timer=setTimeout(()=>error("等待模型或首帧超时，请检查显存、Worker 和本机服务。"),90000);
  cleanup=()=>{release();tray.remove();loading.classList.remove("static");unmount()};
}
