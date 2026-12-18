const $=id=>document.getElementById(id);
export function mount(item,items,icon){
  const is3=item.projection==="gaussian",root=$("viewer");
  const panos=items.filter(i=>i.projection!=="gaussian"),models=items.filter(i=>i.projection==="gaussian");
  const group=is3?models:panos;
  const last=(list,key)=>list.find(i=>i.id===sessionStorage.getItem(key))||list[0];
  sessionStorage.setItem(is3?"last3":"lastPano",item.id);
  root.hidden=false;root.dataset.scene="";root.dataset.kind=item.projection;
  document.body.style.overflow="hidden";$("vinfo").hidden=true;$("loading").replaceChildren();
  const button=(id,g,t)=>`<button id="${id}" aria-label="${t}" title="${t}">${icon(g)}<span>${t}</span></button>`;
  $("vbar").innerHTML=`<a class="btn" href="/demo#home">${icon("back")} 总览</a>
    <h2>${item.title}</h2><span class="badge">${item.category} · ${item.source_type}</span>
    ${item.before?'<span id="version" class="badge">人工修复 · AI 补全</span>':""}
    <div class="switch"><a id="toPano" class="${is3?'':'here'}" href="/demo#view/${last(panos,'lastPano').id}">全景空间</a>
    <a id="toThree" class="${is3?'here':''}" href="/demo#three${models.length?'/'+last(models,'last3').id:''}">三维空间</a></div>
    ${group.length>1?`<select id="choose" aria-label="切换案例">${group.map(s=>`<option value="${s.id}" ${item.id===s.id?"selected":""}>${s.title}</option>`).join("")}</select>`:""}
    ${button("detail","info","详情")}${button("full","full","全屏")}`;
  if($("choose"))$("choose").onchange=e=>location.hash=(is3?"three/":"view/")+e.target.value;
  $("detail").onclick=()=>{$("vinfo").hidden=!$("vinfo").hidden};
  $("full").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await root.requestFullscreen()}catch{$("loading").textContent="请使用浏览器全屏快捷键 F11"}};
  return button;
}
export function unmount(){
  const root=$("viewer");
  root.hidden=true;root.dataset.scene="";root.style.backgroundImage="";
  document.body.style.overflow="";
  if(document.fullscreenElement===root)document.exitFullscreen().catch(()=>{});
  for(const id of ["controls","vbar","loading","vinfo"])$(id).replaceChildren();
}
