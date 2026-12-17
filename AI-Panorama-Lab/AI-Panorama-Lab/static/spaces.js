"use strict";
const by=id=>document.getElementById(id);
let pid,job,busy=false,shown="",count=0;
const base=()=>"/api/projects/"+pid;
async function api(url,data,headers={}) {
  const r=await fetch(url,data===undefined?{cache:"no-store"}:{method:"POST",headers:{"X-Panorama":"1",...headers},body:data instanceof File?data:JSON.stringify(data)});
  if(!r.ok) throw Error((await r.json().catch(()=>({}))).error||"项目不可用，请新建项目");
  return r.json();
}
function lock(value){
  busy=value;
  for(const key of ["create","files","mode","size","ai"]) by(key).disabled=value;
  by("go").disabled=value||count<2;
  by("cancel").disabled=!value||!job;
  for(const b of by("list").querySelectorAll("button")) b.disabled=value;
}
function error(e){by("message").textContent=e.message;lock(false)}
async function refresh(){
  const data=await api(base());
  by("project").textContent="本机项目 / "+pid.slice(0,10);
  by("list").replaceChildren();
  count=0;
  for(const r of data.images.filter(r=>r.groups.includes("panorama"))){
    const f=document.createElement("figure"),im=new Image(),btn=document.createElement("button");
    im.src=base()+"/"+r.thumbnail; im.title=r.name; im.alt=r.name;
    btn.textContent="×";btn.title="移出项目 "+r.name;
    btn.onclick=async()=>{try{await api(base()+"/remove",{image_id:r.image_id});await refresh();by("message").textContent="照片已移出，重新拼接后更新预览"}catch(e){error(e)}};
    f.append(im,btn);by("list").append(f);count++;
  }
  by("count").textContent=count+" / 80";
  lock(busy);
  return data;
}
async function init(){
  pid=new URLSearchParams(location.search).get("project");
  if(!pid||!/^[a-f0-9]{32}$/.test(pid)){
    pid=(await api("/api/projects",{})).project_id;
    history.replaceState(null,"","/spaces?project="+pid);
  }
  const data=await refresh();
  if(data.jobs.length){job=data.jobs.at(-1);lock(true);await poll()}
}
by("create").onclick=()=>location.assign("/spaces");
async function upload(files){
  if(busy||!pid)return;
  job=null;lock(true);const failures=[];
  try{
    let i=0;
    for(const f of files){
      by("message").textContent="上传中 "+(++i)+" / "+files.length;
      try{
        if(f.size>24*1024**2)throw Error("文件超过 24 MB");
        const r=await api(base()+"/images",f,{"X-Name":encodeURIComponent(f.name)});
        if(r.duplicate)failures.push(f.name+" 重复，已跳过");
      }catch(e){failures.push(f.name+" "+e.message)}
      by("bar").value=100*i/files.length;
    }
    await refresh();by("warnings").textContent=failures.join(" · ");
    by("message").textContent="已添加 "+count+" 张不同照片，可继续添加或重新拼接";
    by("hint").textContent=shown?"上次生成结果":"等待拼接";
  }finally{lock(false)}
}
by("files").onchange=e=>{upload([...e.target.files]).catch(error);e.target.value=""};
for(const evt of ["dragover","dragleave","drop"])by("drop").addEventListener(evt,e=>{
  e.preventDefault();by("drop").classList.toggle("active",evt==="dragover");
  if(evt==="drop")upload([...e.dataTransfer.files]).catch(error);
});
function display(r){
  if(!r.output_url||shown===r.output_url)return;
  shown=r.output_url;
  const flat=r.mode==="normal",view=flat?new Image():document.createElement("iframe");
  view.src=flat?shown:"/panorama360?job="+r.job_id;
  view.allowFullscreen=true;
  if(flat){
    let s=1,x=0,y=0;
    const draw=()=>view.style.transform="translate("+x+"px,"+y+"px) scale("+s+")";
    view.draggable=false;
    view.onwheel=e=>{e.preventDefault();s=Math.min(8,Math.max(1,s*Math.exp(-e.deltaY*.001)));if(s===1)x=y=0;draw()};
    view.onpointerdown=e=>view.setPointerCapture(e.pointerId);
    view.onpointermove=e=>{if(view.hasPointerCapture(e.pointerId)){x+=e.movementX;y+=e.movementY;draw()}};
    view.ondblclick=()=>{x=y=0;s=1;draw()};
  }
  by("screen").replaceChildren(view);
  by("hint").textContent=flat?"拖动 · 滚轮缩放 · 双击重置":"拖动环视 · 滚轮缩放";
  by("links").replaceChildren();
  for(const [name,url] of [["下载 "+r.dimensions.join(" × "),shown],["实拍原图",r.ai_mask_url&&r.original_url],["AI 蒙版",r.ai_mask_url],["独立查看",view.src]]){
    if(!url)continue;
    const a=document.createElement("a");a.href=url;a.textContent=name;
    if(name==="独立查看")a.target="_blank";else a.download=name+".png";
    by("links").append(a);
  }
  const coverage=r.real_coverage;
  by("info").textContent=r.backend+" · "+r.mode+" · 使用 "+r.used_images.length+"/"+r.input_count+" 张 · "+(coverage.sphere==null?"画布":"球面")+"覆盖 "+((coverage.sphere??coverage.pixel)*100).toFixed(1)+"% · 几何未验收"+(r.ai_repaired_ratio?" · AI 仅展示 "+(100*r.ai_repaired_ratio).toFixed(1)+"%":"");
  by("warnings").textContent=r.warnings.join(" · ")+(r.missing_sectors.length?"　缺口示例 "+r.missing_sectors.slice(0,3).map(g=>g.band+" "+g.yaw.join("~")+"°").join("、"):"");
}
async function poll(){
  const r=await api("/api/jobs/"+job);
  const labels={queued:"排队中",scan:"检查照片",match:"匹配图像",solve:"估计姿态",render:"投影与融合",repair:"补全极区",completed:"生成完成",partial:"部分完成",failed:"生成失败",cancelled:"已取消"};
  const running=["queued","running"].includes(r.status);
  by("bar").value=r.progress;
  by("message").textContent=(r.current_width && running ? r.current_width+" px · " : "")+(labels[r.stage]||labels[r.status]||r.status)+" · "+r.progress+"%"+(r.error?"　"+r.error:"");
  display(r);
  if(running)setTimeout(()=>poll().catch(error),1000);
  else{lock(false);by("go").textContent=r.status==="failed"?"重试":"重新拼接"}
}
by("go").onclick=async()=>{
  try{job=null;lock(true);by("warnings").textContent="";
    const r=await api(base()+"/panorama",{mode:by("mode").value,resolution:Number(by("size").value),ai_repair:by("ai").checked});
    job=r.job_id;lock(true);await poll();
  }catch(e){error(e)}
};
by("cancel").onclick=()=>{by("cancel").disabled=true;api("/api/jobs/"+job+"/cancel",{}).catch(error)};
init().catch(error);

