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
  for(const key of ["create","files","mode","size","ai","quality","mesh","smart","gain"]) by(key).disabled=value;
  by("go").disabled=value||count<2;
  by("cancel").disabled=!value||!job;
  for(const b of by("list").querySelectorAll("button")) b.disabled=value;
}
function error(e){by("message").textContent=e.message;lock(false)}
async function refresh(){
  const data=await api(base());
  const reconstruction=data.reconstruction?.status;
  by("project").textContent="本机项目 / "+pid.slice(0,10)+"　·　三维重建 "+(!reconstruction||reconstruction==="not_generated"?"未生成":reconstruction);
  by("list").replaceChildren();
  count=0;
  for(const r of data.images.filter(r=>r.groups?.includes("panorama"))){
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
  if(data.jobs.length){job=data.jobs.at(-1);lock(true);await poll(true)}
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
function diagnosticText(d){
  const reason={time_budget:"达到时间上限",pair_budget:"用完图对预算",no_candidates:"没有可用的新图对",
    already_redundant:"通过图已连通且无桥边",no_remaining_cut:"已无可补充的薄弱连接",
    zero_budget:"图对预算为零",disabled:"未开启"};
  const lines=[reason[d.termination_reason]||"补充验证未完整执行，保留已有证据"];
  if(d.before&&d.after){
    const a=d.before.passing,b=d.after.passing;
    lines.push("基础记录 "+d.before.logged.edges+" 对，通过 "+a.edges+" 对",
      "候选 "+d.candidate_count+" 对，尝试 "+d.attempted_pairs+" 对，新增记录 "+d.logged_pairs+" 对，通过 "+d.passed_pairs+" 对",
      "记录图分量 "+d.before.logged.component_count+" → "+d.after.logged.component_count+
      "　通过图分量 "+a.component_count+" → "+b.component_count,
      "最大通过分量 "+b.largest+" / "+b.nodes+"　桥边 "+a.bridges.length+" → "+b.bridges.length+
      "　关节点 "+b.articulation_points.length,
      "孤立照片 ID 前缀　"+(b.isolated.map(x=>x.slice(0,10)).join("、")||"无"));
  }
  if(d.reused)lines.push("沿用同一相机快照的预览证据，未重复验证");
  else if(d.elapsed_seconds!=null)lines.push("补充耗时 "+d.elapsed_seconds.toFixed(2)+" 秒");
  lines.push("仅为固定全景相机的边级证据，未进行项目级签发。");
  return lines.join("\n");
}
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
  for(const [name,url] of [["下载 "+r.dimensions.join(" × "),shown],["补全前拼接图",r.ai_mask_url&&(r.optimized_url||r.original_url)],["AI 蒙版",r.ai_mask_url],["有效蒙版",r.valid_mask_url],["独立查看",view.src],["复核原始拼接",r.original_url]]){
    if(!url)continue;
    const a=document.createElement("a");a.href=url;a.textContent=name;
    if(name==="独立查看"||name==="复核原始拼接")a.target="_blank";else a.download=name+".png";
    by("links").append(a);
  }
  const coverage=r.real_coverage;
  const v=r.validation,g=r.real_gaps;
  const visual=({pending_review:"待复核",failed:"复核未通过",passed:"复核通过",partial:"部分可用"})[r.visual_status]||"待复核";
  const geometry=v?.state==="failed"&&v.reasons?.length?"几何验收未通过":"几何未验证，仅供浏览";
  const messages=[];
  const opt=r.visual_optimization;
  if(opt)messages.push((opt.applied?"已视觉优化":"已保留原始拼接")+" · 局部校正"+(opt.mesh_applied?"已采用":"未采用")+" · "+opt.elapsed.toFixed(1)+" 秒"+(opt.reason?" · 回退原因 "+opt.reason:""));
  const d=r.adaptive_validation;
  by("geometry").hidden=!d;
  by("diagnostics").textContent=d?diagnosticText(d):"";
  if(d?.after?.passing.component_count>1)messages.push("建议在相邻视角间加拍有清晰纹理的重叠照片");
  else if(d?.after?.passing.bridges.length)messages.push("部分视角仅靠单条连接，建议补拍交叉视角");
  if(g?.zenith||g?.nadir)messages.push("请补拍缺失极区并与相邻层保持重叠");
  if(g){
    const caps=[g.zenith&&"天顶",g.nadir&&"地底"].filter(Boolean);
    messages.push((caps.length?caps.join("、")+"有缺口":"无极区缺口")+" · 实拍球面缺失 "+(100*g.sphere_missing).toFixed(4)+"%");
  }
  if(v?.scope==="pre_render_pto")messages.push("留出验证仅覆盖前序 Hugin 工程，未验证最终 OpenCV 成图");
  else if(v?.passing?.edges===0)messages.push("无通过边，请复核直线、轮廓和接缝");
  else if(v?.passing?.sizes?.length>1)messages.push("通过边分成 "+v.passing.sizes.length+" 个分量");
  if(r.missing_sectors?.length)messages.push("缺口示例 "+r.missing_sectors.slice(0,3).map(s=>s.band+" "+s.yaw.join("~")+"°").join("、"));
  const translations={"Horizontal loop not confirmed. Showing a local panorama.":"首尾闭环证据不足，已回退到局部全景",
    "Real sphere coverage is incomplete. See missing_sectors.":g?"":"实拍覆盖不完整",
    "Some inputs were excluded by quality or connectivity; consult image records.":"部分照片未参与成图",
    "No edge met the held-out check. Inspect the diagnostic preview.":v?"":"请复核原始拼接"};
  by("info").textContent=[r.backend,r.mode,"使用 "+r.used_images.length+"/"+r.input_count+" 张",(coverage.sphere==null?"画布":"实拍球面")+"覆盖 "+((coverage.sphere??coverage.pixel)*100).toFixed(2)+"%",geometry,"视觉"+visual,"AI 补全 "+(100*(r.ai_repaired_ratio||0)).toFixed(2)+"%"].join(" · ");
  by("warnings").textContent=messages.concat((r.warnings||[]).map(x=>translations[x]??x)).filter(Boolean).join(" · ");
}
async function poll(restore=false){
  const r=await api("/api/jobs/"+job);
  if(restore && r.visual_options){
    by("quality").value="quality";
    by("enhancement").hidden=false;
    by("mesh").checked=r.visual_options.local_mesh;
    by("smart").checked=r.visual_options.seam_strategy==="adaptive";
    by("gain").checked=r.visual_options.exposure_compensation;
    by("ai").checked=!!r.ai_repair;
    by("mode").value=r.requested_mode;
    by("size").value=String(r.resolution);
  }
  const labels={queued:"排队中",scan:"检查照片",match:"匹配图像",solve:"估计姿态",render:"投影与融合",repair:"补全极区",completed:"生成完成",partial:"部分完成",failed:"生成失败",cancelled:"已取消"};
  const running=["queued","running"].includes(r.status);
  by("bar").value=r.progress;
  by("message").textContent=(r.current_width && running ? r.current_width+" px · " : "")+(labels[r.stage]||labels[r.status]||r.status)+" · "+r.progress+"%"+(r.error?"　"+r.error:"");
  display(r);
  if(r.status==="failed"&&!r.output_url){
    by("geometry").hidden=true;shown="";by("links").replaceChildren();by("warnings").textContent="";
    by("screen").textContent=r.error?.includes("No connected component")?"照片之间缺少可验证的重叠，已拒绝拼接":"本次任务未生成全景";
    by("hint").textContent="请检查输入照片";by("info").textContent="几何验收不适用 · 无成图";
  }
  if(running)setTimeout(()=>poll().catch(error),1000);
  else{lock(false);by("go").textContent=r.status==="failed"?"重试":"重新拼接"}
}
by("quality").onchange=()=>{by("enhancement").hidden=by("quality").value!=="quality"};
by("go").onclick=async()=>{
  try{job=null;lock(true);by("warnings").textContent="";
    const q=by("quality").value;
    const r=await api(base()+"/panorama",{mode:by("mode").value,resolution:Number(by("size").value),ai_repair:by("ai").checked,
      profile:q==="standard"?"quality":"fast",visual_optimization:q==="quality"?"quality":"off",
      local_mesh:by("mesh").checked,smart_seam:by("smart").checked,exposure_compensation:by("gain").checked});
    job=r.job_id;lock(true);await poll();
  }catch(e){error(e)}
};
by("cancel").onclick=()=>{by("cancel").disabled=true;api("/api/jobs/"+job+"/cancel",{}).catch(error)};
init().catch(error);

