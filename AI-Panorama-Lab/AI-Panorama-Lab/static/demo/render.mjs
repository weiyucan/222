// Same camera convention and renderer as 3D_shared/viewer.mjs. This frame owns every GPU/worker resource.
const now=()=>performance.now(), next=()=>new Promise(requestAnimationFrame);
const stats={}, embedded=parent!==window;
let viewer, orbit, dead=false, active=false, animation, pausedAt=0, playing=false;
const status=document.querySelector("#status");
function notify(kind,detail={}) {
  if (embedded) parent.postMessage({kind,...detail},location.origin);
  else if (detail.message) status.textContent=detail.message;
}
function dispose(){
  if(dead)return;
  dead=true;active=false;cancelAnimationFrame(animation);
  orbit?.dispose();
  viewer?.stop();
  viewer?.dispose().catch(()=>{});
}
function fail(error){
  if(dead)return;
  notify("error",{message:String(error?.message||error||"三维渲染中断")});
  dispose();
}
window.disposeScene=dispose;
addEventListener("pagehide",dispose);
addEventListener("unhandledrejection",e=>fail(e.reason));
addEventListener("error",e=>fail(e.message),true);
async function json(url){
  const r=await fetch(url,{signal:AbortSignal.timeout(15000)});
  if(!r.ok)throw Error("读取场景失败 "+r.status);
  return r.json();
}
async function main(){
  const id=new URLSearchParams(location.search).get("scene");
  const scene=(await json("config")).scenes.find(s=>s.id===id);
  if(!scene)throw Error("未安装当前模型");
  notify("phase",{message:"正在初始化三维渲染器…"});
  const start=now();
  const [gs,T,cams]=await Promise.all([import("./vendor/gaussians.js"),import("./vendor/three.module.js"),json(scene.assets.cameras)]);
  stats.modulesAndCameras=now()-start;
  cams.sort((a,b)=>a.img_name<b.img_name?-1:a.img_name>b.img_name?1:0);
  if(cams.length!==scene.views)throw Error("参考相机数量不匹配");
  const key="gs:"+id+":"+scene.version, anchor=scene.presets[0];
  const {position,rotation}=cams[anchor];
  const probe=document.createElement("canvas").getContext("webgl2");
  if(!probe)throw Error("设备不支持 WebGL 2，请检查浏览器图形加速");
  probe.getExtension("WEBGL_lose_context")?.loseContext();
  viewer=new gs.Viewer({
    cameraUp:rotation.map(row=>-row[1]),initialCameraPosition:[...position],
    initialCameraLookAt:rotation.map((row,i)=>position[i]+row[2]),
    sharedMemoryForWorkers:false,sphericalHarmonicsDegree:2,useBuiltInControls:false,
    ignoreDevicePixelRatio:true,sceneRevealMode:gs.SceneRevealMode.Instant
  });
  const cam=viewer.camera,canvas=viewer.renderer.domElement,gl=viewer.renderer.getContext();
  canvas.addEventListener("webglcontextlost",()=>fail("WebGL 上下文丢失"));
  viewer.renderer.debug.onShaderError=()=>fail("着色器编译失败");
  stats.webgl=gl.getParameter(gl.VERSION);
  const info=gl.getExtension("WEBGL_debug_renderer_info");
  stats.device=info?gl.getParameter(info.UNMASKED_RENDERER_WEBGL):null;
  let progress=-1;
  const download=now();
  await viewer.addSplatScene(scene.assets.point_cloud,{showLoadingUI:false,splatAlphaRemovalThreshold:0,onProgress:(pct,label,phase)=>{
    if(dead)return;
    if(phase===0){
      const percent=Math.floor(pct);
      if(progress!==percent)notify("phase",{message:"正在读取高斯模型"+(Number.isFinite(percent)?" · "+percent+"%":"…")});
      progress=percent;
    }else if(!stats.read){
      stats.read=now()-download;notify("phase",{message:"正在解析高斯数据并构建场景…"});
    }
  }});
  if(dead)return;
  stats.parseAndBuild=now()-download-stats.read;
  stats.splats=viewer.splatMesh.getSplatCount();
  notify("phase",{message:"正在准备首帧…"});
  const vec=a=>new T.Vector3(...a), target=new T.Vector3();
  let index=anchor, sorting=false,dirty=false;
  async function sort(){
    dirty=true;
    if(sorting||dead)return;
    sorting=true;
    while(dirty&&!dead){
      while(viewer.sortRunning&&!dead)await next();
      if(dead)return;
      dirty=false;
      await viewer.runSplatSort(true,true);
      while(viewer.sortRunning&&!dead)await next();
      if(!dead)viewer.forceRenderNextFrame();
    }
    sorting=false;
  }
  function pose(){
    return {p:cam.position.toArray(),q:cam.quaternion.toArray(),up:cam.up.toArray(),t:target.toArray(),index};
  }
  function save(){if(active)sessionStorage.setItem(key,JSON.stringify(pose()))}
  function frame(i){
    const c=cams[i],p=vec(c.position),up=vec(c.rotation.map(r=>-r[1])),f=vec(c.rotation.map(r=>r[2]));
    const q=new T.Quaternion().setFromRotationMatrix(new T.Matrix4().lookAt(p,p.clone().add(f),up));
    return {p,q};
  }
  function apply(a,b=a,t=0){
    cam.position.lerpVectors(a.p,b.p,t);
    cam.quaternion.slerpQuaternions(a.q,b.q,t);
    cam.up.set(0,1,0).applyQuaternion(cam.quaternion);
    target.set(0,0,-1).applyQuaternion(cam.quaternion).add(cam.position);
    cam.updateMatrixWorld();viewer.forceRenderNextFrame();
  }
  function attach(){
    orbit?.dispose();
    const p=cam.position.clone();
    orbit=new gs.OrbitControls(cam,canvas);
    cam.position.copy(p);
    orbit.enableDamping=false;orbit.target.copy(target);orbit.update();cam.updateMatrixWorld();
    orbit.addEventListener("change",()=>{
      target.copy(orbit.target);viewer.forceRenderNextFrame();
    });
    orbit.addEventListener("end",()=>{save();sort()});
  }
  function stop(pause=false){
    cancelAnimationFrame(animation);
    if(!pause)pausedAt=0;
    if(playing){playing=false;attach();save();sort()}
    notify("tour",{state:pausedAt?"paused":"stopped"});
  }
  function preset(i){
    if(!scene.presets.includes(i))return;
    stop();index=i;apply(frame(i));attach();save();return sort();
  }
  function play(){
    const route=scene.tour;
    if(playing)return stop(true);
    if(route.length<2)return;
    playing=true;orbit.enabled=false;notify("tour",{state:"playing"});
    const t0=now()-pausedAt;
    function update(t){
      if(dead||!playing)return;
      pausedAt=Math.max(0,t-t0);
      const u=Math.min(route.length-1,pausedAt/2100);
      const i=Math.min(route.length-2,Math.floor(u)),x=u-i;
      index=route[i];apply(frame(index),frame(route[i+1]),x*x*(3-2*x));
      if(u>=route.length-1)return stop();
      animation=requestAnimationFrame(update);
    }
    animation=requestAnimationFrame(update);
  }
  for(const evt of ["pointerdown","wheel"])canvas.addEventListener(evt,()=>{if(playing||pausedAt)stop()},true);
  document.addEventListener("visibilitychange",()=>{
    if(!active)return;
    if(document.hidden){stop();viewer.stop()}else{viewer.start();viewer.forceRenderNextFrame()}
  });
  cam.fov=46;cam.updateProjectionMatrix();
  const v=JSON.parse(sessionStorage.getItem(key)||"null");
  if(v&&[...v.p,...v.q,...v.t,...v.up].every(Number.isFinite)){
    index=v.index;cam.position.fromArray(v.p);cam.quaternion.fromArray(v.q);cam.up.fromArray(v.up);
    target.fromArray(v.t);cam.updateMatrixWorld();
  }else apply(frame(index));
  attach();viewer.start();await next();await sort();
  const pix=new Uint8Array(4);
  while(!dead){
    await next();if(dead)return;
    viewer.render();
    const values=[];
    for(let i=1;i<=5;i++)for(let j=1;j<=3;j++){
      gl.readPixels(gl.drawingBufferWidth*i/6|0,gl.drawingBufferHeight*j/4|0,1,1,gl.RGBA,gl.UNSIGNED_BYTE,pix);
      values.push(pix[0]+pix[1]+pix[2]);
    }
    if(gl.getError()===gl.OUT_OF_MEMORY)throw Error("图形内存不足");
    if(Math.max(...values)-Math.min(...values)>30&&values.filter(x=>x>35).length>=6){
      stats.samples=values;break;
    }
  }
  if(dead)return;
  active=true;stats.firstFrame=now();
  window.roomViewer=viewer;
  window.sceneAPI={pose,preset,save,play,stop,stats,reset:()=>preset(anchor)};
  window.addEventListener("pagehide",save,{capture:true});
  window.dispatchEvent(new Event("room-ready"));
  status.hidden=true;notify("ready",{stats});
}
main().catch(fail);
