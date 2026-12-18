/* One canvas, one reusable texture. Projection follows panorama360.js. */
const $=id=>document.getElementById(id), canvas=$("sphere"), flat=$("flat"), root=$("viewer");
const state={yaw:0,pitch:0,fov:70}, clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),rad=Math.PI/180;
let gl,program,texture,scene,token=0,spin=0,last=0,mode="preview",drag,scale,x,y,icons,scenes,ready=false;
function init(){
  gl=canvas.getContext("webgl",{alpha:false,antialias:false});
  if(!gl) throw Error("WebGL 不可用，请查看平面原图");
  program=gl.createProgram();
  function add(type,code){
    const shader=gl.createShader(type);
    gl.shaderSource(shader,code);gl.compileShader(shader);
    if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
    gl.attachShader(program,shader);gl.deleteShader(shader);
  }
  add(gl.VERTEX_SHADER,"attribute vec2 vertex; varying vec2 xy; void main(){xy=vertex;gl_Position=vec4(vertex,0.,1.);}");
  add(gl.FRAGMENT_SHADER,`precision highp float;
    varying vec2 xy;uniform sampler2D image;uniform vec3 view;uniform float aspect;uniform float cylinder;
    void main(){
      vec3 p=normalize(vec3(xy.x*aspect*view.z,-xy.y*view.z,1.));
      float cp=cos(view.y),sp=sin(view.y),cy=cos(view.x),sy=sin(view.x);
      vec3 t=vec3(p.x,cp*p.y-sp*p.z,sp*p.y+cp*p.z);
      vec3 d=vec3(cy*t.x+sy*t.z,t.y,-sy*t.x+cy*t.z);
      vec2 uv=vec2(fract(0.5+atan(d.x,d.z)/6.28318530718),0.5+asin(clamp(d.y,-1.,1.))/3.14159265359);
      if(cylinder>0.)uv.y=.5+cylinder*d.y/max(length(d.xz),.00001);
      gl_FragColor=texture2D(image,uv);
    }`);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error("无法初始化全景查看器");
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,1,-1,-1,1,1,1]),gl.STATIC_DRAW);
  const p=gl.getAttribLocation(program,"vertex");
  gl.enableVertexAttribArray(p);gl.vertexAttribPointer(p,2,gl.FLOAT,false,0,0);
  texture=gl.createTexture();gl.bindTexture(gl.TEXTURE_2D,texture);
  for(const k of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,k,gl.LINEAR);
  for(const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE);
}
function draw(){
  if(!scene||!ready)return;
  if(!flat.hidden){flat.firstElementChild.style.transform=`translate(${x}px,${y}px) scale(${scale})`;return}
  const ring=scene.projection==="cylinder", w=canvas.clientWidth,h=canvas.clientHeight;
  if(!w||!h)return;
  const ratio=Math.min(1.6,devicePixelRatio,3000/w);
  if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
    canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio);
  }
  state.yaw=((state.yaw+540)%360)-180;
  state.fov=clamp(state.fov,22,ring?40:105);
  const limit=ring?Math.max(0,22.5-state.fov/2):89;
  state.pitch=clamp(state.pitch,-limit,limit);
  gl.viewport(0,0,canvas.width,canvas.height);
  gl.uniform3f(gl.getUniformLocation(program,"view"),state.yaw*rad,state.pitch*rad,Math.tan(state.fov*rad/2));
  gl.uniform1f(gl.getUniformLocation(program,"aspect"),w/h);
  gl.uniform1f(gl.getUniformLocation(program,"cylinder"),ring?1500/1268:0);
  gl.drawArrays(gl.TRIANGLE_STRIP,0,4);
  canvas.dataset.view=[state.yaw,state.pitch,state.fov].map(v=>v.toFixed(2)).join(",");
}
function reset(){
  [state.yaw,state.pitch,state.fov]=scene.view;
  x=y=0;scale=1;draw();
}
function stop(){
  cancelAnimationFrame(spin);spin=0;last=0;
  $("spin")?.classList.remove("active");
}
function tick(t){
  if(last)state.yaw+=Math.min(50,t-last)*.005;
  last=t;draw();spin=requestAnimationFrame(tick);
}
function zoom(factor){
  if(!flat.hidden)scale=clamp(scale/factor,1,6);
  else state.fov*=factor;
  draw();
}
for(const el of [canvas,flat]){
  el.onpointerdown=e=>{stop();el.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY]};
  el.onpointermove=e=>{
    if(!drag||!el.hasPointerCapture(e.pointerId))return;
    const dx=e.clientX-drag[0],dy=e.clientY-drag[1];drag=[e.clientX,e.clientY];
    if(!flat.hidden){x+=dx;y+=dy}
    else{state.yaw-=dx*state.fov/el.clientHeight;state.pitch+=dy*state.fov/el.clientHeight}
    draw();
  };
  el.onwheel=e=>{e.preventDefault();zoom(Math.exp(e.deltaY*.001))};
  el.ondblclick=reset;
}
window.addEventListener("resize",draw);
document.addEventListener("fullscreenchange",draw);
document.addEventListener("visibilitychange",()=>{if(document.hidden)stop()});
window.addEventListener("keydown",e=>{
  if(!scene||e.target.tagName==="SELECT")return;
  if(e.key==="Escape"&&!document.fullscreenElement)location.hash="panos";
  if(!e.key.startsWith("Arrow"))return;
  e.preventDefault();stop();state.yaw+=({ArrowRight:5,ArrowLeft:-5}[e.key]||0);
  state.pitch+=({ArrowUp:4,ArrowDown:-4}[e.key]||0);draw();
});
async function load(next){
  const id=++token,item=scene;
  $("loading").textContent=next==="preview"?"正在打开空间…":"正在读取原始分辨率…";
  const im=new Image();
  im.src=next==="before"?item.before:next==="preview"?item.preview_path:item.full_path;
  try{
    await im.decode();if(id!==token)return;
    if(item.projection!=="flat"){
      if(!gl)init();
      if(im.width>gl.getParameter(gl.MAX_TEXTURE_SIZE))throw Error("当前显卡纹理上限不足，保留预览");
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,im);
      if(gl.getError()!==gl.NO_ERROR)throw Error("纹理载入失败，可下载原图");
    }else flat.firstElementChild.src=im.src;
    mode=next;ready=true;draw();
    canvas.dataset.width=im.width;canvas.dataset.version=mode;root.dataset.scene=item.id;
    $("hd").classList.toggle("active",mode==="hd");
    $("hd").lastElementChild.textContent=mode==="hd"?"切换预览":item.width===4096?"4K 高清":"高清";
    if($("before")){
      $("before").lastElementChild.textContent=mode==="before"?"修复后":"原始拼接";
      $("version").textContent=mode==="before"?"未补全":"人工修复 · AI 补全";
    }
    $("loading").textContent="";
  }catch(err){
    if(id!==token)return;
    $("loading").textContent=err.message;
    if(!ready){flat.hidden=false;canvas.hidden=true;flat.firstElementChild.src=item.preview_path;ready=true;draw()}
  }
}
export function closeViewer(){
  if(!scene)return;
  stop();token++;scene=null;root.hidden=true;ready=false;
  document.body.style.overflow="";
  if(document.fullscreenElement===root)document.exitFullscreen().catch(()=>{});
  if(gl&&!gl.isContextLost())gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array(4));
  flat.firstElementChild.removeAttribute("src");
}
export function openViewer(item,items,icon){
  stop();scene=item;scenes=items;icons=icon;ready=false;mode="preview";
  document.body.style.overflow="hidden";root.hidden=false;root.dataset.scene="";
  canvas.hidden=item.projection==="flat";flat.hidden=!canvas.hidden;
  $("vinfo").hidden=true;reset();
  const button=(id,g,t)=>`<button id="${id}" title="${t}">${icons(g)}<span>${t}</span></button>`;
  $("vbar").innerHTML=`<a class="btn" href="/demo#home">${icon("back")} 总览</a><h2>${item.title}</h2><span class="badge">${item.source_type}</span>
    ${item.before?'<span id="version" class="badge">人工修复 · AI 补全</span>':""}
    <select id="choose" aria-label="切换案例">${scenes.map(s=>`<option value="${s.id}" ${item.id===s.id?"selected":""}>${s.title}</option>`).join("")}</select>${button("detail","info","详情")}`;
  $("controls").innerHTML=(!canvas.hidden?button("spin","rotate","自动旋转"):"")+button("out","minus","缩小")+button("in","plus","放大")+button("reset","reset","重置")+
    (item.before?button("before","layers","原始拼接"):"")+button("hd","hd","高清")+button("full","full","全屏")+`<a class="btn" download href="${item.full_path}">${icon("download")}下载</a>`;
  $("vinfo").innerHTML=`<h3>${item.title}</h3>${item.category} · ${item.width} × ${item.height}<br>${item.input_count} 张输入，${item.registered_count} 张参与<br>${item.real_coverage!=null?"球面有效覆盖 "+(100*item.real_coverage).toFixed(2)+"%<br>":""}
    ${item.before?"LaMa 补全 8.93% · 人工辅助修复<br>桌面及座椅仍存在局部视差。<br>":""}
    ${item.projection==="cylinder"?"仅覆盖水平方向，已限制俯仰范围。<br>":""}
    几何未验证 · 仅供浏览<p>拖动环视，滚轮缩放，双击重置</p>`;
  $("choose").onchange=e=>{location.hash="view/"+e.target.value};
  $("detail").onclick=()=>{$("vinfo").hidden=!$("vinfo").hidden};
  if($("spin"))$("spin").onclick=()=>{if(spin)stop();else{$("spin").classList.add("active");spin=requestAnimationFrame(tick)}};
  $("hd").onclick=()=>load(mode==="hd"?"preview":"hd");
  if($("before"))$("before").onclick=()=>load(mode==="before"?"hd":"before");
  $("out").onclick=()=>zoom(1.15);$("in").onclick=()=>zoom(.85);
  $("reset").onclick=()=>{stop();reset()};
  $("full").onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await root.requestFullscreen()}catch{$("loading").textContent="请使用浏览器全屏快捷键 F11"}};
  load("preview");
}
