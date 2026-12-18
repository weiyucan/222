"use strict";

const canvas = document.querySelector("#sphere");
const viewer = document.querySelector("#viewer");
const status = document.querySelector("#status");
const readout = document.querySelector("#view-state");
const gl = canvas.getContext("webgl");
const initial = { yaw: 0, pitch: 0, fov: 75 };
const state = { ...initial };
const radians = Math.PI / 180;
const clamp = (x, low, high) => Math.min(high, Math.max(low, x));
let program;
let uniforms;
let ready = false;

function shader(type, source) {
  const result = gl.createShader(type);
  gl.shaderSource(result, source);
  gl.compileShader(result);
  if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
  return result;
}

function render() {
  readout.textContent = '方位 ' + state.yaw.toFixed(1) + '°　俯仰 ' + state.pitch.toFixed(1)
    + '°　视场 ' + state.fov.toFixed(1) + '°';
  if (!ready) return;
  const width = Math.max(1, Math.round(canvas.clientWidth * devicePixelRatio));
  const height = Math.max(1, Math.round(canvas.clientHeight * devicePixelRatio));
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.uniform3f(uniforms.view, state.yaw * radians, state.pitch * radians, Math.tan(state.fov * radians / 2));
  gl.uniform1f(uniforms.aspect, canvas.width / canvas.height);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function move(dx, dy) {
  state.yaw = ((state.yaw + dx + 180) % 360 + 360) % 360 - 180;
  state.pitch = clamp(state.pitch + dy, -89.5, 89.5);
  render();
}

let pointer = null;
canvas.addEventListener("pointerdown", (event) => {
  canvas.setPointerCapture(event.pointerId);
  pointer = { id: event.pointerId, x: event.clientX, y: event.clientY };
});
canvas.addEventListener("pointermove", (event) => {
  if (pointer?.id !== event.pointerId) return;
  move((pointer.x - event.clientX) * 0.23, (event.clientY - pointer.y) * 0.23);
  pointer.x = event.clientX;
  pointer.y = event.clientY;
});
canvas.addEventListener("lostpointercapture", () => { pointer = null; });
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  state.fov = clamp(state.fov * Math.exp(event.deltaY * 0.001), 25, 110);
  render();
}, { passive: false });
canvas.addEventListener("keydown", (event) => {
  const directions = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] };
  if (directions[event.key]) {
    event.preventDefault();
    move(...directions[event.key]);
  }
});
document.querySelector("#reset").onclick = () => { Object.assign(state, initial); render(); };
const full = document.querySelector("#full");
full.onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await viewer.requestFullscreen();
  } catch {
    full.textContent = "全屏不可用";
  }
};
document.addEventListener("fullscreenchange", () => {
  full.textContent = document.fullscreenElement ? "退出全屏" : "全屏";
  render();
});
new ResizeObserver(render).observe(canvas);

async function start() {
  const capture = new URLSearchParams(window.location.search).get("capture");
  const stage7 = capture === "raw14-ai-4k";
  const query = ["supplemented", "raw14-horizontal", "stage6c", "stage6c-baseline", "raw14-ai-4k"].includes(capture)
    ? "?capture=" + capture : "";
  const id = new URLSearchParams(window.location.search).get("job");
  const dynamic = id && /^[a-f0-9]{32}$/.test(id);
  const response = await fetch(dynamic ? "/api/jobs/"+id : "/api/panorama360" + query);
  if (!response.ok) throw new Error("暂无已生成的球面实验结果");
  const report = await response.json();
  if (dynamic) {
    if (!report.preview_url || report.mode==="normal") throw new Error("球面预览尚不可用，请返回项目查看进度或局部图。");
    report.status=report.validation?.state || "unverified";
    report.coverage=report.real_coverage;
    report.high_available=report.output_url!==report.preview_url;
    report.label=report.ai_repaired_ratio ? "AI 补全仅供展示 · 以下为实拍覆盖" : "实拍拼接";
    if (report.mode==="horizontal360") {
      report.vertical_scale=report.dimensions[0]/(2*Math.PI*report.dimensions[1]);
      report.status="partial";
    }
  }
  status.dataset.state = report.status;
  const label = dynamic ? (report.validation?.state==="failed" && report.validation.reasons?.length ? "几何验收未通过" : "几何未验证，仅供浏览")
    : report.status === "accepted" ? "几何验收通过" : "诊断模式 · 几何未验收";
  status.textContent = report.status === "partial" ? dynamic ? "柱面环拍 · 天顶及地底未覆盖 · "+label : "OpenCV 柱面水平环拍 · 天顶及地底未覆盖"
    : (report.label ? report.label + " · " : "") + label + "　|　ERP " + (report.coverage.pixel * 100).toFixed(2)
    + "%　|　球面积 " + (report.coverage.sphere * 100).toFixed(2)
    + "%　|　验证边 " + report.verified_edges;
  if(dynamic && report.real_gaps){
    const g=report.real_gaps;
    if(g.zenith || g.nadir)status.textContent+=" · "+[g.zenith&&"天顶",g.nadir&&"地底"].filter(Boolean).join("、")+"有缺口";
  }
  if (!gl) throw new Error("当前浏览器无法启用 WebGL");
  program = gl.createProgram();
  gl.attachShader(program, shader(gl.VERTEX_SHADER,
    "attribute vec2 vertex; varying vec2 xy; void main(){xy=vertex;gl_Position=vec4(vertex,0.,1.);}"));
  gl.attachShader(program, shader(gl.FRAGMENT_SHADER, [
    "precision highp float; varying vec2 xy; uniform sampler2D image; uniform vec3 view; uniform float aspect; uniform float cylindrical;",
    "void main(){",
    "vec3 p=normalize(vec3(xy.x*aspect*view.z,-xy.y*view.z,1.));",
    "float cp=cos(view.y), sp=sin(view.y), cy=cos(view.x), sy=sin(view.x);",
    "vec3 t=vec3(p.x,cp*p.y-sp*p.z,sp*p.y+cp*p.z);",
    "vec3 d=vec3(cy*t.x+sy*t.z,t.y,-sy*t.x+cy*t.z);",
    "vec2 uv=vec2(fract(0.5+atan(d.x,d.z)/6.28318530718),0.5+asin(clamp(d.y,-1.,1.))/3.14159265359);",
    "if(cylindrical>0.){uv.y=0.5+cylindrical*d.y/max(length(d.xz),0.000001);",
    "if(uv.y<0.||uv.y>1.){gl_FragColor=vec4(0.09,0.13,0.18,1.);return;}}",
    "gl_FragColor=texture2D(image,uv); }",
  ].join("\n")));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);
  const vertex = gl.getAttribLocation(program, "vertex");
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(vertex);
  gl.vertexAttribPointer(vertex, 2, gl.FLOAT, false, 0, 0);
  uniforms = { view: gl.getUniformLocation(program, "view"), aspect: gl.getUniformLocation(program, "aspect") };
  gl.uniform1f(gl.getUniformLocation(program,"cylindrical"),report.vertical_scale ?? 0);
  gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  let mode = dynamic && report.preview_optimized_url && !report.ai_mask_url ? "optimized" : "presentation";
  function sources(hd) {
    return hd ? {original:report.original_url,optimized:report.optimized_url,presentation:report.ai_mask_url&&report.output_url}
      : {original:report.preview_original_url,optimized:report.preview_optimized_url,presentation:!report.high_available&&report.ai_mask_url&&report.preview_url};
  }
  let high = false;
  let upload = 0;
  async function texture(useHigh, version = mode) {
    const request = ++upload;
    const image = new Image();
    image.src = dynamic ? (sources(useHigh)[version] || (useHigh ? report.output_url : report.preview_url)) : "/panorama360/image" + query + (useHigh ? "&detail=high" : "")
      + (stage7 ? "&mode=" + version : "");
    await image.decode();
    if (request !== upload) return false;
    if (Math.max(image.width,image.height) > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error("当前设备的纹理尺寸不足");
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGB,gl.RGB,gl.UNSIGNED_BYTE,image);
    ready = true;
    render();
    canvas.dataset.ready = "true";
    canvas.dataset.textureWidth = String(image.width);
    if(dynamic && report.preview_original_url){
      const nav=document.querySelector("#compare"), urls=sources(useHigh);
      nav.hidden=!urls.optimized&&!urls.presentation;
      mode=urls[version]?version:urls.presentation?"presentation":urls.optimized?"optimized":"original";
      canvas.dataset.version=mode;
      for(const b of nav.querySelectorAll("[data-version]")){
        b.hidden=!urls[b.dataset.version];
        b.setAttribute("aria-pressed",String(mode===b.dataset.version));
        b.onclick=()=>texture(high,b.dataset.version).catch(e=>status.textContent=e.message);
      }
      document.querySelector("#crop-pair").hidden=!urls.optimized;
    }
    return true;
  }
  await texture(false);
  if(dynamic && report.preview_original_url){
    const button=document.querySelector("#crop-pair"), pair=document.querySelector("#pair");
    button.onclick=async()=>{
      if(!pair.hidden){pair.hidden=true;pair.style.display="none";button.textContent="对比当前视野";return}
      const saved=mode;
      button.disabled=true;
      try{
        pair.width=canvas.width*2;pair.height=canvas.height;
        const ctx=pair.getContext("2d");
        for(const [i,v] of ["original","optimized"].entries()){
          if(!await texture(high,v))return;
          render();ctx.drawImage(canvas,i*canvas.width,0);
        }
        pair.hidden=false;pair.style.display="block";button.textContent="收起对照 · 左原始 / 右优化";
      }catch(e){status.textContent=e.message}
      finally{button.disabled=false;await texture(high,saved)}
    };
  }
  if (stage7) {
    const tools = document.querySelector("#stage7-tools");
    tools.hidden = false;
    const cameras = { desk: [12,-2,73], chair: [-124,-17,79], ceiling: [-136,65,85],
      floor: [-161,-66,85], seam: [-180,0,80] };
    for (const button of tools.querySelectorAll("[data-scene]")) {
      button.onclick = () => {
        [state.yaw,state.pitch,state.fov] = cameras[button.dataset.scene];
        render();
      };
    }
    const modes = tools.querySelectorAll("[data-mode]");
    for (const button of modes) {
      button.onclick = async () => {
        try {
          if (!await texture(high,button.dataset.mode)) return;
          mode = button.dataset.mode;
          for (const item of modes) item.setAttribute("aria-pressed",String(item.dataset.mode === mode));
        } catch (error) {
          status.textContent += "　|　" + error.message;
        }
      };
    }
  }
  if (report.high_available) {
    const detail = document.querySelector("#detail");
    detail.hidden = false;
    if (stage7) detail.textContent = "切换 4K";
    detail.onclick = async () => {
      detail.disabled = true;
      try {
        if (!await texture(!high)) return;
        high = !high;
        detail.textContent = stage7 ? (high ? "切换 2K" : "切换 4K") : (high ? "切换预览" : "切换高清");
      } catch (error) {
        status.textContent += "　|　保留当前分辨率 · " + error.message;
      } finally {
        detail.disabled = false;
      }
    };
  }
}

start().catch((error) => { status.textContent += "　|　" + error.message; });
