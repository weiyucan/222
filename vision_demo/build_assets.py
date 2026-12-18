"""Prepare isolated gallery files once, using the local project outputs only."""
from pathlib import Path
import sys, json, csv, shutil, hashlib, collections
import numpy as np
import cv2
from PIL import Image, ImageOps
ROOT=Path(__file__).resolve().parents[1]
WEB=ROOT/"AI-Panorama-Lab/AI-Panorama-Lab"
sys.path.insert(0,str(WEB))
from panorama_stitching.pipeline import stitch_set,example_paths
OUT=ROOT/"outputs"
BASE=OUT/"demo_release"
A=BASE/"assets"
S=OUT/"stage7/final"
B=OUT/"stage7b/bench"
D=OUT/"stage7d/run01"
V=OUT/"stage7d3/run01"
A.mkdir(parents=True,exist_ok=True)
records=[]
def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf8")
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def inspect(p,count=None,origin="实验图表",role="技术讲解",ai=False,manual=False):
    with Image.open(p) as im:
        im.load()
        records.append(dict(path=p.relative_to(ROOT).as_posix(),format=im.format,width=im.width,height=im.height,
           bytes=p.stat().st_size,decoded=True,input_count=count,source=origin,role=role,ai=ai,manual=manual,
           sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
        return im.convert("RGB")
def copy(p,name,*meta):
    inspect(p,*meta)
    shutil.copyfile(p,A/name)
    return 'assets/'+name
def jpg(im,name,size=None):
    if size:
        im=im.copy()
        im.thumbnail(size,Image.Resampling.LANCZOS)
    im.save(A/name,quality=91,subsampling=0)
    return 'assets/'+name
def perspective(im,yaw,pitch,hfov,size,cylinder=False):
    w,h=size
    y,x=np.indices((h,w),np.float32)
    focal=w/2/np.tan(np.radians(hfov/2))
    x=(x-w/2)/focal
    y=(y-h/2)/focal
    s,c=np.sin(np.radians(pitch)),np.cos(np.radians(pitch))
    z=c+y*s
    u=(np.arctan2(x,z)/(2*np.pi)+.5+yaw/360)%1
    v=(c*y-s)/np.hypot(x,z)
    v=.5+(v*1500/1268 if cylinder else np.arctan(v)/np.pi)
    return Image.fromarray(cv2.remap(np.asarray(im),np.float32(u*im.width),np.float32(v*im.height).clip(0,im.height-1),
                                    cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP))

def build():
    cases=[]
    def add(key,title,desc,path,count,used,angle,mode="sphere",real=False,coverage=None,ai=0,manual=False,status="rejected"):
        source="实拍" if real else "模拟取景"
        cat={"sphere":"球面 360°","cylinder":"水平 360°","flat":"普通宽幅"}[mode]
        im=inspect(path,count,source,"精选展示",bool(ai),manual)
        full=key+path.suffix
        shutil.copyfile(path,A/full)
        preview=jpg(im,key+"-preview.jpg",(1536,900))
        if mode=="flat":
            thumb=ImageOps.fit(im,(800,450))
            banner=ImageOps.fit(im,(1920,610))
        else:
            thumb=perspective(im,*angle[:2],76 if mode=="cylinder" else 106,(800,450),mode=="cylinder")
            banner=perspective(im,angle[0]-18,angle[1]+3,96 if mode=="cylinder" else 123,(1920,610),mode=="cylinder")
        cases.append(dict(id=key,title=title,category=cat,description=desc,source_type=source,projection=mode,
            preview_path=preview,full_path="assets/"+full,thumbnail_path=jpg(thumb,key+"-thumb.jpg"),
            banner=jpg(banner,key+"-banner.jpg"),width=im.width,height=im.height,input_count=count,
            registered_count=used,real_coverage=coverage,ai_repaired_ratio=ai,manual_assistance=manual,
            geometry_status=status,view=angle,available_features=["zoom","download","fullscreen","hd"]+
                ([] if mode=="flat" else ["rotation"])+(["before"] if ai else [])))
    lab=read(OUT/"stage7/metrics.json")
    add("lab","智慧实验室","从工作台到天花板，观察真实手持拍摄中的细节与缺口。",S/"panorama_repaired_4096.png",39,lab["frame_count"],[6,-5,71],real=True,coverage=lab["coverage"]["sphere"],ai=lab["ai_area_sphere"],manual=True)
    cases[-1]["before"]=copy(S/"panorama_original_4096.png","lab-before.png",39,"实拍")
    for key,code,title,text,angle in [
        ("factory","06","工业厂房","沿着钢梁与管线环视厂房，探索完整的球面空间。",[-68,7,78]),
        ("gallery","08","室内展厅","在展陈与灯光之间，观察连续的墙面和穹顶纹理。",[67,0,72]),
        ("room","11","数字化房间","从窗边到木质顶棚，查看室内空间的连续细节。",[83,-6,72])]:
        report=read(B/code/"result.json")
        add(key,title,text,B/code/"panorama.png",report["input_count"],len(report["participants"]),angle,coverage=report["coverage"]["sphere"],status=report["geometry_status"])
    add("ring","实验室环拍","十张实拍照片首尾相连，沿水平方向浏览整个实验室。",OUT/"stage6/partial/raw14_horizontal.png",10,10,[-108,0,64],"cylinder",True,status=None)
    add("clock","校园钟楼","由两张相邻照片拼接而成的校园宽幅实景。",WEB/"images/Clock/panorama.jpg",2,2,[0,0,65],"flat",True,status=None)
    samples={}
    for key,paths in [("clock",example_paths("clock")),("raw1",sorted((ROOT/"version2/raw1").glob("*.jpg")))]:
        samples[key]=[copy(p,key+str(i)+".jpg",len(paths),"实拍","实时拼接输入") for i,p in enumerate(paths)]
    inspect(OUT/"horizontal360.png",29,"实拍","非精选，采用另一组柱面环拍")
    copy(OUT/"normal.png","raw1.png",4,"实拍","普通拼接备用")
    tmp=BASE/"clock_evidence"
    tmp.mkdir(exist_ok=True)
    res=stitch_set(list(example_paths("clock")),tmp,scoring="original",projection="auto")
    write(tmp/"metrics.json",res)
    for f in tmp.glob("*.jpg"):
        copy(f,"sift-"+f.name,2,"实拍")
    for code in ("06","07"):
        for f in ("panorama","valid"):
            copy(B/code/(f+".png"),code+"-"+f+".png",32 if code=="06" else 30,"模拟取景")
    copy(S/"ai_fill_mask_4096.png","ai-mask.png",39,"实拍缺口蒙版","技术讲解",True)
    copy(S/"panorama_inpainted_only_4096.png","ai-only.png",39,"实拍","技术讲解",True)
    for k in ("baseline","optimized"):
        copy(V/("baseline" if k=="baseline" else "final")/(k+"_2048.png"),k+".png",39,"实拍")
    for name in ("chair","desk","window"):
        copy(V/"comparison"/(name+"_before_after.jpg"),name+".jpg",39,"实拍")
    for name in ("parallax_map","seam_map","overlap_preview"):
        copy(V/"diagnostics"/(name+".png"),name+".png",39,"实拍诊断")
    layer=V/"layers/2048/layer_0006.tif"
    inspect(layer,1,"实拍","独立投影图层")
    Image.open(layer).save(A/"layer.png")
    for name in ("01_connectivity","02_largest"):
        copy(D/"figures"/(name+".png"),name+".png")
    for name in ("outcomes","pose","timing"):
        copy(B/"figures"/(name+".png"),name+".png")
    graph=rows(D/"strategy_summary.csv")
    stats={k:[dict(group=x["group"],ratio=float(x["largest_after"]),components=int(float(x["components_after"]))) for x in graph
               if x["method"]==k and x["group"] in ("S06","S07","S08","S11")] for k in ("A","E12")}
    result=rows(B/"group_results.csv")
    bench={label:dict(collections.Counter(x["人工复核"] for x in result if x["类型"]==label)) for label in ("模拟","实拍")}
    for p in [B/"group_results.csv",B/"coverage_comparison.csv",B/"mode_accuracy.csv",B/"browser_results.csv",
              D/"strategy_summary.csv",V/"visual_metrics.csv",OUT/"stage7/metrics.json"]:
        shutil.copyfile(p,BASE/p.name)
    write(BASE/"demo_manifest.json",dict(cases=cases,samples=samples,graph=stats,bench=bench,
        assets={p.name:p.stat().st_size for p in sorted(A.iterdir()) if p.is_file()},
        modes=rows(B/"mode_accuracy.csv"),browser_runs=len(rows(B/"browser_results.csv")),
        coverage=[row for row in rows(B/"coverage_comparison.csv") if row["组别"] in ("S06","S07")]))
    write(BASE/"asset_inventory.json",dict(images=records,three_d=[],recordings=[],
        note="基于生成前工作树检索。未找到可发布的三维模型、独立三维服务或本地录屏。模拟取景覆盖率仅指投影有效区域。"))
    sheet=Image.new("RGB",(1240,1200))
    for i,entry in enumerate(cases):
        sheet.paste(Image.open(BASE/entry["banner"]).resize((620,198)),(i%2*620,i//2*400))
        sheet.paste(Image.open(BASE/entry["thumbnail_path"]).resize((355,200)),(i%2*620,i//2*400+199))
    sheet.save(BASE/"selection.jpg",quality=94)

if __name__=="__main__":
    build()
