"""Render numeric diagnostics and source image evidence."""
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from version2.diagnostics.visualization import FONT, PALETTE, thumb


def font():
    return ImageFont.truetype(str(FONT),14) if FONT.exists() else ImageFont.load_default()


def dataset_sheet(root,images,inventory):
    """Write both captures with qualified IDs."""
    canvas=Image.new("RGB",(1540,222*((len(images)+6)//7)),"white")
    d=ImageDraw.Draw(canvas)
    for i,image in enumerate(images):
        x,y=220*(i%7),222*(i//7)
        canvas.paste(thumb(image,(211,165)),(x+6,y+4))
        capture,name=inventory[i]["id"].split("/",1)
        d.text((x+6,y+170),f"{i:02d} {capture}/\n{name[:23]}\n{name[23:]}",
               fill="black",font=font(),spacing=0)
    canvas.save(root/"dataset/contact_sheet.jpg",quality=90)


def evidence_figures(root,images,names,layers,rows,pairs,edges):
    """Render the match matrix, graph, and requested candidate images."""
    dest=root/"cross_matching"
    h=[i for i in layers if layers[i]=="horizontal"]
    v=[i for i in layers if layers[i]!="horizontal"]
    matrix=np.zeros((len(h),len(v)),np.uint8)
    for row in rows:
        if row["cross"]:
            matrix[h.index(row["i"]),v.index(row["j"])]=min(255,row["mutual_unique"]*4)
    raster=cv2.resize(cv2.applyColorMap(matrix,cv2.COLORMAP_VIRIDIS),(720,580),interpolation=cv2.INTER_NEAREST)
    canvas=Image.new("RGB",(810,635),"white")
    d=ImageDraw.Draw(canvas)
    d.text((10,6),"Reciprocal matches | rows raw5 and columns raw6 in natural order",fill="black",font=font())
    canvas.paste(Image.fromarray(raster[:,:,::-1]),(65,44))
    for r,i in enumerate(h):
        d.text((4,44+20*r),names[i].split("/")[1],fill="black",font=font())
    for c,i in enumerate(v):
        d.text((66+20*c,26),str(i-v[0]+1),fill="black",font=font())
    canvas.save(dest/"match_matrix.png")
    canvas=Image.new("RGB",(1000,760),"white")
    d=ImageDraw.Draw(canvas)
    colors={"horizontal":"#1260aa","floor":"#108066","transition":"#1a1a1a","ceiling":"#c24223"}
    d.text((18,10),"Verified edges | blue horizontal, green floor, black transition, orange ceiling",
           fill="black",font=font())
    xy={i:(500+337*np.cos(t),390+322*np.sin(t)) for i,t in enumerate(np.arange(len(names))*2*np.pi/len(names))}
    for i,j in edges:
        d.line((xy[i],xy[j]),fill="#93adc5",width=2)
    for i,(x,y) in xy.items():
        d.ellipse((x-9,y-9,x+9,y+9),fill=colors[layers[i]])
        d.text((x,y),str(i),fill="white",anchor="mm",font=font())
    canvas.save(dest/"cross_group_graph.png")
    priorities=[("raw5/17.jpg","raw6/9.jpg"),("raw5/18.jpg","raw6/9.jpg"),("raw6/9.jpg","raw6/12.jpg")]
    floor=sorted((r for r in rows if r["cross"] and layers[r["j"]]=="floor"),
                 key=lambda r:(r["accepted"],r.get("rotation_inliers",0),r["mutual_unique"]),reverse=True)[:5]
    for idx,(source,target) in enumerate(priorities+[(r["source"],r["target"]) for r in floor],1):
        if source not in names or target not in names:
            continue
        i,j=names.index(source),names.index(target)
        row=next(r for r in rows if (r["i"],r["j"])==(i,j))
        a,b=thumb(images[i],(450,600)),thumb(images[j],(450,600))
        canvas=Image.new("RGB",(a.width+b.width+8,max(a.height,b.height)+64),"white")
        canvas.paste(a,(0,64))
        canvas.paste(b,(a.width+8,64))
        d=ImageDraw.Draw(canvas)
        d.text((6,5),f"{source} / {target}\n{row['mutual_unique']} reciprocal sites | {row['reason'] or 'verified'}",
               fill="black",font=font())
        if (i,j) in pairs:
            p=pairs[i,j]
            for u,v in zip(p["u"],p["v"]):
                d.line((u[0]*a.width/images[i].shape[1],64+u[1]*a.height/images[i].shape[0],
                        a.width+8+v[0]*b.width/images[j].shape[1],64+v[1]*b.height/images[j].shape[0]),fill="#2de8ae")
        canvas.save(dest/f"candidate_{idx}.jpg")


def model_figures(root,rendered,count,poses, *, accepted: bool):
    """Export coverage counts, optical directions, and six perspective views."""
    Image.fromarray(PALETTE[np.minimum(count,3)]).save(root/"coverage_heatmap.png")
    axes=Image.new("RGB",(780,410),"white")
    d=ImageDraw.Draw(axes)
    d.text((12,8),"Optical directions | yaw [-180,180], pitch [-90,90] | blue raw5, orange raw6",
           fill="black",font=font())
    d.rectangle((30,30,750,390),outline="#aaa")
    for p in poses:
        x,y=30+2*(p["yaw"]+180),30+2*(90-p["pitch"])
        d.ellipse((x-3,y-3,x+3,y+3),fill="#1260aa" if p["id"].startswith("raw5/") else "#c24223")
        d.text((x+3,y),str(p["index"]),fill="black",font=font())
    axes.save(root/"optical_axes.png")
    view=Image.new("RGB",(930,685),"white")
    d=ImageDraw.Draw(view)
    d.text((5,3),"ACCEPTED" if accepted else "REJECTED / DIAGNOSTIC ONLY",
           fill="black" if accepted else "#a93626",font=font())
    h,w=rendered.shape[:2]
    grid=(np.arange(300,dtype=np.float32)+.5)/150-1
    x,y=np.meshgrid(grid,grid)
    rays=np.stack((x,y,np.ones_like(x)),axis=-1)
    directions=(("FRONT",[0,0,0]),("RIGHT",[0,90,0]),("BACK",[0,180,0]),
                ("LEFT",[0,-90,0]),("UP",[90,0,0]),("DOWN",[-90,0,0]))
    for idx,(label,rot) in enumerate(directions):
        rx,ry,rz=(rays@cv2.Rodrigues(np.radians(rot))[0].T).transpose(2,0,1)
        px=((np.arctan2(rx,rz)/(2*np.pi)+.5)*w-.5).astype(np.float32)
        py=np.clip((.5+np.arctan2(ry,np.hypot(rx,rz))/np.pi)*h-.5,0,h-1).astype(np.float32)
        image=cv2.remap(rendered,px,py,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        i,j=310*(idx%3),28+328*(idx//3)
        d.text((i+4,j+2),label,fill="black",font=font())
        view.paste(Image.fromarray(image[:,:,::-1]),(i+4,j+23))
    view.save(root/"six_views.png")


def comparison_figure(root,rows):
    """Compare ERP and area-weighted coverage across groups."""
    canvas=Image.new("RGB",(920,80+49*len(rows)),"white")
    d=ImageDraw.Draw(canvas)
    d.text((12,8),"Coverage | blue ERP, orange sphere | 70% ERP gate",fill="black",font=font())
    for j,r in enumerate(rows):
        y=42+49*j
        d.text((12,y),r["group"],fill="black",font=font())
        if "pixel" not in r:
            d.text((45,y),r.get("reason",""),fill="black",font=font())
            continue
        for k,key in enumerate(("pixel","sphere")):
            x=45+540*r[key]
            d.rectangle((45,y+19*k,x,y+19*k+13),fill=("#1260aa","#c24223")[k])
            d.text((x+7,y+19*k-2),f"{r[key]:.2%}",fill="black",font=font())
        d.line((423,y-2,423,y+34),fill="#353535",width=1)
        d.text((675,y),f"M1 holdout median: {r['m1_median']:.1f} px" if r["m1_median"] is not None
               else "M1: insufficient holdout",fill="black",font=font())
    canvas.save(root/"comparison.png")
