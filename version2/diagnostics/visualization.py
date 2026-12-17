"""Render diagnostic figures with Pillow and OpenCV."""
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


COLORS = ("#1260aa", "#c24223")
PALETTE = np.array([[23,25,35],[74,108,179],[77,188,166],[249,213,122]],np.uint8)
FONT = Path(os.environ.get("WINDIR", ".")) / "Fonts" / "msyh.ttc"


def thumb(image: np.ndarray, size: tuple) -> Image.Image:
    result = Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    result.thumbnail(size)
    return result


def visualize(root: Path, images: list, inventory: list, poses: list, intrinsics: list,
              contribution: list, small: dict, count: np.ndarray, pairs: list, evidence: dict,
              candidates: dict, results: list) -> None:
    """Generate contact sheets, sphere and ERP plots, and auxiliary matching figures."""
    vdir = root/"visualizations"
    vdir.mkdir(exist_ok=True)
    font = ImageFont.truetype(str(FONT),13) if FONT.exists() else ImageFont.load_default()
    n = len(images)
    palette = [COLORS[int(r["group"]!="numeric")] for r in inventory]
    contact_sheets(root,images,inventory,poses,intrinsics,contribution)
    by_k = {p["index"]:p for p in intrinsics}
    heat = Image.fromarray(PALETTE[np.minimum(count,3)])
    heat.thumbnail((1080,540))
    page = Image.new("RGB",(heat.width,heat.height+36),"white")
    page.paste(heat,(0,36))
    d = ImageDraw.Draw(page)
    for j,name in enumerate(("0 missing","1 view","2 views","3+ views")):
        d.rectangle((j*130+10,10,j*130+27,26),fill=tuple(PALETTE[j]))
        d.text((j*130+33,9),name,fill="black",font=font)
    page.save(vdir/"coverage_heatmap.png")
    # Longitude/latitude contours are raster edges, so the seam has no connecting line.
    plot = np.full((360,720,3),250,np.uint8)
    for i,hit in small.items():
        edge = cv2.morphologyEx(hit,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
        plot[edge>0] = (115,165,211) if inventory[i]["group"]=="numeric" else (221,138,109)
    page = Image.new("RGB",(790,425),"white")
    page.paste(Image.fromarray(plot),(48,27))
    d = ImageDraw.Draw(page)
    d.text((48,3),"Camera footprints and optical axes | blue numeric / orange other",fill="black",font=font)
    for yaw in range(-180,181,60):
        x=48+2*(yaw+180)
        d.text((x-10,389),str(yaw),fill="black",font=font)
    for pitch in range(-90,91,30):
        d.text((5,20+2*(90-pitch)),str(pitch),fill="black",font=font)
    for p in poses:
        x=48+2*(p["yaw"]+180)
        y=27+2*(90-p["pitch"])
        d.ellipse((x-2,y-2,x+2,y+2),fill=palette[p["index"]])
        d.text((x+3,y-6),str(p["index"]),fill=palette[p["index"]],font=font)
    page.save(vdir/"camera_longitude_latitude.png")
    # Two orthographic views of the same unit sphere, no position interpretation.
    page = Image.new("RGB",(1050,560),"white")
    d = ImageDraw.Draw(page)
    d.text((22,12),"Unit sphere | optical axes and approximate view cones | blue numeric / orange other",fill="black",font=font)
    grid = np.linspace(0,2*np.pi,181)
    for panel,angle in enumerate((-.65,2.49)):
        view = cv2.Rodrigues(np.array([.28,angle,0.]))[0]
        def xy(point):
            x,y,_ = view@point
            return 263+panel*525+207*x,290+207*y
        d.ellipse((56+panel*525,83,470+panel*525,497),outline="#777")
        for height in np.linspace(-.8,.8,5):
            radius = np.sqrt(1-height**2)
            d.line([xy([radius*np.sin(t),height,radius*np.cos(t)]) for t in grid],fill="#ddd")
        for axis,name in zip(np.eye(3),"XYZ"):
            d.line([xy(-axis),xy(axis)],fill="#999")
            d.text(xy(axis*1.1),name,fill="black",font=font)
        for p in poses:
            i=p["index"]
            axis=np.array([p["dx"],p["dy"],p["dz"]])
            if (view@axis)[2]<0:
                continue
            k = by_k[i]
            # Project a small bounding cone on the unit sphere using the half-diagonal angle.
            angle_fov = np.arctan(np.hypot(np.tan(np.radians(k["hfov"]/2)),np.tan(np.radians(k["vfov"]/2))))
            a = np.cross(axis,[0,1,0] if abs(axis[1])<.9 else [1,0,0])
            a /= np.linalg.norm(a)
            b = np.cross(axis,a)
            outline=[xy(np.cos(angle_fov)*axis+np.sin(angle_fov)*(a*np.cos(t)+b*np.sin(t))) for t in grid[::6]]
            d.line(outline,fill="#c8d2da" if palette[i]==COLORS[0] else "#e5cec7")
            x,y=xy(axis)
            d.ellipse((x-3,y-3,x+3,y+3),fill=palette[i])
            d.text((x+4,y-7),str(i),fill=palette[i],font=font)
    page.save(vdir/"camera_directions_3d.png")
    matrix=np.zeros((n,n),np.float32)
    page=Image.new("RGB",(850,880),"white")
    d=ImageDraw.Draw(page)
    d.text((20,10),"Auxiliary SIFT/RANSAC graph | independent of Stitcher",fill="black",font=font)
    positions=[(425+375*np.cos(t),440+375*np.sin(t)) for t in np.arange(n)*2*np.pi/n]
    for p in pairs:
        i,j=p["i"],p["j"]
        matrix[i,j]=matrix[j,i]=p["confidence"]
        if p["edge"]:
            d.line((positions[i],positions[j]),fill="#aebcc6",width=2)
    for i,(x,y) in enumerate(positions):
        d.ellipse((x-10,y-10,x+10,y+10),fill=palette[i])
        d.text((x,y),str(i),anchor="mm",fill="white",font=font)
    page.save(root/"matching/match_graph.png")
    image=cv2.applyColorMap(np.uint8(matrix/max(1.,matrix.max())*255),cv2.COLORMAP_VIRIDIS)
    image=cv2.resize(image,(720,720),interpolation=cv2.INTER_NEAREST)
    page=Image.new("RGB",(768,774),"white")
    page.paste(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),(42,43))
    d=ImageDraw.Draw(page)
    d.text((42,3),f"Auxiliary confidence | 0 to {matrix.max():.2f}",fill="black",font=font)
    for i in range(n):
        x=720*(i+.5)/n
        d.text((42+x,32),str(i),anchor="mm",fill="black",font=font)
        d.text((24,43+x),str(i),anchor="mm",fill="black",font=font)
    page.save(root/"matching/match_confidence_matrix.png")
    excluded_matches(root,images,inventory,evidence,candidates)
    group_chart(root,results)


def contact_sheets(root: Path, images: list, inventory: list, poses: list, intrinsics: list,
                   contribution: list) -> None:
    """Lay out full source filenames and pose annotations without overflowing cells."""
    font = ImageFont.truetype(str(FONT),13) if FONT.exists() else ImageFont.load_default()
    by_pose = {p["index"]:p for p in poses}
    by_k = {p["index"]:p for p in intrinsics}
    by_c = {p["index"]:p for p in contribution}
    for annotated, dest in ((False,root/"dataset/input_contact_sheet.jpg"),
                            (True,root/"visualizations/pose_contact_sheet.jpg")):
        page = Image.new("RGB",(1440,248*((len(images)+5)//6)),"white")
        draw = ImageDraw.Draw(page)
        for i,image in enumerate(images):
            x,y = (i%6)*240,(i//6)*248
            page.paste(thumb(image,(230,175)),(x+5,y+4))
            label = f'{i:02} {inventory[i]["name"]}'
            split = len(label)
            while draw.textlength(label[:split],font=font)>230:
                split -= 1
            color = COLORS[int(inventory[i]["group"]!="numeric")]
            draw.text((x+5,y+180),label[:split]+"\n"+label[split:],fill=color,font=font)
            if annotated:
                p = by_pose.get(i)
                label = "Outside Stitcher component" if p is None else (
                    f'Yaw {p["yaw"]:.1f} / Pitch {p["pitch"]:.1f} / fx {by_k[i]["fx"]:.0f}\n'
                    f'Area {by_c[i]["total"]:.2%} / Unique {by_c[i]["unique"]:.2%}')
                draw.text((x+5,y+212),label,fill="black",font=font)
        page.save(dest,quality=90)


def excluded_matches(root: Path, images: list, inventory: list, evidence: dict, candidates: dict) -> None:
    """Draw the best auxiliary inlier matches for the target images."""
    font = ImageFont.truetype(str(FONT),13) if FONT.exists() else ImageFont.load_default()
    for excluded, rows in candidates.items():
        dest=root/"matching/excluded_image_analysis"
        dest.mkdir(parents=True,exist_ok=True)
        for rank,p in enumerate(rows,1):
            i,j=p["i"],p["j"]
            a,b=thumb(images[i],(465,600)),thumb(images[j],(465,600))
            page=Image.new("RGB",(a.width+b.width+10,max(a.height,b.height)+52),"white")
            page.paste(a,(0,52))
            page.paste(b,(a.width+10,52))
            d=ImageDraw.Draw(page)
            d.text((5,4),f'{i} {inventory[i]["name"]} / {j} {inventory[j]["name"]}\n'
                   f'{p["inliers"]}/{p["matches"]} RANSAC inliers',fill="black",font=font)
            if (i,j) in evidence:
                u,w,_=evidence[i,j]
                for x,y in zip(u,w):
                    d.line((x[0]*a.width/images[i].shape[1],52+x[1]*a.height/images[i].shape[0],
                            a.width+10+y[0]*b.width/images[j].shape[1],52+y[1]*b.height/images[j].shape[0]),
                           fill="#46e4c2")
            page.save(dest/f"{excluded:03}_{rank}_{i}_{j}.jpg",quality=90)


def group_chart(root: Path, results: list) -> None:
    """Compare both coverage metrics for each controlled run."""
    font = ImageFont.truetype(str(FONT),13) if FONT.exists() else ImageFont.load_default()
    page=Image.new("RGB",(790,100+46*len(results)),"white")
    d=ImageDraw.Draw(page)
    d.text((18,10),"Group comparison | ERP pixel (blue) / sphere area (orange)",fill="black",font=font)
    for row_number,r in enumerate(results):
        y=46+46*row_number
        d.text((12,y),f'{r["group"]}{r.get("repeat","")}',fill="black",font=font)
        if r["status"]=="ok":
            for j,key in enumerate(("pixel","sphere")):
                value=r[key]
                d.rectangle((60,y+j*18,60+590*value,y+j*18+13),fill=COLORS[j])
                d.text((69+590*value,y+j*18-3),f"{value:.2%}",fill="black",font=font)
        else:
            d.text((63,y),r.get("reason",""),fill="black",font=font)
    page.save(root/"experiments/group_comparison.png")
