"""Calibrate a checked board on native-size frames and evaluate unseen views."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from version2.diagnostics.run_diagnostics import png, save
from version2.diagnostics.visualization import thumb
from version2.source_code.io_utils import read_image


def scale_intrinsics(k: np.ndarray, source: tuple, target: tuple) -> np.ndarray:
    """Map native pixel centers to OpenCV resize's destination pixel centers."""
    sx,sy = (target[0]/source[0],target[1]/source[1])
    transform=np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])
    return transform @ k


def metadata(path: Path) -> tuple:
    """Read capture properties used to compare camera modes."""
    with Image.open(path) as image:
        exif=image.getexif()
        fields=exif.get_ifd(34665)
        return (image.size, exif.get(272), str(fields.get(37386)),
                str(fields.get(41989)), fields.get(42036), str(fields.get(41986)),exif.get(274))


def detect(image: np.ndarray, board: tuple) -> np.ndarray | None:
    """Detect downsampled corners, then refine at native resolution."""
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    low=cv2.resize(gray,(round(w*.33),round(h*.33)),interpolation=cv2.INTER_AREA)
    ok,corners=cv2.findChessboardCornersSB(low,board,cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    corners=((corners+.5)*[w/low.shape[1],h/low.shape[0]]-.5).astype(np.float32)
    return cv2.cornerSubPix(gray,corners,(7,7),(-1,-1),
                            (cv2.TERM_CRITERIA_MAX_ITER|cv2.TERM_CRITERIA_EPS,40,.002))


def heldout_error(obj, pts, k, dist):
    """Estimate target pose with alternate corners, measure unused corners."""
    keep=np.arange(len(pts))%2==0
    ok,r,t=cv2.solvePnP(obj[keep],pts[keep],k,dist)
    if not ok:
        raise RuntimeError("Could not estimate chessboard holdout pose")
    pred=cv2.projectPoints(obj[~keep],r,t,k,dist)[0]
    return np.linalg.norm(pred.reshape(-1,2)-pts[~keep].reshape(-1,2),axis=1)


def run(folder: Path, capture: Path, root: Path, board: tuple, square_mm=None) -> dict:
    """Calibrate training views and compare distortion on held-out board imagery."""
    cv2.setNumThreads(1)
    files=sorted(p for p in folder.rglob("*") if p.suffix.lower() in (".jpg",".jpeg",".png"))
    inputs=sorted(p for p in capture.rglob("*") if p.suffix.lower() in (".jpg",".jpeg",".png"))
    modes=set(map(metadata,inputs))
    if len(modes)!=1:
        raise ValueError(f"Capture metadata has more than one coordinate or camera mode: {modes}")
    mode=modes.pop()
    size=mode[0]
    obj=np.zeros((np.prod(board),3),np.float32)
    obj[:,:2]=np.mgrid[:board[0],:board[1]].T.reshape(-1,2)
    if square_mm:
        obj*=square_mm
    checked,accepted,seen=[],[],set()
    sheet=Image.new("RGB",(1000,200*((len(files)+4)//5)),"white")
    draw=ImageDraw.Draw(sheet)
    for i,p in enumerate(files):
        digest=hashlib.sha256(p.read_bytes()).hexdigest()
        photo=read_image(p)
        if photo is None:
            raise RuntimeError(f"Unable to decode {p}")
        status="duplicate" if digest in seen else "different recorded mode or dimensions" if metadata(p)!=mode else "corner detection failed"
        seen.add(digest)
        if status=="corner detection failed":
            corners=detect(photo,board)
            if corners is not None:
                status="detected"
                accepted.append((p,corners,len(checked)))
                cv2.drawChessboardCorners(photo,board,corners,True)
        checked.append(dict(file=p.name,status=status,sha256=digest))
        x,y=i%5*200,i//5*200
        sheet.paste(thumb(photo,(193,159)),(x+2,y+2))
        draw.text((x+3,y+163),f"{i:02} {p.name[:22]}\n{status}",fill="black")
        print(p.name,status,flush=True)
    root.mkdir(parents=True,exist_ok=True)
    sheet.save(root/"calibration_contact_sheet.jpg",quality=90)
    if len(accepted)<8:
        save(root,"calibration_errors.csv",checked)
        raise RuntimeError(f"Only {len(accepted)} eligible chessboard views")
    test=[v for i,v in enumerate(accepted) if i%4==1]
    train=[v for i,v in enumerate(accepted) if i%4!=1]
    def calibrate(samples,flags=0):
        return cv2.calibrateCamera([obj]*len(samples),[v[1] for v in samples],size,None,None,flags=flags)
    rms,k,dist,rot,trans=calibrate(train)
    zero_flags=(cv2.CALIB_ZERO_TANGENT_DIST|cv2.CALIB_FIX_K1|cv2.CALIB_FIX_K2|cv2.CALIB_FIX_K3)
    _,k0,d0,_,_=calibrate(train,zero_flags)
    aggregate=[]
    for (_,pts,index),r,t in zip(train,rot,trans):
        pred=cv2.projectPoints(obj,r,t,k,dist)[0]
        e=np.linalg.norm(pred.reshape(-1,2)-pts.reshape(-1,2),axis=1)
        checked[index].update(split="train",rms=float(np.sqrt(np.mean(e**2))),median=float(np.median(e)),p90=float(np.quantile(e,.9)))
    for _,pts,index in test:
        e=heldout_error(obj,pts,k,dist)
        z=heldout_error(obj,pts,k0,d0)
        aggregate.extend(e.tolist())
        checked[index].update(split="test",rms=float(np.sqrt(np.mean(e**2))),median=float(np.median(e)),
                              p90=float(np.quantile(e,.9)),no_dist_median=float(np.median(z)))
    # Sensitivity to the small board sample, using an alternative fixed split.
    _,k1,d1,_,_=calibrate([v for i,v in enumerate(accepted) if i%4!=2])
    allpts=np.concatenate([p for _,p,_ in accepted]).reshape(-1,2)
    hull=cv2.convexHull(allpts)
    sensor_area=float(cv2.contourArea(hull)/np.prod(size))
    scale=(800/size[0],600/size[1])
    cover=np.full((600,800,3),235,np.uint8)
    cv2.polylines(cover,[np.round(hull[:,0]*scale).astype(np.int32)],True,(15,90,135),2)
    for u,v in np.round(allpts*scale).astype(int):
        cv2.circle(cover,(u,v),2,(35,90,167),-1)
    png(root/"calibration_corner_coverage.png",cover)
    image=read_image(test[0][0])
    restored=cv2.undistort(image,k,dist)
    comparison=Image.new("RGB",(1200,485),"white")
    comparison.paste(thumb(image,(600,450)),(0,30))
    comparison.paste(thumb(restored,(600,450)),(600,30))
    painter=ImageDraw.Draw(comparison)
    painter.text((6,5),"Original holdout",fill="black")
    painter.text((606,5),"Undistorted at same focal length",fill="black")
    comparison.save(root/"undistortion_comparison.jpg",quality=93)
    summary=dict(native_size=list(size),camera_metadata=list(mode),square_mm=square_mm,
                 board_inner_corners=list(board),train=len(train),holdout=len(test),input=len(files),
                 rms_train=float(rms),holdout_median=float(np.median(aggregate)),
                 holdout_p90=float(np.quantile(aggregate,.9)),corner_hull_fraction=sensor_area,
                 alternate_fx=float(k1[0,0]),alternate_fy=float(k1[1,1]),alternate_dist=d1.ravel().tolist())
    save(root,"camera_matrix.json",dict(K=k.tolist(),**summary))
    save(root,"distortion_coefficients.json",dict(model="opencv_k1_k2_p1_p2_k3",coefficients=dist.ravel().tolist()))
    save(root,"calibration_errors.csv",checked)
    print(summary,flush=True)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("version2/calibration_data"))
    parser.add_argument("--capture",type=Path,default=Path("outputs/stage4/supplemented/input"))
    parser.add_argument("--output",type=Path,default=Path("outputs/stage5"))
    parser.add_argument("--board",type=int,nargs=2,required=True,metavar=("COLS","ROWS"))
    parser.add_argument("--square-mm",type=float)
    args=parser.parse_args()
    if min(args.board)<3 or (args.square_mm is not None and args.square_mm<=0):
        parser.error("Invalid board dimensions")
    run(args.input,args.capture,args.output,tuple(args.board),args.square_mm)
