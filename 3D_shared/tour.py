"""Render interpolated, smoothed camera paths from a Graphdeco model."""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parent / "third_party/gaussian-splatting"))
from gaussian_renderer import GaussianModel, render
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix


@torch.no_grad()
def tour(root):
    model = root / "gaussians"
    cams = sorted(json.loads((model / "cameras.json").read_text()), key=lambda c:c["img_name"])
    xyz = np.array([c["position"] for c in cams])
    rot = Rotation.from_matrix([c["rotation"] for c in cams])
    dist = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    angle = (rot[:-1].inv()*rot[1:]).magnitude()
    cuts = np.flatnonzero((dist>5*np.median(dist)) | (angle>0.65))+1
    clips = [s for s in np.split(np.arange(len(cams)),cuts) if len(s)>=4]
    print("segments",[(s[0],s[-1]) for s in clips],flush=True)
    if not clips:
        raise ValueError("No continuous trajectory")
    gauss = GaussianModel(3)
    ply = max((model/"point_cloud").glob("iteration_*/point_cloud.ply"),
              key=lambda p:int(p.parent.name.split("_")[-1]))
    gauss.load_ply(str(ply))
    c = cams[0]
    w,h = [2*round(c[k]/4) for k in ("width","height")]
    fx,fy = [2*np.arctan(c[a]/(2*c[b])) for a,b in (("width","fx"),("height","fy"))]
    proj = getProjectionMatrix(0.01,100.,fx,fy).T.cuda()
    pipe = SimpleNamespace(debug=False,antialiasing=False,compute_cov3D_python=False,convert_SHs_python=False)
    bg = torch.zeros(3,device="cuda")
    cmd = ["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{w}x{h}",
           "-r","30","-i","-","-c:v","libx264","-crf","17","-pix_fmt","yuv420p",
           "-movflags","+faststart",str(root/"tour.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for ids in clips:
            t = np.linspace(ids[0],ids[-1],max(60,10*(len(ids)-1)))
            centers = gaussian_filter1d(np.stack([np.interp(t,ids,a) for a in xyz[ids].T],1),5,axis=0)
            R = Slerp(ids,rot[ids])(t).as_matrix()
            R = Rotation.from_matrix(gaussian_filter1d(R,5,axis=0)).as_matrix()
            for pos,ori in zip(centers,R):
                view = torch.eye(4,device="cuda")
                view[:3,:3] = torch.as_tensor(ori,device="cuda")
                view[3,:3] = torch.as_tensor(-pos@ori,device="cuda")
                cam = MiniCam(w,h,fy,fx,0.01,100.,view,view@proj)
                rgb = render(cam,gauss,pipe,bg)["render"]
                enc.stdin.write((rgb.permute(1,2,0)*255+0.5).byte().cpu().numpy().tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__=="__main__":
    tour(Path(sys.argv[1]))
