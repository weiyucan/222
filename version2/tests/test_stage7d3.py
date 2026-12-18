"""Controlled local geometry and rendering invariants. No historical paths required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import cv2
import numpy as np
from PIL import Image, TiffImagePlugin
from version2.panorama_engine.layer_projection import project, distance
from version2.panorama_engine.parallax import tracks, solve, jacobian, analyze
from version2.panorama_engine.seams import custom_cut
from version2.panorama_engine.blending import scaled, render, blur
from version2.panorama_engine.visual_quality import boundaries, guard, protect
from version2.panorama_engine.visual import enhance
from version2.panorama_engine import engine


def synthetic():
    rng = np.random.default_rng(713)
    base = np.zeros((256,512,3), np.uint8)+85
    for y in range(8,250,19):
        cv2.line(base,(0,y),(511,y),(170,180,185),1)
    for x in range(15,510,28):
        cv2.line(base,(x,0),(x,255),(115,112,119),1)
    tile = rng.integers(20,230,(96,144,3),dtype=np.uint8)
    tile = cv2.GaussianBlur(tile,(3,3),0)
    cv2.putText(tile,"NEAR",(4,53),cv2.FONT_HERSHEY_SIMPLEX,1.35,(245,245,245),3)
    a,b = base.copy(),base.copy()
    a[80:176,180:324]=tile
    b[80:176,182:326]=tile
    b = cv2.convertScaleAbs(b,alpha=1.035)
    b[90:146,306:335]=22
    return a,b


def known():
    y,x=np.mgrid[84:172:4,185:300:4]
    points=np.column_stack((x.ravel(),y.ravel())).astype(np.float32)
    pts=np.column_stack((points,np.tile([2.,0.],(len(points),1))))
    ok=np.zeros((256,512),bool)
    ok[76:180,174:305]=True
    return pts,ok


def tiff(path,rgba,x=0,y=0):
    info=TiffImagePlugin.ImageFileDirectory_v2()
    for k,v in ((282,150),(283,150),(286,x/150),(287,y/150)):
        info[k]=TiffImagePlugin.IFDRational(v)
    Image.fromarray(rgba).save(path,tiffinfo=info)


class Layers(unittest.TestCase):
    def test_black_alpha_crop_and_source(self):
        with TemporaryDirectory() as tmp:
            d=Path(tmp)/"测试图层"
            d.mkdir()
            a=np.zeros((50,75,4),np.uint8)
            a[5:,3:,3]=255
            a[15:30,35:43,3]=0
            tiff(d/"layer_0000.tif",a,23,9)
            v=np.zeros((80,160),bool)
            v[9:59,23:98]=a[:,:,3]>0
            layers,c=project(d,["hash"],v,160,lambda:None)
            self.assertTrue(np.array_equal(c,v))
            self.assertEqual(layers[0].rect,(23,9,75,50))
            rgb,source=render(layers,np.zeros_like(c),v,dict(parallax_map=c),{},{},True,lambda:None)
            self.assertFalse(rgb.any())
            self.assertTrue(np.array_equal(source,v))
            v[0,0]=True
            with self.assertRaises(ValueError):
                project(d,["hash"],v,160,lambda:None)

    def test_periodic_and_scale(self):
        m=np.zeros((32,64),bool)
        m[:,:8]=m[:,-9:]=True
        self.assertGreater(distance(m)[12,0],6)
        a=np.zeros(m.shape,np.float32)
        a[10,0]=1
        self.assertGreater(blur(a,2,True)[10,-1],0)
        self.assertTrue(boundaries(np.where(m,1,2).astype('uint8'))[1,8])
        for n in (2048,4096):
            f=scaled(np.ones((256,512,2),np.float32),(n//2,4,15,17),n)*n/512
            self.assertAlmostEqual(float(f.mean())/n,1/512)

    def test_triple_ownership_and_wrap(self):
        a=np.ones((64,128),np.uint8)*20
        b=a.copy()
        b[:,30:70]=0
        a[:,:6]=0
        rgb=np.zeros((*a.shape,3),np.uint8)
        use=custom_cut(rgb,rgb,a,b,np.zeros_like(a))
        self.assertTrue(use[:,:6].all())
        self.assertFalse(use[:,30:70].any())

    def test_low_overlap_no_warp(self):
        from types import SimpleNamespace
        a=np.zeros((128,256,3),np.uint8)
        ds=[np.zeros(a.shape[:2],np.uint8) for _ in range(2)]
        ds[0][:,:130]=20
        ds[1][:,129:]=20
        fields,*_=analyze([SimpleNamespace(rgb=a,distance=d) for d in ds],lambda:None)
        self.assertFalse(fields)


class Warp(unittest.TestCase):
    def test_controlled_foreground_and_holdout(self):
        pts,ok=known()
        f,r=solve(pts,ok,np.zeros(ok.shape,np.float32))
        self.assertTrue(r["applied"])
        self.assertLess(np.mean(r["after"]),.4*np.mean(r["before"]))
        self.assertFalse(f[~ok].any())
        self.assertEqual(jacobian(f)[0],0)
        a,b=synthetic()
        yy,xx=np.indices(ok.shape,np.float32)
        fixed=cv2.remap(b,xx+f[:,:,0],yy+f[:,:,1],cv2.INTER_LINEAR)
        roi=np.s_[95:158,195:289]
        self.assertLess(cv2.absdiff(a,fixed)[roi].mean(),cv2.absdiff(a,b)[roi].mean())
        self.assertTrue(np.array_equal(fixed[~ok],b[~ok]))

    def test_real_lk_shift_and_occlusion(self):
        a,b=synthetic()
        _,ok=known()
        p=tracks(a[:,:,0],b[:,:,0],ok)
        self.assertGreater(len(p),20)
        self.assertAlmostEqual(float(np.median(p[:,2])),2,delta=.2)
        self.assertFalse((p[:,0]>=305).any())

    def test_fold(self):
        f=np.zeros((16,32,2),np.float32)
        f[:,8:16,0]=-10
        self.assertGreater(jacobian(f)[0],0)

    def test_aligned_and_weak_texture(self):
        p,ok=known()
        p[:,2:]=0
        self.assertIsNone(solve(p,ok,ok)[0])
        self.assertEqual(len(tracks(ok.astype('uint8')*0,ok.astype('uint8')*0,ok)),0)
        self.assertIsNone(solve(p[:4],ok,ok)[0])

    def test_pole_and_seam_guard(self):
        a,b=synthetic()
        mask=np.ones(a.shape[:2],bool)
        f,w=protect(a,b,mask,~mask,np.full(mask.shape,255,np.uint8))
        self.assertTrue(np.array_equal(a[:20],f[:20]))
        self.assertTrue(np.array_equal(a[:,-1],f[:,-1]))
        self.assertEqual(guard({"valid":10},{"valid":9}),"coverage")

    def test_disabled_unchanged(self):
        with patch.object(engine,"process",return_value="original") as fn:
            self.assertEqual(engine.generate_panorama("in","out"),"original")
            self.assertEqual(fn.call_args.args[-1]["visual_optimization"],"off")

    def test_cancel_timeout_and_unsupported(self):
        for cfg,reason in (({"visual_optimization_time_budget_seconds":0},"time budget"),({},"unsupported")):
            out=dict(timings={},backend="opencv")
            a=np.zeros((16,32,4),np.uint8)
            self.assertIs(enhance(None,None,out,a,cfg,Mock()),a)
            self.assertIn(reason,out["visual_optimization"]["reason"])
        with self.assertRaises(InterruptedError):
            enhance(None,None,{},a,dict(checkpoint=Mock(side_effect=InterruptedError)),Mock())
