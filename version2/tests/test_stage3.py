import unittest
from pathlib import Path

import cv2
import numpy as np

from version2.experiments.stage3.geometry import (
    angle,bearings,evaluate,fit_rotation,fusion_ready,graph,optimize_rotations,
    robust_rotation,rotation_angle,
)
from version2.experiments.stage3.run_stage3 import image_id
from version2.diagnostics.dataset import project
from version2.source_code.spherical360 import render_equirectangular
from version2.tests.test_spherical360 import cube


def rotation(x,y,z):
    return cv2.Rodrigues(np.radians([x,y,z]))[0]


def data(n=48):
    rng=np.random.default_rng(107)
    k=np.array([[810,0,630],[0,810,840],[0,0,1.]])
    u=rng.uniform([180,350],[1060,1340],(n,2))
    return k,u,bearings(k,u)


class Stage3Tests(unittest.TestCase):
    def test_relative_rotation(self):
        _,_,a=data()
        r=rotation(8,16,-11)
        np.testing.assert_allclose(fit_rotation(a,a@r.T),r,atol=1e-10)

    def test_robust_rotation_outliers(self):
        _,_,a=data()
        r=rotation(8,16,-11)
        b=a@r.T
        b[:14]=b[:14][::-1]
        result,keep=robust_rotation(a,b,13,.1)
        self.assertLess(rotation_angle(result.T@r),1e-5)
        self.assertTrue(keep[14:].all())
        self.assertEqual(keep[:14].sum(),0)

    def test_same_filename_across_groups(self):
        self.assertEqual(image_id(Path("version2/raw5/9.jpg")),"raw5/9.jpg")
        self.assertNotEqual(image_id(Path("raw5/9.jpg")),image_id(Path("raw6/9.jpg")))

    def test_valid_cycle(self):
        a,b=rotation(8,16,-11),rotation(-20,9,4)
        g=graph([0,1,2],{(0,1):a,(1,2):b,(0,2):b@a})
        self.assertLess(g["triangles"][0]["deg"],1e-5)
        self.assertFalse(g["bridges"])

    def test_invalid_cycle(self):
        a,b=rotation(8,16,-11),rotation(-20,9,4)
        g=graph([0,1,2],{(0,1):a,(1,2):b,(0,2):rotation(0,0,8)@b@a})
        self.assertAlmostEqual(g["triangles"][0]["deg"],8.,places=9)

    def test_disconnected_graph_is_rejected(self):
        self.assertFalse(fusion_ready([0,1,2],{(0,1):np.eye(3)},
                         {0:"horizontal",1:"floor",2:"ceiling"}))

    def test_single_bridge_is_insufficient(self):
        e={(0,1):np.eye(3),(1,2):np.eye(3)}
        self.assertEqual(set(graph([0,1,2],e)["bridges"]),set(e))
        self.assertFalse(fusion_ready([0,1,2],e,{0:"horizontal",1:"floor",2:"ceiling"}))

    def test_calibrated_projection(self):
        k,u,_=data()
        r=rotation(5,9,-4)
        h=k@r@np.linalg.inv(k)
        v=project(h,u)
        e=evaluate(h,k,u,v)
        self.assertLess(e["median"],1e-10)
        self.assertLess(e["angular_p90"],1e-10)

    def test_global_optimization(self):
        _,_,a=data()
        truth=[np.eye(3),rotation(1,18,3),rotation(3,-14,9)]
        links=((0,1),(1,2),(0,2))
        train,holdout=a[:32],a[32:]
        obs=[(i,j,train,train@truth[i].T@truth[j]) for i,j in links]
        noisy=[truth[0],rotation(4,2,1)@truth[1],rotation(-3,5,4)@truth[2]]
        def error(poses):
            return max(np.median(angle(holdout@poses[i].T,holdout@truth[i].T@truth[j]@poses[j].T))
                       for i,j in links)
        result=optimize_rotations(noisy,obs)
        self.assertGreater(error(noisy),3)
        self.assertLess(error(result),1e-4)
        np.testing.assert_array_equal(result[0],truth[0])

    def test_translation_near_far(self):
        k,u,a=data()
        rays=a/a[:,2:]
        model=rotation(2,8,1)
        depths=np.repeat([.8,8.],len(u)//2)
        shifted=(rays*depths[:,None])@model.T+np.array([.08,0,0])
        q=shifted@k.T
        v=q[:,:2]/q[:,2:]
        h=k@model@np.linalg.inv(k)
        near=evaluate(h,k,u[:24],v[:24])
        far=evaluate(h,k,u[24:],v[24:])
        self.assertGreater(near["median"],60)
        self.assertGreater(near["median"],8*far["median"])

    def test_stage1_north_and_front_regression(self):
        images,cameras=cube()
        result=render_equirectangular(images,cameras,1.,90)
        np.testing.assert_allclose(result[0,90],images[4][64,64],atol=1)
        np.testing.assert_allclose(result[45,90],images[0][64,64],atol=1)
