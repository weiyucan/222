import unittest

import cv2
import numpy as np

from version2.calibration.calibrate import heldout_error, scale_intrinsics
from version2.calibration.board import chessboard
from version2.experiments.stage5.protocol import controls, rays, scores


class Stage5Tests(unittest.TestCase):
    def test_resize_maps_pixel_centers(self):
        k=np.array([[2800,0,1999.5],[0,2800,1499.5],[0,0,1.]])
        small=scale_intrinsics(k,(4000,3000),(1500,1125))
        np.testing.assert_allclose(small,[[1050,0,749.5],[0,1050,562],[0,0,1]])
        np.testing.assert_allclose(rays(k,[[3000.,800.]]),
                                   rays(small,(np.array([[3000.,800.]])+.5)*.375-.5))

    def test_calibration_holdout_does_not_broadcast(self):
        obj=np.zeros((54,3),np.float32)
        obj[:,:2]=np.mgrid[:9,:6].T.reshape(-1,2)
        k=np.array([[2800.,0,1999.5],[0,2800,1499.5],[0,0,1.]])
        pts=cv2.projectPoints(obj,np.array([.2,.1,.05]),np.array([-3.,-2.,15.]),k,None)[0]
        for data in (pts,pts.reshape(-1,2)):
            errors=heldout_error(obj,data,k,None)
            self.assertEqual(errors.shape,(27,))
            self.assertLess(errors.max(),.002)

    def test_back_facing_predictions_count_as_outliers(self):
        k=np.eye(3)
        expected=rays(k,np.array([[.1,.2],[.2,.3]]))
        predicted=expected.copy()
        predicted[-1]*=-1
        result=scores(predicted,expected,np.array([[.1,.2],[.2,.3]]),k)
        self.assertEqual(result["valid"],1)
        self.assertEqual(result["outliers"],.5)

    def test_real_gate_on_synthetic_models(self):
        rows={r["test"]:r for r in controls()}
        self.assertTrue(rows["T1_exact"]["local_ok"])
        self.assertTrue(rows["T3_outliers_10pct"]["local_ok"])
        self.assertFalse(rows["T6_translation_near_far"]["local_ok"])
        self.assertTrue(rows["T5_distortion_corrected"]["local_ok"])
        self.assertFalse(rows["T5_distortion_uncorrected"]["local_ok"])
        self.assertTrue(rows["T7_coherent_wrong_rotation"]["local_ok"])
        self.assertFalse(rows["T7_coherent_wrong_rotation"]["global_ok"])

    def test_board_dimensions(self):
        board=chessboard(9,6,20)
        self.assertIn('width="240mm" height="180mm"',board)
        self.assertEqual(board.count("<rect "),36)
