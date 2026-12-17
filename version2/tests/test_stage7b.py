from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import numpy as np
from version2.panorama_engine.candidates import horizontal_edges
from version2.panorama_engine.geometry import controls,score
from version2.experiments.stage7.pipeline import distributed_support,generate_panorama


class Stage7B(unittest.TestCase):
    def test_strip_is_not_a_bridge(self):
        row={"dimensions":[1000,800]}
        pts=np.array([[0,0],[900,0],[900,20],[0,20]])
        self.assertFalse(distributed_support([pts,pts],row,row))
        self.assertTrue(distributed_support([pts* [1,20]]*2,row,row))

    def test_normalized_horizontal(self):
        u=np.column_stack((np.linspace(200,490,10),np.linspace(10,400,10)))
        rows=[{"dimensions":[500,500]},{"dimensions":[1000,1000]}]
        self.assertIn((0,1),horizontal_edges({(0,1):(u,(u-[190,0])*2)},rows))
        self.assertFalse(horizontal_edges({(0,1):(u,(u-[0,190])*2)},rows))

    def test_bidirectional_native_scale_and_exclusion(self):
        rows=[{"image_id":str(i),"dimensions":[3000,2000]} for i in range(2)]
        def identity(tool,args,stdin):
            return "\n".join(line.split(" ",1)[1] for line in stdin.splitlines())
        u=np.array([[10.+i*50,20.] for i in range(10)])
        with TemporaryDirectory() as folder:
            p=Path(folder)/"check.pto"
            p.write_text("c n1 N0 x16 y20 X10 Y20 t0\n")
            self.assertEqual(controls(p)[0,1][0,0,0],10)
            def result(dx):
                return score(identity,p,{(0,1):(None,[u,u+[dx,0]])},{0:0,1:1},rows)[0]
            self.assertTrue(result(8)["passed"])
            self.assertEqual(result(8)["directions"][0]["sample_count"],9)
            self.assertFalse(result(8.1)["passed"])
            self.assertEqual(result(10)["directions"][1]["median"],5)

    def test_reuse_rejects_changed_snapshot(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            preview=root/"preview"
            preview.mkdir()
            (preview/"result.json").write_text(json.dumps(dict(project_id="a",requested_mode="auto",
                status="partial",files={"pto":"p.pto"},pto_sha256="bad")))
            (preview/"images.json").write_text(json.dumps(dict(project_id="a",images=[])))
            (preview/"p.pto").write_text("changed")
            r=generate_panorama(root/"source",root/"hd",config={"reuse_preview":preview})
            self.assertEqual(r["status"],"failed")
            self.assertIn("snapshot changed",r["issues"][0])
            self.assertFalse(r["used_images"])

