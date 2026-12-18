"""Small format and path tests; no model, network or accelerator needed."""
from pathlib import Path
import tempfile
import unittest
import json
from vision_demo.scenes import FIELDS,cameras,inspect_model,local,catalogue

class SceneContract(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()

    def test_ply(self):
        p=self.root/'point_cloud.ply'
        header='ply\nformat binary_little_endian 1.0\nelement vertex 1\n'
        header+=''.join('property float '+k+'\n' for k in FIELDS)+'end_header\n'
        data=header.encode()+bytes(4*len(FIELDS))
        p.write_bytes(data)
        self.assertEqual(inspect_model(p),1)
        for bad in (data[:-1],data.replace(b'rot_0',b'rot_x'),b'version https://git-lfs.github.com/spec/v1\n'):
            p.write_bytes(bad)
            with self.assertRaises(ValueError):
                inspect_model(p)

    def test_camera(self):
        path=self.root/'cameras.json'
        c=dict(position=[0,0,0],rotation=[[1,0,0],[0,1,0],[0,0,1]],
               width=10,height=10,fx=9,fy=9,img_name='a')
        path.write_text(json.dumps([dict(c,position=[x,0,0],img_name=str(i))
                                   for i,x in enumerate([0,1,2,90])]))
        self.assertEqual(cameras(path)[1]['cuts'],[3])
        for bad in [dict(c,fx=-1),dict(c,rotation=[[-1,0,0],[0,1,0],[0,0,1]]),
                    dict(c,position=[0,0,float('nan')])]:
            path.write_text(json.dumps([bad]))
            with self.assertRaises(ValueError):
                cameras(path)

    def test_missing_vendor_and_path_escape(self):
        (self.root/'secret').write_bytes(b'')
        folder=self.root/'assets'
        folder.mkdir()
        with self.assertRaises(ValueError):
            local(folder,'../secret')
        with self.assertLogs(level='ERROR'):
            self.assertEqual(catalogue(self.root)[0],[])

if __name__=='__main__':
    unittest.main()
