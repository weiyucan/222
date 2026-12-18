"""Production scheduling and snapshot contract without a Hugin installation."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree

from version2.panorama_engine import adaptive_validation as av
from version2.panorama_engine import geometry as geo
from version2.panorama_engine.evidence import graph, validation


def edge(pair, passed=True):
    return dict(pair=list(pair), passed=passed, directions=[{}, {}])


def ranked(nodes, edges, candidates):
    rows = [edge(p.lower(), p.islower()) for p in edges.split()]
    pool = {tuple(p):dict(pair=list(p), score=1.) for p in candidates.split()}
    return av.rank_validation_candidates(pool, av.graphs(nodes, rows), rows)


class Connectivity(unittest.TestCase):
    def test_cycle_and_duplicate(self):
        g = graph("cab", ["ab", "ba", "ca", "bc", "aa", "cd"])
        self.assertEqual((g["edges"], g["cycle_rank"], g["largest_ratio"]), (3,1,1.))
        self.assertFalse(g["bridges"] or g["articulation_points"])

    def test_isolates(self):
        self.assertEqual(graph("abc", ["ab"])["isolated"], ["c"])
        self.assertEqual(graph("abcd", ["ba"])["sizes"], [2,1,1])
        self.assertEqual(ranked("abcde", "ab cd", "ac ae")[0]["priority"], "A_isolated")

    def test_logged_cut(self):
        self.assertEqual(ranked("abcd", "ab cd", "ac")[0]["priority"], "B_logged_cut")

    def test_passing_cut(self):
        self.assertEqual(ranked("abcd", "ab BC cd", "ad")[0]["priority"], "C_passing_cut")

    def test_bridge_bypass(self):
        edges = "ab bc ac cd de ef df"
        g=graph("abcdef", edges.split())
        self.assertEqual(g["bridges"], [["c","d"]])
        self.assertEqual(g["articulation_points"], ["c","d"])
        self.assertEqual(ranked("abcdef", edges, "ae")[0]["priority"], "D_bridge_bypass")
        self.assertEqual(ranked("abcd", "ab bc cd ad", "ac"), [])

    def test_exclude_native_endpoints(self):
        pts=np.array([[12.,1],[12.,0],[13.,0]])
        trees={idx:cKDTree([[0.,0]]) for idx in (2,4)}
        kept=geo.filter_hold((4,2), [pts,pts[[1,0,2]]],trees)
        self.assertEqual(kept[0].tolist(), [[13.,0.]])
        self.assertTrue(geo.passes([geo.stats(np.array([4.]*9+[5.]*3))]*2))
        self.assertFalse(geo.passes([geo.stats(np.zeros(8)),geo.stats(np.zeros(10))]))
        self.assertFalse(geo.passes([geo.stats(np.array([0.]*8+[np.inf]*4))]*2))

    def test_modes(self):
        result=dict(backend="hugin",selected_mode="spherical360",status="partial",participants=["a"])
        self.assertTrue(av.supported(result))
        for overrides in [dict(backend="opencv"),dict(selected_mode="horizontal360"),
                          dict(selected_mode="normal"),dict(status="failed")]:
            self.assertFalse(av.supported({**result,**overrides}))
        self.assertEqual(validation(dict(result,backend="opencv"),[])["scope"], "pre_render_pto")
        self.assertEqual(validation(result)["state"],"unverified")


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)/"内部 测试"
        self.root.mkdir()
        self.items=[]
        for i,k in enumerate("fadbce"):
            path=self.root/f"view {9-i}.png"
            path.write_bytes(b"fixture")
            self.items.append(dict(image_id=k, dimensions=[640+i,480], feature_size=[640+i,480],
                                   render_path=str(path), hist=np.array([1.,0.])))
        self.pto=self.write_pto(self.root,2048)
        self.masks=np.ones((6,12),bool)

    def write_pto(self,root,w):
        path=root/"test.pto"
        text=[f"p f2 w{w} h{w//2} v360  k0"]
        text.extend('i w{} h480 f0 y0 n"{}"'.format(r["dimensions"][0],r["render_path"]) for r in self.items)
        path.write_text("\n".join(text),encoding="utf-8")
        (root/"heldout.json").write_text("[]",encoding="utf-8")
        return path

    def run_check(self,config=None,scheduled=(),base=(),match=None):
        with patch.object(av,"estimate_view_overlap",return_value=self.masks):
            return av.run_validation(self.items,self.pto,[2048,1024],base,scheduled,None,
                                     match or (lambda a,b,t: None),config or {})

    def test_scheduled_and_failed_pairs_are_not_retried(self):
        d=self.run_check(scheduled=["fa","af"],base=[edge("be",False)])
        pairs=[tuple(r["pair"]) for r in d["attempts"]]
        self.assertEqual(len(set(pairs)),12)
        self.assertNotIn(("a","f"),pairs)
        self.assertNotIn(("b","e"),pairs)
        for r in d["attempts"]:
            self.assertEqual([self.items[i]["image_id"] for i in r["pto_indices"]], r["pair"])

    def test_order_invariant(self):
        pairs=self.run_check()["attempts"]
        self.items.reverse()
        self.assertEqual([p["pair"] for p in pairs],[p["pair"] for p in self.run_check()["attempts"]])

    def test_no_candidate(self):
        self.masks[:]=False
        self.assertEqual(self.run_check()["termination_reason"],"no_candidates")

    def test_budgets(self):
        for n in (0,1,2,4,12,20):
            d=self.run_check(dict(validation_pair_budget=n))
            self.assertEqual(len(d["attempts"]),min(15,n))
        self.assertEqual(self.run_check(dict(validation_time_budget_seconds=0))["status"],"timeout")

    def test_cancellation(self):
        def stop():
            raise InterruptedError("cancelled")
        with self.assertRaises(InterruptedError):
            self.run_check(dict(checkpoint=stop))

    def test_missing_features(self):
        d=self.run_check(match=lambda a,b,row:a["desc"])
        self.assertEqual(d["status"],"degraded")
        self.assertEqual(d["before"],d["after"])

    def test_camera_index_and_shape(self):
        av.camera_signature(self.pto,self.items,[2048,1024])
        with self.assertRaises(ValueError):
            av.camera_signature(self.pto,self.items[::-1],[2048,1024])
        with self.assertRaises(ValueError):
            av.camera_signature(self.pto,self.items,[4096,2048])

    def test_reuse_and_refusal(self):
        def result(pto,w):
            return dict(backend="hugin",selected_mode="spherical360",status="completed",
                        participants=[r["image_id"] for r in self.items],files=dict(pto=pto.name),
                        dimensions=[w,w//2],pto_sha256=sha256(pto.read_bytes()).hexdigest())
        first=result(self.pto,2048)
        with patch.object(av,"estimate_view_overlap",return_value=self.masks), \
                patch.object(geo,"evaluate",side_effect=lambda run,pto,pairs,widths:
                             {k:np.zeros((9,2)) for k in pairs}):
            av.attach(self.root,first,self.items,[],[],{},None,None,
                      lambda a,b,t:(None,[np.ones((9,2))]*2))
        self.assertGreater(first["verified_edges"],0)
        (self.root/"result.json").write_text(json.dumps(first))
        hd=self.root/"hd"
        hd.mkdir()
        path=self.write_pto(hd,4096)
        def check(config):
            r=result(path,4096)
            rows=av.attach(hd,r,self.items,[],[],config,self.root,None,None)
            self.assertEqual(r["status"],"completed")
            return rows,r["adaptive_validation"]
        rows,d=check({})
        self.assertTrue(d["reused"])
        self.assertEqual(len(rows),first["verified_edges"])
        self.assertEqual(check(dict(adaptive_validation=False))[1]["status"],"disabled")
        self.assertEqual(check(dict(validation_pair_budget=1))[1]["status"],"degraded")
        path.write_text(path.read_text(encoding="utf-8").replace("y0","y1",1),encoding="utf-8")
        self.assertEqual(check({})[0],[])
        self.write_pto(hd,4096)
        (self.root/"adaptive_validation.json").write_text("{}")
        self.assertEqual(check({})[1]["status"],"degraded")
        (self.root/"adaptive_validation.json").unlink()
        self.assertEqual(check({})[0],[])
