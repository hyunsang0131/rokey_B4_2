import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
import unittest
import cv2
import numpy as np
from amodal_preview import AmodalPreview, render

class AmodalTests(unittest.TestCase):
    def setUp(self):
        self.shape=(240,320)
        a=np.zeros(self.shape,np.uint8); cv2.circle(a,(120,120),55,1,-1)
        self.a=a.astype(bool)
        self.s=np.zeros(self.shape,bool); self.s[30:195,108:132]=True
        self.clean=np.full(self.shape,.5,np.float32); self.clean[self.a]=.34
        self.depth=self.clean.copy(); self.depth[self.s]=.30
        self.p=AmodalPreview()
    def r(self,l,m): return dict(label=l,mask=m,confidence=.95)
    def init(self): self.p.update([self.r('rice_bowl',self.a)],self.clean,1_000_000_000)
    def update(self,records,depth=None,t=1_100_000_000,stationary=True):
        return self.p.update(records,self.depth if depth is None else depth,t,stationary)
    def test_template_exact(self):
        self.init(); v=self.a&~self.s
        out=self.update([self.r('rice_bowl',v),self.r('spoon',self.s)])
        self.assertEqual(out[0]['kind'],'TEMPLATE'); np.testing.assert_array_equal(out[0]['full'],self.a)
        np.testing.assert_array_equal(out[0]['visible'],v)
    def test_ellipse_without_template(self):
        out=self.update([self.r('rice_bowl',self.a&~self.s),self.r('spoon',self.s)])
        o=out[0]; self.assertEqual(o['kind'],'ELLIPSE')
        self.assertGreater((o['full']&self.a).sum()/(o['full']|self.a).sum(),.95)
    def test_split(self):
        left=self.a&~self.s; left[:,120:]=False
        right=self.a&~self.s; right[:,:120]=False
        out=self.update([self.r('rice_bowl',left),self.r('rice_bowl',right),self.r('spoon',self.s)])
        bowls=[o for o in out if o['label']=='rice_bowl']; self.assertEqual(len(bowls),1); self.assertEqual(bowls[0]['kind'],'ELLIPSE')
    def test_no_occluder_no_completion(self):
        self.init(); v=self.a&~self.s
        out=self.update([self.r('rice_bowl',v)],self.clean)
        self.assertEqual(out[0]['kind'],'VISIBLE')
    def test_distinct_bowls(self):
        b=np.zeros(self.shape,np.uint8); cv2.circle(b,(250,120),45,1,-1); b=b.astype(bool)
        dep=self.depth.copy(); dep[b]=.34
        out=self.update([self.r('rice_bowl',self.a&~self.s),self.r('rice_bowl',b),self.r('spoon',self.s)],dep)
        self.assertEqual(sum(o['label']=='rice_bowl' for o in out),2)
    def test_moving_clears_cache(self):
        self.init(); out=self.update([self.r('rice_bowl',self.a&~self.s),self.r('spoon',self.s)],stationary=False)
        self.assertFalse(self.p.templates); self.assertEqual(out[0]['kind'],'VISIBLE')
    def test_missing_short_hold(self):
        self.init(); out=self.update([self.r('spoon',self.s)])
        self.assertEqual(sum(o['kind']=='HOLD' for o in out),1)
        out=self.update([self.r('spoon',self.s)],t=1_800_000_000)
        self.assertFalse(any(o['kind']=='HOLD' for o in out))
    def test_removed_no_hold(self):
        self.init(); dep=np.full(self.shape,.5,np.float32); dep[self.s]=.30
        out=self.update([self.r('spoon',self.s)],dep)
        self.assertFalse(any(o['kind']=='HOLD' for o in out))
    def test_render_no_mutation(self):
        v=self.a&~self.s; records=[self.r('rice_bowl',v),self.r('spoon',self.s)]
        old=v.copy(); d=self.depth.copy(); rgb=np.full((*self.shape,3),100,np.uint8)
        out=self.update(records); view=render(rgb,out,True)
        self.assertEqual(view.shape,rgb.shape); np.testing.assert_array_equal(v,old); np.testing.assert_array_equal(self.depth,d); self.assertTrue(np.all(rgb==100))
    def test_stacked_different_classes(self):
        b=np.zeros(self.shape,np.uint8); cv2.circle(b,(120,120),75,1,-1); b=b.astype(bool)
        dep=np.full(self.shape,.5,np.float32); dep[b]=.37; dep[self.a]=.34; dep[self.s]=.30
        out=self.update([self.r('rice_bowl',self.a&~self.s),self.r('soup_bowl',b&~self.a&~self.s),self.r('spoon',self.s)],dep)
        self.assertEqual({o['label'] for o in out},{'rice_bowl','soup_bowl','spoon'})

if __name__=='__main__': unittest.main()
