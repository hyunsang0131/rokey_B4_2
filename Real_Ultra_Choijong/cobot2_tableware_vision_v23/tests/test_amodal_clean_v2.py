import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
import unittest
import cv2
import numpy as np
from amodal_clean_v2 import silhouette, clean_preview, render_clean
class TestClean(unittest.TestCase):
    def setUp(self):
        self.p=np.zeros((220,260),np.uint8); cv2.circle(self.p,(120,110),65,1,-1); self.p=self.p.astype(bool)
        self.o=np.zeros_like(self.p); self.o[40:180,116:124]=True
        self.d=np.full(self.p.shape,.55,np.float32); self.d[self.o]=.52
    def item(self,m,l='rice_bowl',conf=.8): return dict(label=l,visible=m,full=m,kind='VISIBLE',confidence=conf,z=.55)
    def test_holes(self):
        p=self.p.copy(); p[90:125,135:160]=False
        f=silhouette(p); self.assertIsNotNone(f); self.assertTrue(f[105,145]); self.assertFalse(p[105,145])
    def test_preview_fragment(self):
        c=np.zeros_like(self.p); c[85:140,124:160]=self.p[85:140,124:160]
        items=[self.item(self.p),self.item(c,conf=.6),self.item(self.o,'spoon')]
        r,a=clean_preview(items,self.d); self.assertEqual(len(r),2); self.assertEqual(len(a),1); self.assertEqual(len(items),3)
    def test_real_round(self):
        c=np.zeros(self.p.shape,np.uint8); cv2.circle(c,(140,110),28,1,-1)
        r,a=clean_preview([self.item(self.p),self.item(c.astype(bool)),self.item(self.o,'spoon')],self.d); self.assertEqual(len(r),3)
    def test_render(self):
        r=render_clean(np.zeros((*self.p.shape,3),np.uint8),[self.item(self.p),self.item(self.o,'spoon')],True); self.assertEqual(r.shape,(*self.p.shape,3))
