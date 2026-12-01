import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
import unittest
import cv2
import numpy as np
from containment_filter_v2 import bbox_ios,mask_ios,filter_contained_duplicates,ContainmentConfig

class ContainmentTests(unittest.TestCase):
    def setUp(self):
        self.shape=(240,320)
        self.p=self.circle(140,120,65)
        self.o=np.zeros(self.shape,bool); self.o[45:195,137:145]=1
        c=np.zeros(self.shape,np.uint8); cv2.ellipse(c,(140,120),(48,48),0,-90,90,1,-1)
        self.c=c.astype(bool)&~self.o
        self.d=np.full(self.shape,.6,np.float32); self.d[self.p]=.55; self.d[self.o]=.53
    def circle(self,x,y,r):
        m=np.zeros(self.shape,np.uint8); cv2.circle(m,(x,y),r,1,-1); return m.astype(bool)
    def rec(self,l,m,i,conf=.85):
        x,y,w,h=cv2.boundingRect(m.astype('uint8'))
        return dict(label=l,mask=m,bbox=[x,y,x+w,y+h],confidence=conf,source_index=i,external_id=None)
    def records(self,p=None,c=None,l='rice_bowl',occ=True,conf=.60):
        r=[self.rec('rice_bowl',self.p if p is None else p,0),self.rec(l,self.c if c is None else c,1,conf)]
        if occ:r.append(self.rec('spoon',self.o,2))
        return r
    def runfilter(self,r=None,d=None):
        return filter_contained_duplicates(self.records() if r is None else r,self.d if d is None else d)
    def test_ios(self):
        self.assertEqual(bbox_ios([0,0,100,100],[10,10,30,30]),1.)
        self.assertEqual(mask_ios(self.p,self.c),1.)
        self.assertEqual(bbox_ios([0,0,0,0],[0,0,5,5]),0.)
    def test_fragment_removed(self):
        r,a=self.runfilter(); self.assertEqual([v['source_index'] for v in r],[0,2]); self.assertTrue(a[0]['removed'])
    def test_parent_occluded(self):
        r,a=self.runfilter(self.records(p=self.p&~self.o)); self.assertEqual(len(r),2)
    def test_same_class_round_nested(self):
        c=self.circle(155,120,33); d=self.d.copy(); d[c]=.53
        r,a=self.runfilter(self.records(c=c),d); self.assertEqual(len(r),3); self.assertEqual(a[0]['reason'],'independent_round_shape')
    def test_different_class(self):
        self.assertEqual(len(self.runfilter(self.records(l='soup_bowl'))[0]),3)
    def test_depth_step(self):
        d=self.d.copy(); d[self.c]=.527
        r,a=self.runfilter(d=d); self.assertEqual(len(r),3); self.assertEqual(a[0]['reason'],'independent_depth_edge')
    def test_no_cutlery(self):
        r,a=self.runfilter(self.records(occ=False)); self.assertEqual(len(r),2); self.assertEqual(a[0]['reason'],'no_cutlery_boundary_evidence')
    def test_missing_depth(self):
        r,a=self.runfilter(d=np.zeros_like(self.d)); self.assertEqual(len(r),3); self.assertEqual(a[0]['reason'],'insufficient_depth')
    def test_distinct(self):
        self.assertEqual(len(self.runfilter(self.records(c=self.circle(255,120,40)))[0]),3)
    def test_similar_sizes(self):
        self.assertEqual(len(self.runfilter(self.records(c=self.circle(140,120,58)))[0]),3)
    def test_conflict(self):
        r,a=self.runfilter(self.records(conf=.99)); self.assertEqual(len(r),3); self.assertEqual(a[0]['reason'],'child_confidence_conflict')
    def test_no_mutation(self):
        r=self.records(); m=[v['mask'].copy() for v in r]; d=self.d.copy(); self.runfilter(r)
        for v,b in zip(r,m): np.testing.assert_array_equal(v['mask'],b)
        np.testing.assert_array_equal(d,self.d)
    def test_reverse_order(self):
        r,a=self.runfilter(list(reversed(self.records()))); self.assertEqual({v['source_index'] for v in r},{0,2})
    def test_invalid_config(self):
        with self.assertRaises(ValueError): ContainmentConfig(mask_ios=1.2)
    def test_empty(self):
        self.assertEqual(self.runfilter([]),([],[]))
