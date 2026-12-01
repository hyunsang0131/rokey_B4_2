import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
import numpy as np
import cv2
from occlusion_merge import merge_fragments


def scene():
    h,w=220,240
    circle=np.zeros((h,w),np.uint8)
    cv2.circle(circle,(120,110),65,1,-1)
    occ=np.zeros_like(circle); occ[25:195,110:130]=1
    left=circle.copy(); left[:,110:]=0
    right=circle.copy(); right[:,:130]=0
    z=np.full((h,w),0.8,np.float32); z[circle>0]=0.6; z[occ>0]=0.585
    def rec(m,l,i):
        x,y,ww,hh=cv2.boundingRect(m)
        return dict(label=l,confidence=.9,bbox=[x,y,x+ww,y+hh],mask=m,source_index=i,external_id=None)
    return [rec(left,'rice_bowl',0),rec(right,'rice_bowl',1),rec(occ,'spoon',2)],z

class MergeTests(unittest.TestCase):
    def test_merge_and_no_fake_depth(self):
        r,z=scene(); out,n=merge_fragments(r,z)
        self.assertEqual(n,1); self.assertEqual(len(out),2)
        self.assertTrue(out[0]['uncertain']); self.assertTrue(out[0]['merged'])
        np.testing.assert_array_equal(out[0]['mask'], r[0]['mask'] | r[1]['mask'])
        self.assertFalse(np.any(out[0]['mask'] & out[0]['hidden']))
        self.assertFalse(np.any(out[0]['hidden'] & ~r[2]['mask'].astype(bool)))
    def test_no_occluder(self):
        r,z=scene(); self.assertEqual(merge_fragments(r[:2],z)[1],0)
    def test_different_classes(self):
        r,z=scene(); r[1]['label']='soup_bowl'; self.assertEqual(merge_fragments(r,z)[1],0)
    def test_depth_mismatch(self):
        r,z=scene(); z[r[1]['mask']>0]=.64; self.assertEqual(merge_fragments(r,z)[1],0)
    def test_occluder_behind(self):
        r,z=scene(); z[r[2]['mask']>0]=.65; self.assertEqual(merge_fragments(r,z)[1],0)
    def test_depth_missing(self):
        r,z=scene(); z[r[2]['mask']>0]=0; self.assertEqual(merge_fragments(r,z)[1],0)
    def test_two_occluders_ambiguous(self):
        r,z=scene(); r.append(dict(r[2],source_index=3)); self.assertEqual(merge_fragments(r,z)[1],0)
    def test_full_separate_bowls(self):
        r,z=scene(); a=np.zeros_like(r[0]['mask']); b=a.copy();cv2.circle(a,(62,110),45,1,-1);cv2.circle(b,(178,110),45,1,-1)
        for d,m in zip(r,[a,b]):
            x,y,w,h=cv2.boundingRect(m); d.update(mask=m,bbox=[x,y,x+w,y+h]);z[m>0]=.6
        self.assertEqual(merge_fragments(r,z)[1],0)

if __name__=='__main__': unittest.main()
