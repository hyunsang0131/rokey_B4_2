import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
from temporal_occlusion import (OcclusionTemporalFilter, DisplayHold, separate_overlaps, draw_preview, class_color)
from test_temporal_filter import det

class Tests(unittest.TestCase):
    def warm(self, f):
        d,m=det()
        for k in range(5):
            out,c=f.update([d],[m],(k+1)*100_000_000)
        self.assertEqual(len(out),1)
        return d,m,out,c
    def test_no_cross_class_swap(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        other,_=det(label='soup_bowl')
        o,c=f.update([other],[m],600_000_000)
        self.assertFalse(o); self.assertNotEqual(c[0]['track_id'],0)
        o,c=f.update([d],[m],700_000_000)
        self.assertEqual(c[0]['track_id'],0)
    def test_depth_gate(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        d,_=det(z=.58); o,c=f.update([d],[m],600_000_000)
        self.assertFalse(o); self.assertNotEqual(c[0]['track_id'],0)
    def test_invalid_current_no_xyz(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        d['valid']=False; o,c=f.update([d],[m],600_000_000)
        self.assertFalse(o); self.assertEqual(c[0]['status'],'current_depth_invalid')
    def test_conflict_no_xyz(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        d['overlap_ambiguous']=True; o,c=f.update([d],[m],600_000_000)
        self.assertFalse(o); self.assertEqual(c[0]['status'],'ambiguous_overlap_depth')
    def test_hold_not_stable(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        h=DisplayHold(.45); z=np.full(m.shape,.52)
        self.assertFalse(h.update(o,c,[d],[m],z,500_000_000,True))
        o,c=f.update([],[],600_000_000); self.assertFalse(o)
        hold=h.update(o,c,[],[],z,600_000_000,True)
        self.assertEqual(len(hold),1)
        self.assertFalse(h.update([],[],[],[],z,1_000_000_000,True))
    def test_hold_removed_depth(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        h=DisplayHold(); z=np.full(m.shape,.52)
        h.update(o,c,[d],[m],z,500_000_000,True)
        z[m.astype(bool)]=.60
        self.assertFalse(h.update([],[],[],[],z,600_000_000,True))
    def test_hold_reset(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        h=DisplayHold(); z=np.full(m.shape,.52)
        h.update(o,c,[d],[m],z,500_000_000,True)
        self.assertFalse(h.update([],[],[],[],z,600_000_000,False)); self.assertFalse(h.cache)
    def test_hold_motion(self):
        f=OcclusionTemporalFilter(min_hits=3); d,m,o,c=self.warm(f)
        h=DisplayHold(); z=np.full(m.shape,.52)
        h.update(o,c,[d],[m],z,500_000_000,True)
        new,nm=det(x=70); c=[dict(track_id=0,source_detection_id=0,status='object_or_camera_moving')]
        self.assertFalse(h.update([],c,[new],[nm],z,600_000_000,True))
    def test_preview_no_click(self):
        im=np.zeros((40,40,3),np.uint8); ids=np.zeros((40,40),np.uint16); m=np.ones((40,40),bool)
        ids[10:20,10:20]=1; draw_preview(im,ids,m,'HOLD')
        self.assertEqual(ids[15,15],1); self.assertEqual(ids[0,0],65535)
    def overlap(self, label='spoon', dz=.020):
        a=np.zeros((100,100),np.uint8); a[15:85,15:85]=1
        b=np.zeros_like(a); b[25:75,45:55]=1
        z=np.full(a.shape,.55); z[b>0]-=dz
        return separate_overlaps([dict(label='rice_bowl',mask=a),dict(label=label,mask=b)],z)
    def test_contained_foreground_supported(self):
        masks,amb,sup,shared=self.overlap()
        self.assertFalse(amb); self.assertEqual(sup,{0,1})
        self.assertFalse(np.any(masks[0]&masks[1])); self.assertEqual(masks[1].sum(),500)
        self.assertFalse(np.any(masks[0][shared]))
    def test_same_class_conflict(self):
        masks,amb,sup,shared=self.overlap('rice_bowl')
        self.assertEqual(amb,{0,1}); self.assertFalse(sup); self.assertFalse(masks[1].any())
    def test_equal_depth_conflict(self):
        masks,amb,sup,shared=self.overlap(dz=0)
        self.assertEqual(amb,{0,1}); self.assertFalse(sup)
    def test_color_fixed(self):
        self.assertEqual(class_color('rice_bowl'),class_color('rice_bowl'))
        self.assertNotEqual(class_color('rice_bowl'),class_color('soup_bowl'))

if __name__=='__main__': unittest.main()
