import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ros_debug'))
import unittest
import cv2
import numpy as np
from rim_reconstruction import components, complete_round, reconstruct_items, render_and_guard, RESERVED
from amodal_preview import COLORS


def ellipse(center=(130,110),axes=(80,70),shape=(220,260)):
    m=np.zeros(shape,np.uint8); cv2.ellipse(m,center,axes,0,0,360,1,-1); return m.astype(bool)


def item(label,v,full=None,z=.4,kind='VISIBLE'):
    return dict(label=label,visible=v,full=v if full is None else full,z=z,kind=kind,confidence=.9)


class RimTests(unittest.TestCase):
    def test_single_disconnected_instance(self):
        f=ellipse(); o=np.zeros_like(f); o[:,112:148]=True; v=f&~o
        snapshot=v.copy(); self.assertEqual(components(v)['significant_components'],2)
        out,a=complete_round(v,o)
        self.assertEqual(a['completed_components'],1)
        self.assertGreater((out&f).sum()/(out|f).sum(),.95)
        np.testing.assert_array_equal(v,snapshot)

    def test_clipped_at_bottom(self):
        f=ellipse((130,198)); o=np.zeros_like(f); o[:,112:148]=True
        out,a=complete_round(f&~o,o)
        self.assertTrue(a['clipped']); self.assertEqual(out.shape,f.shape)
        self.assertGreater((out&f).sum()/(out|f).sum(),.95)

    def test_nested_ring(self):
        f=ellipse(); o=ellipse(axes=(65,55)); v=f&~o
        out,a=complete_round(v,o)
        self.assertGreater((out&f).sum()/(out|f).sum(),.95)
        self.assertGreater(out.sum()/v.sum(),1.55)

    def test_no_unsupported_big_bridge(self):
        a=ellipse((60,110),(35,35)); b=ellipse((200,110),(35,35)); v=a|b
        out,_=complete_round(v,np.zeros_like(v)); np.testing.assert_array_equal(v,out)

    def test_nested_reconstruction_with_reversed_median_depth(self):
        outer=ellipse(); inner=ellipse(axes=(65,55)); rim=outer&~inner
        depth=np.full(outer.shape,.6); depth[rim]=.343; depth[inner]=.372
        out,audits=reconstruct_items([item('soup_bowl',rim,z=.343),item('rice_bowl',inner,z=.372)],depth)
        self.assertGreater((out[0]['full']&outer).sum()/(out[0]['full']|outer).sum(),.95)
        self.assertEqual(len(out),2)

    def test_hidden_stable_id_not_clickable(self):
        f=ellipse(); ids=np.zeros(f.shape,np.uint16); ids[f]=2
        _,guard=render_and_guard(np.zeros((*f.shape,3),np.uint8),[],ids,[],[])
        self.assertTrue(np.all(guard[f]==RESERVED))

    def test_nonround_unchanged(self):
        f=ellipse(); out,_=reconstruct_items([item('spoon',f)],np.full(f.shape,.3))
        np.testing.assert_array_equal(out[0]['full'],f)

    def test_moving_camera_disables_completion(self):
        f=ellipse(); v=f.copy(); v[:,112:148]=False
        out,_=reconstruct_items([item('rice_bowl',v,f,kind='TEMPLATE')],np.full(f.shape,.3),False)
        np.testing.assert_array_equal(out[0]['full'],v)

    def test_guard_only_original_ids(self):
        f=ellipse(); v=f.copy(); v[:,112:148]=False
        ids=np.zeros(f.shape,np.uint16); ids[v]=8
        orig=ids.copy(); rgb=np.zeros((*f.shape,3),np.uint8)
        _,guard=render_and_guard(rgb,[item('rice_bowl',v,f,kind='RIM_ELLIPSE')],ids,[dict(**{'class':'rice_bowl'},source_detection_id=0,track_id=7)],[v])
        self.assertTrue(np.all(guard[f&~v]==RESERVED)); self.assertTrue(np.all(guard[v]==8))
        np.testing.assert_array_equal(ids,orig)

    def test_nested_depth_order_does_not_hide_inner(self):
        f=ellipse(); inner=ellipse(axes=(55,45)); v=f&~inner
        # Outer rim closer than bottom of inner bowl: should not conceal inner.
        ids=np.zeros(f.shape,np.uint16); ids[v]=2; ids[inner]=3
        rgb=np.zeros((*f.shape,3),np.uint8)
        objs=[{'class':'soup_bowl','source_detection_id':0,'track_id':1},{'class':'rice_bowl','source_detection_id':1,'track_id':2}]
        view,guard=render_and_guard(rgb,[item('soup_bowl',v,f,.343,'RIM_ELLIPSE'),item('rice_bowl',inner,z=.372)],ids,objs,[v,inner])
        self.assertEqual(guard[110,130],3)
        np.testing.assert_array_equal(view[110,130],(np.array(COLORS['rice_bowl'])*.35).astype('uint8'))

    def test_utensil_measured_in_inferred_gap(self):
        f=ellipse(); spoon=np.zeros_like(f); spoon[45:180,125:135]=True; v=f&~spoon
        ids=np.zeros(f.shape,np.uint16); ids[v]=2; ids[spoon]=3
        rgb=np.zeros((*f.shape,3),np.uint8)
        objs=[{'class':'rice_bowl','source_detection_id':0,'track_id':1},{'class':'spoon','source_detection_id':1,'track_id':2}]
        _,guard=render_and_guard(rgb,[item('rice_bowl',v,f,kind='RIM_ELLIPSE'),item('spoon',spoon,z=.3)],ids,objs,[v,spoon]); self.assertEqual(guard[110,130],3)

    def test_ambiguous_group_no_click(self):
        f=ellipse(); a=f.copy();a[:,130:]=False; b=f&~a
        ids=np.zeros(f.shape,np.uint16); ids[a]=2;ids[b]=3
        rgb=np.zeros((*f.shape,3),np.uint8)
        objs=[{'class':'rice_bowl','source_detection_id':0,'track_id':1},{'class':'rice_bowl','source_detection_id':1,'track_id':2}]
        _,guard=render_and_guard(rgb,[item('rice_bowl',a|b,f,kind='TEMPLATE')],ids,objs,[a,b]); self.assertTrue(np.all(guard[f]==RESERVED))

    def test_hold_never_clickable(self):
        f=ellipse(); ids=np.zeros(f.shape,np.uint16); ids[f]=2
        _,guard=render_and_guard(np.zeros((*f.shape,3),np.uint8),[item('rice_bowl',np.zeros_like(f),f,kind='HOLD')],ids,[{'class':'rice_bowl','source_detection_id':0,'track_id':1}],[f]);self.assertTrue(np.all(guard[f]==RESERVED))

    def test_current_observation_wins_over_old_hold(self):
        f=ellipse(); ids=np.zeros(f.shape,np.uint16); ids[f]=2
        _,guard=render_and_guard(np.zeros((*f.shape,3),np.uint8),[item('rice_bowl',np.zeros_like(f),f,kind='HOLD'),item('soup_bowl',f)],ids,[{'class':'soup_bowl','source_detection_id':0,'track_id':1}],[f]);self.assertTrue(np.all(guard[f]==2))

if __name__=='__main__': unittest.main()
