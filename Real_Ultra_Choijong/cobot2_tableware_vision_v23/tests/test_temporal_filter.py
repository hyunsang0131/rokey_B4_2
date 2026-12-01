import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ros_debug'))
from temporal_filter import TemporalInstanceFilter


def det(x=50, y=50, label='rice_bowl', conf=0.9, z=0.52, object_id=0):
    mask = np.zeros((160, 240), np.uint8)
    x, y = int(x), int(y)
    mask[y:y+30, x:x+30] = 1
    data = dict(id=object_id, class_=label, confidence=conf,
                bbox_xyxy=[float(x), float(y), float(x+30), float(y+30)],
                valid=True, valid_ratio=0.97, depth_spread_m=0.009,
                camera_xyz_m=[(x-120)*0.001, (y-80)*0.001, z])
    data['class'] = data.pop('class_')
    return data, mask


class TemporalFilterTests(unittest.TestCase):
    def test_class_vote_depth_outlier_and_ema(self):
        f = TemporalInstanceFilter(window=5, min_hits=4)
        z_values = [0.520, 0.521, 0.610, 0.519, 0.522]
        classes = ['rice_bowl', 'rice_bowl', 'soup_bowl', 'rice_bowl', 'rice_bowl']
        out = []
        for i, (z, cls) in enumerate(zip(z_values, classes)):
            d, m = det(label=cls, conf=0.6 if cls=='soup_bowl' else 0.9, z=z)
            out, candidates = f.update([d], [m], 1_000_000_000 + i*200_000_000)
            if i < 4:
                self.assertEqual(out, [], 'A full 5-frame window is required')
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['class'], 'rice_bowl')
        self.assertAlmostEqual(out[0]['camera_xyz_m'][2], 0.5205, places=3)
        self.assertEqual(out[0]['xyz_samples_used'], 4)
        self.assertEqual(out[0]['track_id'], 0)

    def test_one_missing_frame_stable_and_no_stale_objects(self):
        f = TemporalInstanceFilter()
        out = None
        for i in range(5):
            if i == 2:
                ds, ms = [], []
            else:
                d, m = det()
                ds, ms = [d], [m]
            out, info = f.update(ds, ms, (i+1)*100_000_000)
            if i == 2:
                self.assertFalse(out)
        self.assertEqual(len(out), 1)
        out, _ = f.update([], [], 600_000_000)
        self.assertEqual(out, [], 'Missing current detection must not publish stale XYZ')

    def test_order_swap_does_not_swap_ids(self):
        f = TemporalInstanceFilter()
        for i in range(5):
            a, am = det(x=20, label='rice_bowl', object_id=0)
            b, bm = det(x=170, label='soup_bowl', object_id=1)
            ds, ms = ([a, b], [am, bm]) if i%2 == 0 else ([b, a], [bm, am])
            out, _ = f.update(ds, ms, (i+1)*100_000_000)
        self.assertEqual({o['class']: o['track_id'] for o in out},
                         {'rice_bowl':0, 'soup_bowl':1})

    def test_moving_object_suppresses_stable(self):
        f = TemporalInstanceFilter(max_center_spread_px=10)
        for i in range(5):
            d,m = det(x=20+10*i)
            out, info = f.update([d],[m],(i+1)*100_000_000)
        self.assertEqual(out,[])

    def test_ambiguous_overlap_suppresses_stable(self):
        f = TemporalInstanceFilter()
        for i in range(5):
            a, ma = det(x=40, label='rice_bowl', object_id=0)
            b, mb = det(x=42, label='soup_bowl', object_id=1)
            out, inf = f.update([a,b],[ma,mb],(i+1)*100_000_000)
        self.assertEqual(out, [])
        self.assertIn('ambiguous_overlap_or_id', [x['status'] for x in inf])

    def test_nonstationary_resets(self):
        f = TemporalInstanceFilter()
        for i in range(5):
            d,m = det()
            out, _ = f.update([d],[m],(i+1)*100_000_000)
        self.assertEqual(len(out),1)
        out,_ = f.update([],[],600_000_000,stationary=False)
        self.assertEqual(out, [])
        self.assertEqual(len(f.tracks),0)
        d,m = det()
        out,_ = f.update([d],[m],700_000_000)
        self.assertEqual(out,[])

    def test_invalid_depth_blocks_stable(self):
        f=TemporalInstanceFilter()
        for i in range(5):
            d,m=det()
            if i<3:
                d['valid_ratio']=0.02
            out, info=f.update([d],[m],(i+1)*100_000_000)
        self.assertEqual(out, [])
        self.assertEqual(info[0]['status'],'not_enough_valid_depth_frames')

if __name__ == '__main__':
    unittest.main()
