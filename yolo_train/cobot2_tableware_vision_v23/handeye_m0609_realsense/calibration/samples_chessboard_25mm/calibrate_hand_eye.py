#!/usr/bin/env python3
"""Eye-in-hand calibration from samples.jsonl (robot base->link_6 and camera optical->board)."""
import argparse
import json
import numpy as np
import cv2
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser()
parser.add_argument('samples', nargs='?', default='samples.jsonl')
args = parser.parse_args()
with open(args.samples, encoding='utf-8') as f:
    rows = [json.loads(s) for s in f if s.strip()]
if len(rows) < 4:
    raise ValueError('At least 4 diverse poses recommended')
for i, row in enumerate(rows):
    assert row['inner_corners_x'] == 10 and row['inner_corners_y'] == 7, f'Unexpected board at row {i}'
    assert np.isclose(row['square_size_m'], .025), f'Unexpected square size at row {i}'
    assert row['tool_frame'] == 'link_6' and row['camera_frame'] == 'camera_color_optical_frame'
A = np.array([r['T_base_tool'] for r in rows], float)
B = np.array([r['T_camera_board'] for r in rows], float)
R, t = cv2.calibrateHandEye(
    [x[:3,:3] for x in A], [x[:3,3] for x in A],
    [x[:3,:3] for x in B], [x[:3,3] for x in B],
    method=cv2.CALIB_HAND_EYE_PARK,
)
X=np.eye(4);X[:3,:3]=R;X[:3,3]=t.ravel()
base_board = A @ X @ B
position = base_board[:,:3,3]
distance = np.linalg.norm(position-position.mean(axis=0),axis=1)*1000
orientations = Rotation.from_matrix(base_board[:,:3,:3])
angular = np.degrees((orientations.mean().inv()*orientations).magnitude())
q=Rotation.from_matrix(R).as_quat()
print('Samples:',len(rows))
print('Transform: link_6 -> camera_color_optical_frame (NOT camera_link)')
print('T_link6_camera_optical =\n',np.array2string(X,precision=7,suppress_small=True))
print('translation [m]:',t.ravel().tolist())
print('quaternion xyzw:',q.tolist())
print('Board consistency: median/max displacement [mm]:',np.median(distance),distance.max())
print('Board consistency: median/max angle [deg]:',np.median(angular),angular.max())
print('CAUTION: Do not publish optical frame as a second child of link_6; preserve existing RealSense TF tree.')
