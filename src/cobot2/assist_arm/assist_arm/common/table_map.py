"""웹캠 이미지 px → 테이블 평면(로봇 베이스 x, y mm) 호모그래피. calibrate_pointer.py 로 만든 yaml 사용.
finger_pointer(콕) 와 watch_node(안전 감시) 공용."""
import os

import numpy as np
import yaml


def load_calibration(path):
    with open(os.path.expanduser(path)) as f:
        c = yaml.safe_load(f)
    return np.array(c['H'], dtype=np.float64).reshape(3, 3), float(c.get('table_z_mm', 0.0)), c


def apply_h(H, uv):
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    q = np.hstack([uv, np.ones((len(uv), 1))]) @ H.T
    return q[:, :2] / q[:, 2:3]
