"""컵 쥠 판별 (RealSense 깊이): 손가락 사이에 컵이 있으면 gap 작음, 빈손 C자면 사이로 테이블이 보여 큼."""
import numpy as np

from assist_arm.perception.rs_hand import RsHandNode


def _case(cup):
    w, h = 640, 480
    depth = np.full((h, w), 700, np.uint16)              # 테이블 700mm
    pts = np.zeros((21, 3), np.float32)
    pts[4], pts[8], pts[12] = [0.40, 0.5, 0], [0.55, 0.45, 0], [0.55, 0.55, 0]
    cam = np.full((21, 3), np.nan, np.float32)
    cam[[4, 8, 12], 2] = 450                              # 손가락 끝 450mm
    if cup:
        depth[200:280, 270:340] = 460                     # 손가락 사이 컵 벽
    return RsHandNode.grip_gap(pts, depth, cam, w, h)


def test_cup_vs_empty():
    assert _case(True) < 50
    assert _case(False) > 200
