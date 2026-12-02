"""수저 3D 축 인식(yolo_container/assist_yolo/utensil_line.py): 합성 깊이 영상으로 확인 (2026-11-30)."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'yolo_container' / 'assist_yolo'))
from assist_yolo import utensil_line as ul  # noqa: E402

INTR = {'fx': 909.5, 'fy': 909.1, 'ppx': 640.0, 'ppy': 360.0}
W, H = 1280, 720
TABLE = 400.0                                          # 카메라에서 식탁까지 (mm)


def width_profile(t, length=142.0, head=50.0):
    """머리(앞 50 mm)는 폭 35, 손잡이는 12."""
    return 35.0 if t < head else 12.0


def render(utensils, noise=0.8, seed=0):
    """utensils: [(head_xyz, axis_unit, length)] 카메라 좌표. 반환 depth, masks."""
    rng = np.random.default_rng(seed)
    depth = np.full((H, W), TABLE)
    owner = np.full((H, W), -1)
    for k, (head, axis, length) in enumerate(utensils):
        head, axis = np.asarray(head, float), np.asarray(axis, float) / np.linalg.norm(axis)
        side = np.cross(axis, [0, 0, 1.0])
        side /= np.linalg.norm(side)
        for t in np.arange(0, length, 0.5):
            w = width_profile(t)
            for s in np.arange(-w / 2, w / 2, 0.5):
                p = head + t * axis + s * side
                u, v = ul.project(p, INTR)[0]
                u, v = int(round(u)), int(round(v))
                if 0 <= u < W and 0 <= v < H and p[2] < depth[v, u]:
                    depth[v, u] = p[2]
                    owner[v, u] = k
    masks = [owner == k for k in range(len(utensils))]
    depth = depth + rng.normal(0, noise, depth.shape)
    return depth, masks


def pitch_deg(axis):                                   # 카메라 +z 가 아래(식탁 쪽). 손잡이 끝이 위로 = z 감소
    return math.degrees(math.asin(-axis[2]))


def test_flat_spoon_axis_head_and_length():
    head, axis = [-60.0, 0.0, TABLE - 4], [1.0, 0.0, 0.0]
    depth, masks = render([(head, axis, 142.0)])
    f = ul.fit_utensil(masks[0], depth, INTR)
    assert f and not f['uncertain']
    assert np.dot(f['axis'], axis) > 0.99               # 손잡이 방향을 맞힘 (머리/손잡이 구분)
    assert abs(f['length'] - 142) < 12
    assert np.linalg.norm(f['head'][:2] - head[:2]) < 8
    assert abs(pitch_deg(f['axis'])) < 3
    assert abs(f['handle_width'] - 12) < 3                # 손잡이 폭 (합성 12 mm)


def test_tilted_spoon_pitch_30_deg():
    p = math.radians(30)
    axis = np.array([math.cos(p), 0.0, -math.sin(p)])   # 손잡이 끝이 카메라 쪽(위)으로
    head = np.array([-50.0, 20.0, TABLE - 10])
    depth, masks = render([(head, axis, 142.0)])
    f = ul.fit_utensil(masks[0], depth, INTR)
    assert f and not f['uncertain']
    assert abs(pitch_deg(f['axis']) - 30) < 4
    assert np.linalg.norm(f['head'] - head) < 10
    assert abs(f['handle_width'] - 12) < 3


def test_fork_on_spoon_is_top():
    spoon = ([-60.0, 0.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    p = math.radians(12)
    fork_axis = np.array([0.0, math.cos(p), -math.sin(p)])
    fork = (np.array([10.0, -60.0, TABLE - 4]) , fork_axis, 142.0)   # 숟가락 손잡이 위를 가로질러 올라감
    depth, masks = render([spoon, fork])
    fits = [ul.fit_utensil(m, depth, INTR) for m in masks]
    assert all(fits)
    states = ul.stack_states(fits, masks, INTR)
    assert states == [ul.STACK_UNDER, ul.STACK_TOP]


def test_separate_utensils_are_alone_and_encode():
    a = ([-150.0, -80.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    b = ([-150.0, 80.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    depth, masks = render([a, b])
    fits = [ul.fit_utensil(m, depth, INTR) for m in masks]
    states = ul.stack_states(fits, masks, INTR)
    assert states == [0, 0]
    flat = ul.encode(fits, states, [0.9, 0.8], [0, 1])
    assert len(flat) == 30
    assert abs(flat[11] - 12) < 3


def render_bent(head, d_head, d_handle, head_len=50.0, handle_len=92.0, noise=0.8, seed=0):
    """휜 숟가락: 머리(앞 50 mm, 폭 35)는 d_head 방향, 손잡이(폭 12)는 d_handle 방향."""
    rng = np.random.default_rng(seed)
    depth = np.full((H, W), TABLE)
    owner = np.full((H, W), -1)
    head = np.asarray(head, float)
    neck = head + head_len * np.asarray(d_head, float)
    for start, d, L, w in ((head, np.asarray(d_head, float), head_len, 35.0), (neck, np.asarray(d_handle, float), handle_len, 12.0)):
        side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side)
        for t in np.arange(0, L, 0.5):
            for sw in np.arange(-w / 2, w / 2, 0.5):
                q = start + t * d + sw * side
                u, v = ul.project(q, INTR)[0]
                u, v = int(round(u)), int(round(v))
                if 0 <= u < W and 0 <= v < H and q[2] < depth[v, u]:
                    depth[v, u], owner[v, u] = q[2], 0
    return depth + rng.normal(0, noise, depth.shape), owner == 0


def test_bent_spoon_handle_axis_follows_handle_not_whole_spoon():
    a = math.radians(12)
    d_head = np.array([1.0, 0.0, 0.0])
    d_handle = np.array([math.cos(a), math.sin(a), 0.0])                # 손잡이가 12° 꺾임
    depth, mask = render_bent([-70.0, -10.0, TABLE - 4], d_head, d_handle)
    f = ul.fit_utensil(mask, depth, INTR)
    h = f['handle_axis']
    ang = math.degrees(math.atan2(h[1], h[0]))
    whole = math.degrees(math.atan2(f['axis'][1], f['axis'][0]))
    assert abs(ang - 12) < 3                                            # 잡는 구간(손잡이) 방향
    assert abs(whole - 12) > abs(ang - 12)                              # 전체 직선보다 손잡이 방향이 정확


def test_average_axes_aligns_signs():
    a = ul.average_axes([np.array([1.0, 0.0, 0.0]), np.array([-0.99, -0.1, 0.0]), None])
    assert a[0] > 0.99
