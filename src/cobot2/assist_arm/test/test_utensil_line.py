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


def test_spoon_split_by_fork_head_is_merged_and_under():
    """11-30 실물: 포크 머리가 숟가락 목을 덮어 숟가락이 두 조각(손잡이·머리)으로 검출 → 하나로 합치고 아래로 판정."""
    spoon = ([-80.0, 0.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    fork = ([-20.0, -25.0, TABLE - 9], [0.0, 1.0, 0.0], 142.0)     # 머리(폭 35)가 숟가락 머리에서 42~78 mm 를 덮음
    depth, masks = render([spoon, fork])
    u = ul.project(np.array([-20.0, 0.0, TABLE - 4]), INTR)[0][0]
    vs, us = np.nonzero(masks[0])
    assert us.min() < u - 20 < u + 20 < us.max()                         # 숟가락이 포크 양쪽에 보임
    left, right = masks[0].copy(), masks[0].copy()
    left[:, int(u):] = False
    right[:, :int(u)] = False
    cands = [{'mask': left, 'label': 4, 'score': 0.9, 'box': [0, 0, 1, 1]},
             {'mask': right, 'label': 4, 'score': 0.8, 'box': [2, 2, 3, 3]},
             {'mask': masks[1], 'label': 5, 'score': 0.95, 'box': [4, 4, 5, 5]}]
    merged = ul.merge_fragments(cands, depth, INTR)
    assert [c['label'] for c in merged] == [4, 5] and merged[0].get('merged')
    fits = [ul.fit_utensil(c['mask'], depth, INTR) for c in merged]
    assert not fits[0]['uncertain'] and abs(fits[0]['length'] - 142) < 15
    assert ul.stack_states(fits, [c['mask'] for c in merged], INTR) == [ul.STACK_UNDER, ul.STACK_TOP]


def test_two_separate_spoons_are_not_merged():
    a = ([-150.0, -80.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    b = ([-150.0, 80.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    depth, masks = render([a, b])
    cands = [{'mask': m, 'label': 4, 'score': 0.9, 'box': [0, 0, 1, 1]} for m in masks]
    assert len(ul.merge_fragments(cands, depth, INTR)) == 2              # 가린 수저가 없으면 합치지 않음


def test_partial_duplicate_of_same_utensil_is_dropped_but_fragments_kept():
    """11-30 실물: 포크 전체(0.80)와 포크 머리만(0.68)이 함께 검출 → 머리만 검출은 버린다."""
    full = np.zeros((H, W), bool)
    full[300:400, 460:830] = True
    head = np.zeros((H, W), bool)
    head[305:398, 645:826] = True
    other = np.zeros((H, W), bool)
    other[380:560, 650:770] = True
    cands = [{'mask': head, 'label': 5, 'score': 0.68, 'box': [645, 305, 826, 398]},
             {'mask': full, 'label': 5, 'score': 0.80, 'box': [460, 300, 830, 400]},
             {'mask': other & ~full, 'label': 4, 'score': 0.9, 'box': [650, 380, 770, 560]}]
    out = ul.drop_contained(cands)
    assert sorted((c['label'], c['score']) for c in out) == [(4, 0.9), (5, 0.80)]
    a, b = np.zeros((H, W), bool), np.zeros((H, W), bool)               # 가려서 나뉜 두 조각은 거의 안 겹침 → 유지
    a[100:200, 100:130] = True
    b[230:330, 100:130] = True
    assert len(ul.drop_contained([{'mask': a, 'label': 4, 'score': 0.9, 'box': 0},
                                  {'mask': b, 'label': 4, 'score': 0.8, 'box': 0}])) == 2


def test_side_by_side_touching_utensils_are_alone_12_02():
    """12-02 실물: 자리에 37 mm 간격으로 나란히 놓은 숟가락·포크가 '위아래 모름'이 되어 정리에서 빠짐 → 단독."""
    a = ([-70.0, -20.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)
    b = ([-70.0, 17.0, TABLE - 4], [1.0, 0.0, 0.0], 142.0)         # 축 간격 37 mm, 머리 폭 35 → 틈 2 mm
    depth, masks = render([a, b])
    fits = [ul.fit_utensil(m, depth, INTR) for m in masks]
    assert all(fits)
    fat = [ul._dilate(m, 4) for m in masks]                       # 실물 YOLO 마스크는 몇 px 부풀어 맞닿음
    assert ul.stack_states(fits, fat, INTR) == [ul.STACK_ALONE, ul.STACK_ALONE]   # 고치기 전: [3, 3] (모름)


def test_same_direction_stack_is_not_side_by_side():
    """같은 방향으로 포갠 수저(축 거리 5 mm)는 나란히가 아님 → 위아래 판정 그대로."""
    a = {'head': [0.0, 0.0, 400.0], 'axis': [1.0, 0.0, 0.0], 'length': 142.0}
    b = {'head': [5.0, 5.0, 396.0], 'axis': [1.0, 0.0, 0.0], 'length': 142.0}
    c = {'head': [0.0, 0.0, 396.0], 'axis': [0.0, 1.0, 0.0], 'length': 142.0}   # 가로지름
    assert not ul.side_by_side(a, b) and not ul.side_by_side(a, c)
    assert ul.side_by_side(a, dict(b, head=[0.0, 37.0, 400.0]))
