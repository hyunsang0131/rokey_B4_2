"""ROS·로봇 없이 시험: 경로 가공, 사람 안전 판정, 컵 depth 측정, 따르기 회차, 그리고 세 동작의 dry_run 흐름.
python3 -m pytest -q src/cobot2/assist_special/test
"""
import math
import os
import threading
import time

import numpy as np
import pytest
import yaml

from assist_special import special_skills as S
from assist_special.cup_level import FakeCupLevel, PourPlan, base_to_pixel, measure_cup, pose_matrix
from assist_special.path_mirror import HandTrack, area_zigzag, hand_clear, min_dist_to_path, process_path, wipe_segment

CFG = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'special_skills.yaml'),
                          encoding='utf-8'))
TABLE_Z = -2.8
BOUNDS = ((250.0, -450.0), (800.0, 450.0))
SHELF = [((-78.0, -627.0), (925.0, -328.0))]
# 실물 보정 값(손끝 계산값 기준 음수, 12-01 형님 매직블록 TCP −17 mm)은 가짜 로봇의 '식탁 아래 금지' 검사와 맞지 않음 → 시험은 예전 값
CFG['wipe'] = {**CFG['wipe'], 'block_grasp_tip_z': 3.0, 'block_protrude_mm': 3.0, 'hover_tcp_z_abs': None}


def wipe_hand(t, center=(600.0, 0.0), amp=(70.0, 40.0), dur=4.0, z=TABLE_Z + 40):
    return np.array([center[0] + amp[0] * math.sin(2 * math.pi * t / 1.2), center[1] + amp[1] * (2 * t / dur - 1), z])


# ---------------------------------------------------------------- 경로
def test_process_path_basic():
    ts = np.arange(0, 4.0, 1 / 30)
    ps = np.array([wipe_hand(t) for t in ts]) + np.random.default_rng(0).normal(0, 2, (len(ts), 3))
    r = process_path(ts, ps, CFG['wipe'], TABLE_Z, BOUNDS, SHELF)
    assert r['ok'], r['reason']
    assert 5 <= len(r['xy']) <= CFG['wipe']['max_points']
    seg = np.linalg.norm(np.diff(r['xy'], axis=0), axis=1)
    assert np.all(seg / r['dt'][1:] <= CFG['wipe']['max_speed_mms'] + 1e-6)   # 속도 상한
    assert r['xy'][:, 0].min() >= 250 and r['xy'][:, 0].max() <= 800


def test_process_path_clips_to_table_and_drops_shelf_and_raised():
    ts = np.linspace(0, 3, 90)
    ps = np.array([wipe_hand(t, center=(780.0, 0.0), amp=(80.0, 30.0)) for t in ts])
    ps[40:50, 2] = TABLE_Z + 400                  # 손을 든 구간
    shelf_pts = np.array([[500.0, -500.0, TABLE_Z + 30]] * 5)
    r = process_path(np.r_[ts, ts[-1] + np.arange(1, 6) * 0.03], np.r_[ps, shelf_pts], CFG['wipe'], TABLE_Z,
                     BOUNDS, SHELF)
    assert r['ok']
    assert r['xy'][:, 0].max() <= 800.0 + 1e-9
    assert r['clipped'] > 0 and r['dropped'] >= 15


def test_process_path_too_small():
    ts = np.linspace(0, 2, 60)
    ps = np.tile([600.0, 0.0, TABLE_Z + 30], (60, 1))
    r = process_path(ts, ps, CFG['wipe'], TABLE_Z, BOUNDS, SHELF)
    assert not r['ok']


def test_wipe_segment_end_on_lift_and_still():
    ts = np.linspace(0, 4, 120)
    ps = np.array([wipe_hand(t) for t in ts])
    lifted = np.r_[ps, [[650.0, 0, TABLE_Z + 300]]]
    done, t_end = wipe_segment(np.r_[ts, 4.1], lifted, TABLE_Z)
    assert done and abs(t_end - 4.0) < 0.05
    still = np.r_[ps, np.tile(ps[-1], (40, 1))]
    done, _ = wipe_segment(np.r_[ts, 4 + np.arange(1, 41) / 30], still, TABLE_Z)
    assert done
    done, _ = wipe_segment(ts, ps, TABLE_Z)
    assert not done


def test_hand_clear():
    xy = np.array([[600.0, -50], [600, 50]])
    assert not hand_clear(np.array([[700.0, 0, 30]]), xy, 250)
    assert hand_clear(np.array([[900.0, 0, 30]]), xy, 250)
    assert hand_clear(np.zeros((0, 3)), xy, 250)
    assert abs(min_dist_to_path(np.array([[600.0, 200, 0]]), xy) - 150) < 1e-6


# ---------------------------------------------------------------- 컵 depth
def synth_depth(cam_posx, T_g2c, intr, cup_xy, floor_z, rim_z, r_in, table_z, shape=(480, 640)):
    """간단한 광선 추적: 식탁면·컵 바닥(안쪽 원)·테두리 링"""
    h, w = shape
    T = pose_matrix(cam_posx) @ T_g2c
    o = T[:3, 3]
    vv, uu = np.mgrid[:h, :w]
    dirs_c = np.stack([(uu - intr['ppx']) / intr['fx'], (vv - intr['ppy']) / intr['fy'], np.ones_like(uu, float)], -1)
    dirs = dirs_c @ T[:3, :3].T
    depth = np.zeros(shape)
    for z_plane, rmin, rmax in ((table_z, r_in + 5, 1e9), (floor_z, 0, r_in), (rim_z, r_in, r_in + 5)):
        s = (z_plane - o[2]) / dirs[..., 2]
        p = o + s[..., None] * dirs
        r = np.hypot(p[..., 0] - cup_xy[0], p[..., 1] - cup_xy[1])
        m = (r >= rmin) & (r < rmax) & (s > 0)
        depth[m] = s[m]                      # 카메라 z 성분 = s (dirs_c z=1)
    return depth


def test_measure_cup_synthetic():
    T_g2c = np.eye(4)
    T_g2c[:3, 3] = [0, 60.0, 0]
    intr = {'fx': 600.0, 'fy': 600.0, 'ppx': 320.0, 'ppy': 240.0}
    cup = np.array([550.0, -100.0])
    posx = [cup[0], cup[1] - 60.0, 380.0, 0, 180, 0]       # 카메라가 컵 바로 위
    floor, rim = TABLE_Z + 8 + 25.0, TABLE_Z + 90.0      # 돌멩이 25 mm
    d = synth_depth(posx, T_g2c, intr, cup, floor, rim, 35.0, TABLE_Z)
    m = measure_cup(d, intr, T_g2c, posx, [cup[0], cup[1], rim], 35.0)
    assert m['ok'], m
    assert abs(m['inner_z'] - floor) < 1.5
    assert abs(m['rim_z'] - rim) < 3.0
    u, v, _ = base_to_pixel([cup[0], cup[1], rim], T_g2c, posx, intr)
    assert abs(u - 320) < 1 and abs(v - 240) < 1


# ---------------------------------------------------------------- 따르기 회차
def test_pour_plan_stops_at_target_or_limit():
    c = CFG['pour']
    fake = FakeCupLevel(floor_z=5.0, inner_depth_mm=80, flow_angle_deg=95, gain_mm_per_deg=0.9, stock_mm=200,
                        noise_mm=0)
    m0 = fake.measure()
    plan = PourPlan(c, m0['inner_z'], rim_z=m0['rim_z'])
    st, nxt = plan.decide()
    while st == 'continue':
        fake.pour(nxt)
        plan.update(nxt, plan.level(fake.measure()['inner_z']))
        st, nxt = plan.decide()
    assert plan.h <= plan.h_max + 1e-6
    assert st in ('done', 'limit', 'max_rounds', 'max_angle')


def test_pour_plan_predictive_limit():
    c = {**CFG['pour'], 'target_fill': [0.9, 0.95]}          # 목표가 상한보다 위 → 상한 예측으로 멈춰야
    plan = PourPlan(c, 0.0, inner_depth_mm=80.0)
    plan.update(100, 30.0)
    plan.update(110, 55.0)                                    # Δh=25 → 55+25 > 65 (h_max)
    assert plan.decide()[0] == 'limit'


def test_pour_geom_spout_fixed_and_clear():
    from assist_special import pour_geom as G
    c = {**CFG['pour'], 'pour_dir_deg': 90.0}
    cup, rim = np.array([500.0, -200.0]), TABLE_Z + 90
    d = G.pour_dir(cup, c)
    assert abs(d @ np.r_[G.unit(cup), 0]) < 1e-9                        # 옆으로
    for th in (60, 90, 120, 130):
        tcp, sp, pa = G.tilt_tcp(cup, rim, d, th, c, TABLE_Z, 72.0)
        assert np.allclose(sp[:2], cup)                                  # 60° 부터 입구가 컵 중심 위
        assert np.allclose(pa + G.bottle_axis(d, th) * c['mouth_above_grip_mm'], sp)
        T = pose_matrix(tcp)
        tip = T[:3, 3] + T[:3, 2] * 72.0
        assert abs(np.linalg.norm(tip - pa) - c['grip_depth_mm']) < 1e-6
    poses = G.round_poses(cup, rim, c, 130, TABLE_Z, 72.0)
    assert poses[0][0] == 0 and max(t for t, _ in poses) == 130 and poses[-1][0] == 0
    with pytest.raises(ValueError):                                      # 입구를 너무 낮게 → 그리퍼가 컵에
        G.round_poses(cup, rim, {**c, 'spout_above_rim_mm': -60.0, 'bottom_clear_mm': -500}, 130, TABLE_Z, 72.0)


def test_plan_pour_moves_far_cup():
    tm = FakeTM()
    c = S.cfg(tm, 'pour')
    loc, c2, rest = S.plan_pour(tm, np.array([680.0, -150.0]), TABLE_Z + 90, c)
    assert np.allclose(loc, c['pour_spot_xy']) and c2['pour_dir_deg'] in c['pour_dir_options']
    loc, _, _ = S.plan_pour(tm, np.array([500.0, -200.0]), TABLE_Z + 90, c)
    assert np.allclose(loc, [500, -200])


def test_arrival_check():
    tm = FakeTM()
    tm._sim_posx = True
    tm.posx = lambda: [600.0, 0.0, 400.0, 0, 180, 0]                    # 컨트롤러가 '성공'인데 안 움직임
    with pytest.raises(S.TaskFailed):
        S.mv(tm, [650.0, 0.0, 267.0, 0, 180, 0], 100)
    S.mv(tm, [600.0, 0.0, 401.0, 0, 180, 0], 100)                         # 1 mm 는 통과


# ---------------------------------------------------------------- dry_run 흐름 (가짜 task_manager)
class Log:
    def __init__(self):
        self.lines = []

    def info(self, s):
        self.lines.append(s)

    warn = error = info


class FakeTM:
    """robot_io 의 dry_run 과 같은 동작만 흉내: 명령을 기록하고, 손끝 하한을 검사한다."""

    def __init__(self):
        self.sp = CFG
        self.dr = None
        self.layout = {'tip_below_tcp_mm': 72.0, 'surface_contact_tcp_z_mm': {'table': 69.2, 'shelf': 61.0},
                       'min_tip_clearance_mm': 2.0, 'shelf_bounds_xy_mm': {'min': SHELF[0][0], 'max': SHELF[0][1]}}
        self.wp = {'workspace': {'min': [250, -450, 0], 'max': [800, 450, 450]}}
        self.table_z = TABLE_Z
        self.T_g2c = np.eye(4)
        self.T_g2c[:3, 3] = [0, 60.0, 0]
        self.hands = HandTrack()
        self.world = None
        self.cup_sensor = None
        self.pause_flag = self.stop_flag = self.cancel_flag = False
        self.holding = None
        self.moves, self.grips, self.said, self.work = [], [], [], []
        self.dets = {'cup': [500.0, -200.0, 50.0], 'bottle': [450.0, 250.0, 120.0],
                     'magic_block': [300.0, 350.0, 20.0]}
        self._log = Log()
        self.palm = None
        self._pos = [400, 0, 400, 0, 180, 0]

    def get_logger(self):
        return self._log

    def speed(self, k):
        return {'speed_free_mms': 250.0, 'speed_near_human_mms': 100.0, 'speed_final_approach_mms': 40.0}[k]

    def check(self):
        if self.stop_flag:
            raise S.SafetyAbort()

    def check_tip_height(self, xyz):
        if xyz[2] < 69.2 + 2.0:
            raise S.TaskFailed(f'손끝 하한 {xyz[2]:.1f}')

    def movel(self, p, v, **k):
        self.check_tip_height(p[:3])
        self.moves.append((list(p), v))
        self._pos = list(p)

    def posx(self):
        return list(self._pos)

    def grip(self, close, width=None):
        self.grips.append((close, width))

    def tool_force(self):
        return np.zeros(3)

    def detect_one(self, cls):
        if cls not in self.dets:
            raise S.TaskFailed(f'{cls} 없음')
        return np.array(self.dets[cls])

    def detect_all(self, classes):
        return [{'cls': c, 'xyz': np.array(self.dets[c]), 'score': 0.9} for c in classes if c in self.dets]

    def observe_table(self):
        pass

    def near_hand_spot(self, mm):
        return [550.0, 0.0]

    def user_front(self):
        return [650.0, 0.0]

    def say(self, s):
        self.said.append(s)

    def state_note(self, *a):
        pass

    def publish_work_point(self, p):
        self.work.append(p)


def test_dry_pour(tmp_path):
    tm = FakeTM()
    tm.sp = {**CFG, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'log.jsonl')}}
    r = S.pour_water(tm, {})
    assert r['stage'] == 'done'
    assert r['rounds'] >= 1 and r['h_mm'] <= r['h_max'] + 3.0          # 잡음 1 mm 허용
    assert r['cup_to'] == [550.0, 0.0]
    assert any(abs(m[0][4] - 180) > 30 for m in tm.moves)              # 실제로 기울였음
    assert all(v <= 250.0 for _, v in tm.moves)
    assert (tmp_path / 'log.jsonl').exists()


def test_dry_tissue(tmp_path):
    tm = FakeTM()
    tm.sp = {**CFG, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'l.jsonl')}}
    tm.dets['tissue_box'] = [350.0, 300.0, 97.2]
    r = S.bring_tissue(tm, {})
    assert r['src'] == 'vision' and r['to'] == [550.0, 0.0]
    assert tm.grips[0] == (False, 1000)                                  # 넓게 벌림
    zs = [m[0][2] for m in tm.moves]
    assert min(zs) >= TABLE_Z + 72 + 60 - 1e-6                           # 휴지 놓는 높이 이상


def _feed(tm, t0, dur=4.0, center=(600.0, 0.0)):
    for k in range(int(dur * 30)):
        t = t0 + k / 30
        tm.hands.add(t, wipe_hand(k / 30, center=center, dur=dur), None, 'rs')
        tm.hands.add(t, None, None, 'webcam')


def test_dry_wipe_mirror_delay_and_height(tmp_path):
    tm = FakeTM()
    c = {**CFG['wipe'], 'prebuffer_sec': 5.0, 'delay_sec': 1.5, 'clear_hold_sec': 0.2, 'end_still_sec': 0.3,
         'dry_time_scale': 0.05}
    tm.sp = {**CFG, 'wipe': c, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'w.jsonl')}}
    now = time.monotonic()
    _feed(tm, now - 4.2)
    tm.hands.add(now - 0.1, [700.0, 0.0, TABLE_Z + 400], None, 'rs')    # 손을 들어 치움
    tm.sp['wipe']['wipe_mode'] = 'path'
    r = S.wipe_mirror(tm, {'t_req': now - 1.0})
    assert r['mode'] == 'path', r
    assert r['actual_delay_sec'] >= 1.5
    hover = TABLE_Z + 72 + c['hover_mm'] + c['block_protrude_mm']
    near = [m for m in tm.moves if np.hypot(m[0][0] - 600, m[0][1]) < 260]     # 닦는 자리 근처 이동만
    assert any(abs(m[0][2] - hover) < 1e-6 for m in near), '식탁 위 3 mm 높이로 내려가야 함'
    assert min(m[0][2] for m in near) >= hover - 1e-6                    # 그보다 낮게는 안 감
    xs = np.array(r['path_xy'])
    assert xs[:, 0].min() >= 250 and xs[:, 0].max() <= 800


def test_wipe_refuses_when_hand_stays(tmp_path):
    tm = FakeTM()
    c = {**CFG['wipe'], 'prebuffer_sec': 5.0, 'delay_sec': 0.0, 'min_after_end_sec': 0.0, 'clear_hold_sec': 0.2,
         'wait_clear_timeout_sec': 0.8, 'end_still_sec': 0.3, 'max_record_sec': 0.5}
    tm.sp = {**CFG, 'wipe': c, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'w.jsonl')}}
    now = time.monotonic()
    _feed(tm, now - 4.2)
    stop = threading.Event()

    def keep_hand():                                                     # 사람 손이 닦던 자리에 그대로
        while not stop.is_set():
            tm.hands.add(time.monotonic(), [600.0, 0.0, TABLE_Z + 300], np.array([[600.0, 0.0, TABLE_Z + 40]]),
                         'webcam')
            time.sleep(0.03)
    th = threading.Thread(target=keep_hand, daemon=True)
    th.start()
    try:
        with pytest.raises(S.TaskFailed):
            S.wipe_mirror(tm, {'t_req': now - 1.0})
    finally:
        stop.set()
    hover = TABLE_Z + 72 + c['hover_mm'] + c['block_protrude_mm']
    near = [m for m in tm.moves if np.hypot(m[0][0] - 600, m[0][1]) < 260]
    assert near and all(m[0][2] > hover + 50 for m in near)             # 닦을 자리로 내려가지 않았음


def test_wipe_requires_monitor_on_robot(tmp_path):
    tm = FakeTM()
    tm.dr = object()                                                     # '실물' 표시 (감시 없음 → 거절)
    c = {**CFG['wipe'], 'prebuffer_sec': 5.0, 'delay_sec': 0.0, 'min_after_end_sec': 0.0, 'end_still_sec': 0.3,
         'max_record_sec': 0.3, 'block_preheld': True}
    tm.sp = {**CFG, 'wipe': c, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'w.jsonl')}}
    now = time.monotonic()
    for k in range(120):                                                 # 녹화는 있지만 감시 토픽은 오래됨
        tm.hands.add(now - 10 + k / 30, wipe_hand(k / 30), None, 'rs')
    with pytest.raises(S.TaskFailed):
        S.wipe_mirror(tm, {'t_req': now - 7.0})


def test_three_tip_center():
    from assist_special.path_mirror import three_tip_center
    pts = np.zeros((21, 3))
    pts[8], pts[12], pts[16] = [600, 30, 40], [610, 0, 40], [605, -30, 40]
    assert np.allclose(three_tip_center(pts), [605, 0, 40])
    assert np.allclose(three_tip_center(np.r_[pts, pts + 100]), [605, 0, 40])   # 두 손이면 첫 손
    assert three_tip_center(pts[:20]) is None                                   # 점이 빠지면 순서 불명 → None


def test_area_has_corners():
    ts = np.linspace(0, 4, 120)
    ps = np.array([wipe_hand(t) for t in ts])
    r = area_zigzag(ts, ps, CFG['wipe'], TABLE_Z, BOUNDS, SHELF)
    cs = np.array(r['corners'])
    assert cs.shape == (4, 2) and np.allclose(cs.mean(axis=0), r['center'], atol=1.0)


def test_wipe_uses_magic_block_tissue_uses_box():
    assert CFG['wipe']['block_class'] == 'magic_block' and CFG['tissue']['box_class'] == 'tissue_box'
    assert CFG['wipe']['track_point'] == 'three_tips'


def test_clip_reach():
    from assist_special.path_mirror import clip_reach
    p = {'xy': np.array([[600.0, 0], [760, 0], [760, 40], [600, 40]]), 'dt': np.array([0, 3, 1, 3.0]),
         'corners': [[600, 0], [760, 0], [760, 40], [600, 40]], 'clipped': 0}
    q, n = clip_reach(p, 680.0)
    assert n == 2 and np.all(np.linalg.norm(q['xy'], axis=1) <= 680.0 + 0.1)
    assert np.all(np.linalg.norm(q['corners'], axis=1) <= 680.0 + 0.1)
    same, n0 = clip_reach(p, 900.0)
    assert n0 == 0 and same is p


def test_dry_wipe_far_area_is_clipped(tmp_path):
    tm = FakeTM()
    c = {**CFG['wipe'], 'wipe_mode': 'area', 'prebuffer_sec': 5.0, 'delay_sec': 0.3, 'clear_hold_sec': 0.2,
         'end_still_sec': 0.3, 'dry_time_scale': 0.02}
    tm.sp = {**CFG, 'wipe': c, 'common': {**CFG['common'], 'log_jsonl': str(tmp_path / 'w.jsonl')}}
    now = time.monotonic()
    _feed(tm, now - 4.2, center=(730.0, 0.0))
    tm.hands.add(now - 0.1, [700.0, 300.0, TABLE_Z + 400], None, 'rs')
    r = S.wipe_mirror(tm, {'t_req': now - 1.0})
    assert r['reach_clipped'] > 0
    assert np.all(np.linalg.norm(r['path_xy'], axis=1) <= c['max_reach_radius_mm'] + 0.1)
    assert all(np.hypot(m[0][0], m[0][1]) <= c['max_reach_radius_mm'] + 0.1 for m in tm.moves
               if m[0][2] < TABLE_Z + 72 + 60)                           # 낮게 간 곳은 모두 반경 안
