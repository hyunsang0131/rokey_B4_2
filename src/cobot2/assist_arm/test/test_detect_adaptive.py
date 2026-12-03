"""12-01 식탁 인식: table_top 먼저, 화면 끝에 잘린 물체 쪽만 left/right 로 다시 보기."""
from pathlib import Path

import numpy as np
import yaml

from assist_arm.execution.robot_io import RobotIO

CFG = Path(__file__).resolve().parent.parent / 'config'
LAYOUT = yaml.safe_load((CFG / 'table_layout.yaml').read_text())
WP = yaml.safe_load((CFG / 'waypoints.yaml').read_text())
T = np.load(CFG / 'T_gripper2camera_tcp174.npy')


class _Log:
    def __init__(self):
        self.lines = []

    def warn(self, m):
        self.lines.append(m)

    info = warn


def _io(per_view, cams=None):
    """per_view: {자세 이름: (안쪽 검출들, 잘린 검출들)} — 베이스 좌표로 바로."""
    class S(RobotIO):
        pass
    io = S.__new__(S)
    io.layout, io.wp, io.T_g2c = LAYOUT, WP, T
    io.use_fake_detections = lambda: False
    io.flag = lambda n: False
    io.g = lambda k: 0.0 if k == 'settle_sec' else 'detect'
    io.speed = lambda k: 100.0
    log = _Log()
    io.get_logger = lambda: log
    cams = cams or {'table_top': [450, 100], 'table_top_left': [450, 200], 'table_top_right': [450, 0]}
    io.visited = []

    def view_at(name, q):
        io.visited.append(name)
        io.view_name = name
        return np.asarray(cams[name], float)
    io._view_at = view_at
    io.move_approach = lambda pre, tgt, v: io.visited.append(('above', round(float(tgt[0])), round(float(tgt[1]))))

    def here(classes, edges=False):
        inner, edge = per_view.get(io.view_name, ([], []))
        io.last_edge_dets = [dict(e) for e in edge]
        return [dict(d) for d in inner]
    io._detect_here = here
    return io, log


def _d(cls, x, y, **k):
    return {'cls': cls, 'xyz': np.array([x, y, 20.0]), 'score': 0.9, **k}


def test_waypoints_adaptive_views_come_from_teach_views():
    io, _ = _io({})
    ad = io.adaptive_cfg()
    assert [n for n, _, _ in ad] == ['table_top', 'table_top_left', 'table_top_right']
    assert ad[0][1] == WP['teach_views']['table_top']
    assert [n for n, _ in io.detect_views()] == ['table_top', 'table_top_left', 'table_top_right']


def test_nothing_cut_means_single_view():
    io, _ = _io({'table_top': ([_d('soup_bowl', 500, 100), _d('spoon', 520, 60)], [])})
    out = io.detect_all(['soup_bowl', 'spoon'])
    assert io.visited == ['table_top'] and sorted(d['cls'] for d in out) == ['soup_bowl', 'spoon']


def test_cut_bowl_on_minus_y_side_is_reviewed_from_right_only():
    # table_top: 국그릇 하나 온전, 밥그릇은 −y 끝에 잘림(+ 숟가락에 갈린 조각) → right 에서 온전히 다시 봄
    io, log = _io({
        'table_top': ([_d('soup_bowl', 500, 150)], [_d('rice_bowl', 480, -80, edge=2), _d('rice_bowl', 470, -60, edge=2)]),
        'table_top_right': ([_d('rice_bowl', 478, -105), _d('soup_bowl', 502, 151)], []),
    })
    out = io.detect_all(['rice_bowl', 'soup_bowl'])
    assert io.visited == ['table_top', 'table_top_right']
    assert sorted(d['cls'] for d in out) == ['rice_bowl', 'soup_bowl']          # 국그릇은 두 자세에서 보여도 하나
    rice = next(d for d in out if d['cls'] == 'rice_bowl')
    assert rice['view'] == 'table_top_right' and abs(rice['xyz'][1] + 105) < 1e-6
    soup = next(d for d in out if d['cls'] == 'soup_bowl')
    assert soup['view'] == 'table_top'                                          # 카메라 중심에 더 가까운 쪽을 남김


def test_cut_on_plus_y_goes_left_and_x_edge_is_dropped():
    io, log = _io({
        'table_top': ([], [_d('plate', 470, 260, edge=8), _d('cup', 760, 100, edge=4)]),
        'table_top_left': ([_d('plate', 465, 280)], []),
    })
    out = io.detect_all(['plate', 'cup'])
    assert io.visited[:2] == ['table_top', 'table_top_left']
    assert [v[0] for v in io.visited[2:]] == ['above']                            # 12-02: 자세가 없으면 바로 위에서
    assert [d['cls'] for d in out if not d.get('unresolved')] == ['plate']
    cup = next(d for d in out if d['cls'] == 'cup')                                # 12-02: 거기서도 못 보면 버리지 않고
    assert cup['uncertain'] and cup['unresolved']                                 #   확인 못 한 물체로 남김
    assert any('cup' in m and '없어' in m for m in log.lines)                     # x 쪽 끝: 다시 볼 옆 자세 없음


def test_extra_view_only_fills_cut_objects_no_duplicate_12_01():
    """12-01 실물: 국그릇 안 밥그릇이 table_top 에서 (410, 5), right 에서 (378, 37) 로 40 mm 달라 둘 다 남던 문제.
    right 자세 결과는 잘렸던 물체(−y 끝 국그릇)에만 쓰고, 가운데 그릇들은 table_top 결과 하나."""
    io, log = _io({
        'table_top': ([_d('soup_bowl', 393, 27), _d('rice_bowl', 410, 5)], [_d('soup_bowl', 430, -120, edge=2)]),
        'table_top_right': ([_d('soup_bowl', 379, 31), _d('rice_bowl', 378, 37), _d('soup_bowl', 432, -160)], []),
    })
    out = io.detect_all(['rice_bowl', 'soup_bowl'])
    assert io.visited == ['table_top', 'table_top_right']
    assert sorted((d['cls'], d['view']) for d in out) == [('rice_bowl', 'table_top'), ('soup_bowl', 'table_top'),
                                                         ('soup_bowl', 'table_top_right')]
    assert any('1개만 씀' in m for m in log.lines)


def test_extra_view_adds_object_missing_from_first_view_12_01():
    """12-01 실물: +y 포크가 table_top 에서 깜빡여 잘림으로도 안 나왔는데 left 자세(밥그릇 때문에 감)에서는 보임 → 넣는다.
    table_top 에 있는 물체는 위치가 40 mm 달라도 중복으로 넣지 않는다."""
    io, log = _io({
        'table_top': ([_d('soup_bowl', 480, 179)], [_d('rice_bowl', 471, 176, edge=8)]),
        'table_top_left': ([_d('rice_bowl', 475, 179), _d('soup_bowl', 470, 140), _d('fork', 497, 188)], []),
    })
    out = io.detect_all(['rice_bowl', 'soup_bowl', 'fork'])
    assert sorted(d['cls'] for d in out) == ['fork', 'rice_bowl', 'soup_bowl']
    assert any('빠졌던 fork' in m for m in log.lines)


def test_refind_failure_is_logged():
    io, log = _io({'table_top': ([], [_d('rice_bowl', 480, -80, edge=2)]), 'table_top_right': ([], [])})
    out = io.detect_all(['rice_bowl'])
    assert [(d['cls'], d['uncertain'], d['unresolved']) for d in out] == [('rice_bowl', True, True)]
    assert any('다시 못 찾음' in m for m in log.lines) and any('확인 못 한 물체' in m for m in log.lines)


def test_cut_in_both_views_is_found_from_directly_above_12_02():
    """12-02 실물: 자리 1 숟가락·포크(y −175 ~ −315)가 table_top·right 둘 다 화면 끝에 걸려 정리에서 빠짐
    → 그 물체 바로 위에서 다시 보고 찾으면 넣는다. 이미 있는 물체는 다시 가지 않는다."""
    io, log = _io({
        'table_top': ([_d('soup_bowl', 445, -195)], [_d('spoon', 533, -202, edge=2), _d('fork', 569, -202, edge=2)]),
        'table_top_right': ([_d('soup_bowl', 446, -196)], [_d('spoon', 533, -230, edge=2), _d('fork', 569, -230, edge=2)]),
        'above': ([_d('spoon', 533, -245), _d('fork', 571, -245)], []),
    })
    out = io.detect_all(['soup_bowl', 'spoon', 'fork'])
    aboves = [v for v in io.visited if isinstance(v, tuple)]
    assert len(aboves) == 1                                                       # 포크는 숟가락 볼 때 같이 찾음
    assert sorted(d['cls'] for d in out) == ['fork', 'soup_bowl', 'spoon']
    assert next(d for d in out if d['cls'] == 'spoon')['view'] == 'above'


def test_detect_here_parses_alle_and_falls_back_for_old_container():
    class S(RobotIO):
        pass
    io = S.__new__(S)
    io.layout, io.table_z, io.T_g2c, io.wp = LAYOUT, LAYOUT['table_z_mm'], T, {}
    io.flag = lambda n: False
    log = _Log()
    io.get_logger = lambda: log
    io.posx = lambda: [366.79, 79.19, 447.25, 100.53, 179.18, -78.71]
    calls = []
    inner = [103.1, -102.2, 533.0, 0.8, 0, -1]

    def call(t):
        calls.append(t.split(':')[0])
        if t.startswith('alle:'):
            return inner + [0.0] + [150.0, -100.0, 533.0, 0.7, 0, -1, 8.0]
        return inner
    io._call_detect = call
    out = io._detect_here(['rice_bowl'], edges=True)
    assert len(out) == 1 and len(io.last_edge_dets) == 1 and io.last_edge_dets[0]['edge'] == 8
    io._call_detect = lambda t: calls.append(t.split(':')[0]) or ([0.0, 0.0, 0.0] if t.startswith('alle:') else inner)
    calls.clear()
    out = io._detect_here(['rice_bowl'], edges=True)
    assert calls == ['alle', 'all'] and len(out) == 1 and io.last_edge_dets == []


def test_dish_rims_outer_nested_bowl_sits_on_surface_12_01():
    """국그릇 안을 밥그릇이 덮으면 국그릇 비전 z 는 안쪽 것(31.6) → 바깥 그릇은 지지면 위로 본다. 안쪽 밥그릇은 측정 그대로."""
    class S(RobotIO):
        pass
    io = S.__new__(S)
    io.layout = LAYOUT
    io.support_z = lambda xy: float(LAYOUT['table_z_mm'])
    dets = [{'cls': 'soup_bowl', 'xyz': np.array([507.2, 11.0, 31.6]), 'stacked': True},
            {'cls': 'rice_bowl', 'xyz': np.array([503.2, 9.6, 17.6]), 'stacked': True}]
    soup, rice = io.dish_rims(dets)
    t = LAYOUT['table_z_mm']
    assert abs(soup['rim_top_z'] - (t + LAYOUT['items']['soup_bowl']['rim']['height_mm'])) < 1e-6
    rr = LAYOUT['items']['rice_bowl']['rim']
    assert abs(rice['floor_z'] - 17.6) < 1e-6 and abs(rice['rim_top_z'] - (17.6 - (rr['height_mm'] - rr['inner_depth_mm']) + rr['height_mm'])) < 1e-6


# ---- 12-01 집기 직전 가까이 다시 보기 (refine_target) ----
def _refine_io(close_dets):
    io, log = _io({})
    io.flag = lambda n: n == 'refine_before_grasp'
    io.holding = None
    io.speed = lambda k: 100.0
    io.on_shelf = lambda xy: False
    io.support_z = lambda xy: -7.8
    io.moves = []
    io.move_approach = lambda pre, tgt, v: io.moves.append(list(tgt))
    io.g = lambda k: 0.0 if k == 'settle_sec' else 'detect'
    io._detect_here = lambda classes, edges=False: [dict(d) for d in close_dets]
    return io, log


def test_refine_view_pose_puts_camera_straight_above_target():
    from assist_arm.common.geometry import get_robot_pose_matrix
    io, _ = _refine_io([])
    cfg = io.refine_cfg()
    pose = io.refine_view_pose([410.0, 5.0], cfg)
    cam = get_robot_pose_matrix(*pose) @ T
    assert np.allclose(cam[:2, 3], [410.0, 5.0], atol=0.5)
    assert abs(cam[2, 3] - (-7.8 + cfg['camera_above_mm'])) < 0.5 and cam[2, 2] < -0.99   # 수직 하향


def test_refine_replaces_target_and_nearby_container():
    """넓게 본 밥그릇 (410, 5) → 가까이 (380, 35). 같은 자리 국그릇도 새 값. 멀리 있는 접시는 그대로."""
    rice, soup, plate = _d('rice_bowl', 410, 5), _d('soup_bowl', 393, 27), _d('plate', 623, 18)
    io, log = _refine_io([_d('rice_bowl', 380, 35), _d('soup_bowl', 385, 30), _d('plate', 600, 20)])
    new, dets = io.refine_target(rice, [soup, rice, plate])
    assert io.moves and np.allclose(new['xyz'][:2], [380, 35])
    assert np.allclose(dets[0]['xyz'][:2], [385, 30]) and dets[1] is new and dets[2] is plate
    assert any('30, 35' in m or '380' in m for m in log.lines)


def test_refine_not_found_keeps_wide_value_and_off_switch_does_nothing():
    rice = _d('rice_bowl', 410, 5)
    io, log = _refine_io([_d('rice_bowl', 560, 5)])              # 150 mm 밖 → 다른 그릇
    new, dets = io.refine_target(rice, [rice])
    assert new is rice and any('못 찾음' in m for m in log.lines)
    io, _ = _refine_io([])
    io.flag = lambda n: False
    new, _ = io.refine_target(rice, [rice])
    assert new is rice and io.moves == []


def test_refine_adds_bowl_missed_in_wide_view_12_01():
    """넓게 볼 때 깜빡여 빠진 국그릇이 가까이 본 화면 가운데에 있으면 넣는다 (그 안 숟가락의 그릇 안 판정용)."""
    spoon = _d('spoon', 450, -170)
    io, log = _refine_io([_d('spoon', 449, -172), _d('soup_bowl', 431, -160), _d('plate', 650, 20)])
    new, dets = io.refine_target(spoon, [spoon])
    assert sorted(d['cls'] for d in dets) == ['soup_bowl', 'spoon']          # 접시는 150 mm 밖이라 안 넣음
    assert any('없던 soup_bowl' in m for m in log.lines)


def test_nested_bowls_never_refound_stay_as_uncertain_and_block_clear_12_02():
    """12-02 실물: 자리 2 국그릇 안 밥그릇이 table_top 에서 잘리고, left·바로 위에서는 인식 서비스가 '겹침 애매'로 버려
    끝내 못 봄 → 예전에는 목록에서 빠져 '다 치웠어요'. 이제 둘 다 애매한 물체로 남아 플래너가 집지 않고 멈춘다."""
    from assist_arm.execution.table_planner import BLOCKED, TablePlanner
    io, log = _io({
        'table_top': ([], [_d('soup_bowl', 347, 175, edge=8), _d('rice_bowl', 340, 185, edge=8)]),
        'table_top_left': ([], []),
        'above': ([], []),
    })
    out = io.detect_all(['rice_bowl', 'soup_bowl'])
    assert sorted(d['cls'] for d in out) == ['rice_bowl', 'soup_bowl'] and all(d['uncertain'] for d in out)
    planner = TablePlanner(LAYOUT, workspace=LAYOUT['planner_workspace'])
    res = planner.next_action(out, {}, {2: {'xy': [400.0, 265.0], 'state': 'DONE'}}, mode='clear', use_policy=False)
    assert res.status == BLOCKED and 'uncertain' in res.reason


def test_outer_bowl_with_rice_inside_is_not_marked_stacked_12_02():
    """12-02 실물: 밥그릇이 든 국그릇도 '포갬'으로 보아 고리 깊이 z 로 받침·테두리 평면을 올렸다. 위일 수 있는 건 작은 쪽뿐."""
    class S(RobotIO):
        pass
    io = S.__new__(S)
    io.layout, io.table_z, io.T_g2c, io.wp = LAYOUT, LAYOUT['table_z_mm'], T, {}
    io.flag = lambda n: False
    io.get_logger = lambda: _Log()
    io.posx = lambda: [366.79, 79.19, 447.25, 100.53, 179.18, -78.71]
    cam = [103.1, -102.2, 533.0]
    io._call_detect = lambda t: [*cam, 0.9, 0, -1, 0.0, *cam[:2], 520.0, 0.9, 1, -1, 0.0]
    out = io._detect_here(['soup_bowl', 'rice_bowl'], edges=True)
    st = {d['cls']: d['stacked'] for d in out}
    assert st == {'soup_bowl': False, 'rice_bowl': True}


def test_scan_scene_skips_unresolved_cut_object_12_03():
    """12-03 실물: 끝내 다시 못 본 잘린 포크(fill 없음)를 스냅샷에 넣다가 KeyError 로 rl_table_test 가 죽음."""
    import json
    from types import SimpleNamespace
    from assist_arm.execution.skills import scan_scene
    pubs = {}
    tm = SimpleNamespace(
        layout=LAYOUT, wp={}, dr=object(), observe_table=lambda: None,
        detect_all=lambda classes: [{'cls': 'rice_bowl', 'xyz': np.array([500.0, 0.0, 10.0]), 'score': 0.9, 'fill': 0.0},
                                    {'cls': 'fork', 'xyz': np.array([105.0, 161.0, 0.0]), 'score': 0.5, 'edge': 4,
                                     'uncertain': True, 'unresolved': True}],
        call=lambda *a, **k: None, spill_scan_cli=None, g=lambda k: 0.1, posx=lambda: [0.0] * 6,
        scene_pub=SimpleNamespace(publish=lambda m: pubs.__setitem__('scene', m.data)),
        snapshot_pub=SimpleNamespace(publish=lambda m: pubs.__setitem__('snap', m.data)),
        get_logger=lambda: _Log())
    scan_scene(tm, {})
    assert [o['cls'] for o in json.loads(pubs['snap'])['objects']] == ['rice_bowl']
