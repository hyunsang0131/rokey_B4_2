"""실행기(executor) 단위 시험 — 가짜 task_manager 로 관찰→결정→실행→DB 기록 흐름 확인.

robot_io 가 geometry_msgs·od_msg 를 import 하므로 ROS 환경을 불러온 터미널에서 실행:
  source ~/rokey_B4_2/install/setup.bash && cd src/cobot2/assist_arm && python3 -m pytest test/ -q
"""
import os
import sys
from types import SimpleNamespace
from copy import deepcopy
from itertools import count

import pytest
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from assist_arm.common.datadb import DataDB  # noqa: E402
from assist_arm.execution.executor import Executor, run_plan  # noqa: E402
from assist_arm.execution.robot_io import RobotIO, SafetyAbort, ServiceGripper, TaskFailed  # noqa: E402
from assist_arm.execution.skills import TASKS  # noqa: E402
from assist_arm.execution.table_planner import TablePlanner, seat_slots  # noqa: E402

CFG = os.path.join(os.path.dirname(__file__), '..', 'config')
LAYOUT = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), 'fixtures', 'legacy_table_layout.yaml')))
WP = yaml.safe_load(open(os.path.join(CFG, 'waypoints.yaml')))
SEAT1 = [600.0, -150.0]


class FakeTM:
    """executor 가 쓰는 task_manager 기능만 흉내 (로봇·ROS 없음)"""
    contained_grasp_allowed = True
    unmeasured_stack_grasp_allowed = True

    def __init__(self, db, dets, fail_pick=0, abort_at=None):
        self.db, self.layout = db, LAYOUT
        self.planner = TablePlanner(LAYOUT, workspace=LAYOUT['planner_workspace'])
        self.dets = dets
        self.dry_removed, self.holding, self.at_observe = set(), None, False
        self.dry_relocations = {}
        self.dry_placed = {}
        self.fail_pick, self.abort_at = fail_pick, abort_at
        self.said, self.moves = [], []
        self.params = {'seats_file': '/nonexistent/seats.yaml', 'poke_radius_mm': 120.0}

    def g(self, n):
        return self.params[n]

    def check(self):
        if self.abort_at is not None and len(self.moves) >= self.abort_at:
            raise SafetyAbort()

    def observe_table(self):
        self.at_observe = True

    def detect_all(self, classes):
        assert self.at_observe
        return [dict(d, xyz=self.dry_relocations.get(d['id'], d['xyz']))
                for d in self.dets + list(self.dry_placed.values())
                if d['cls'] in classes and d['id'] not in self.dry_removed]

    def pick(self, item, xyz, z_offset=0.0):
        self.check()
        if self.fail_pick:
            self.fail_pick -= 1
            raise TaskFailed('그리퍼 폭 이상')
        self.moves.append(('pick', item, z_offset))
        self.holding = item

    def place(self, item, xy, slow=False, z_offset=0.0):
        self.check()
        self.moves.append(('place', item, tuple(round(v) for v in xy), z_offset))
        self.holding = None

    def recover_holding(self):
        return RobotIO.recover_holding(self)

    def say(self, t):
        self.said.append(t)

    def state_note(self, s, extra=''):
        pass


def det(i, cls, xy):
    return {'id': i, 'cls': cls, 'xyz': [xy[0], xy[1], 30.0], 'score': 0.9, 'fill': 0.0}


@pytest.fixture
def db(tmp_path):
    return DataDB(str(tmp_path / 'x.db'), quiet=True)


def test_clear_stacks_by_type_and_logs(db):
    rice = seat_slots(LAYOUT, SEAT1)
    rice_xy = next(xy for it, xy in rice if it == 'rice_bowl')
    tm = FakeTM(db, [det(1, 'bowl', rice_xy), det(2, 'rice_bowl', [550, 100]), det(3, 'spoon', [520, 200])])
    status = run_plan(tm, 'clear', seats={1: {'xy': SEAT1, 'state': 'DONE'}})
    assert status == 'DONE'
    inv = db.inventory()
    assert inv['stack_B'] == ['rice_bowl', 'rice_bowl']          # bowl 은 자리 템플릿으로 밥그릇 판정
    assert inv['holder_spoon'] == ['spoon']
    places = [m for m in tm.moves if m[0] == 'place' and m[1] == 'rice_bowl']
    assert places[0][3] == -3.0 and places[1][3] == 12.0          # 선반(-3 mm), 두 번째는 한 개 높이만큼 위
    e = db.query('SELECT * FROM episodes')[0]
    assert e['status'] == 'DONE' and e['success'] == 1 and e['n_actions'] == 3     # 옮긴 물체 3개
    assert len(db.query('SELECT 1 FROM task_log')) == 6                            # pick·place 3쌍
    assert tm.said[-1] == '다 치웠어요'


def test_pick_failures_stop_with_blocked(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])], fail_pick=5)
    assert run_plan(tm, 'clear', seats={}) == 'BLOCKED'
    rows = db.query('SELECT success, error_code FROM task_log')
    assert len(rows) == 3 and all(r['success'] == 0 for r in rows)
    assert db.query('SELECT status FROM episodes')[0]['status'] == 'BLOCKED'


def test_one_failure_then_success(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])], fail_pick=1)
    assert run_plan(tm, 'clear', seats={}) == 'DONE'
    assert db.inventory('stack_B') == ['rice_bowl']


def test_clear_dish_only_pointed_object(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0]), det(2, 'soup_bowl', [600, 200])])
    assert run_plan(tm, 'clear', seats={}, target_xy=[600, 210], max_actions=1) == 'DONE'
    assert db.inventory() == {'stack_A': ['soup_bowl']}


def test_clear_dish_nothing_near_point(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])])
    assert run_plan(tm, 'clear', seats={}, target_xy=[300, 400], max_actions=1) == 'BLOCKED'
    assert '가리킨 곳' in tm.said[-1]


def test_set_table_uses_inventory(db):
    for loc, items in LAYOUT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = FakeTM(db, [])
    seats = {1: {'xy': SEAT1, 'state': 'EMPTY'}}
    assert run_plan(tm, 'set_table', seats=seats) == 'DONE'
    need = [it for it, _ in seat_slots(LAYOUT, SEAT1) if it in tm.planner.storable()] + ['plate']   # + 가운데 접시
    picked = [m[1] for m in tm.moves if m[0] == 'pick']
    assert sorted(picked) == sorted(need)
    rice_pick = next(m for m in tm.moves if m[0] == 'pick' and m[1] == 'rice_bowl')
    assert rice_pick[2] == 12.0                                   # 선반(-3) 위 2개 쌓인 더미의 맨 위
    assert len(db.inventory('stack_B')) == 1


def test_safety_abort_marks_episode(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])], abort_at=1)
    with pytest.raises(SafetyAbort):
        run_plan(tm, 'clear', seats={})
    assert db.query('SELECT status FROM episodes')[0]['status'] == 'ABORTED'


def test_move_dish_to_point_selects_nearest_and_ignores_policy(db):
    tm = FakeTM(db, [det(1, 'plate', [550, 0]), det(2, 'rice_bowl', [620, 0])])

    def unexpected_policy(*args):
        pytest.fail('move_dish에서 RL 정책을 호출함')

    tm.planner.policy = unexpected_policy
    TASKS['move_dish'](tm, {'point': [615, 0, 0], 'to_point': [600, 250, 100]})
    assert tm.moves == [('pick', 'rice_bowl', 0.0), ('place', 'rice_bowl', (600, 250), 0.0)]
    assert tm.detect_all(['rice_bowl'])[0]['xyz'] == [600, 250, 30]
    assert db.inventory() == {}
    assert db.query('SELECT mode, planner, status, n_actions FROM episodes') == [
        {'mode': 'move_dish', 'planner': 'rule', 'status': 'DONE', 'n_actions': 1}]
    assert db.query('SELECT skill, success FROM task_log ORDER BY id') == [
        {'skill': 'pick', 'success': 1}, {'skill': 'place', 'success': 1}]


def test_move_dish_to_saved_seat_classifies_bowl(db, tmp_path):
    seat2 = [650, 150]
    rice1 = dict(seat_slots(LAYOUT, SEAT1))['rice_bowl']
    rice2 = dict(seat_slots(LAYOUT, seat2))['rice_bowl']
    tm = FakeTM(db, [det(1, 'bowl', rice1)])
    seats_file = tmp_path / 'seats.yaml'
    seats_file.write_text(yaml.safe_dump({'seats': [SEAT1, seat2]}))
    tm.params['seats_file'] = str(seats_file)
    TASKS['move_dish'](tm, {'point': [float(rice1[0]), float(rice1[1]), 0], 'to': 'seat2'})
    assert tm.moves[-1] == ('place', 'rice_bowl', tuple(round(v) for v in rice2), 0.0)
    assert db.query("SELECT dst FROM task_log WHERE skill='place'") == [{'dst': 'seat2:rice_bowl'}]


def test_move_dish_to_shelf_uses_stack_height_and_inventory(db):
    db.inventory_push('stack_B', 'rice_bowl')
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])])
    TASKS['move_dish'](tm, {'point': [550, 0, 0], 'to': 'shelf'})
    assert tm.moves[-1] == ('place', 'rice_bowl', (450, -400), 12.0)
    assert tm.detect_all(['rice_bowl']) == []
    assert db.inventory('stack_B') == ['rice_bowl', 'rice_bowl']
    assert db.query("SELECT skill, dst, dst_top_type FROM task_log WHERE dst<>''") == [
        {'skill': 'place_stack', 'dst': 'stack_B', 'dst_top_type': 'rice_bowl'}]


@pytest.mark.parametrize(('dest', 'message'), [
    ({'to_point': [600, 200, 0]}, '다른 물체'),
    ({'to_point': [900, 0, 0]}, '목적지에 손이 닿지'),
    ({'to': 'seat2'}, '저장된 자리'),
    ({'to_point': [600, 0, float('nan')]}, '좌표가 필요'),
    ({'to': 'shelf', 'to_point': [600, 200, 0]}, '하나를 지정'),
    ({'to': 'shelf'}, '다른 물체'),
])
def test_move_dish_rejects_before_pick(db, dest, message):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0]), det(2, 'cup', [600, 200]),
                     det(3, 'fork', [450, -400])])
    with pytest.raises(TaskFailed, match=message) as failure:
        TASKS['move_dish'](tm, {'point': [550, 0, 0], **dest})
    assert tm.moves == []
    assert db.inventory() == {}
    assert db.query('SELECT status, reason, n_actions FROM episodes') == [
        {'status': 'BLOCKED', 'reason': str(failure.value), 'n_actions': 0}]


@pytest.mark.parametrize(('xy', 'point', 'message'), [
    ([550, 0], [350, 0, 0], '근처에 그릇이 없어요'),
    ([850, 0], [850, 0, 0], '그릇이 손이 닿지'),
])
def test_move_dish_rejects_missing_or_unreachable_source(db, xy, point, message):
    tm = FakeTM(db, [det(1, 'rice_bowl', xy)])
    with pytest.raises(TaskFailed, match=message):
        TASKS['move_dish'](tm, {'point': point, 'to_point': [600, 250, 0]})
    assert tm.moves == []


def test_move_dish_failed_pick_logs_failure_without_placing(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])], fail_pick=1)
    with pytest.raises(TaskFailed, match='그리퍼 폭'):
        TASKS['move_dish'](tm, {'point': [550, 0, 0], 'to': 'shelf'})
    assert tm.moves == [] and db.inventory() == {}
    assert db.query('SELECT status FROM episodes') == [{'status': 'BLOCKED'}]
    assert db.query('SELECT skill, success FROM task_log') == [{'skill': 'pick', 'success': 0}]


@pytest.mark.parametrize(('mode', 'connected', 'dry_fake', 'expected'), [
    ('auto', False, True, True),
    ('auto', False, False, False),
    ('auto', True, True, False),
    ('always', True, False, True),
    ('never', False, True, False),
])
def test_robot_io_fake_detection_mode(mode, connected, dry_fake, expected):
    io = RobotIO()
    io.dr = object() if connected else None
    io.g = {'fake_detections': mode, 'dry_fake_detections': dry_fake}.__getitem__
    assert io.use_fake_detections() == expected


def test_robot_io_always_fake_missing_object_fails_before_service_call():
    io = RobotIO()
    io.g = {'fake_detections': 'always'}.__getitem__
    io.wp = {'dry_detections': []}
    io.dry_placed = {}
    with pytest.raises(TaskFailed, match='가짜 검출에 없음'):
        io.detect_one('plate')


def test_service_gripper_uses_blocking_commands_and_reports_failure():
    requests = []
    tm = SimpleNamespace(create_client=lambda _, name: name,
                         get_logger=lambda: SimpleNamespace(info=lambda _: None))

    def call(client, request, timeout):
        assert client == '/onrobot/sendCommand' and timeout > 0
        requests.append(request.command)
        return SimpleNamespace(success=True)

    tm.call = call
    gripper = ServiceGripper(tm)
    gripper.open_gripper()
    gripper.close_gripper()
    gripper.move_gripper(600)
    assert requests == ['o', 'c', '600'] and not gripper.get_status()[0]
    tm.call = lambda *args, **kwargs: SimpleNamespace(success=False, message='거절됨')
    with pytest.raises(TaskFailed, match='거절됨'):
        gripper.open_gripper()


def test_robot_io_rejected_motion_does_not_wait_or_complete():
    io = RobotIO()
    io.layout = LAYOUT
    io.dr = SimpleNamespace(DR_BASE=0, DR_TOOL=1, DR_MV_MOD_REL=1, amovel=lambda *args, **kwargs: -1)
    io.check = io.wait_unpaused = lambda: None
    io.publish_work_point = lambda _: None
    with pytest.raises(TaskFailed, match='직선 이동 명령 실패'):
        io.movel([400, 0, 100, 0, 180, 0], 100.0)


@pytest.fixture
def motion_io(monkeypatch):
    ticks = count(step=0.05)
    monkeypatch.setattr('assist_arm.execution.robot_io.time.monotonic', lambda: next(ticks))
    monkeypatch.setattr('assist_arm.execution.robot_io.time.sleep', lambda _: None)
    io = RobotIO()
    io.layout = LAYOUT
    io.pause_flag = io.stop_flag = io.cancel_flag = False
    io.publish_work_point = lambda _: None
    io.get_logger = lambda: SimpleNamespace(info=lambda _: None, warn=lambda _: None)
    io.g = {'motion_position_tolerance_mm': 3.0, 'motion_orientation_tolerance_deg': 2.0,
            'motion_joint_tolerance_deg': 2.0, 'joint_vel_dps': 60.0,
            'approach_joint_vel_dps': 30.0, 'dry_move_sec': 0.0}.__getitem__
    io.dr = SimpleNamespace(DR_STATE_IDLE=0, DR_BASE=0, DR_TOOL=1, DR_MV_MOD_REL=1,
                            amovel=lambda *args, **kwargs: 0, amovej=lambda *args, **kwargs: 0,
                            check_motion=lambda: 0)
    return io


@pytest.mark.parametrize('position,angle,reached', [(0, 0, True), (3, 2, True),
                                                    (3.01, 0, False), (0, 2.01, False)])
def test_movel_verifies_position_and_equivalent_zyz_orientation(motion_io, position, angle, reached):
    motion_io.dr.get_current_posx = lambda ref: ([400 + position, 0, 100, 180, angle, 180], 0)
    target = [400, 0, 100, 0, 0, 0]
    if reached:
        motion_io.movel(target, 100.0)
    else:
        with pytest.raises(TaskFailed, match='목표 자세 미도달'):
            motion_io.movel(target, 100.0)


@pytest.mark.parametrize('bad_target_joint', [None, [0, 0, 90, 0, 14.9, 0], [0, 0, 151, 0, 80, 0]])
def test_approach_validates_both_poses_before_vertical_lift(motion_io, bad_target_joint):
    io = motion_io
    pre = [500, 20, 220, 0, 180, 0]
    target = [500, 20, 100, 0, 180, 0]
    start = [420, -55, 120, 15, 165, 0]      # 이동 높이(식탁 64.2+100) 아래 → 이동 높이까지만 상승
    events = []
    io.dr.get_current_posx = lambda ref: (start, 2)
    io.dr.get_current_posj = lambda: [0, 0, 90, 0, 80, 0]
    io.dr.get_current_solution_space = lambda: 2

    def ikin(pose, sol, ref):
        events.append(('ikin', pose, sol, ref))
        return bad_target_joint if pose == target and bad_target_joint else [0, 0, 90, 0, 15, 0]

    def amovejx(pose, **kwargs):
        events.append(('movejx', pose, kwargs))
        io.dr.get_current_posx = lambda ref: (pose, 2)
        return 0

    io.dr.ikin = ikin
    io.dr.fkin = lambda joints, ref: events[-1][1]
    io.dr.amovejx = amovejx
    io.movel = lambda pose, vel: events.append(('movel', pose, vel))
    if bad_target_joint:
        with pytest.raises(TaskFailed, match='자세 불가: 조작점'):
            io.move_approach(pre, target, 100.0)
        assert events == [('ikin', pre, 2, 0), ('ikin', target, 2, 0)]
    else:
        io.move_approach(pre, target, 100.0)
        lift = [420, -55, 164.2, 15, 165, 0]
        assert events == [('ikin', pre, 2, 0), ('ikin', target, 2, 0), ('ikin', lift, 2, 0),
                          ('movel', lift, 100.0),
                          ('movejx', pre, {'sol': 2, 'ref': 0, 'vel': 30.0, 'acc': 30.0})]


def test_approach_rejects_an_ik_boundary_projection_before_motion(motion_io):
    io = motion_io
    io.dr.get_current_posx = lambda ref: ([300, 0, 390, 0, 170, 0], 2)
    io.dr.get_current_solution_space = lambda: 2
    io.dr.ikin = lambda pose, sol, ref: [-23.279, 63.757, 0, 0, 116.243, -23.279]
    io.dr.fkin = lambda joints, ref: [644.296, -270.395, 184.455, 0, 180, 0]
    io.dr.amovejx = lambda *args, **kwargs: pytest.fail('unreachable pose moved')
    with pytest.raises(TaskFailed, match='자세 불가: 접근점 IK 해가 목표와 불일치'):
        io.move_approach([655, -275, 190.2, 0, 180, 0], [655, -275, 70.2, 0, 180, 0], 100.0)


def test_dry_approach_logs_ik_skip_and_tracks_feedback(motion_io):
    io = motion_io
    io.dr = None
    io.wp = {}
    logs = []
    io.get_logger = lambda: SimpleNamespace(info=logs.append)
    pre = [500, 20, 220, 0, 180, 0]
    io.move_approach(pre, [500, 20, 100, 0, 180, 0], 100.0)
    assert io._dry_motion_pose.tolist() == pre
    assert any('IK 검사 생략' in line for line in logs)


def test_movel_tool_relative_uses_start_pose_and_waits_for_feedback(motion_io):
    start = [400, 0, 100, 0, 180, 0]
    # 마지막 자세는 [0, 180, 0]과 같은 ZYZ 표기로 제공한다.
    poses = iter([start, start, [395, 0, 90, 180, 180, 180]])
    refs = []

    def actual(ref):
        refs.append(ref)
        return next(poses), 0

    motion_io.dr.get_current_posx = actual
    motion_io.movel([5, 0, 10, 0, 0, 0], 100.0, ref=1, mod=1)
    assert refs == [0, 0, 0]


@pytest.mark.parametrize('detected', [False, True])
def test_pick_converts_surface_or_detected_tip_z_to_tcp(motion_io, detected):
    io = motion_io
    io.layout = deepcopy(LAYOUT)
    io.layout['items']['spoon']['use_table_z'] = not detected
    io.table_z = LAYOUT['table_z_mm']
    io.speed = lambda _: 100.0
    io.grip = lambda *args, **kwargs: None
    commands = []
    io.movel = lambda pos, vel: commands.append(pos)
    io.move_approach = lambda pre, target, vel: commands.append(pre)
    io.pick('spoon', [450, 0, 5])
    assert commands[1][2] == pytest.approx(77.0 if detected else 70.2)
    assert commands[0][2] == pytest.approx(commands[1][2] + 120.0)


@pytest.mark.parametrize('dry', [False, True])
def test_tip_guard_uses_support_surface_before_motion(motion_io, dry):
    io = motion_io
    commands = []
    if dry:
        io.dr = None
    else:
        io.dr.amovel = lambda target, **kwargs: commands.append(target) or 0
        io.dr.get_current_posx = lambda ref: (commands[-1], 0)
    io.movel([300, -400, 63.0, 0, 180, 0], 100)
    with pytest.raises(TaskFailed, match='손끝 높이 하한.*table'):
        io.movel([300, -245, 63.0, 0, 180, 0], 100)
    with pytest.raises(TaskFailed, match='손끝 높이 하한.*shelf'):
        io.movel([300, -400, 62.99, 0, 180, 0], 100)
    assert len(commands) == (0 if dry else 1)


def test_low_pick_does_not_open_gripper(motion_io):
    io = motion_io
    io.layout = deepcopy(LAYOUT)
    io.layout['items']['spoon']['use_table_z'] = False
    io.table_z = LAYOUT['table_z_mm']
    io.speed = lambda _: 100.0
    commands = []
    io.grip = lambda *args, **kwargs: commands.append('grip')
    io.dr.amovel = lambda *args, **kwargs: commands.append('move')
    with pytest.raises(TaskFailed, match='손끝 높이 하한'):
        io.pick('spoon', [400, 0, -20])
    assert commands == []


def test_relative_tip_guard_uses_the_last_dry_pose(motion_io):
    io = motion_io
    io.dr = None
    io.movel([400, 0, 75, 0, 180, 0], 100)
    with pytest.raises(TaskFailed, match='손끝 높이 하한'):
        io.movel([0, 0, 10, 0, 0, 0], 100, ref=1, mod='rel')


@pytest.mark.parametrize('error,reached', [(0, True), (2, True), (2.01, False), (180, False)])
def test_movej_verifies_each_joint(motion_io, error, reached):
    motion_io.dr.get_current_posj = lambda: [0, 10, 0, 0, 0, error]
    if reached:
        motion_io.movej([0, 10, 0, 0, 0, 0])
    else:
        with pytest.raises(TaskFailed, match='목표 자세 미도달'):
            motion_io.movej([0, 10, 0, 0, 0, 0])


def test_movej_invalid_feedback_is_a_task_failure(motion_io):
    motion_io.dr.get_current_posj = lambda: -1
    with pytest.raises(TaskFailed, match='현재 자세 응답이 유효하지 않음'):
        motion_io.movej([0] * 6)


@pytest.mark.parametrize('rejected_move', [1, 2, 3, 4, 5, 6])
def test_idle_without_reaching_fails_executor_step(db, motion_io, rejected_move):
    tm = FakeTM(db, [det(1, 'spoon', [520, 200])])
    io = motion_io
    io.layout, io.table_z, io.holding = tm.layout, 0.0, None
    io.speed = lambda _: 100.0
    actual = [520, 200, 250, 0, 180, 0]
    targets, gripper = [], []

    def command(target, **kwargs):
        nonlocal actual
        targets.append(target)
        if len(targets) != rejected_move:
            actual = target
        return 0

    io.dr.amovel = io.dr.amovejx = command
    io.dr.get_current_solution_space = lambda: 2
    ik_pose = []

    def ikin(pose, solution, ref):
        ik_pose[:] = pose
        return [0, 0, 90, 0, 80, 0]

    io.dr.ikin = ikin
    io.dr.fkin = lambda joints, ref: ik_pose
    io.dr.get_current_posj = lambda: [0, 0, 90, 0, 80, 0]
    io.dr.get_current_posx = lambda ref: (actual, 0)
    io.gripper = SimpleNamespace(open_gripper=lambda: gripper.append('open'),
                                 close_gripper=lambda: gripper.append('close'),
                                 move_gripper=lambda _: gripper.append('width'),
                                 get_status=lambda: (False,))

    def use_robot(method):
        def call(*args, **kwargs):
            try:
                return method(*args, **kwargs)
            finally:
                tm.holding = io.holding
        return call

    tm.pick, tm.place = use_robot(io.pick), use_robot(io.place)
    ep = db.start_episode('clear')
    executor = Executor(tm, 'clear', ep, max_fail=1)
    assert executor.run({}) == 'BLOCKED'
    assert db.query('SELECT status FROM episodes') == [{'status': 'BLOCKED'}]
    failed = db.query('SELECT skill, success, error_code FROM task_log ORDER BY id')[-1]
    assert failed['success'] == 0
    assert failed['skill'] == ('pick' if rejected_move <= 3 else 'place_holder')
    if rejected_move in (3, 4, 5):
        assert tm.holding == 'spoon' and 'open' not in gripper
        assert db.inventory() == {}
        assert tm.recover_holding()
        assert db.inventory('temp_1') == ['spoon'] and gripper[-1] == 'open'
    elif rejected_move == 6:
        assert failed['error_code'] == 'RELEASED_TASK_FAILED'
        assert tm.holding is None and db.inventory('holder_spoon') == ['spoon']


@pytest.mark.parametrize('tcp', ['GripperDA_v1', 'wrong_tcp'])
def test_robot_io_initializes_dsr_library_globals(monkeypatch, tcp):
    init_module, driver_module, dsr_node = SimpleNamespace(), SimpleNamespace(get_tcp=lambda: tcp), object()
    monkeypatch.setitem(sys.modules, 'DR_init', init_module)
    monkeypatch.setitem(sys.modules, 'DSR_ROBOT2', driver_module)
    monkeypatch.setattr('rclpy.create_node', lambda name, namespace: dsr_node)
    io = RobotIO()
    io.layout = LAYOUT
    io.create_publisher = lambda *args: None
    io.g = {'dry_run': False, 'gripper_backend': 'none',
            'robot_id': 'dsr01', 'robot_model': 'm0609'}.__getitem__
    if tcp == LAYOUT['tcp_name']:
        io.connect_robot()
        assert io.dr is driver_module
    else:
        with pytest.raises(TaskFailed, match='TCP 불일치'):
            io.connect_robot()
        assert io.dr is None
    assert vars(init_module) == {'__dsr__id': 'dsr01', '__dsr__model': 'm0609', '__dsr__node': dsr_node}
    assert io.gripper is None


def test_mixed_stack_relocation_then_setting_preserves_inventory(db):
    tm = FakeTM(db, [])
    tm.layout = deepcopy(LAYOUT)
    tm.layout['seat_layout'] = [{'item': 'soup_bowl'}]
    tm.layout['center_layout'] = []          # 가운데 접시 없이 자리 식기만 시험
    tm.layout['storage']['stack_height_mm']['rice_bowl'] = 22.0
    tm.planner = TablePlanner(tm.layout, LAYOUT['planner_workspace'])
    db.inventory_set('stack_A', ['soup_bowl', 'rice_bowl'])
    seats = {1: {'xy': SEAT1}}
    ex = Executor(tm, 'set_table', db.start_episode('set_table'))
    action = tm.planner.next_action([], db.inventory(), seats=seats, mode='set_table').action
    assert action.item == 'rice_bowl' and action.kind == 'relocate'
    ex.execute(action)
    assert ex.history.placed == set()
    assert db.inventory() == {'stack_A': ['soup_bowl'], 'stack_B': ['rice_bowl']}
    assert tm.moves[0] == ('pick', 'rice_bowl', 12.0)  # 아래 국그릇 높이 15 - 선반 3
    assert ex.run(seats) == 'DONE'
    assert ex.history.placed == {(1, 'soup_bowl')}
    assert db.inventory() == {'stack_B': ['rice_bowl']}


def test_mixed_stack_relocates_to_temp_and_uses_it_later(db):
    tm = FakeTM(db, [])
    tm.layout = deepcopy(LAYOUT)
    tm.layout['seat_layout'] = [{'item': 'soup_bowl'}]
    tm.layout['center_layout'] = []          # 가운데 접시 없이 자리 식기만 시험
    tm.planner = TablePlanner(tm.layout, LAYOUT['planner_workspace'])
    db.inventory_set('stack_A', ['soup_bowl', 'cup', 'cup'])
    assert run_plan(tm, 'set_table', seats={1: {'xy': SEAT1}}) == 'DONE'
    assert db.inventory() == {'temp_1': ['cup'], 'temp_3': ['cup']}
    assert db.query('SELECT n_actions FROM episodes')[0]['n_actions'] == 3
    db.inventory_set('temp_2', ['soup_bowl'])
    tm.dry_placed.clear()                                # 사람이 식탁을 비운 뒤 다시 세팅
    assert run_plan(tm, 'set_table', seats={1: {'xy': SEAT1}}) == 'DONE'
    assert not db.inventory('temp_2')


def test_setting_then_clearing_fake_scene_conserves_stock(db):
    tm = FakeTM(db, [])
    initial = LAYOUT['initial_inventory']
    for name, items in initial.items():
        db.inventory_set(name, items)
    for _ in range(3):
        assert run_plan(tm, 'set_table', seats={1: {'xy': SEAT1}}) == 'DONE'
        assert run_plan(tm, 'clear', seats={1: {'xy': SEAT1}}) == 'DONE'
        assert db.inventory() == initial


def test_failed_relocation_recovers_into_empty_temp(db, monkeypatch):
    tm = FakeTM(db, [])
    tm.layout = deepcopy(LAYOUT)
    tm.layout['seat_layout'] = [{'item': 'soup_bowl'}]
    tm.layout['center_layout'] = []          # 가운데 접시 없이 자리 식기만 시험
    tm.planner = TablePlanner(tm.layout, LAYOUT['planner_workspace'])
    db.inventory_set('stack_A', ['soup_bowl', 'rice_bowl'])
    db.inventory_set('temp_1', ['cup'])
    original = tm.place
    attempts = []

    def place(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise TaskFailed('놓기 실패')
        return original(*args, **kwargs)

    monkeypatch.setattr(tm, 'place', place)
    assert run_plan(tm, 'set_table', seats={1: {'xy': SEAT1}}) == 'DONE'
    assert db.inventory() == {'temp_1': ['cup'], 'temp_2': ['rice_bowl']}
    assert db.query('SELECT COUNT(*) AS n FROM task_log WHERE success=0')[0]['n'] == 1


@pytest.mark.parametrize('released', [False, True])
def test_recovery_failure_preserves_holding_or_released_inventory(db, released):
    tm = FakeTM(db, [])
    tm.holding = 'spoon'

    def place(*args, **kwargs):
        if released:
            tm.holding = None
        raise TaskFailed('목표 자세 미도달')

    tm.place = place
    with pytest.raises(TaskFailed, match='목표 자세 미도달'):
        tm.recover_holding()
    if released:
        assert tm.holding is None and db.inventory('temp_1') == ['spoon']
    else:
        assert tm.holding == 'spoon' and db.inventory() == {}
        assert tm.said[-1] == '임시 자리에 내려놓지 못했어요. 들고 있는 식기를 확인해 주세요'


class AbortAfterGripTM(FakeTM):
    """쥔 뒤 들어올리는 중 정지"""

    def pick(self, item, xyz, z_offset=0.0):
        self.moves.append(('pick', item, z_offset))
        self.holding = item
        raise SafetyAbort()


class AbortAfterReleaseTM(FakeTM):
    """놓은 뒤 물러나는 중 정지"""

    def place(self, item, xy, slow=False, z_offset=0.0):
        self.moves.append(('place', item, tuple(round(v) for v in xy), z_offset))
        self.holding = None
        raise SafetyAbort()


def test_abort_after_grip_from_storage_keeps_inventory_single(db):
    db.inventory_set('stack_B', ['rice_bowl'])
    tm = AbortAfterGripTM(db, [])
    with pytest.raises(SafetyAbort):
        run_plan(tm, 'set_table', seats={1: {'xy': SEAT1, 'state': 'EMPTY'}})
    assert db.inventory('stack_B') == [] and tm.holding == 'rice_bowl'
    assert RobotIO.recover_holding(tm)
    counts = [it for inv in db.inventory().values() for it in inv]
    assert counts == ['rice_bowl']                       # 원래 더미와 임시 자리에 중복 기록되지 않음
    row = db.query("SELECT success, error_code FROM task_log WHERE skill='pick'")[0]
    assert row == {'success': 0, 'error_code': 'ABORTED'}


def test_abort_after_grip_on_table_removes_fake_detection(db):
    tm = AbortAfterGripTM(db, [det(1, 'rice_bowl', [550, 0])])
    with pytest.raises(SafetyAbort):
        run_plan(tm, 'clear', seats={})
    assert 1 in tm.dry_removed and tm.holding == 'rice_bowl'


def test_abort_after_release_records_placed_dish(db):
    tm = AbortAfterReleaseTM(db, [det(1, 'rice_bowl', [550, 0])])
    with pytest.raises(SafetyAbort):
        run_plan(tm, 'clear', seats={})
    assert db.inventory('stack_B') == ['rice_bowl'] and tm.holding is None
    row = db.query("SELECT success, error_code FROM task_log WHERE skill='place_stack'")[0]
    assert row == {'success': 1, 'error_code': 'RELEASED_ABORTED'}
    assert db.query('SELECT status FROM episodes')[0]['status'] == 'ABORTED'


def test_abort_while_holding_on_place_keeps_holding_for_recovery(db):
    tm = FakeTM(db, [det(1, 'rice_bowl', [550, 0])], abort_at=1)   # 집기 1회 뒤 놓기 전 정지
    with pytest.raises(SafetyAbort):
        run_plan(tm, 'clear', seats={})
    assert tm.holding == 'rice_bowl' and db.inventory('stack_B') == []
    tm.abort_at = None
    assert RobotIO.recover_holding(tm)
    assert db.inventory('temp_1') == ['rice_bowl']


def test_rerun_after_partial_setting_does_not_duplicate(db):
    """BLOCKED 로 일부만 세팅한 뒤 다시 요청해도 이미 놓인 식기는 다시 놓지 않는다 (검토 3번)"""
    tm = FakeTM(db, [])
    db.inventory_set('stack_B', ['rice_bowl'])            # 국그릇·접시·수저·포크 재고 없음 → 밥그릇만 놓고 BLOCKED
    seats = {1: {'xy': SEAT1}}
    assert run_plan(tm, 'set_table', seats=seats) == 'BLOCKED'
    places = [m for m in tm.moves if m[0] == 'place']
    assert [m[1] for m in places] == ['rice_bowl']
    for name, items in {'stack_A': ['soup_bowl'], 'stack_B': ['rice_bowl'], 'stack_C': ['plate'],
                        'holder_spoon': ['spoon'], 'holder_fork': ['fork']}.items():
        db.inventory_set(name, items)
    assert run_plan(tm, 'set_table', seats=seats) == 'DONE'
    placed = [m[1] for m in tm.moves if m[0] == 'place']
    assert placed.count('rice_bowl') == 1 and sorted(placed[1:]) == ['fork', 'plate', 'soup_bowl', 'spoon']
    assert run_plan(tm, 'set_table', seats=seats) == 'DONE'        # 가운데 접시까지 모두 놓였으면 0동작
    assert [m[1] for m in tm.moves if m[0] == 'place'] == placed
    assert db.inventory('stack_B') == ['rice_bowl']       # 두 번째 밥그릇은 꺼내지 않음


def test_setting_blocked_raises_without_second_announcement(db, monkeypatch, tmp_path):
    tm = FakeTM(db, [])
    tm.params.update({'use_planner': True, 'seats_file': str(tmp_path / 'seats.yaml')})
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    with pytest.raises(TaskFailed) as e:
        TASKS['seat_setting'](tm, {'seats': [SEAT1]})
    assert getattr(e.value, 'spoken', False)
    assert tm.said[-1] != '잘 안 됐어요'


def test_move_dish_counts_released_place_on_abort(db):
    tm = AbortAfterReleaseTM(db, [det(1, 'plate', [550, 0])])
    tm.params['seats_file'] = '/nonexistent/seats.yaml'
    with pytest.raises(SafetyAbort):
        TASKS['move_dish'](tm, {'point': [550, 0, 0], 'to_point': [650, 100, 0]})
    e = db.query('SELECT status, n_actions FROM episodes')[0]
    assert e == {'status': 'ABORTED', 'n_actions': 1}


class _BusyGripper:
    """동작 중 상태를 한 번 돌려주는 실물형 그리퍼 흉내"""

    def __init__(self):
        self.busy = True

    def open_gripper(self):
        pass

    def close_gripper(self):
        pass

    def get_status(self):
        busy, self.busy = self.busy, False
        return (busy,)


def _io_stopping_during_gripper_wait():
    io = RobotIO()
    io.layout = LAYOUT
    io.dr, io.gripper, io.holding = object(), _BusyGripper(), None
    io.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    calls = []

    def check():
        calls.append(1)
        if len(calls) > 1:                                # 명령 전 확인은 통과, 기다리는 중 정지
            raise SafetyAbort()
    io.check = check
    return io


def test_grip_open_interrupted_while_waiting_counts_as_released():
    io = _io_stopping_during_gripper_wait()
    io.holding = 'plate'
    with pytest.raises(SafetyAbort):
        io.grip(False)
    assert io.holding is None


def test_grip_close_interrupted_while_waiting_counts_as_holding():
    io = _io_stopping_during_gripper_wait()
    io.item_cfg = lambda item: {}
    io.orient = lambda item: [0, 180, 0]
    io.table_z = 0.0
    io.speed = lambda name: 100.0
    io.movel = lambda *args, **kwargs: None
    io.move_approach = lambda *args: None
    with pytest.raises(SafetyAbort):
        io.pick('plate', [500.0, 0.0, 0.0])
    assert io.holding == 'plate'


def test_point_clear_bypasses_loaded_policy_and_logs_rule(db):
    tm = FakeTM(db, [det(1, 'soup_bowl', [550, 0]), det(2, 'rice_bowl', [600, 200])])

    def unexpected_policy(obs, candidates):
        pytest.fail('point clear called the learned policy')

    tm.planner.policy = unexpected_policy
    assert run_plan(tm, 'clear', seats={}, target_xy=[550, 0], max_actions=1) == 'DONE'
    assert db.inventory() == {'stack_A': ['soup_bowl']}
    assert tm.dry_removed == {1}
    assert db.query('SELECT planner FROM episodes')[0]['planner'] == 'rule'
    assert tm.planner.policy is unexpected_policy


@pytest.mark.parametrize('cls,z_offset', [('rice_bowl', 45.0), ('plate', 20.0)])
def test_pointed_container_moves_each_utensil_before_dish(db, cls, z_offset):
    tm = FakeTM(db, [det(1, cls, [600, 0]), det(2, 'spoon', [600, 0]),
                     det(3, 'fork', [600, 0]), det(4, 'rice_bowl', [470, 220])])

    def unexpected_policy(*args):
        pytest.fail("point clear must use the rule")

    tm.planner.policy = unexpected_policy
    assert run_plan(tm, 'clear', seats={}, target_xy=[600, 0], max_actions=1) == 'DONE'
    picks = [move for move in tm.moves if move[0] == 'pick']
    assert {move[1] for move in picks[:2]} == {'spoon', 'fork'}
    assert [move[2] for move in picks[:2]] == [z_offset, z_offset]
    assert picks[2] == ('pick', cls, 0.0)
    assert tm.dry_removed == {1, 2, 3}
    assert db.query('SELECT planner,n_actions FROM episodes')[0] == {'planner': 'rule', 'n_actions': 3}


def test_uncalibrated_contained_grasp_stops_before_motion(db):
    tm = FakeTM(db, [det(1, 'soup_bowl', [600, 0]), det(2, 'spoon', [600, 0])])
    tm.contained_grasp_allowed = False
    assert run_plan(tm, 'clear', seats={}) == 'BLOCKED'
    assert not tm.moves
    assert tm.said[-1] == '그릇 안 수저를 먼저 빼 주세요'
    assert db.query('SELECT reason FROM episodes')[0]['reason'] == 'contained_utensil:uncalibrated'


def test_emulator_proof_requires_virtual_driver_and_both_loopback_addresses():
    from assist_arm.execution.task_manager import has_loopback_virtual_hardware

    description = ('<robot><ros2_control><hardware><plugin>dsr_hardware2/DRHWInterface</plugin>'
                   '<param name="mode">virtual</param><param name="host">127.0.0.1</param>'
                   '<param name="rt_host">127.0.0.1</param></hardware></ros2_control></robot>')
    assert has_loopback_virtual_hardware(description)
    assert not has_loopback_virtual_hardware(description.replace('virtual', 'real'))
    assert not has_loopback_virtual_hardware(description.replace('127.0.0.1', '192.168.1.1', 1))
    assert not has_loopback_virtual_hardware(description.replace('rt_host', 'other'))
    assert not has_loopback_virtual_hardware('<robot')


def test_no_lift_when_already_at_transit_height_far_seat():
    """3f 검증 D 결함: 먼 자리 위(손끝 120 mm)에서 다음 식기의 더 높은 접근점까지 제자리 상승하지 않는다."""
    from types import SimpleNamespace
    from assist_arm.execution.robot_io import RobotIO
    io = RobotIO.__new__(RobotIO)
    io.layout = {'surface_contact_tcp_z_mm': {'table': 64.2, 'shelf': 61.0}, 'transit_tip_clearance_mm': 100.0,
                 'min_tip_clearance_mm': 2.0, 'shelf_bounds_xy_mm': {'min': [-78, -627], 'max': [925, -328]}}
    io.dr = None
    io.check = io.wait_unpaused = lambda: None
    io.g = {'approach_joint_vel_dps': 30.0, 'dry_move_sec': 0.0}.__getitem__
    io.get_logger = lambda: SimpleNamespace(info=lambda *_: None)
    io.publish_work_point = lambda *_: None
    lifts = []
    io.movel = lambda pos, vel: lifts.append(pos)
    io._dry_motion_pose = __import__("numpy").array([655.0, 85.0, 190.2, 0, 180, 0])      # 수저를 놓은 뒤 접근점
    io.move_approach([300.0, -400.0, 265.7, 0, 180, 0], [300.0, -400.0, 145.7, 0, 180, 0], 100.0)
    assert lifts == []
    io._dry_motion_pose = __import__("numpy").array([655.0, 85.0, 75.0, 0, 180, 0])       # 너무 낮은 위치 → 이동 높이까지만
    io.move_approach([300.0, -400.0, 265.7, 0, 180, 0], [300.0, -400.0, 145.7, 0, 180, 0], 100.0)
    assert len(lifts) == 1 and lifts[0][2] == pytest.approx(164.2)


def _zdet(i, cls, xy, z):
    return {**det(i, cls, xy), 'xyz': [xy[0], xy[1], z]}


def _real_layout_tm(db, dets):
    """실측 포갬 높이가 들어 있는 실제 config/table_layout.yaml 로 실행기를 돌린다."""
    tm = FakeTM(db, dets)
    tm.layout = yaml.safe_load(open(os.path.join(CFG, 'table_layout.yaml')))
    tm.planner = TablePlanner(tm.layout, workspace=tm.layout['planner_workspace'])
    return tm


@pytest.mark.parametrize('top,below,lift', [('soup_bowl', 'rice_bowl', 49.0), ('rice_bowl', 'soup_bowl', 9.0),   # 11-29 그릇 높이 실측(국 56)
                                            ('rice_bowl', 'rice_bowl', 18.5), ('soup_bowl', 'soup_bowl', 26.5)])
def test_table_stack_top_is_picked_at_measured_height(db, top, below, lift):
    """사람이 식탁에 포개 둔 그릇: 위 그릇을 먼저, 실측 포갬 높이만큼 올려서 집는다 (2026-11-28 실측)."""
    # 12-02: 중심이 반경 차 안이면 실물은 크기로 위아래를 정하므로, 높이로 정하는 이 시험은 25 mm 어긋나게 둔다
    tm = _real_layout_tm(db, [_zdet(1, below, [600, 0], 0.0), _zdet(2, top, [625, 1], 40.0)])
    assert run_plan(tm, 'clear', seats={}) == 'DONE'
    picks = [move for move in tm.moves if move[0] == 'pick']
    assert picks[0] == ('pick', top, pytest.approx(lift))
    assert picks[1] == ('pick', below, 0.0)


@pytest.mark.parametrize('top,lift', [('rice_bowl', 5.0), ('soup_bowl', 5.0)])   # 11-29 실측 접시 22·국 56, 전체 61 유지
def test_bowl_on_plate_is_picked_at_measured_height(db, top, lift):
    tm = _real_layout_tm(db, [det(1, 'plate', [600, 0]), det(2, top, [625, 10])])
    assert run_plan(tm, 'clear', seats={}) == 'DONE'
    picks = [move for move in tm.moves if move[0] == 'pick']
    assert picks[0] == ('pick', top, pytest.approx(lift))
    assert picks[1] == ('pick', 'plate', 0.0)


def test_unmeasured_table_stack_stops_before_motion_on_real_robot(db):
    """종류를 모르는 그릇이 접시 위에 있으면 포갬 높이를 모른다 → 실물에서는 움직이기 전에 멈추고 안내한다."""
    tm = _real_layout_tm(db, [det(1, 'plate', [600, 0]), det(2, 'bowl', [610, 0])])
    tm.unmeasured_stack_grasp_allowed = False
    assert run_plan(tm, 'clear', seats={}) == 'BLOCKED'
    assert not [move for move in tm.moves if move[0] == 'pick']
    assert tm.said[-1] == '포개진 그릇의 위 그릇을 먼저 내려 주세요'
    assert 'stack_top_unmeasured' in db.query('SELECT reason FROM episodes')[0]['reason']


def test_unresolved_cut_utensil_does_not_block_line_grasp_in_bowl_12_03(db):
    """12-03 실물: 로봇 받침 옆 잘린 포크(끝내 못 봄, 3D 축 없음)까지 세어 '수저 3D 축이 다 있지 않음' → 그릇 안 포크를
    '그릇 안 수저를 먼저 빼 주세요'로 막음. 애매로 남긴 수저는 빼고 본다."""
    import numpy as np
    line = {'head': np.array([600.0, 0.0, 10.0]), 'axis': np.array([0.866, 0.0, 0.5]), 'length': 142.0}
    spoon = {**det(2, 'spoon', [640, 0]), 'line': line, 'stack_state': 0, 'uncertain': False}
    ghost = {**det(3, 'fork', [105, 161]), 'uncertain': True, 'unresolved': True, 'edge': 4}
    tm = _real_layout_tm(db, [_zdet(1, 'rice_bowl', [600, 0], 5.0), spoon, ghost])
    for loc, items in tm.layout['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm.contained_grasp_allowed = False

    def pick_utensil_line(item, d, dets):
        tm.moves.append(('pick_line', item))
        tm.holding = item
    tm.pick_utensil_line = pick_utensil_line
    run_plan(tm, 'clear', seats={}, max_actions=1)
    assert ('pick_line', 'spoon') in tm.moves
    assert '그릇 안 수저를 먼저 빼 주세요' not in tm.said


def test_unmeasured_table_stack_still_runs_in_simulated_modes(db):
    tm = _real_layout_tm(db, [det(1, 'plate', [600, 0]), det(2, 'bowl', [610, 0])])
    assert run_plan(tm, 'clear', seats={}) == 'DONE'
    picks = [move for move in tm.moves if move[0] == 'pick']
    assert picks[0] == ('pick', 'bowl', 0.0)


def test_utensil_with_3d_line_in_bowl_is_picked_first_via_line(db):
    """11-30: 수저 3D 축(line)이 있으면 그릇 안 수저도 막지 않고 수저 먼저, pick_utensil_line 으로 집는다."""
    import numpy as np
    line = {'head': np.array([600.0, 0.0, 10.0]), 'axis': np.array([0.866, 0.0, 0.5]), 'length': 142.0}
    spoon = {**det(2, 'spoon', [640, 0]), 'line': line, 'stack_state': 0, 'uncertain': False}
    bowl = _zdet(1, 'rice_bowl', [600, 0], 5.0)
    tm = _real_layout_tm(db, [bowl, spoon])
    for loc, items in tm.layout['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm.contained_grasp_allowed = False                 # 실물 기본: 그릇 안 수저 높이 미보정

    def pick_utensil_line(item, d, dets):
        assert d['line'] is line and any(x['cls'] == 'rice_bowl' for x in dets)
        tm.moves.append(('pick_line', item))
        tm.holding = item
    tm.pick_utensil_line = pick_utensil_line
    res = run_plan(tm, 'clear', seats={})
    assert res == 'DONE', (tm.said, tm.moves)
    picks = [m for m in tm.moves if m[0] in ('pick', 'pick_line')]
    assert picks[0] == ('pick_line', 'spoon') and picks[1][:2] == ('pick', 'rice_bowl')


# ---------------------------------------------------------------------- 12-02 포갠 그릇 자동 밀기
CURRENT = yaml.safe_load(open(os.path.join(CFG, 'table_layout.yaml')))


class PushTM(FakeTM):
    """지금 배치(table_layout.yaml) + 밀기 기록. 밀기 계산은 RobotIO 와 같은 함수를 쓴다."""
    table_z = CURRENT['table_z_mm']

    def __init__(self, db, dets):
        super().__init__(db, dets)
        self.layout = CURRENT
        self.planner = TablePlanner(CURRENT, workspace=CURRENT['planner_workspace'])
        self.pushes, self.picks = [], []

    inside_push_plan = RobotIO.inside_push_plan

    def push_nested_if_needed(self, inner_cls, inner_xy, outer_cls, outer_xy, floor_z, where='식탁'):
        self.push_inside = lambda s, e, tip, **kw: self.pushes.append((where, inner_cls, outer_cls, tuple(s), tuple(e), tip)) or 0.0
        self.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
        return RobotIO.push_nested_if_needed(self, inner_cls, inner_xy, outer_cls, outer_xy, floor_z, where)

    def pick(self, item, xyz, z_offset=0.0, **kw):
        self.picks.append((item, [round(float(v), 1) for v in xyz[:2]]))
        return super().pick(item, xyz, z_offset)


def test_shelf_rice_inside_soup_is_pushed_before_pick(db):
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [])
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0]}}) == 'DONE'
    shelf = [p for p in tm.pushes if p[0] == '선반 stack_A']
    assert len(shelf) == 1 and shelf[0][1:3] == ('rice_bowl', 'soup_bowl')
    pos = CURRENT['storage']['stacks']['stack_A']['pos']
    rice = next(xy for item, xy in tm.picks if item == 'rice_bowl')
    away = (rice[0] - pos[0]) * pos[0] + (rice[1] - pos[1]) * pos[1]
    assert away > 0                                        # 로봇에서 먼 쪽으로 옮긴 자리에서 집는다
    # 바닥 높이: 밥 테두리 = 선반면 + 국 56 + 26.5 + 26.5 + 11 = 선반 위 120 → 안쪽 바닥 = 테두리 − 51, 손끝 +15
    floor = CURRENT['table_z_mm'] - 8.0 + 56.0 + 26.5 + 26.5 + 11.0 - 51.0
    assert shelf[0][5] == pytest.approx(floor + 15.0)


def test_table_nested_rice_is_pushed_only_when_gap_is_short(db):
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    seat = {1: {'xy': [670.0, 0.0], 'state': 'DONE'}}
    for rice_x, pushed in ((572.0, True), (592.0, False)):    # 로봇 쪽으로 쏠림(틈 ~0) / 먼 쪽(틈 ~20)
        tm = PushTM(db, [det(1, 'soup_bowl', [580.0, 45.0]), det(2, 'rice_bowl', [rice_x, 45.0])])
        tm.dets[1]['xyz'][2] = 12.0                          # 국 안 밥 안쪽 바닥 (계산 13.2)
        tm.dets[0]['xyz'][2] = 10.0                          # 국그릇도 안쪽 바닥 근처 (실물: 높이 차 5 mm 미만 → 크기로 위아래)
        run_plan(tm, 'clear', seats=seat, max_actions=1)
        assert bool([p for p in tm.pushes if p[0] == '식탁']) is pushed
        assert tm.picks[0][0] == 'rice_bowl'
        if pushed:
            assert tm.picks[0][1][0] > rice_x               # 민 자리(먼 쪽)에서 집는다
            assert tm.pushes[0][5] == pytest.approx(12.0 + 15.0)
        db.inventory_set('stack_B', list(CURRENT['initial_inventory']['stack_B']))


NEST_FLOOR = CURRENT['table_z_mm'] + 56.0 + 11.0 - 51.0      # 국 안 밥 안쪽 바닥 계산값 (식탁면 + 국 높이 + 포갬 − 밥 안쪽 깊이)


def _nested_tm(db, rice_z, refine=None):
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [det(1, 'soup_bowl', [580.0, 45.0]), det(2, 'rice_bowl', [572.0, 45.0])])
    tm.dets[1]['xyz'][2] = rice_z
    tm.dets[0]['xyz'][2] = min(rice_z, 13.0) - 2.0

    if refine is not None:
        tm.refine_target = refine
    return tm


def test_implausible_floor_depth_uses_geometry_for_push_height_12_02(db):
    """12-02 실물: 바로 위에서 다시 잰 국 안 밥그릇 바닥이 58.2 mm(테두리 근처) → 손끝 73.2 가 밥그릇 테두리보다 높아
    허공을 밀었다. 계산값과 15 mm 넘게 다르면 계산값으로 민다."""
    tm = _nested_tm(db, 58.2)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.pushes and tm.pushes[0][5] == pytest.approx(NEST_FLOOR + 15.0)


def test_push_that_did_not_move_bowl_is_not_followed_by_pick_12_02(db):
    """민 뒤 다시 본 밥그릇이 계획만큼 안 움직였으면(허공을 밂) 집지 않는다 (힘 변화로는 못 가림)."""
    def refine(d, dets):
        if d['cls'] != 'rice_bowl':
            return d, dets
        return dict(d, xyz=np.array([572.5, 45.0, 13.0])), dets     # 거의 제자리
    tm = _nested_tm(db, 13.0, refine)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.pushes and not [p for p in tm.picks if p[0] == 'rice_bowl']
    assert '잘 안 됐어요. 다시 볼게요' in tm.said


def test_push_that_moved_bowl_is_followed_by_pick_12_02(db):
    def refine(d, dets):
        if d['cls'] != 'rice_bowl':
            return d, dets
        return dict(d, xyz=np.array([float(d['xyz'][0]), float(d['xyz'][1]), 13.0])), dets   # 계획대로 밀림
    tm = _nested_tm(db, 13.0, refine)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.picks[0][0] == 'rice_bowl'


def test_push_that_left_short_gap_is_not_followed_by_pick_12_02(db):
    """12-02 실물: 민 뒤 잡다가 국그릇 테두리를 건드림. 다시 본 위치로 손끝 높이 틈을 다시 재서 모자라면 잡지 않는다."""
    def refine(d, dets):
        if d['cls'] != 'rice_bowl':
            return d, dets
        return dict(d, xyz=np.array([float(d['xyz'][0]) - 6.0, float(d['xyz'][1]), 13.0])), dets   # 6 mm 덜 밀림 (틈 약 12 < 15)
    tm = _nested_tm(db, 13.0, refine)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.pushes and not [p for p in tm.picks if p[0] == 'rice_bowl']


def test_rice_on_plate_is_not_pushed(db):
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [det(1, 'plate', [450.0, 0.0]), det(2, 'rice_bowl', [445.0, 0.0])])
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.pushes == []


def test_sync_shelf_senses_stacks_from_above_and_overrides_db_12_02(db):
    """12-02 실물: DB 는 A = 국 3 + 밥 1 인데 실제로는 국 3 만 있었다 → 위에서 본 결과로 DB 를 고치고, 국 안 밥 밀기도 안 함."""
    from assist_arm.execution.perception_v2 import expected_stack_top_z
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [])
    tm.params.update(shelf_stack_check=True)
    tm.wp = {'shelf_detect_view': 'shelf_top', 'shelf_stack_camera_above_mm': 480.0}
    tm.use_fake_detections = lambda: False
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    st = CURRENT['storage']
    S, R, P = 'soup_bowl', 'rice_bowl', 'plate'
    real = {'stack_A': [S, S, S], 'stack_B': [R, R], 'stack_C': [P]}

    def floor(name):
        s = real[name]
        surface = CURRENT['table_z_mm'] + st['stacks'][name]['z_mm']
        return expected_stack_top_z(s, CURRENT['items'], st['stack_height_mm'], surface) - \
            CURRENT['items'][s[-1]]['rim']['inner_depth_mm']
    looked = []

    def look(xy, above, classes, name=''):
        looked.append(name)
        stack = name.replace('shelf_', '')
        return [{'cls': real[stack][-1], 'xyz': [xy[0] + 2, xy[1] - 1, floor(stack) + 2]}]
    tm.look_down_at = look
    tm.detect_shelf = lambda classes, view: [{'cls': 'spoon', 'xyz': [90, -563, -8]},
                                             {'cls': 'fork', 'xyz': [240, -568, -8]}]
    ex = Executor(tm, 'set_table', db.start_episode('set_table'))
    assert ex._sync_shelf(True) == ''
    assert sorted(looked) == ['shelf_stack_A', 'shelf_stack_B', 'shelf_stack_C']
    assert db.inventory('stack_A') == [S, S, S] and db.inventory('stack_B') == [R, R]
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0]}}) in ('DONE', 'BLOCKED')
    assert not [p for p in tm.pushes if p[0].startswith('선반')]            # 국그릇만 있으니 밀지 않음


def test_clear_puts_utensil_into_free_shelf_spot_not_onto_existing_12_02(db):
    """12-02 실물: 사람이 선반 수저를 아무 순서로 놓아 빈 칸(U6) 자리에 포크가 이미 있었는데 그 위에 겹쳐 놓음
    → 정리 때 수저 구역을 보고 빈자리에 놓는다."""
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [det(1, 'fork', [571.0, 45.0])])
    tm.params.update(shelf_perception=True)
    tm.wp = {'shelf_detect_view': 'shelf_top'}
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    looks = []
    holders = CURRENT['storage']['holders']
    shelf = [{'cls': 'fork', 'xyz': [x, -561.0, -8.0]} for x in (240.0, 340.0)] + \
        [{'cls': 'spoon', 'xyz': [x, -561.0, -8.0]} for x in (90.0, 140.0)]
    tm.detect_shelf = lambda classes, view: looks.append(view) or [dict(d) for d in shelf]
    placed = []
    orig_place = tm.place
    tm.place = lambda item, xy, slow=False, z_offset=0.0: placed.append((item, list(xy))) or orig_place(item, xy, slow, z_offset)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert looks == ['shelf_top']
    item, xy = placed[0]
    assert item == 'fork' and xy[1] == pytest.approx(holders['U6']['pos'][1])
    assert all(abs(xy[0] - d['xyz'][0]) >= 48.0 for d in shelf)              # 있던 수저와 겹치지 않음


def test_seat_utensils_are_placed_with_handle_toward_person_12_02(db):
    """12-02 실물: 자리 3(맞은편)에 수저를 손잡이 −y 로 놓아 머리가 +y, 숟가락이 포크와 같은 줄에 겹침.
    자리 수저는 손잡이가 그 자리 사람 쪽: 자리 1(−y 쪽) −y, 자리 2(+y 쪽) +y, 자리 3(맞은편) +x."""
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [])
    dirs = {}
    orig = tm.place

    def place(item, xy, slow=False, z_offset=0.0):
        hd = getattr(tm, 'place_handle_dir', None)
        if item in ('spoon', 'fork'):
            dirs.setdefault(item, []).append((tuple(round(v) for v in xy), None if hd is None else tuple(round(v) for v in hd)))
        return orig(item, xy, slow, z_offset)
    tm.place = place
    seats = {i: {'xy': xy} for i, xy in enumerate(([400.0, -265.0], [400.0, 265.0], [670.0, 0.0]), 1)}
    assert run_plan(tm, 'set_table', seats=seats) == 'DONE'
    want = {(545, -245): (0, -1), (255, 245): (0, 1), (650, 145): (1, 0),        # 숟가락 (12-02 템플릿 v −145)
            (582, -245): (0, -1), (218, 245): (0, 1), (650, 182): (1, 0)}        # 포크 (v −182)
    got = {xy: hd for item in dirs for xy, hd in dirs[item]}
    assert got == want
    assert getattr(tm, 'place_handle_dir', None) is None


def test_place_neighbors_include_dishes_placed_earlier_12_02(db):
    """자리 3: 국그릇을 먼저 놓은 뒤 밥그릇을 놓을 때 국그릇이 이웃으로 넘어간다 (그리퍼 돌림 판단용)."""
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [])
    seen = {}
    orig = tm.place

    def place(item, xy, slow=False, z_offset=0.0):
        seen.setdefault(item, []).append([dict(n) for n in (getattr(tm, 'place_neighbors', None) or [])])
        return orig(item, xy, slow, z_offset)
    tm.place = place
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0]}}) == 'DONE'
    order = [m[1] for m in tm.moves if m[0] == 'place']
    later = 'rice_bowl' if order.index('soup_bowl') < order.index('rice_bowl') else 'soup_bowl'
    other = 'soup_bowl' if later == 'rice_bowl' else 'rice_bowl'
    other_xy = next(m[2] for m in tm.moves if m[0] == 'place' and m[1] == other)
    assert any(n.get('xy') and tuple(round(v) for v in n['xy']) == other_xy for n in seen[later][0])
    assert getattr(tm, 'place_neighbors', None) is None


def _shelf_tm(db, table, shelf_xs):
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, table)
    tm.params.update(shelf_perception=True)
    tm.wp = {'shelf_detect_view': 'shelf_top'}
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    line = lambda x: {'head': [x, -490.0, -8.0], 'axis': [0.0, -1.0, 0.0], 'length': 142.0}
    shelf = [{'cls': c, 'xyz': [x, -561.0, -8.0], 'line': line(x), 'stack_state': 0} for c, x in shelf_xs]
    tm.detect_shelf = lambda classes, view: [dict(d) for d in shelf]
    tm.shelf_moves = []
    tm.pick_utensil_line = lambda item, d, dets: tm.shelf_moves.append((item, round(d['xyz'][0])))
    return tm


def test_clear_moves_only_utensils_next_to_the_spot_12_02(db):
    """12-02 사용자 요청: 선반에 자리가 모자라면 넣을 자리를 정하고 그 양옆 수저만 비켜 놓는다 (전부 칸에 맞추지 않음)."""
    xs = (110.0, 160.0, 210.0, 260.0, 310.0)                                   # 36 mm 자리도 없음
    tm = _shelf_tm(db, [det(1, 'spoon', [533.0, -100.0])],
                   (('spoon', 110.0), ('spoon', 160.0), ('fork', 210.0), ('fork', 260.0), ('fork', 310.0)))
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert 0 < len(tm.shelf_moves) < 5                                          # 넣을 자리 옆 몇 개만
    places = [m for m in tm.moves if m[0] == 'place' and m[2][1] < -400]
    n = len(tm.shelf_moves)
    final = [p[2][0] for p in places[:n]] + [x for x in xs if round(x) not in [m[1] for m in tm.shelf_moves]]
    put = places[n]
    assert put[1] == 'spoon' and all(abs(put[2][0] - x) >= 48.0 - 1e-6 for x in final), (put, final, tm.shelf_moves, places)


def test_uncertain_table_utensil_does_not_reserve_shelf_spot_12_02(db):
    """12-02 실물: 끝내 다시 못 본 잘린 포크(애매, 집지 않음)까지 세어 선반 자리를 하나 더 남기려다 '빈자리 없음'
    → 숟가락을 임시 칸 두 곳으로 오감. 애매한 수저는 세지 않는다."""
    table = [det(1, 'spoon', [533.0, -100.0]), dict(det(2, 'fork', [106.0, 163.0]), uncertain=True, unresolved=True)]
    tm = _shelf_tm(db, table, (('spoon', 87.0), ('spoon', 140.0), ('fork', 190.0), ('fork', 290.0), ('fork', 335.0)))
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert tm.shelf_moves == []                                           # 자리 하나는 이미 있음 → 안 옮김
    place = next(m for m in tm.moves if m[0] == 'place')
    assert place[1] == 'spoon' and place[2][1] < -400                     # 임시 칸이 아니라 선반


def test_clear_first_syncs_shelf_utensils_when_db_not_synced_12_02(db):
    """12-02 실물: 켜자마자 정리 → 시작 재고(U1~U6 가득) 그대로라 숟가락을 임시 칸으로 보냄.
    이번 실행에서 선반을 본 적이 없으면 정리도 먼저 선반을 보고 수저 칸 재고를 실제로 맞춘다."""
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    tm = PushTM(db, [det(1, 'spoon', [610.0, -130.0])])
    tm.params.update(shelf_perception=True)
    tm.wp = {'shelf_detect_view': 'shelf_top'}
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    looks = []
    shelf = [{'cls': c, 'xyz': [x, -561.0, -8.0]} for c, x in (('spoon', 90.0), ('fork', 240.0), ('fork', 290.0))]
    tm.detect_shelf = lambda classes, view: looks.append(view) or [dict(d) for d in shelf]
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert looks and looks[0] == 'shelf_top'
    place = next(m for m in tm.moves if m[0] == 'place')
    assert place[1] == 'spoon' and place[2][1] < -400          # 선반 수저 구역 (임시 칸 아님)
    assert tm.shelf_db_synced
    tm2 = PushTM(db, [det(2, 'fork', [610.0, -100.0])])         # 같은 실행에서 이미 맞췄으면 다시 안 봄
    tm2.params.update(shelf_perception=True)
    tm2.shelf_db_synced = True
    tm2.detect_shelf = lambda classes, view: (_ for _ in ()).throw(AssertionError('다시 봄'))
    tm2.get_logger = tm.get_logger
    tm2.params['shelf_perception'] = False
    run_plan(tm2, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)


def test_nested_inner_bowl_is_gripped_3mm_inward_and_needs_15mm_12_02(db):
    """12-02 실물: 민 뒤 밥그릇을 잡다가 국그릇 테두리를 건드림. 벌림은 그대로 두고 잡는 점만 그릇 안쪽으로 3 mm
    → 바깥 손가락이 덜 나가 필요한 틈 18 → 15 mm. 놓을 때도 쥔 자리 그대로."""
    tm = _nested_tm(db, 13.0)
    pl = RobotIO.inside_push_plan(tm, 'rice_bowl', [592.0, 45.0], 'soup_bowl', [580.0, 45.0])
    assert pl['need'] == pytest.approx(15.0)
    seen = []
    tm.pick = lambda item, xyz, z_offset=0.0, **kw: seen.append((item, getattr(tm, 'grip_inward_mm', None))) \
        or FakeTM.pick(tm, item, xyz, z_offset)
    run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}}, max_actions=1)
    assert seen[0] == ('rice_bowl', 3.0) and tm.grip_inward_mm == 0.0     # 그 집기에서만


def test_grasp_pose_inward_shift_moves_grip_point_toward_bowl_centre_12_02():
    io = RobotIO.__new__(RobotIO)
    io.layout, io.table_z = CURRENT, CURRENT['table_z_mm']
    io.item_cfg = lambda c: CURRENT['items'][c]
    io.on_shelf = lambda xy: False
    io.tcp_z_for_tip = lambda z: z
    g0, _, w0, (o0, _) = RobotIO.grasp_pose(io, 'rice_bowl', [500.0, 0.0, 0.0])
    io.grip_inward_mm = 3.0
    g1, _, w1, (o1, _) = RobotIO.grasp_pose(io, 'rice_bowl', [500.0, 0.0, 0.0])
    assert w1 == w0                                                       # 벌림 그대로
    assert np.linalg.norm(o0) - np.linalg.norm(o1) == pytest.approx(3.0)  # 쥔 점이 중심 쪽으로 3 mm
    assert g1[0] - g0[0] == pytest.approx(3.0)                            # 로봇 쪽 테두리 → +x 로 3 mm



def test_push_inside_stops_when_force_rises_on_contact_12_02():
    """12-02 사용자 요청: 안쪽 그릇이 바깥 그릇 벽에 닿아 힘이 늘면 거기서 미는 것을 멈춘다 (더 밀면 바깥 그릇까지 끌려감).
    벽 닿는 점까지 간 뒤 2 mm 씩 밀고 멈출 때마다 힘을 읽는다."""
    io = RobotIO.__new__(RobotIO)
    io.layout = CURRENT
    io.dr = object()
    io.tcp_z_for_tip = lambda z: z
    io.speed = lambda k: 100.0
    io.grip = lambda close, width=None: None
    io.move_approach = lambda pre, tgt, v: None
    moves = []
    io.movel = lambda pos, v: moves.append([round(float(c), 1) for c in pos[:3]])
    log = []
    io.get_logger = lambda: SimpleNamespace(info=log.append, warn=log.append)
    forces = iter([1.0, 1.2, 1.6, 4.5])                         # 기준 1.0 → 3번째 걸음(6 mm)에서 +3.5 N
    io._static_force = lambda n=2, dt=0.12: next(forces)
    rise = RobotIO.push_inside(io, [500.0, 0.0], [530.0, 0.0], 20.0, contact_from_mm=10.0)
    pushes = [m for m in moves if m[2] == 20.0 and m[0] > 510.0]
    assert io.last_push_mm == pytest.approx(6.0) and rise >= 2.5
    assert [m[0] for m in pushes] == [512.0, 514.0, 516.0, 514.0]    # 닿은 뒤로는 더 안 밀고 2 mm 물러남
    assert '닿아서 멈춤' in log[-1]


def test_push_inside_without_force_runs_full_distance_12_02():
    io = RobotIO.__new__(RobotIO)
    io.layout, io.dr = CURRENT, None
    io.tcp_z_for_tip = lambda z: z
    io.speed = lambda k: 100.0
    io.grip = lambda close, width=None: None
    io.move_approach = lambda pre, tgt, v: None
    moves = []
    io.movel = lambda pos, v: moves.append(pos)
    RobotIO.push_inside(io, [500.0, 0.0], [530.0, 0.0], 20.0, contact_from_mm=10.0)
    assert io.last_push_mm == pytest.approx(20.0)                      # 가상: 힘이 없으니 계획대로


class _FakeRG:
    def __init__(self, grip):
        self.connected, self.grip_bit, self.cmds = True, grip, []

    def get_status(self):
        return [0, int(self.grip_bit), 0, 0, 0, 0, 0]

    def get_width(self):
        return 3.6 if self.grip_bit else 0.4

    def close_gripper(self):
        self.cmds.append('close')

    def open_gripper(self):
        self.cmds.append('open')

    def move_gripper(self, w):
        self.cmds.append(('move', w))


def _grip_io(grip):
    io = RobotIO.__new__(RobotIO)
    io.layout, io.table_z, io.dr = CURRENT, CURRENT['table_z_mm'], None
    io.gripper = _FakeRG(grip)
    io.check = lambda: None
    io.item_cfg = lambda c: {**CURRENT['items'].get('default', {}), **CURRENT['items'][c]}
    io.on_shelf = lambda xy: False
    io.tcp_z_for_tip = lambda z: z
    io.speed = lambda k: 100.0
    io.move_approach = lambda pre, tgt, v: None
    io.moves = []
    io.movel = lambda pos, v: io.moves.append(pos)
    io.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    return io


def test_empty_grip_is_detected_and_nothing_is_held_12_02():
    """12-02 실물: 국그릇을 허공에서 쥐고도 더미 A 에 '놓아' DB 에 국그릇이 하나 더 기록됨 → 빈손이면 실패로."""
    from assist_arm.execution.robot_io import TaskFailed
    io = _grip_io(False)
    with pytest.raises(TaskFailed, match='빈손'):
        RobotIO.pick(io, 'soup_bowl', [500.0, 0.0, 0.0])
    assert io.holding is None and io.gripper.cmds[-1] == 'open'
    io = _grip_io(True)
    RobotIO.pick(io, 'soup_bowl', [500.0, 0.0, 0.0])
    assert io.holding == 'soup_bowl'


def test_grip_check_skipped_without_real_gripper_12_02():
    io = _grip_io(False)
    io.gripper.connected = False                                       # 가상(연결 안 된 RG)·서비스 그리퍼
    assert RobotIO.grasp_check(io) == (None, None)
    RobotIO.pick(io, 'soup_bowl', [500.0, 0.0, 0.0])
    assert io.holding == 'soup_bowl'


def _temp_tm(db, stack_b, dets):
    for loc, items in CURRENT['initial_inventory'].items():
        db.inventory_set(loc, list(items))
    db.inventory_set('stack_B', list(stack_b))
    db.inventory_set('temp_2', ['rice_bowl'])
    tm = PushTM(db, dets)
    tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
    return tm


def test_dish_in_temp_slot_is_not_cleared_again_12_03(db):
    """12-03 실물: temp_2 에 둔 밥그릇을 '자리 2 밥그릇'으로 보고 temp_1 로, 또 자리가 없어 멈춤.
    DB 에 임시 칸 재고로 있는 식기가 그 자리에서 보이면 식탁 물체로 치우지 않는다."""
    t2 = CURRENT['storage']['temp_slots']['temp_2']['pos']
    tm = _temp_tm(db, ['rice_bowl'] * 3, [det(1, 'rice_bowl', [t2[0] + 3.0, t2[1] - 2.0])])   # 더미 B 가득
    db.inventory_set('stack_A', ['soup_bowl'] * 4)                                          # 국 더미도 가득
    assert run_plan(tm, 'clear', seats={2: {'xy': [400.0, 265.0], 'state': 'DONE'}}) == 'DONE'
    assert not tm.moves and db.inventory('temp_2') == ['rice_bowl']


def test_temp_slot_dish_moves_to_stack_when_room_12_03(db):
    t2 = CURRENT['storage']['temp_slots']['temp_2']['pos']
    tm = _temp_tm(db, ['rice_bowl'], [det(1, 'rice_bowl', [t2[0], t2[1]])])
    db.inventory_set('stack_A', ['soup_bowl'] * 4)
    base = FakeTM.detect_all
    tm.detect_all = lambda classes: base(tm, classes) if db.inventory('temp_2') else []      # 옮기면 안 보임
    assert run_plan(tm, 'clear', seats={2: {'xy': [400.0, 265.0], 'state': 'DONE'}}) == 'DONE'
    assert db.inventory('temp_2') == [] and db.inventory('stack_B') == ['rice_bowl', 'rice_bowl']


def test_clear_looks_at_shelf_every_command_12_03(db):
    """12-03 실물: 같은 실행의 두 번째 정리는 선반을 안 봐 DB 가 낡음. 정리도 명령마다 처음에 선반을 본다."""
    for loc, items in CURRENT['rl_test_inventory'].items():
        db.inventory_set(loc, list(items))
    looks = []
    for _ in range(2):
        tm = PushTM(db, [])
        tm.params.update(shelf_perception=True)
        tm.wp = {'shelf_detect_view': 'shelf_top'}
        tm.get_logger = lambda: SimpleNamespace(info=lambda *_: None, warn=lambda *_: None)
        tm.shelf_db_synced = True                                  # 이미 한 번 맞췄어도
        tm.detect_shelf = lambda classes, view: looks.append(view) or []
        run_plan(tm, 'clear', seats={1: {'xy': [670.0, 0.0], 'state': 'DONE'}})
    assert looks.count('shelf_top') == 2


def test_held_tilt_is_levelled_by_wrist_when_placing_12_03():
    """12-03 실물 실측: 밥그릇·접시는 벽이 벌어져 쥔 반대쪽이 내려간 채 들림 (밥 11/60 mm → 10.6°, 접시 56/215 mm
    → 15.1°). 놓을 때 쥔 점(손끝)은 그대로 두고 손목을 돌려 식기 아래 축을 수직으로. 국그릇은 보정 없음."""
    from scipy.spatial.transform import Rotation
    from assist_arm.execution.robot_io import held_tilt_normal
    io = _grip_io(True)
    io.place_hold_rotation = lambda item, xy, off, ori, rim, z, lift: (off, ori)
    for item, deg in (('rice_bowl', 10.6), ('plate', 15.1)):
        off = np.array([-float(CURRENT['items'][item]['rim']['radius_mm']), 0.0])     # 로봇 쪽(−x) 테두리를 쥠
        io.held_rim, io.holding = (off, [0.0, 180.0, 0.0]), item
        tgt, pre = RobotIO.place_pose(io, item, [500.0, 0.0])
        r = Rotation.from_euler('ZYZ', tgt[3:], degrees=True)
        n_tool = Rotation.from_euler('ZYZ', [0.0, 180.0, 0.0], degrees=True).inv().apply(held_tilt_normal(off, deg))
        assert np.allclose(r.apply(n_tool), [0, 0, -1], atol=1e-6)                   # 식기 아래 축이 수직
        tip = np.array(tgt[:3]) + r.apply([0, 0, 72.0])
        assert tip[0] == pytest.approx(500.0 + off[0]) and tip[1] == pytest.approx(0.0)   # 쥔 점 그대로 (처짐 xy 보정 없음)
        assert np.degrees(r.inv().apply([0, 0, -1])[2] * 0 + np.arccos(-r.apply([0, 0, 1])[2])) == pytest.approx(deg, abs=0.05)
        assert pre[2] - tgt[2] == pytest.approx(float(CURRENT['items'][item].get('pre_lift', 120.0)))
    io.layout = {**CURRENT, 'hold_tilt_compensation': False}
    io.held_rim, io.holding = (np.array([-69.5, 0.0]), [0.0, 180.0, 0.0]), 'soup_bowl'
    tgt, _ = RobotIO.place_pose(io, 'soup_bowl', [500.0, 0.0])
    assert tgt[3:] == [0.0, 180.0, 0.0]                                              # 끄면 그대로


def test_far_side_goes_up_when_levelling_12_03():
    """쥔 반대쪽(가운데 쪽)이 내려가 있었으니, 손목을 돌리면 가운데 쪽 점이 올라가야 한다."""
    from scipy.spatial.transform import Rotation
    from assist_arm.execution.robot_io import held_tilt_normal, level_place_pose
    off = np.array([-55.0, 0.0])                                   # 쥔 점은 가운데보다 −x
    ori = [0.0, 180.0, 0.0]
    r0 = Rotation.from_euler('ZYZ', ori, degrees=True)
    tilt = Rotation.from_rotvec(np.radians(10.6) * np.array([0.0, 1.0, 0.0]))      # 가운데(+x) 쪽이 내려가게
    far_tool = r0.inv().apply(tilt.apply([110.0, 0.0, 0.0]))       # 쥔 점 기준 먼 쪽 끝 (툴 좌표, 기울어진 채)
    assert r0.apply(far_tool)[2] < 0                               # 처음엔 먼 쪽이 낮음
    pose = level_place_pose([0.0, 0.0, 0.0], ori, held_tilt_normal(off, 10.6), 72.0)
    r = Rotation.from_euler('ZYZ', pose[3:], degrees=True)
    assert abs(r.apply(far_tool)[2]) < 0.5                         # 수평이 됨


class _FakeDR:
    """순응 놓기 흉내: 아래로 밀면 1 mm 씩 내려가다 바닥(floor_z)에서 멈추고, 닿으면 위쪽 힘이 생김."""
    DR_BASE, DR_FC_MOD_REL = 0, 1

    def __init__(self, z0, floor_z, weight=2.5, push=6.0):
        self.z, self.floor, self.weight, self.push, self.forcing = z0, floor_z, weight, push, False
        self.calls = []

    def set_ref_coord(self, r):
        self.calls.append('ref')

    def task_compliance_ctrl(self, stx):
        self.calls.append(('compliance', stx[2]))

    def set_desired_force(self, fd, dir, mod):
        self.forcing = True
        self.calls.append(('force', fd[2]))

    def release_force(self):
        self.forcing = False
        self.calls.append('release_force')

    def release_compliance_ctrl(self):
        self.calls.append('release_compliance')

    def step(self):
        if self.forcing and self.z > self.floor:
            self.z = max(self.floor, self.z - 1.0)

    def get_tool_force(self):
        on = self.z <= self.floor + 1e-9
        return [0.0, 0.0, (self.push if on else -self.weight)]


def _touch_io(dr):
    io = _grip_io(True)
    io.dr = dr
    io.posx = lambda: (dr.step(), [0.0, 0.0, dr.z, 0.0, 180.0, 0.0])[1]
    io.check = lambda: None
    logs = []
    io.get_logger = lambda: SimpleNamespace(info=logs.append, warn=logs.append, error=logs.append)
    io.logs = logs
    return io


def test_compliant_touchdown_stops_when_dish_lands_12_03(monkeypatch):
    """12-03 사용자 요청: 놓을 높이 1 cm 위부터 순응제어로 내려 닿으면(힘 +4 N 이상 & z 멈춤) 멈추고 놓는다."""
    import assist_arm.execution.robot_io as rio
    monkeypatch.setattr(rio.time, 'sleep', lambda s: None)
    dr = _FakeDR(z0=110.0, floor_z=103.0)                 # 목표 100 보다 3 mm 위에서 닿음 (더미 높이 오차)
    io = _touch_io(dr)
    landed, dz = RobotIO.compliant_touchdown(io, 'rice_bowl', [500.0, 0.0, 100.0, 0.0, 180.0, 0.0])
    assert landed and dz == pytest.approx(3.0)
    assert ('force', -6.0) in dr.calls and dr.calls[-2:] == ['release_force', 'release_compliance']


def test_compliant_touchdown_stops_at_original_place_height_12_03(monkeypatch):
    """12-03 사용자 요청: 힘이 안 느껴져도 원래 놓던 높이(목표)까지 내려가면 멈추고 놓는다 (더 내려가지 않음)."""
    import assist_arm.execution.robot_io as rio
    monkeypatch.setattr(rio.time, 'sleep', lambda s: None)
    dr = _FakeDR(z0=110.0, floor_z=50.0)                  # 바닥이 훨씬 아래 (닿지 않음)
    io = _touch_io(dr)
    landed, dz = RobotIO.compliant_touchdown(io, 'plate', [500.0, 0.0, 100.0, 0.0, 180.0, 0.0])
    assert not landed and dz == pytest.approx(0.0) and '원래 놓던 높이' in io.logs[-1]
    assert dr.calls[-2:] == ['release_force', 'release_compliance']


def test_single_force_spike_is_not_landing_12_03(monkeypatch):
    import assist_arm.execution.robot_io as rio
    monkeypatch.setattr(rio.time, 'sleep', lambda s: None)
    dr = _FakeDR(z0=110.0, floor_z=50.0)
    reads = iter([-2.5, -2.5, 3.0] + [-2.5] * 100)          # 기준 −2.5, 한 번만 +5.5 튐
    dr.get_tool_force = lambda: [0.0, 0.0, next(reads)]
    io = _touch_io(dr)
    landed, dz = RobotIO.compliant_touchdown(io, 'rice_bowl', [500.0, 0.0, 100.0, 0.0, 180.0, 0.0])
    assert not landed and dz == pytest.approx(0.0)


def test_soup_bowl_hold_tilt_is_7_deg_12_03():
    assert CURRENT['items']['soup_bowl']['rim']['hold_tilt_deg'] == 7.0


def test_measured_grip_distance_updates_place_plan_12_03():
    io = _grip_io(True)
    plan = {'t': 71.0, 'tilt': 25.0}                                  # 그릇 안 기운 수저 (손목 25° 숙임)
    RobotIO._apply_axial_grip(io, 'spoon', plan, {'t_meas': 64.0, 'side': 'head'})
    assert plan['t'] == 64.0 and plan['t_plan'] == 71.0
    flat = {'t': 76.0, 'tilt': 0.0}                                   # 12-03: 평평한 포크는 보정 안 함 (머리 갈래 짧게 재짐)
    RobotIO._apply_axial_grip(io, 'fork', flat, {'t_meas': 67.0, 'side': 'head'})
    assert flat['t'] == 76.0
    plan = {'t': 71.0, 'tilt': 25.0}
    RobotIO._apply_axial_grip(io, 'spoon', plan, {'t_meas': 110.0, 'side': 'head'})   # 25 mm 넘게 다름 → 안 씀
    assert plan['t'] == 71.0
    RobotIO._apply_axial_grip(io, 'spoon', plan, {'t_meas': 72.0, 'side': 'head'})    # 2 mm 안 → 그대로
    assert plan['t'] == 71.0


def test_shelf_place_uses_measured_grip_distance_12_03():
    """머리 끝을 수저 구역 변에 맞출 때 잰 거리로 잡은 점을 둔다 → 머리 끝이 변에 온다."""
    from assist_arm.execution import utensil_grasp as ug
    held = {'handle_in_tool': [0.0, -1.0, 0.0], 't': 64.0, 'length': 137.0}
    plan = ug.plan_place(held, [190.0, -563.0], lambda xy: -10.8, CURRENT, head_edge_y=-490.0)
    assert plan['tip'][1] == pytest.approx(-490.0 - 64.0)



def test_free_spot_prefers_slot_position_over_squeezing_next_to_fork_12_03():
    """12-03 실물: U2(140) 자리가 차서 옆 포크(292)에서 36 mm 떨어진 첫 자리 x 328 을 골라 끝 칸(U6 340)보다 −x 로
    치우쳐 붙음. 원래 칸에 못 넣으면 칸 위치(U1~U6 x)를 먼저 고른다."""
    from assist_arm.execution.perception_v2 import _new_seg, free_utensil_x
    zone = ((72.5, 357.5), (0.0, 0.0))
    segs = [_new_seg(x, -490.0, 142.0) for x in (90.0, 140.0, 190.0, 240.0, 292.0)]
    slots = [90.0, 140.0, 190.0, 240.0, 290.0, 340.0]
    assert free_utensil_x(zone, -490.0, 142.0, 140.0, segs, 48.0, min_gap_mm=36.0) == pytest.approx(328.0, abs=1.5)
    assert free_utensil_x(zone, -490.0, 142.0, 140.0, segs, 48.0, min_gap_mm=36.0, slot_xs=slots) == 340.0
    segs2 = [_new_seg(x, -490.0, 142.0) for x in (90.0, 190.0)]       # 칸 자리가 비었으면 원래 칸 그대로
    assert free_utensil_x(zone, -490.0, 142.0, 140.0, segs2, 48.0, min_gap_mm=36.0, slot_xs=slots) == 140.0
