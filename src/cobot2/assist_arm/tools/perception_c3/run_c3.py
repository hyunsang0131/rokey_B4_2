"""인식 기하 정확도 검증(C3) 실행 스크립트 (2026-11-28 Claude).

장면마다
  1) 로봇 손끝이 놓을 자리 위 30 mm 를 가리킨다 (수저는 손잡이 끝 쪽으로 한 번 그어 방향을 보여 줌).
     선반 그릇 더미는 테이프 표시 칸에 놓는다 (가리키지 않음: 팔을 많이 뻗어야 함).
  2) 사람이 물체를 놓고 Enter (아래 물체부터).
  3) 로봇이 그 장면의 관찰 자세로 가서 인식 v2 를 --repeats 번 부른다.
  4) 정답(scenes.py)과 비교해 기록한다. 끝나면 판정 표(evaluate.py 기준)를 저장한다.

모드
  --mode fake       로봇·인식 없이 정답 + 잡음으로 흐름·판정만 시험
  --mode robot      실물 또는 에뮬레이터. 인식 서비스(/assist/get_3d_position, all2:/shelf2:) 필요
      --fake-perception  인식 대신 정답 + 잡음 (에뮬레이터 동작 시험용)
      --auto             Enter 를 기다리지 않음 (에뮬레이터 시험용, 실물에서는 쓰지 말 것)

예 (실물, 은상 인식 연동 뒤):
  python3 tools/perception_c3/run_c3.py --mode robot --repeats 3 --out ~/data/assist_arm/c3
안전: 이동 속도 30~60 mm/s. 사람이 물체를 놓는 동안 로봇은 멈춰 있고, Enter 뒤에만 움직인다.
"""
import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.perception_c3 import evaluate, scenes as SC  # noqa: E402

VIEWS = {'table': ('table_view_j', 'all2:', ['rice_bowl', 'soup_bowl', 'plate', 'bowl', 'spoon', 'fork']),
         'shelf_utensil': ('shelf_utensil_view_j', 'shelf2:', ['spoon', 'fork']),
         'shelf_ab': ('shelf_stack_ab_view_j', 'shelf2:', ['rice_bowl', 'soup_bowl', 'plate', 'bowl']),
         'shelf_c': ('shelf_stack_c_view_j', 'shelf2:', ['rice_bowl', 'soup_bowl', 'plate', 'bowl'])}
NAMES = {'rice_bowl': '밥그릇', 'soup_bowl': '국그릇', 'plate': '접시', 'spoon': '숟가락', 'fork': '포크'}
TIP_BELOW_TCP = 72.0
POINT_CLEAR = 30.0          # 가리킬 때 손끝은 놓을 물체 윗면 위 30 mm
TRANSIT_Z = 250.0
SLOW, FAST = 30.0, 60.0


def load_yaml(name):
    return yaml.safe_load((ROOT / 'config' / name).read_text())


class Robot:
    """두산 서비스로 직접 움직이는 최소 클라이언트 (task_manager 없이)."""

    def __init__(self, fake_perception, rng):
        import rclpy
        from dsr_msgs2.srv import GetCurrentPosx, GetLastAlarm, MoveJoint, MoveLine
        from od_msg.srv import SrvDepthPosition
        from assist_arm.common.geometry import load_gripper2cam
        self.rclpy, self.rng, self.fake = rclpy, rng, fake_perception
        rclpy.init()
        self.node = rclpy.create_node('perception_c3')
        s = '/dsr01/dsr_controller2/'
        self.cli = {'line': (MoveLine, s + 'motion/move_line'), 'joint': (MoveJoint, s + 'motion/move_joint'),
                    'posx': (GetCurrentPosx, s + 'aux_control/get_current_posx'),
                    'alarm': (GetLastAlarm, s + 'system/get_last_alarm')}
        self.cli = {k: (t, self.node.create_client(t, n)) for k, (t, n) in self.cli.items()}
        if not fake_perception:
            self.det = self.node.create_client(SrvDepthPosition, '/assist/get_3d_position')
            self.det_t = SrvDepthPosition
        self.T_g2c = load_gripper2cam('')
        for k, (_, c) in self.cli.items():
            if not c.wait_for_service(timeout_sec=15.0):
                raise RuntimeError(f'두산 서비스 없음: {k}')
        self.alarm0 = self.alarm()

    def call(self, client, req, timeout=120.0):
        fut = client.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
        if not fut.done():
            raise RuntimeError('서비스 응답 없음')
        return fut.result()

    def alarm(self):
        t, c = self.cli['alarm']
        a = self.call(c, t.Request(), 10.0).log_alarm
        return (a.level, a.index, a.param[0] if a.param else '')

    def _check(self, what):
        a = self.alarm()
        if a != self.alarm0 and a[1] not in (0, 3206):          # 3206: 특이점 영역을 벗어남(정보)
            raise RuntimeError(f'경보 {a} ({what})')
        self.alarm0 = a

    def posx(self):
        t, c = self.cli['posx']
        return list(self.call(c, t.Request(ref=0), 10.0).task_pos_info[0].data[:6])

    def line(self, xyz, yaw=180.0, vel=FAST):
        t, c = self.cli['line']
        r = self.call(c, t.Request(pos=[*map(float, xyz), 0.0, 180.0, float(yaw)], vel=[float(vel), 30.0],
                                   acc=[2 * float(vel), 60.0], ref=0, mode=0, sync_type=0))
        if not r.success:
            raise RuntimeError(f'직선 이동 실패 {xyz}')
        self._check(f'line {xyz}')

    def joint(self, q):
        t, c = self.cli['joint']
        r = self.call(c, t.Request(pos=[float(v) for v in q], vel=20.0, acc=40.0, sync_type=0))
        if not r.success:
            raise RuntimeError(f'관절 이동 실패 {q}')
        self._check(f'joint {q}')

    def detect(self, prefix, classes, scene):
        if self.fake:
            return evaluate.fake_detections(scene, self.rng)
        from assist_arm.common.geometry import transform_to_base
        from assist_arm.execution.perception_v2 import parse_v2
        req = self.det_t.Request(target=prefix + ','.join(classes))
        flat = list(self.call(self.det, req, 20.0).depth_position)
        cur = self.posx()
        return parse_v2(flat, classes, lambda c: transform_to_base(c, self.T_g2c, cur))


def extension(xy, tcp_z, model):
    v = tcp_z + model['flange_to_tcp'] + model['wrist'] - model['base_z']
    return math.hypot(math.hypot(xy[0], xy[1]), v) / (model['upper'] + model['forearm'])


def transit_z(xy, low, model, limit=0.90):
    """수평 이동 높이: 250 mm 를 넘지 않고 팔 뻗음이 limit 이하인 가장 높은 값 (먼 선반은 낮아짐). 최소 low."""
    z = TRANSIT_Z
    while z > low and extension(xy, z, model) > limit:
        z -= 5.0
    return max(z, low)


def point_at(robot, o, layout):
    """손끝을 물체가 놓일 자리 위 30 mm 로. 수저는 손잡이 끝 쪽으로 그었다 돌아와 방향을 보여 준다."""
    model = layout['reach_model']
    if o['check_z']:
        z = o['z_top'] + POINT_CLEAR + TIP_BELOW_TCP
    else:                                                     # 그릇 안 수저: 그릇 테두리 위를 가리킴
        z = SC.surfaces(layout)[0] + SC.ITEM_H['rice_bowl'] + POINT_CLEAR + TIP_BELOW_TCP
    if extension(o['xy'], z, model) > 0.92:
        raise RuntimeError(f"가리킬 점이 너무 멀어요(팔 뻗음 {extension(o['xy'], z, model):.2f}) {o['xy']}")
    cur = robot.posx()
    up = transit_z(cur[:2], cur[2], model)
    if up > cur[2]:
        robot.line([cur[0], cur[1], up])
    robot.line([o['xy'][0], o['xy'][1], transit_z(o['xy'], z + 20.0, model)])
    robot.line([o['xy'][0], o['xy'][1], z], vel=SLOW)
    if o['yaw'] is not None:                                   # 손잡이 쪽으로 긋기. 멀면 팔 뻗음 0.90 안까지만 짧게
        r = math.radians(o['yaw'])
        for length in (70.0, 50.0, 35.0, 20.0):
            end = [o['xy'][0] + length * math.cos(r), o['xy'][1] + length * math.sin(r)]
            if extension(end, z, model) <= 0.90:
                robot.line([end[0], end[1], z], vel=SLOW)
                robot.line([o['xy'][0], o['xy'][1], z], vel=SLOW)
                break


def describe(o):
    s = f"{NAMES.get(o['cls'], o['cls'])} 중심 ({o['xy'][0]:.0f}, {o['xy'][1]:.0f})"
    if o['yaw'] is not None:
        s += f", 손잡이 끝이 {o['yaw']:.0f}° 방향(로봇이 그은 쪽)"
    if o['stack_state'] == 1:
        s += ', 아래 물체 위에 얹기'
    return s


def wait(auto, msg):
    print(msg, flush=True)
    if auto:
        time.sleep(0.5)
    else:
        input('  → 준비되면 Enter ')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode', choices=['fake', 'robot'], required=True)
    ap.add_argument('--fake-perception', action='store_true')
    ap.add_argument('--auto', action='store_true')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--scenes', nargs='*', help='장면 id (예: C3-01 C3-14). 없으면 전부')
    ap.add_argument('--out', default=os.path.expanduser('~/data/assist_arm/c3'))
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    layout, wp = load_yaml('table_layout.yaml'), load_yaml('waypoints.yaml')
    all_scenes = SC.build(layout)
    todo = [s for s in all_scenes if not args.scenes or s['id'] in args.scenes]
    rng = np.random.default_rng(args.seed)
    out = Path(args.out) / dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    robot = Robot(args.fake_perception, rng) if args.mode == 'robot' else None
    rows, raw = [], []
    try:
        for scene in todo:
            view, prefix, classes = VIEWS[scene['view']]
            print(f"\n=== {scene['id']} {scene['note']}", flush=True)
            if robot is not None:
                wait(args.auto, '  식탁·선반에서 이전 장면 물체를 치워 주세요.')
                for o in sorted(scene['objects'], key=lambda o: o['z_top']):
                    if scene['view'] in ('shelf_ab', 'shelf_c'):
                        wait(args.auto, f"  {describe(o)} — 테이프 표시 칸 가운데에 놓아 주세요(더미 아래부터).")
                        continue
                    point_at(robot, o, layout)
                    wait(args.auto, f"  손끝 아래에 놓기: {describe(o)}")
                cur = robot.posx()
                up = transit_z(cur[:2], cur[2], layout['reach_model'])
                if up > cur[2]:
                    robot.line([cur[0], cur[1], up])                     # 물체에서 손을 떼고 위로
                robot.joint(wp[view])
                time.sleep(1.0)
            for k in range(args.repeats):
                dets = robot.detect(prefix, classes, scene) if robot is not None else evaluate.fake_detections(scene, rng)
                scored = evaluate.score_scene(scene, dets)
                rows += scored
                raw.append({'scene': scene['id'], 'repeat': k, 'detections': [
                    {**d, 'xyz': [float(v) for v in d['xyz']]} for d in dets]})
            (out / 'raw.json').write_text(json.dumps({'scenes': todo, 'runs': raw}, ensure_ascii=False, indent=1, default=float))
    finally:
        if robot is not None:
            robot.rclpy.try_shutdown()
    summary = evaluate.summarize(rows)
    (out / 'rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    text = evaluate.report(summary, rows)
    (out / 'report.md').write_text(f'# C3 인식 기하 정확도 ({out.name}, {args.mode}{", 가짜 인식" if args.fake_perception else ""})\n\n' + text + '\n')
    print('\n' + evaluate.report(summary), f'\n\n저장: {out}', flush=True)


if __name__ == '__main__':
    main()
