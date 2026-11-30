"""비전 집기 확인 도구 (2026-11-30 Claude). 인식 → 잡는 계획을 보여 주고, Enter 를 누를 때만 한 단계씩 움직인다.
그릇·접시·컵(상자 중심 + 테두리 높이 보정)과 수저(3D 축)를 모두 다룬다.

명령
  v            식탁 관찰 자세에서 인식. 물체마다 번호와 잡는 계획 (수저는 기울기·위아래·손잡이 폭도)
  vs           선반 수저 구역 관찰 자세에서 수저만 인식 (흩어진 수저, 세팅 때 가상 칸 U1~U6 배정도 표시)
  g 1          1번 물체 집기: 접근점 → (Enter) 미리 좁히고 잡는 높이로 → (Enter) 닫기 → (Enter) 들기 → 잘 잡혔나 기록
  p stack_B 1  들고 있는 그릇을 선반 더미 stack_B 에 놓기 (숫자 = 이미 쌓인 개수, 생략하면 0)
  p temp_1     식탁 임시 칸에 놓기
  p U3         들고 있는 수저를 선반 칸 U3 에 수평으로 놓기 (머리 끝을 수저 구역 변에 맞춤)
  p 400 -150   식탁 (400, -150) 에 놓기 (수저는 수평으로)
  t 1          1번 물체의 '로봇이 계산한 잡는 점' 위 15 mm 를 닫은 손끝으로 가리킨다 (위치 오차 재기)
               → 손끝을 옮겨 실제 가운데에 맞추고 s (움직인 합계 = 오차, 베이스 x/y 로 환산해 기록). q = 기록 없이 끝
                 a3 / b3   A·B 손가락 쪽으로 3 mm (손잡이 옆 방향. A·B 가 어느 쪽인지 화면에 표시)
                 h3 / m3   손잡이 끝 쪽 / 머리 쪽으로 3 mm (손잡이 길이 방향)
                 x+1 / y-2 로봇 베이스 기준 (x+: 사람 쪽, y−: 선반 쪽)
  o            지금 자리에서 그리퍼 열기 (놓기)
  q / 빈 줄    끝 (들고 있지 않으면 홈으로)
각 단계에서 q 를 누르면 그 동작을 멈추고 접근점(위)으로 올라간다.

필요: 로봇(sod2 → sodreal, 펜던트 속도 낮게, 비상정지), RealSense, 컨테이너 인식 서비스(grasp: 지원 판).
실행:
  source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash
  python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/utensil_check.py
기록: ~/data/assist_arm/utensil_check/<시각>.yaml
"""
import datetime as dt
import os
from pathlib import Path
import sys
import threading

import numpy as np
import rclpy
import yaml
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assist_arm.execution import utensil_grasp as ug  # noqa: E402
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed  # noqa: E402
from assist_arm.execution.task_manager import TaskManager  # noqa: E402

CLASSES = ['rice_bowl', 'soup_bowl', 'plate', 'cup', 'spoon', 'fork']
from assist_arm.execution.executor import stack_top_offset  # noqa: E402
UTENSILS = ('spoon', 'fork')
SPEEDS = {'speed_free_mms': 60.0, 'speed_near_human_mms': 40.0, 'speed_final_approach_mms': 15.0,
          'joint_vel_dps': 20.0, 'approach_joint_vel_dps': 15.0}
STATE_KO = {0: '단독', 1: '위', 2: '아래', 3: '모름'}
WHERE_KO = {'inside_dish': '그릇 안', 'above_rim': '테두리 위', 'outside': '밖'}


class Stop(Exception):
    pass


def height_note(g):
    if g.get('flat'):
        return '평평 → 높이는 면 + 2 mm'
    return f"기울어짐 → 낮은 끝을 면에 맞춤({g.get('anchor_shift', 0.0):+.0f} mm)"


def rotate_yaw(euler, deg):
    """ZYZ 자세를 베이스 z 축 기준으로 deg 만큼 돌린 ZYZ (그리퍼를 제자리에서 돌림, + = 위에서 볼 때 반시계)."""
    from scipy.spatial.transform import Rotation
    import warnings
    if not deg:
        return list(euler)
    r = Rotation.from_euler('z', deg, degrees=True) * Rotation.from_euler('ZYZ', euler, degrees=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, b, c = r.as_euler('ZYZ', degrees=True)
    if abs(abs(b) - 180.0) < 1e-6:
        return [0.0, 180.0, float((-(a - c) + 180.0) % 360.0 - 180.0)]
    return [float(a), float(b), float(c)]


def describe(v):
    """베이스 방향 → 말 (x+: 사람 쪽, x−: 로봇 쪽, y−: 선반 쪽, y+: 선반 반대쪽)."""
    words = []
    if v[0] > 0.38:
        words.append('사람 쪽')
    elif v[0] < -0.38:
        words.append('로봇 쪽')
    if v[1] < -0.38:
        words.append('선반 쪽')
    elif v[1] > 0.38:
        words.append('선반 반대쪽')
    return '·'.join(words)


def fmt(v, n=1):
    return [round(float(x), n) for x in v]


class UtensilCheck(TaskManager):
    def run(self):
        for k, v in SPEEDS.items():
            self.set_parameters([Parameter(k, value=float(v))])
        self.set_parameters([Parameter('utensil_3d', value=True)])
        try:
            self.connect_robot()
        except TaskFailed as e:
            self.get_logger().error(str(e))
            return
        out = Path(os.path.expanduser('~/data/assist_arm/utensil_check'))
        out.mkdir(parents=True, exist_ok=True)
        self.out_path = out / f'{dt.datetime.now():%Y%m%d_%H%M%S}.yaml'
        self.records, self.dets, self.utensils = [], [], []
        print(__doc__.split('필요:')[0])
        if input('홈으로 이동할까요? [Enter / q] ').strip().lower() == 'q':
            return
        try:
            self.home()
            self.grip(False)
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
            return
        while rclpy.ok():
            words = input('\n명령 (v / vs / g N / t N / p stack_B 1 / p temp_1 / p U3 / p x y / o / q) > ').strip().split()
            if not words or words[0] == 'q':
                break
            try:
                if words[0] == 'v':
                    self.view()
                elif words[0] == 'vs':
                    self.view(shelf=True)
                elif words[0] == 'g' and len(words) == 2:
                    self.grasp(int(words[1]))
                elif words[0] == 'p' and len(words) in (2, 3):
                    self.put(words[1:])
                elif words[0] == 't' and len(words) == 2:
                    self.point(int(words[1]))
                elif words[0] == 'o':
                    self.grip(False)
                    print('  열었습니다')
                else:
                    print('  v / g N / p U3 / p x y / o / q')
            except ValueError:
                print('  입력을 확인하세요')
            except Stop:
                print('  멈췄습니다')
            except SafetyAbort:
                print('  정지 신호(/safety/stop). 해제 뒤 계속')
            except (TaskCancelled, TaskFailed) as e:
                print(f'  거부·실패: {e}')
        try:
            if self.holding:
                print('수저를 쥐고 있어 홈으로 가지 않습니다. p 로 놓거나 펜던트로 정리하세요.')
            else:
                self.home()
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
        print(f'기록 {len(self.records)}건: {self.out_path}')

    # ------------------------------------------------------------------
    def save(self, rec):
        self.records.append(rec)
        self.out_path.write_text(yaml.safe_dump(self.records, allow_unicode=True, sort_keys=False))

    def step(self, msg):
        if input(f'  {msg} [Enter / q] ').strip().lower() == 'q':
            raise Stop()

    def view(self, shelf=False):
        if self.holding:
            print('  수저를 쥐고 있어요. 먼저 p 로 놓으세요')
            return
        self.at_observe = False
        if shelf:                                    # 실행(세팅)과 같은 경로: 선반 관찰 자세 + grasp:
            self.dets = self.detect_shelf(list(UTENSILS), 'shelf_utensil_view_j')
            from assist_arm.execution.executor import utensil_zone
            from assist_arm.execution.perception_v2 import assign_shelf_utensils
            holders = (self.layout.get('storage', {}) or {}).get('holders') or {}
            inv, poses, blocked, reason = assign_shelf_utensils(self.dets, holders, utensil_zone(self.layout))
            slots = ', '.join(f"{k}={v[0]}" for k, v in inv.items() if v) or '없음'
            print(f'  가상 칸 배정: {slots}  (안 집는 수저 {blocked}개{", " + reason if reason else ""})')
        else:
            self.observe_detect()
            self.dets = self.detect_all(CLASSES)
        self.view_posx = self.posx()
        self.objs = [d for d in self.dets if d['cls'] not in UTENSILS] + [d for d in self.dets if d['cls'] in UTENSILS]
        if not self.objs:
            print('  검출 없음 (화면에 다 들어오는 곳: x 200~550, y 약 20~170)')
        rec = {'time': f'{dt.datetime.now():%H:%M:%S}', 'posx': fmt(self.posx(), 2), 'objects': []}
        for i, d in enumerate(self.objs, 1):
            if d['cls'] not in UTENSILS:
                grasp, _, opening, _ = self.grasp_pose(d['cls'], d['xyz'])
                print(f"  [{i}] {d['cls']:9s} 위치 {fmt(d['xyz'][:2])}  잡기: TCP {fmt(grasp[:3])}, "
                      f"벌림 {(opening or 0) / 10:.0f} mm")
                rec['objects'].append({'n': i, 'cls': d['cls'], 'xyz': fmt(d['xyz']), 'grasp_tcp': fmt(grasp),
                                       'open_mm': (opening or 0) / 10})
                continue
            line = d.get('line')
            info = {'n': i, 'cls': d['cls'], 'center': fmt(d['xyz'])}
            if line is None:
                print(f"  [{i}] {d['cls']} 3D 축 없음 (인식 서비스가 grasp: 를 지원하는지 확인)")
                rec['objects'].append(info)
                continue
            info.update({'pitch_deg': round(ug.pitch_deg(line['axis']), 1), 'length': round(line['length'], 1),
                         'head': fmt(line['head']), 'axis': fmt(line['axis'], 3),
                         'stack': STATE_KO.get(d.get('stack_state'), '?'), 'uncertain': bool(d.get('uncertain')),
                         'handle_width': None if not line.get('handle_width') else round(line['handle_width'], 1)})
            try:
                g = self.plan_utensil_grasp(d['cls'], d, self.dets)
                info['plan'] = {'where': g['where'], 't_from_head': round(g['t'], 1), 'tilt_deg': round(g['tilt'], 1),
                                'tip': fmt(g['tip']), 'tcp': fmt(g['tcp']), 'euler': fmt(g['euler']),
                                'open_mm': round(g['open_mm'], 1)}
                top = d['line']['head'] + g['t'] * d['line']['axis']
                info['plan_top_above_support_mm'] = round(float(top[2] - self.support_z(top[:2])), 1)
                plan = (f"잡는 점 윗면: 지지면 위 {info['plan_top_above_support_mm']:.1f} mm "
                        f"(비전 z 보정 {self.vision_dz():+.0f} 적용)\n      "
                        f"잡기: {WHERE_KO.get(g['where'], g['where'])}, 머리에서 {g['t']:.0f} mm, "
                        f"벌림 {g['open_mm']:.0f} mm, {height_note(g)}, "
                        f"숙임 {g['tilt']:.0f}°, 손끝 z {g['tip'][2]:.1f}")
            except TaskFailed as e:
                info['plan'] = str(e)
                plan = f'잡기 불가: {e}'
            flags = (' [애매 → 실행에서는 안 집음]' if d.get('uncertain') else '') + \
                    (' [아래 수저 → 위 수저 먼저]' if d.get('stack_state') == 2 else '')
            hw = f"{info['handle_width']:.0f}" if info['handle_width'] else '?'
            print(f"  [{i}] {d['cls']} 기울기 {info['pitch_deg']:+.0f}° 길이 {info['length']:.0f} 손잡이 폭 {hw} "
                  f"위아래 {info['stack']}{flags}\n      {plan}")
            rec['objects'].append(info)
        self.save(rec)

    def grasp(self, n):
        if self.holding:
            print('  이미 쥐고 있어요')
            return
        if not 1 <= n <= len(getattr(self, 'objs', [])):
            print('  먼저 v, 번호 확인')
            return
        d = self.objs[n - 1]
        if d['cls'] not in UTENSILS:
            return self.grasp_dish(n, d)
        if d.get('line') is None:
            print('  3D 축이 없는 수저')
            return
        g = self.plan_utensil_grasp(d['cls'], d, self.dets)
        c = self.item_cfg(d['cls'])
        grasp = [*g['tcp'], *g['euler']]
        pre = [g['tcp'][0], g['tcp'][1], g['tcp'][2] + float(c.get('pre_lift', 120.0)), *g['euler']]
        print(f"  TCP {fmt(grasp)}  ({WHERE_KO.get(g['where'], g['where'])}, 숙임 {g['tilt']:.0f}°)")
        va = self.speed('speed_final_approach_mms')
        self.step('접근점(잡는 점 위 120 mm)으로 갑니다')
        self.move_approach(pre, grasp, self.speed('speed_free_mms'))
        try:
            self.step(f"그리퍼를 {g['open_mm']:.0f} mm 로 좁히고 잡는 높이로 천천히 내립니다")
            self.grip(False, width=round(g['open_mm'] * 10))   # 손잡이 폭 + 여유로 미리 좁힘
            self.movel(grasp, va)
            adj = self.adjust_before_close(grasp, g, d)
            self.grip(True)
            self.holding, self.held_utensil = d['cls'], g
            self.step('들어 올립니다')
        except Stop:
            self.movel(pre, va)
            raise
        self.movel(pre, va)
        note = input('  잘 잡혔나요? (y / n / 메모) > ').strip()
        self.save({'time': f'{dt.datetime.now():%H:%M:%S}', 'grasp': n, 'cls': d['cls'], 'where': g['where'],
                   'tilt_deg': round(g['tilt'], 1), 'pitch_deg': round(g['pitch'], 1), 'tcp': fmt(grasp),
                   'tip': fmt(g['tip']), 'flat': bool(g.get('flat')), 'open_mm': round(g['open_mm'], 1),
                   'adjust': adj, 'result': note})

    def point(self, n):
        """계산한 잡는 점(수저: 손잡이 위 잡는 점, 그릇: 중심) 위 15 mm 를 수직·닫은 손끝으로 가리킨다."""
        if self.holding:
            print('  쥐고 있어요. 먼저 놓으세요')
            return
        if not 1 <= n <= len(getattr(self, 'objs', [])):
            print('  먼저 v, 번호 확인')
            return
        d = self.objs[n - 1]
        along = None
        if d['cls'] in UTENSILS and d.get('line') is not None:
            g = self.plan_utensil_grasp(d['cls'], d, self.dets)
            target = (d['line']['head'] + g['t'] * d['line']['axis'])[:2]
            yaw = g['grip_yaw']
            along = np.asarray(d['line']['axis'][:2], float)
            along = along / np.linalg.norm(along)
        else:
            target, yaw = d['xyz'][:2], 0.0
        from scipy.spatial.transform import Rotation
        side = Rotation.from_euler('ZYZ', [0.0, 180.0, yaw], degrees=True).apply([1.0, 0.0, 0.0])[:2]
        side = side / np.linalg.norm(side)               # 손가락이 닫히는 방향 (A 손가락 쪽)
        dirs = {'a': side, 'b': -side}
        if along is not None:
            dirs.update({'h': along, 'm': -along})
        print(f"  A 손가락 = {describe(side)} / B 손가락 = {describe(-side)}"
              + (f"  (손잡이 끝 = {describe(along)})" if along is not None else ''))
        tip_z = self.support_z(target) + 15.0 + (0.0 if d['cls'] in UTENSILS else
                                                (self.item_cfg(d['cls']).get('rim') or {}).get('height_mm', 0.0))
        tcp = [float(target[0]), float(target[1]), tip_z + float(self.layout.get('tip_below_tcp_mm', 72.0)),
               0.0, 180.0, float(yaw)]
        pre = tcp[:2] + [tcp[2] + 100.0] + tcp[3:]
        print(f"  가리킬 점 {fmt(target)} (손끝은 그 위 15 mm, {'손잡이' if d['cls'] in UTENSILS else '그릇 테두리 위'})")
        self.step('닫고 그 위로 갑니다')
        self.grip(True)
        self.move_approach(pre, tcp, self.speed('speed_free_mms'))
        self.movel(tcp, self.speed('speed_final_approach_mms'))
        err, jog = None, np.zeros(2)
        while True:
            across = float(jog @ side)
            hint = f'A쪽 {across:+.1f}' + (f' 손잡이끝쪽 {float(jog @ along):+.1f}' if along is not None else '')
            cmd = input(f'  이동 합계 {hint} (베이스 x {jog[0]:+.1f} y {jog[1]:+.1f})  '
                        f'(a3 b3 h3 m3 / s 기록 / q) > ').strip().lower()
            if cmd in ('s', 'q'):
                err = jog.tolist() if cmd == 's' else None
                break
            try:
                if cmd[:1] in dirs:
                    mm = float(cmd[1:])
                    step = dirs[cmd[0]] * mm
                elif cmd[:2] in ('x+', 'x-', 'y+', 'y-'):
                    mm = float(cmd[1:])
                    step = np.array([mm, 0.0]) if cmd[0] == 'x' else np.array([0.0, mm])
                else:
                    print('  a3 / b3 / h3 / m3 / x+1 / y-2 / s / q')
                    continue
            except ValueError:
                print('  숫자를 확인하세요')
                continue
            new = jog + step
            if abs(mm) > 10 or np.any(np.abs(new) > 40):
                print('  한 번 10 mm, 합계 40 mm 까지')
                continue
            tgt = [tcp[0] + new[0], tcp[1] + new[1]] + tcp[2:]
            try:
                self.movel(tgt, self.speed('speed_final_approach_mms'))
                jog = new
            except TaskFailed as e:
                print(f'  거부: {e}')
        self.movel([tcp[0] + jog[0], tcp[1] + jog[1], pre[2]] + tcp[3:], self.speed('speed_free_mms'))
        self.grip(False)
        m = self.detect_xy_affine()
        raw = target if m is None else np.linalg.solve(m[:, :2], np.asarray(target, float) - m[:, 2])
        self.save({'time': f'{dt.datetime.now():%H:%M:%S}', 'point': n, 'cls': d['cls'], 'target_xy': fmt(target),
                   'target_raw_xy': fmt(raw), 'detect_pose': str(self.g('detect_pose')),
                   'affine_used': None if m is None else m.tolist(),
                   'actual_minus_target_mm': err,
                   'err_across_toward_A_mm': None if err is None else round(float(np.dot(err, side)), 1),
                   'err_along_to_handle_end_mm': None if err is None or along is None
                   else round(float(np.dot(err, along)), 1), 'finger_A_dir': fmt(side, 3), 'posx_view': fmt(getattr(self, 'view_posx', [0] * 6), 2),
                   'line': None if d.get('line') is None else {'head': fmt(d['line']['head']),
                                                               'axis': fmt(d['line']['axis'], 4),
                                                               'length': round(d['line']['length'], 1)}})

    def grasp_dish(self, n, d):
        """그릇·접시(테두리) / 컵: 실행기와 같은 grasp_pose (인식 위치 + 실측 높이·미리 좁힘)."""
        grasp, pre, opening, held_rim = self.grasp_pose(d['cls'], d['xyz'])
        va = self.speed('speed_final_approach_mms')
        print(f"  {d['cls']} TCP {fmt(grasp)}  벌림 {(opening or 0) / 10:.0f} mm")
        self.step('접근점(잡는 점 위)으로 갑니다')
        self.move_approach(pre, grasp, self.speed('speed_free_mms'))
        try:
            self.step(f"그리퍼를 {(opening or 0) / 10:.0f} mm 로 좁히고 잡는 높이로 천천히 내립니다")
            if opening:
                self.grip(False, width=opening)
            self.movel(grasp, va)
            self.step('닫습니다')
            self.held_rim = held_rim
            self.grip(True)
            self.holding = d['cls']
            self.step('들어 올립니다')
        except Stop:
            self.movel(pre, va)
            raise
        self.movel(pre, va)
        note = input('  잘 잡혔나요? (y / n / 메모) > ').strip()
        self.save({'time': f'{dt.datetime.now():%H:%M:%S}', 'grasp': n, 'cls': d['cls'], 'tcp': fmt(grasp),
                   'open_mm': (opening or 0) / 10, 'result': note})

    def put_dish(self, args):
        item = self.holding
        storage = self.layout.get('storage', {}) or {}
        stacks, temps = storage.get('stacks', {}) or {}, storage.get('temp_slots', {}) or {}
        if args[0] in stacks:
            cfg = stacks[args[0]]
            below = int(args[1]) if len(args) > 1 else 0
            xy, z_off = list(cfg['pos'][:2]), float(cfg.get('z_mm', 0.0))
            if below:
                z_off += stack_top_offset(self, [cfg['type']] * below + [item])
        elif args[0] in temps:
            xy, z_off = list(temps[args[0]]['pos'][:2]), float(temps[args[0]].get('z_mm', 0.0))
        else:
            xy, z_off = [float(args[0]), float(args[1])], 0.0
        tgt, pre = self.place_pose(item, xy, z_off)
        va = self.speed('speed_final_approach_mms')
        print(f"  놓는 TCP {fmt(tgt)}")
        self.step('놓을 자리 위로 갑니다')
        self.move_approach(pre, tgt, self.speed('speed_free_mms'))
        try:
            self.step('내립니다')
            self.movel(tgt, va)
            self.step('엽니다')
            self.grip(False)
        except Stop:
            self.movel(pre, va)
            raise
        self.movel(pre, va)
        note = input('  잘 놓였나요? (y / n / 메모) > ').strip()
        self.save({'time': f'{dt.datetime.now():%H:%M:%S}', 'place': args, 'cls': item, 'tcp': fmt(tgt),
                   'result': note})

    def adjust_before_close(self, grasp, g, d):
        """닫기 전에 손끝 맞추기: -1 / +1 (높이), a2 / b2 (손잡이 옆, A·B 손가락 쪽), h2 / m2 (손잡이 길이).
        Enter = 닫기. 맞춘 양은 기록 (위치별 식탁 높이·비전 위치 오차 분석용)."""
        from scipy.spatial.transform import Rotation
        side = Rotation.from_euler('ZYZ', [0.0, 180.0, g['grip_yaw']], degrees=True).apply([1.0, 0.0, 0.0])[:2]
        side = side / np.linalg.norm(side)
        along = np.asarray(d['line']['axis'][:2], float)
        along = along / np.linalg.norm(along)
        print(f"  A 손가락 = {describe(side)} / B 손가락 = {describe(-side)}  (손잡이 끝 = {describe(along)})")
        dz, dxy, dyaw = 0.0, np.zeros(2), 0.0
        old_clear = self.layout.get('min_tip_clearance_mm', 2.0)
        self.layout['min_tip_clearance_mm'] = -4.0      # 벌린 손끝은 닫은 손끝보다 높아서 조금 더 내려가도 됨 (이 조정 중에만)
        try:
            while True:
                cmd = input(f'  닫기 전 조정: 높이 {dz:+.0f}, A쪽 {float(dxy @ side):+.0f}, 손잡이끝쪽 {float(dxy @ along):+.0f}, '
                            f'회전 {dyaw:+.0f}°  (-1 / +1 / a2 / b2 / h2 / m2 / r+3 r-3 / Enter = 닫기, q = 멈춤) > '
                            ).strip().lower()
                if cmd == '':
                    break
                if cmd == 'q':
                    raise Stop()
                step_yaw = 0.0
                try:
                    if cmd[0] in '+-':
                        step_z, step_xy = float(cmd), np.zeros(2)
                    elif cmd[0] == 'r':
                        step_z, step_xy, step_yaw = 0.0, np.zeros(2), float(cmd[1:])
                    elif cmd[0] in 'abhm':
                        mm = float(cmd[1:])
                        step_z = 0.0
                        step_xy = {'a': side, 'b': -side, 'h': along, 'm': -along}[cmd[0]] * mm
                    else:
                        raise ValueError
                except ValueError:
                    print('  -1 / +1 / a2 / b2 / h2 / m2 / Enter')
                    continue
                nz, nxy, nyaw = dz + step_z, dxy + step_xy, dyaw + step_yaw
                if abs(nz) > 15 or np.any(np.abs(nxy) > 20) or abs(nyaw) > 30:
                    print('  높이 ±15, 옆 ±20 mm, 회전 ±30° 까지')
                    continue
                tgt = [grasp[0] + nxy[0], grasp[1] + nxy[1], grasp[2] + nz] + rotate_yaw(list(grasp[3:]), nyaw)
                try:
                    self.movel(tgt, self.speed('speed_final_approach_mms'))
                    dz, dxy, dyaw = nz, nxy, nyaw
                except TaskFailed as e:
                    print(f'  거부: {e}')
        finally:
            self.layout['min_tip_clearance_mm'] = old_clear
        return {'dz_mm': dz, 'dyaw_deg': dyaw, 'handle_heading_deg': round(float(np.degrees(np.arctan2(along[1], along[0]))), 1),
                'dxy_base_mm': fmt(dxy), 'across_toward_A_mm': round(float(dxy @ side), 1),
                'along_to_handle_end_mm': round(float(dxy @ along), 1), 'finger_A_dir': fmt(side, 3),
                'tip_after_z': round(float(g['tip'][2] + dz), 1)}

    def put(self, args):
        if not self.holding:
            print('  쥐고 있는 것이 없어요')
            return
        if self.holding not in UTENSILS or self.held_utensil is None:
            return self.put_dish(args)
        holders = (self.layout.get('storage', {}) or {}).get('holders', {}) or {}
        xy = list(holders[args[0]]['pos'][:2]) if len(args) == 1 else [float(args[0]), float(args[1])]
        item, held = self.holding, self.held_utensil
        shape = (self.layout.get('storage', {}) or {}).get('utensil_shape') or {}
        edge = shape.get('head_edge_y_mm') if self.on_shelf(xy) else None
        pl = ug.plan_place(held, xy, self.support_z, self.layout,
                           tip_below_tcp=float(self.layout.get('tip_below_tcp_mm', 72.0)),
                           head_edge_y=edge, place_tip_z=float(self.item_cfg(item).get('place_z', 2.0)))
        tgt = [*pl['tcp'], *pl['euler']]
        pre = [pl['tcp'][0], pl['tcp'][1], pl['tcp'][2] + float(self.item_cfg(item).get('pre_lift', 120.0)),
               *pl['euler']]
        print(f"  놓는 TCP {fmt(tgt)}  수평 보정 {pl['level_angle']:.0f}°, 손끝 z {pl['tip'][2]:.1f}")
        va = self.speed('speed_final_approach_mms')
        self.step('놓을 자리 위로 갑니다 (수저를 수평으로 돌린 자세)')
        self.move_approach(pre, tgt, self.speed('speed_free_mms'))
        try:
            self.step('내립니다')
            self.movel(tgt, va)
            self.step('엽니다')
            self.grip(False)
        except Stop:
            self.movel(pre, va)
            raise
        self.movel(pre, va)
        note = input('  수평으로 잘 놓였나요? (y / n / 메모) > ').strip()
        self.save({'time': f'{dt.datetime.now():%H:%M:%S}', 'place': args, 'cls': item,
                   'level_deg': round(pl['level_angle'], 1), 'tcp': fmt(tgt), 'result': note})


def main():
    rclpy.init()
    node = UtensilCheck()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.run()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
