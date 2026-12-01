"""실물 집기 보정 도구 (작업 3번, 2026-11-29 Claude).

task_manager 와 같은 집기 계산(robot_io.grasp_pose / place_pose)과 같은 안전 검사(손끝 높이 하한,
접근 IK 검사, /safety/stop·pause)를 그대로 쓰고, 한 단계씩 멈추며 높이·위치를 1 mm 단위로 조정한다.
table_layout.yaml 은 고치지 않는다. 기록 파일에 '이 값으로 바꾸라'는 제안만 남긴다.

대상 (프롬프트에 입력)
  stack_A 2                  보관 더미(stack_A/B/C)에 n개가 쌓였을 때 맨 위 집기
  U1                         선반 수저 칸 (U1~U6)
  temp_1 rice_bowl           임시 칸에 놓인 식기
  table rice_bowl 400 50     식탁 위 단독 식기 (중심 x y, mm)
  table soup_bowl/rice_bowl 400 50   식탁 위 포갬: 밥그릇 위 국그릇을 집기 (위/아래)

한 대상의 단계
  1) 접근점(집기 높이 + pre_lift) → 2) 집기 높이 + 30 mm 에서 멈춤 → 3) Enter 로 집기 높이까지 하강
  그 뒤 명령:
    +1 / -2      손끝 높이 조정 (mm, 위 +)        x+2 / y-1   베이스 좌표 xy 조정 (mm)
    c            그리퍼 닫기                       o           그리퍼 열기 (집기 폭)
    u            접근점으로 들어 올리기            d           다시 집기 높이(+조정)로 내리기
    r            제자리에 다시 놓기 (같은 조정값, 놓은 뒤 접근점)
    s            지금 조정값을 기록                q           접근점으로 올린 뒤 이 대상 끝
    lim -6       손끝 하한 변경 (-8~2 mm, 기본 2, 이 실행 중에만). 기준은 닫은 손끝이 지지면에 닿는 높이
  끝: 빈 줄 또는 'exit' → 홈으로

실행 (실물: sod2 → sodreal, 펜던트 속도 낮게, 비상정지를 손에)
  source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash
  python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/grasp_calib.py
  # 시험: ... grasp_calib.py --ros-args -p dry_run:=true
기록: ~/data/assist_arm/grasp_calib/<시각>.yaml
"""
import datetime as dt
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import rclpy
import yaml
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # assist_arm 소스 (설치본보다 먼저)
from assist_arm.execution.executor import stack_top_offset  # noqa: E402
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed  # noqa: E402
from assist_arm.execution.task_manager import TaskManager  # noqa: E402

CALIB_SPEEDS = {'speed_free_mms': 60.0, 'speed_near_human_mms': 40.0, 'speed_final_approach_mms': 15.0,
                'joint_vel_dps': 20.0, 'approach_joint_vel_dps': 15.0}
HOVER_MM = 30.0
MAX_ADJ_MM = 30.0           # 한 대상에서 높이 조정 누적 한도 (잘못 입력 방지)
MAX_ADJ_XY_MM = 80.0        # xy 누적 한도 (수저는 잡는 점이 칸 좌표에서 수십 mm 떨어질 수 있음)


def parse_target(layout, words):
    """→ dict(name, item, xyz, z_offset, n, kind) 또는 ValueError"""
    storage = layout.get('storage', {}) or {}
    stacks, holders, temps = storage.get('stacks', {}), storage.get('holders', {}), storage.get('temp_slots', {})
    name = words[0]
    if name in stacks:
        cfg = stacks[name]
        n = int(words[1]) if len(words) > 1 else 1
        if not 1 <= n <= int(cfg.get('max', 3)):
            raise ValueError(f'{name} 개수는 1~{cfg.get("max", 3)}')
        inv = [cfg['type']] * n
        return {'name': f'{name}x{n}', 'slot': f'stacks.{name}', 'item': cfg['type'], 'xyz': [*cfg['pos'][:2], 0.0], 'kind': 'stack',
                'n': n, 'z_offset': float(cfg.get('z_mm', 0.0)), 'stack': inv}
    if name in holders:
        cfg = holders[name]
        return {'name': name, 'slot': f'holders.{name}', 'item': cfg['type'], 'xyz': [*cfg['pos'][:2], 0.0], 'kind': 'holder', 'n': 1,
                'z_offset': float(cfg.get('z_mm', 0.0)), 'stack': [cfg['type']]}
    if name in temps:
        if len(words) < 2:
            raise ValueError('임시 칸은 식기 종류도 적어 주세요 (예: temp_1 rice_bowl)')
        cfg = temps[name]
        return {'name': f'{name}:{words[1]}', 'slot': f'temp_slots.{name}', 'item': words[1], 'xyz': [*cfg['pos'][:2], 0.0], 'kind': 'temp',
                'n': 1, 'z_offset': float(cfg.get('z_mm', 0.0)), 'stack': [words[1]]}
    if name == 'table':
        if len(words) != 4:
            raise ValueError('table <종류 또는 위/아래> <x> <y>')
        parts = words[1].split('/')
        stack = list(reversed(parts))                  # 아래 → 위
        return {'name': f'table:{words[1]}@{words[2]},{words[3]}', 'item': parts[0],
                'xyz': [float(words[2]), float(words[3]), 0.0], 'kind': 'table_stack' if len(parts) > 1 else 'table',
                'n': len(parts), 'z_offset': 0.0, 'stack': stack}
    raise ValueError(f'모르는 대상: {name}')


def suggestion(layout, target, dz, dxy, base_dz=None):
    """조정값 → table_layout.yaml 에 반영할 제안 문장 목록.
    base_dz: 같은 자리 1단에서 기록한 dz. 2단 이상은 1단 보정을 뺀 나머지만 포갬 높이 차이다."""
    item = target['item']
    cfg = {**layout['items'].get('default', {}), **layout['items'].get(item, {})}
    out = []
    if target['n'] == 1:
        if cfg.get('rim'):
            out.append(f"items.{item}.rim.depth_mm: {cfg['rim']['depth_mm']} → {cfg['rim']['depth_mm'] - dz:g}"
                       ' (테두리에서 잡는 깊이)')
        else:
            out.append(f"items.{item}.grasp_z: {cfg.get('grasp_z')} → {float(cfg.get('grasp_z', 40.0)) + dz:g}")
        if target['kind'] in ('stack', 'holder', 'temp') and dz:
            out.append(f"(또는 storage.{target['slot']}.z_mm 를 {dz:+g} — 지지면 높이 차이라면)")
    else:
        below, above = target['stack'][-2], target['stack'][-1]
        rows = layout.get('storage', {}).get('stack_height_mm', {})
        old = rows.get(above, {}).get(below)
        levels = target['n'] - 1
        if base_dz is None:
            out.append(f'(지금 설정으로 잰 같은 자리 1단 기록이 없어 포갬 높이를 계산하지 않음: dz {dz:+g} 그대로 기록. '
                       '1단을 먼저 재세요)')
        else:
            new = (old if old is not None else 0.0) + (dz - base_dz) / levels
            out.append(f'storage.stack_height_mm.{above}.{below}: {old} → {new:g} '
                       f'(1단 dz {base_dz:+g} 를 뺀 값, {levels}단 평균)')
    if np.any(np.abs(dxy) > 0):
        out.append(f'xy 조정 {dxy.tolist()} mm — 자리 좌표(pos)나 테두리 반경(shelf_grip_radius_mm) 확인')
    return out


class GraspCalib(TaskManager):
    def run(self):
        for k, v in CALIB_SPEEDS.items():
            self.set_parameters([Parameter(k, value=float(v))])
        try:
            self.connect_robot()
        except TaskFailed as error:
            self.get_logger().error(str(error))
            return
        out_dir = Path(os.path.expanduser(os.environ.get('GRASP_CALIB_DIR', '~/data/assist_arm/grasp_calib')))
        out_dir.mkdir(parents=True, exist_ok=True)
        self.out_path = out_dir / f'{dt.datetime.now():%Y%m%d_%H%M%S}.yaml'
        self.records = []
        print(__doc__.split('실행 (')[0])
        print(f'속도 {CALIB_SPEEDS}  기록 {self.out_path}')
        if not self.ask('홈 자세로 이동할까요? [Enter=예 / q=종료] '):
            return
        try:
            self.home()
            self.grip(False)
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
            return
        while rclpy.ok():
            line = input('\n대상 (예: stack_B 1 / U1 / table rice_bowl 400 50, 빈 줄=끝) > ').strip()
            if line in ('', 'exit'):
                break
            try:
                target = parse_target(self.layout, line.split())
            except (ValueError, KeyError, IndexError) as e:
                print(f'입력 오류: {e}')
                continue
            try:
                self.session(target)
            except SafetyAbort:
                print('정지 신호(/safety/stop). 해제 뒤 다시 대상을 입력하세요.')
                while rclpy.ok() and self.stop_flag:
                    time.sleep(0.1)
            except (TaskCancelled, TaskFailed) as e:
                print(f'중단: {e}')
        try:
            if self.holding is None:
                self.home()
            else:
                print('식기를 쥐고 있어 홈으로 가지 않습니다. 펜던트로 정리해 주세요.')
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
        print(f'기록 {len(self.records)}건: {self.out_path}')

    @staticmethod
    def ask(prompt):
        return input(prompt).strip().lower() not in ('q', 'n')

    def base_dz(self, t):
        """같은 자리(slot)·같은 종류의 1단 기록 dz (이번 실행 우선, 없으면 기록 폴더의 최신 파일)"""
        if t['n'] == 1 or 'slot' not in t:
            return None
        key = t['name'].split('x')[0]
        files = sorted(self.out_path.parent.glob('*.yaml'))
        recs = []
        for f in files:
            if f != self.out_path:
                try:
                    recs += yaml.safe_load(f.read_text()) or []
                except (OSError, yaml.YAMLError):
                    pass
        recs += self.records
        ref = self.layout_ref(t['item'])
        hits = [r for r in recs if r.get('target') == f'{key}x1' and r.get('item') == t['item']
                and r.get('layout_ref') == ref]       # 설정(깊이·높이)이 바뀐 뒤의 1단 기록만 기준으로 쓴다
        return float(hits[-1]['dz_mm']) if hits else None

    def layout_ref(self, item):
        rim = (self.layout['items'].get(item) or {}).get('rim') or {}
        cfg = self.layout['items'].get(item) or {}
        return {'height_mm': rim.get('height_mm'), 'depth_mm': rim.get('depth_mm'), 'grasp_z': cfg.get('grasp_z')}

    def load(self):
        """관절 토크·외력 토크·툴 힘 (실물만). 10 Hz 갱신이라 멈춘 뒤 0.5 s 기다려 읽는다"""
        if self.dr is None:
            return None
        time.sleep(0.5)
        out = {}
        for key, fn in (('joint_torque_nm', 'get_joint_torque'), ('external_torque_nm', 'get_external_torque'),
                        ('tool_force', 'get_tool_force')):
            try:
                out[key] = [round(float(v), 2) for v in list(getattr(self.dr, fn)())[:6]]
            except Exception as e:  # noqa: BLE001
                out[key] = f'읽기 실패: {e}'
        return out

    def save(self):
        self.out_path.write_text(yaml.safe_dump(self.records, allow_unicode=True, sort_keys=False))

    def session(self, t):
        if self.holding:
            print(f'{self.holding} 를 쥐고 있어요. 먼저 펜던트로 내려놓고 그리퍼를 열어 주세요.')
            return
        item = t['item']
        z_off = t['z_offset'] + (stack_top_offset(self, t['stack']) if t['n'] > 1 else 0.0)
        grasp, pre, opening, held_rim = self.grasp_pose(item, t['xyz'], z_off)
        grasp, pre = np.array(grasp), np.array(pre)
        tip = grasp[2] - float(self.layout.get('tip_below_tcp_mm', 72.0))
        print(f"[{t['name']}] {item}  집기 TCP {np.round(grasp, 1).tolist()}  손끝 z {tip:.1f}  "
              f"벌림 {opening}  더미 보정 {z_off:+.1f} mm")
        dz, dxy = 0.0, np.zeros(2)
        loads = {}
        base = self.base_dz(t)
        vf, va = self.speed('speed_free_mms'), self.speed('speed_final_approach_mms')

        def pose(extra_z=0.0):
            p = grasp.copy()
            p[:2] += dxy
            p[2] += dz + extra_z
            return p.tolist()

        def lift():
            p = pre.copy()
            p[:2] += dxy
            return p.tolist()

        hover = pose(HOVER_MM)
        if not self.ask(f'접근점 → 집기 위 {HOVER_MM:g} mm 로 갑니다 [Enter / q] '):
            return
        self.move_approach(pre.tolist(), hover, vf)
        if opening:
            self.grip(False, width=opening)
        if not self.ask('집기 높이까지 천천히 내립니다 [Enter / q] '):
            self.movel(lift(), vf)
            return
        self.movel(pose(), va)
        while rclpy.ok():
            cmd = input(f'  조정 z {dz:+.0f} xy {dxy.tolist()} > ').strip().lower()
            try:
                if cmd and (cmd[0] in '+-' or cmd[:2] in ('x+', 'x-', 'y+', 'y-')):
                    axis = 'z' if cmd[0] in '+-' else cmd[0]
                    try:
                        mm = float(cmd if axis == 'z' else cmd[1:])
                    except ValueError:
                        print('  숫자를 다시 입력하세요 (예: -2, x+1.5)')
                        continue
                    ndz = dz + mm if axis == 'z' else dz
                    ndxy = dxy + (np.array([mm, 0.0]) if axis == 'x' else np.array([0.0, mm]) if axis == 'y'
                                  else 0.0)
                    if abs(mm) > 10 or abs(ndz) > MAX_ADJ_MM or np.any(np.abs(ndxy) > MAX_ADJ_XY_MM):
                        print(f'  한 번 10 mm, 누적 높이 {MAX_ADJ_MM:g} mm · xy {MAX_ADJ_XY_MM:g} mm 까지')
                        continue
                    old = (dz, dxy)
                    dz, dxy = ndz, ndxy
                    try:
                        self.movel(pose(), va)
                    except TaskFailed:
                        dz, dxy = old            # 거부되면 로봇이 안 움직였으므로 조정값도 되돌린다
                        raise
                elif cmd == 'c':
                    loads['before_close'] = self.load()
                    self.grip(True)
                    self.holding, self.held_rim = item, held_rim     # 열 때 지워지므로 닫을 때마다 다시
                elif cmd == 'o':
                    self.grip(False, width=opening) if opening else self.grip(False)
                elif cmd == 'u':
                    self.movel(lift(), va if self.holding else vf)
                    if self.holding:
                        loads['lifted'] = self.load()
                        if loads.get('lifted') and isinstance(loads['lifted'].get('joint_torque_nm'), list):
                            print('  들어 올린 뒤 관절 토크 N·m', loads['lifted']['joint_torque_nm'])
                elif cmd == 'd':
                    self.move_approach(lift(), pose(), vf)
                    self.movel(pose(), va)
                elif cmd == 'r':
                    if self.holding != item:
                        print('  쥐고 있지 않아요 (c 로 닫은 뒤)')
                        continue
                    tgt, ppre = self.place_pose(item, np.asarray(t['xyz'][:2]) + dxy, z_off + dz)
                    self.move_approach(ppre, tgt, va)
                    self.movel(tgt, va)
                    self.grip(False)
                    self.movel(ppre, va)
                    print('  놓았습니다 (접근점). d 로 다시 내려가 반복할 수 있어요')
                elif cmd == 's':
                    rec = {'time': f'{dt.datetime.now():%H:%M:%S}', 'target': t['name'], 'item': item,
                           'kind': t['kind'], 'n': t['n'], 'dz_mm': float(dz), 'dxy_mm': dxy.tolist(),
                           'tcp': [round(v, 2) for v in pose()],
                           'tip_z_mm': round(pose()[2] - float(self.layout.get('tip_below_tcp_mm', 72.0)), 2),
                           'suggest': suggestion(self.layout, t, dz, dxy, base), 'load': dict(loads),
                           'layout_ref': self.layout_ref(item),
                           'min_tip_clearance_mm': float(self.layout.get('min_tip_clearance_mm', 2.0))}
                    if self.dr is not None:
                        rec['posx_actual'] = [round(float(v), 2) for v in self.posx()]
                    self.records.append(rec)
                    self.save()
                    print('  기록:', *rec['suggest'], sep='\n    ')
                elif cmd.startswith('lim'):
                    try:
                        v = float(cmd[3:])
                    except ValueError:
                        print(f"  지금 하한: 지지면 위 {self.layout.get('min_tip_clearance_mm', 2.0)} mm. 예: lim 0")
                        continue
                    if not -8.0 <= v <= 2.0:
                        print('  -8~2 mm 만 허용')
                        continue
                    if v < 0:
                        print('  주의: 하한은 *닫은* 손끝이 닿는 높이 기준. RG2 는 벌리면 손끝이 올라가서 벌린 채로는 더 내려가도 되지만,'
                              '\n        이 높이에서 닫으면 손끝이 내려오며 지지면을 누를 수 있어요. -1 씩, 닿기 직전까지만.')
                    self.layout['min_tip_clearance_mm'] = v
                    print(f'  손끝 하한 → 지지면 위 {v:g} mm (이 도구 실행 중에만, 설정 파일은 그대로)')
                elif cmd == 'q':
                    self.movel(lift(), va if self.holding else vf)
                    if self.holding:
                        print('  아직 쥐고 있어요. 펜던트로 내려놓은 뒤 다음 대상을 고르세요 (다음엔 q 전에 r).')
                    return
                elif cmd:
                    print('  +n -n x±n y±n c o u d r s q  lim <-8~2>')
            except TaskFailed as e:          # 높이 하한·IK 등: 움직이지 않고 계속
                print(f'  거부: {e}')


def main():
    rclpy.init()
    node = GraspCalib()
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
