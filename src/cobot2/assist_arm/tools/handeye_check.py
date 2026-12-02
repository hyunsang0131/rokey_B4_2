"""손눈 보정 확인 도구 (2026-11-29 Claude). 새 행렬(TCP 174 기준)과 예전 행렬을 같은 인식 결과로 비교한다.

순서
  1) p 400 50      로봇 손끝이 식탁 (400, 50) 위 40 mm 를 가리킨다 → 그 아래에 그릇 중심을 맞춰 놓는다
  2) v             식탁 관찰 자세로 가서 인식 서비스(all:)를 부르고, 검출마다 새·예전 행렬의 베이스 좌표와
                   정답(마지막으로 가리킨 xy)과의 오차를 보여 준다
  3) s             마지막 결과를 기록
  그 밖: t x y (정답 xy 직접 지정), q / 빈 줄 (홈으로 끝)

z 정답: 인식 서비스는 상자 중심의 깊이 = 그릇 안쪽 바닥. 식탁 높이 + (바깥 높이 − 안쪽 깊이)로 비교한다.
필요: 은상 인식 서비스 /assist/get_3d_position (all: 형식, 새 모델), 로봇 sod2 → sodreal, 펜던트 속도 낮게.
실행:
  source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash
  python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/handeye_check.py
기록: ~/data/assist_arm/handeye_check/<시각>.yaml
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
from assist_arm.common.geometry import load_gripper2cam, transform_to_base  # noqa: E402,F401
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed  # noqa: E402
from assist_arm.execution.task_manager import TaskManager  # noqa: E402

CLASSES = ['rice_bowl', 'soup_bowl', 'plate', 'cup']
SPEEDS = {'speed_free_mms': 60.0, 'speed_final_approach_mms': 20.0, 'joint_vel_dps': 20.0,
          'approach_joint_vel_dps': 15.0}
POINT_ABOVE_MM = 40.0


class HandeyeCheck(TaskManager):
    def run(self):
        for k, v in SPEEDS.items():
            self.set_parameters([Parameter(k, value=float(v))])
        try:
            self.connect_robot()
        except TaskFailed as e:
            self.get_logger().error(str(e))
            return
        self.T_new = load_gripper2cam('')
        self.T_old = load_gripper2cam('robot_control')
        out = Path(os.path.expanduser('~/data/assist_arm/handeye_check'))
        out.mkdir(parents=True, exist_ok=True)
        self.out_path = out / f'{dt.datetime.now():%Y%m%d_%H%M%S}.yaml'
        self.records, self.truth, self.last = [], None, None
        print(__doc__.split('실행:')[0])
        print('새 행렬 t', np.round(self.T_new[:3, 3], 1), ' 예전 t', np.round(self.T_old[:3, 3], 1))
        if input('홈으로 이동할까요? [Enter / q] ').strip().lower() == 'q':
            return
        try:
            self.home()
            self.grip(True)                      # 닫은 손끝으로 가리킨다
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
            return
        while rclpy.ok():
            words = input('\n명령 (p x y / v / t x y / s / q) > ').strip().split()
            if not words or words[0] == 'q':
                break
            try:
                cmd = words[0]
                if cmd == 'p' and len(words) == 3:
                    self.point(float(words[1]), float(words[2]))
                elif cmd == 't' and len(words) == 3:
                    self.truth = [float(words[1]), float(words[2])]
                    print(f'  정답 xy = {self.truth}')
                elif cmd == 'v':
                    self.view()
                elif cmd == 's':
                    if self.last is None:
                        print('  먼저 v')
                        continue
                    self.records.append(self.last)
                    self.out_path.write_text(yaml.safe_dump(self.records, allow_unicode=True, sort_keys=False))
                    print(f'  기록 {len(self.records)}건 → {self.out_path}')
                else:
                    print('  p x y / v / t x y / s / q')
            except ValueError:
                print('  숫자를 확인하세요')
            except SafetyAbort:
                print('  정지 신호(/safety/stop). 해제 뒤 계속')
            except (TaskCancelled, TaskFailed) as e:
                print(f'  거부·실패: {e}')
        try:
            self.home()
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            print(f'홈 이동 실패: {e}')
        print(f'기록 {len(self.records)}건: {self.out_path}')

    def point(self, x, y):
        tip = self.table_z + POINT_ABOVE_MM
        z = self.tcp_z_for_tip(tip)
        target = [x, y, z, 0.0, 180.0, 0.0]
        pre = [x, y, z + 80.0, 0.0, 180.0, 0.0]
        self.move_approach(pre, target, self.speed('speed_free_mms'))
        self.movel(target, self.speed('speed_final_approach_mms'))
        self.truth = [x, y]
        print(f'  손끝이 ({x:g}, {y:g}) 위 {POINT_ABOVE_MM:g} mm. 그 아래에 그릇 중심을 맞춰 놓고 v')

    def detect_xy_fixed(self, cam, cur, plane):
        from assist_arm.common.geometry import rim_plane_xy
        if plane is None:
            return transform_to_base(cam, self.T_new, cur)[:2]
        return rim_plane_xy(cam, self.T_new, cur, plane)

    def view(self):
        self.at_observe = False
        # 인식 자세가 A·B 둘이면 정답 위치 쪽 자세 (y ≥ 0 → 첫 번째, y < 0 → 두 번째).
        # 12-01 table_detect_adaptive 면 식탁 전체가 보이는 첫 자세(table_top) 하나로
        two = self.truth is not None and self.truth[1] < 0 and not self.adaptive_cfg()
        self.observe_detect(view=1 if two else 0)
        cur = self.posx()
        flat = list(self._call_detect('all:' + ','.join(CLASSES)))
        items = self.layout['items']
        dets = []
        for i in range(0, len(flat) - 5, 6):
            x, y, z, score, k, _fill = flat[i:i + 6]
            cls = CLASSES[int(k)]
            new = transform_to_base([x, y, z], self.T_new, cur)
            old = transform_to_base([x, y, z], self.T_old, cur)
            plane = self.rim_plane_z(cls, new[2])
            fixed = self.detect_xy_fixed([x, y, z], cur, plane)
            rim = (items.get(cls) or {}).get('rim') or {}
            floor = (self.table_z + rim['height_mm'] - rim['inner_depth_mm']) if 'inner_depth_mm' in rim else None
            d = {'cls': cls, 'score': round(float(score), 3), 'camera_mm': [round(float(v), 1) for v in (x, y, z)],
                 'base_new': [round(float(v), 1) for v in new], 'base_old': [round(float(v), 1) for v in old],
                 'expected_floor_z': None if floor is None else round(floor, 1),
                 'base_new_rim_plane_xy': [round(float(v), 1) for v in fixed]}
            if self.truth is not None:
                d['truth_xy'] = list(self.truth)
                d['err_new_xy'] = round(float(np.hypot(*(new[:2] - self.truth))), 1)
                d['err_old_xy'] = round(float(np.hypot(*(old[:2] - self.truth))), 1)
                d['err_fixed_xy'] = round(float(np.hypot(*(np.asarray(fixed) - self.truth))), 1)
            dets.append(d)
            msg = f"  {cls:9s} {d['score']:.2f}  새 {d['base_new']}  예전 {d['base_old']}"
            if 'err_new_xy' in d:
                msg += (f"  xy 오차: 실행 계산(새+테두리 높이) {d['err_fixed_xy']} · 새 {d['err_new_xy']}"
                        f" · 예전 {d['err_old_xy']} mm")
            if floor is not None:
                msg += f"  z 기대(안쪽 바닥) {floor:.1f}"
            print(msg)
        if not dets:
            print('  검출 없음 (인식 서비스·모델 확인)')
        self.last = {'time': f'{dt.datetime.now():%H:%M:%S}', 'posx': [round(float(v), 2) for v in cur],
                     'detections': dets}


def main():
    rclpy.init()
    node = HandeyeCheck()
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
