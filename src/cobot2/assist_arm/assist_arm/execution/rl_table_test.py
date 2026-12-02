"""RL 실물 시험 노드 (2026-12-02). 선반 식기 → 고른 자리에 세팅 → 다시 선반으로 정리.

task_manager 와 같은 TaskManager 를 그대로 쓴다 (실물에서 맞춘 인식·집기·놓기 전부: 다시 보기 인식, 집기 직전 다시 보기,
수저 3D 축 집기·끝 잡기·쥔 수저 재기, 테두리 높이 보정 등). 계획은 planner_mode(기본 rl = 정책 L2 s96).
세팅 전에 선반 수저 구역을 인식해 U1~U6 을 다시 배정한다(shelf_perception). 그릇 더미는 DB 재고를 믿는다.

자리: table_layout.yaml seat_presets 의 1·2·3 (배치도). 고른 자리만 1, 2, … 로 다시 번호를 매겨 플래너에 넘긴다.

명령 (다른 터미널에서):
  ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'set 1 3'}"   # 자리 1·3 세팅
  ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'clear'}"     # 세팅한 자리 정리
  ... "{data: 'seed'}"   선반 재고를 rl_test_inventory 로 다시 넣음 (선반을 손으로 다시 채운 뒤)
  ... "{data: 'inv'}"    지금 DB 재고 보기
  ... "{data: 'home'}"   홈으로
  ... "{data: 'scan'}"   식탁 관찰 스냅샷만 (/table/snapshot → 호연 world_bridge 가 물체 위치 DB 에 반영)
  ... "{data: 'stop'}"   지금 동작 취소 (다음 명령을 기다림)
파라미터: seats ('' 또는 '1,3' → 시작하자마자 세팅), seed (시작 때 재고 넣기, 기본 true),
         speed (slow | normal | full, 기본 normal = utensil_check 와 같음),
         world_snapshot (세팅·정리 뒤 식탁 스냅샷 발행 + seed 때 world_bridge 식탁 기록 지우기, 기본 false)
"""
import os
import queue
import threading
import time

import rclpy
import yaml
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.parameter import Parameter
from std_msgs.msg import String
from std_srvs.srv import Trigger

from assist_arm.execution.executor import load_seats, run_plan
from assist_arm.execution.skills import scan_scene
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed
from assist_arm.execution.task_manager import TaskManager

SPEEDS = {'slow': {'speed_free_mms': 60.0, 'speed_near_human_mms': 40.0, 'speed_final_approach_mms': 15.0,
                   'joint_vel_dps': 20.0, 'approach_joint_vel_dps': 15.0},
          'normal': {'speed_free_mms': 180.0, 'speed_near_human_mms': 80.0, 'speed_final_approach_mms': 25.0,
                     'joint_vel_dps': 45.0, 'approach_joint_vel_dps': 30.0},
          'full': {}}
NAMES = {'soup_bowl': '국', 'rice_bowl': '밥', 'plate': '접시', 'spoon': '숟가락', 'fork': '포크'}


def parse_seats(text, presets):
    """'1,3' / '1 3' → [1, 3]. 모르는 번호·중복이면 ValueError."""
    nums = [int(t) for t in str(text).replace(',', ' ').split()]
    if not nums:
        raise ValueError('자리 번호가 없어요')
    bad = [n for n in nums if n not in presets]
    if bad or len(set(nums)) != len(nums):
        raise ValueError(f'자리 번호를 확인해 주세요: {nums} (가능: {sorted(presets)})')
    return nums


def seat_presets(layout):
    return {int(k): [float(v) for v in xy[:2]] for k, xy in (layout.get('seat_presets') or {}).items()}


class RLTableTest(TaskManager):
    def __init__(self):
        super().__init__()
        self.declare_parameter('seats', '', ParameterDescriptor(dynamic_typing=True))   # '3' 은 정수로 들어옴
        self.declare_parameter('seed', True)
        self.declare_parameter('speed', 'normal')
        self.declare_parameter('connect_retry_sec', 60.0)
        self.declare_parameter('world_snapshot', False)
        self.world_reset_cli = self.create_client(Trigger, '/assist/world/reset_table')
        self.commands = queue.Queue()
        self.create_subscription(String, '/rl_test/command', self._on_command, 10)
        self.presets = seat_presets(self.layout)
        self.chosen = []

    def _on_command(self, msg):
        text = msg.data.strip()
        if text == 'stop':
            self.cancel_flag = True
            self.get_logger().warn('[RL 시험] 취소 요청')
            return
        self.commands.put(text)

    # ------------------------------------------------------------------ 준비
    def _connect(self):
        deadline = time.monotonic() + float(self.g('connect_retry_sec'))
        while rclpy.ok():
            try:
                self.connect_robot()
                return True
            except Exception as e:  # noqa: BLE001  (드라이버가 아직 안 뜸)
                if time.monotonic() > deadline:
                    self.get_logger().error(f'[RL 시험] 로봇 연결 실패: {e}')
                    return False
                self.get_logger().info(f'[RL 시험] 로봇 기다리는 중… ({e})')
                time.sleep(3.0)
        return False

    def seed(self):
        inv = self.layout.get('rl_test_inventory') or {}
        for loc in list(self.db.inventory()):
            self.db.inventory_set(loc, [])
        for loc, items in inv.items():
            self.db.inventory_set(loc, list(items))
        self.shelf_db_synced = False                    # 다음 세팅·정리에서 선반을 보고 실제 재고로 맞춘다
        self.get_logger().info('[RL 시험] 선반 재고를 rl_test_inventory 로 넣었어요 (실제 선반은 처음 세팅·정리 때 보고 맞춤)')
        if self.g('world_snapshot'):                     # 호연 물체 위치 DB: 식탁 위 기록만 지움 (선반은 위 재고를 따라감)
            if self.world_reset_cli.wait_for_service(timeout_sec=3.0):
                self.world_reset_cli.call_async(Trigger.Request())
                self.get_logger().info('[RL 시험] world_bridge 식탁 기록 지움')
            else:
                self.get_logger().warn('[RL 시험] world_bridge 가 없어 식탁 기록은 그대로')
        self.show_inventory()

    def show_inventory(self):
        inv = self.db.inventory()
        lines = [f'  {loc:8s} {" + ".join(NAMES.get(i, i) for i in items) or "(비어 있음)"}'
                 for loc, items in sorted(inv.items()) if items]
        self.get_logger().info('[RL 시험] DB 재고 (아래 → 위)\n' + '\n'.join(lines or ['  없음']))

    # ------------------------------------------------------------------ 세팅·정리
    def set_table(self, nums):
        xy = [self.presets[n] for n in nums]
        path = os.path.expanduser(self.g('seats_file'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:                      # 정리(load_seats)가 같은 자리를 쓴다
            yaml.safe_dump({'seats': xy, 'presets': nums, 'saved': time.strftime('%Y-%m-%d %H:%M:%S')}, f)
        self.chosen = nums
        self.get_logger().info(f'[RL 시험] 자리 {nums} 세팅 시작 (플래너 {self.g("planner_mode")})')
        seats = {i: {'xy': list(p), 'state': 'EMPTY'} for i, p in enumerate(xy, start=1)}
        return run_plan(self, 'set_table', seats=seats)

    def clear(self):
        seats = load_seats(self)
        if not seats:
            raise TaskFailed('저장된 자리가 없어요. 먼저 set 으로 세팅해 주세요')
        self.get_logger().info(f'[RL 시험] 자리 {self.chosen or list(seats)} 정리 시작')
        return run_plan(self, 'clear', seats=seats)

    def do(self, text):
        words = text.split()
        if not words:
            return
        cmd = words[0]
        t0 = time.monotonic()
        if cmd == 'set':
            status = self.set_table(parse_seats(' '.join(words[1:]), self.presets))
        elif cmd == 'clear':
            status = self.clear()
        elif cmd == 'seed':
            self.seed()
            return
        elif cmd == 'inv':
            self.show_inventory()
            return
        elif cmd == 'home':
            self.home()
            return
        elif cmd == 'scan':
            self.snapshot_table(force=True)
            self.home()
            return
        else:
            self.get_logger().warn(f'[RL 시험] 모르는 명령: {text!r} (set 1 3 / clear / seed / inv / home / stop)')
            return
        self.get_logger().info(f'[RL 시험] {cmd} 결과 {status}, {time.monotonic() - t0:.1f} s')
        self.show_inventory()
        self.snapshot_table()
        self.home()

    def snapshot_table(self, force=False):
        """식탁을 보고 /table/snapshot 발행 (호연 world_bridge 가 물체 위치를 맞춤). 실패해도 시험은 계속."""
        if not (force or self.g('world_snapshot')):
            return
        try:
            scan_scene(self, {})
            n = len((getattr(self, 'snapshot', None) or {}).get('objects', []))
            self.get_logger().info(f'[RL 시험] 식탁 스냅샷 발행: {n}개')
        except TaskFailed as e:
            self.get_logger().warn(f'[RL 시험] 식탁 스냅샷 실패: {e}')

    def run(self):
        speed = SPEEDS.get(str(self.g('speed')), SPEEDS['normal'])
        if speed:
            self.set_parameters([Parameter(k, value=float(v)) for k, v in speed.items()])
        if not self._connect():
            return
        try:
            self.home()
            self.grip(False)
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            self.get_logger().error(f'[RL 시험] 홈 이동 실패: {e}')
            return
        if self.g('seed'):
            self.seed()
        if str(self.g('seats')).strip():
            self.commands.put('set ' + str(self.g('seats')))
        self.get_logger().info('[RL 시험] 명령 기다리는 중: set 1 3 / clear / seed / inv / home / stop '
                               '(/rl_test/command)')
        while rclpy.ok():
            try:
                text = self.commands.get(timeout=0.2)
            except queue.Empty:
                continue
            self.busy, self.cancel_flag = True, False
            try:
                self.do(text)
            except ValueError as e:
                self.get_logger().warn(f'[RL 시험] {e}')
            except SafetyAbort:
                self.get_logger().error('[RL 시험] 정지 신호(/safety/stop). 해제 뒤 다시 명령')
            except TaskCancelled:
                self.get_logger().warn('[RL 시험] 취소했어요')
            except TaskFailed as e:
                self.get_logger().error(f'[RL 시험] 실패: {e}')
                self.show_inventory()
            finally:
                self.busy = False


def main(args=None):
    rclpy.init(args=args)
    node = RLTableTest()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except Exception:  # noqa: BLE001  (종료 중)
            if rclpy.ok():
                raise
    threading.Thread(target=spin, daemon=True).start()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
