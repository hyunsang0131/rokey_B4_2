"""RL 실행 서비스 노드 (2026-12-03 통합). 지휘자(assist_conductor)가 보내는 요청만 실행한다.

rl_table_test(RL 실물 시험 노드)를 그대로 상속한다 — 인식·집기·놓기·RL 플래너·재고 처리는 하나도 바꾸지 않고,
명령 입구만 사람 문자열(/rl_test/command) 대신 TaskRequest 로 받고 결과를 상태 토픽으로 알린다.

  /rl/request  assist_arm_msgs/TaskRequest
      seat_setting {target_seats: [1, 2]}  (또는 people_count: N → 1..N)   RL 상차림 (seat_presets 번호)
      clear_all    {}  (또는 target_seats: [1, 2] → 그 자리를 세팅한 자리로 저장 후 정리, 치우기 연습)   RL 정리
      move_dish    {point: [x,y,z], to_point: [x,y,z]}                    가리킨 그릇을 그 자리로 (RL 쪽 그릇별 잡기)
      home / seed / scan                                                  홈 / 재고 다시 넣기 / 식탁 스냅샷
      cancel                                                              지금 동작 취소
  /rl/status   std_msgs/String JSON {seq, task, state: busy|done|blocked|failed|cancelled|aborted, msg}

손동작 쪽(ho_final 실행기)과 같은 토픽 이름을 쓰는 것들은 launch(rl_stack.launch.py)에서 /rl/... 로 옮겨 띄운다.
"""
import json
import queue
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.parameter import Parameter
from std_msgs.msg import String

from assist_arm.execution import skills
from assist_arm.execution.rl_table_test import SPEEDS, RLTableTest
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed
from assist_arm.execution.table_planner import DONE
from assist_arm_msgs.msg import TaskRequest

TASKS = ('seat_setting', 'clear_all', 'move_dish', 'home', 'seed', 'scan')


def seat_numbers(args, presets):
    """voice/지휘자 인자 → 자리 번호 [1, 2, ...] (seat_presets 에 있는 것만, 순서 유지·중복 제거)"""
    nums = args.get('target_seats')
    if not nums and args.get('people_count'):
        nums = list(range(1, int(args['people_count']) + 1))
    out = []
    for n in nums or []:
        n = int(n)
        if n not in presets:
            raise TaskFailed(f'{n}번 자리는 배치도(seat_presets)에 없어요')
        if n not in out:
            out.append(n)
    if not out:
        raise TaskFailed('세팅할 자리 번호가 없어요')
    return out


class RLService(RLTableTest):
    def __init__(self):
        super().__init__()
        self.status_pub = self.create_publisher(String, '/rl/status', 10)
        self.create_subscription(TaskRequest, '/rl/request', self._on_rl_request, 10)
        self.seq = 0

    def _publish(self, seq, task, state, msg=''):
        self.status_pub.publish(String(data=json.dumps(
            {'seq': seq, 'task': task, 'state': state, 'msg': msg}, ensure_ascii=False)))

    def _on_rl_request(self, req):
        if req.task == 'cancel':
            self.cancel_flag = True
            self.get_logger().warn('[RL] 취소 요청')
            return
        if req.task not in TASKS:
            self.get_logger().warn(f'[RL] 모르는 작업 {req.task!r} (무시)')
            return
        try:
            args = json.loads(req.args or '{}')
        except json.JSONDecodeError:
            args = {}
        self.seq += 1
        self.commands.put({'seq': self.seq, 'task': req.task, 'args': args if isinstance(args, dict) else {}})

    def do(self, cmd):
        if isinstance(cmd, str):                        # /rl_test/command 문자열도 그대로 받음 (시험용)
            return super().do(cmd)
        seq, task, args = cmd['seq'], cmd['task'], cmd['args']
        self._publish(seq, task, 'busy')
        t0 = time.monotonic()
        try:
            status, text = self._run(task, args)
        except SafetyAbort:
            self._publish(seq, task, 'aborted', '정지 신호')
            raise
        except TaskCancelled:
            self._publish(seq, task, 'cancelled')
            raise
        except (TaskFailed, ValueError) as e:
            self._publish(seq, task, 'failed', str(e))
            self._go_home_quietly()
            raise
        self.get_logger().info(f'[RL] {task} 결과 {status}, {time.monotonic() - t0:.1f} s')
        self._publish(seq, task, 'done' if status == DONE else 'blocked', text or str(status))

    def _run(self, task, args):
        if task == 'seat_setting':
            status = self.set_table(seat_numbers(args, self.presets))
        elif task == 'clear_all':
            if args.get('target_seats') or args.get('people_count'):   # 치우기 연습: 세팅 없이 이 자리들을 '세팅한 자리' 로
                self._save_seats(seat_numbers(args, self.presets))
            status = self.clear()
        elif task == 'move_dish':
            skills.move_dish(self, args)                # RL_final 의 move_dish: plan_move_dish 검사 + Executor 그릇별 잡기
            status = DONE
        elif task == 'seed':
            self.seed()
            return DONE, ''
        elif task == 'scan':
            self.snapshot_table(force=True)
            self.home()
            return DONE, ''
        else:                                           # home
            self.home()
            return DONE, ''
        self.show_inventory()
        self.snapshot_table()
        self.home()
        return status, ''

    def run(self):
        """rl_table_test.run 과 같되, 켜질 때 로봇을 움직이지 않는다 (홈 이동 X).
        손동작 실행기가 같은 로봇으로 시작 자세·시작 스캔을 하므로 둘이 동시에 움직이면 안 됨.
        로봇은 지휘자가 /rl/request 를 보낼 때만 움직인다."""
        speed = SPEEDS.get(str(self.g('speed')), SPEEDS['normal'])
        if speed:
            self.set_parameters([Parameter(k, value=float(v)) for k, v in speed.items()])
        if not self._connect():
            return
        if self.g('seed'):
            self.seed()
        self.get_logger().info('[RL] 지휘자 요청 기다리는 중 (/rl/request: seat_setting / clear_all / move_dish)')
        self._publish(0, '', 'ready')
        while rclpy.ok():
            try:
                cmd = self.commands.get(timeout=0.2)
            except queue.Empty:
                continue
            self.busy, self.cancel_flag = True, False
            try:
                self.do(cmd)
            except ValueError as e:
                self.get_logger().warn(f'[RL] {e}')
            except SafetyAbort:
                self.get_logger().error('[RL] 정지 신호(/safety/stop). 해제 뒤 다시 요청')
            except TaskCancelled:
                self.get_logger().warn('[RL] 취소했어요')
            except TaskFailed as e:
                self.get_logger().error(f'[RL] 실패: {e}')
                self.show_inventory()
            finally:
                self.busy = False

    def _save_seats(self, nums):
        """set_table 과 같은 자리 파일을 써서 clear(load_seats)가 이 자리를 치우게 함 (로봇은 안 움직임)"""
        import os
        import yaml
        path = os.path.expanduser(self.g('seats_file'))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            yaml.safe_dump({'seats': [self.presets[n] for n in nums], 'presets': nums,
                            'saved': time.strftime('%Y-%m-%d %H:%M:%S') + ' (치우기 연습)'}, f)
        self.chosen = nums
        self.get_logger().info(f'[RL] 치우기 연습: 자리 {nums} 를 세팅한 자리로 저장')

    def _go_home_quietly(self):
        try:
            if self.holding:
                self.recover_holding()
            self.home()
        except (SafetyAbort, TaskCancelled, TaskFailed) as e:
            self.get_logger().error(f'[RL] 실패 뒤 홈 이동도 실패: {e}')


def main(args=None):
    rclpy.init(args=args)
    node = RLService()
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
