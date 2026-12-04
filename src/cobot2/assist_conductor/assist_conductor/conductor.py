"""지휘자 노드 (2026-12-03 통합). 손동작 스택과 RL 스택을 한 로봇에서 차례로 쓴다.

  /assist/request  (손동작 router·음성 voice_gate·decision 등이 보내는 요청)  → 여기서만 받는다
      ├─ RL 작업 (seat_setting·clear_all·move_dish) → RealSense 1280x720 30fps 로 바꾸고 → /rl/request
      │      끝나면 640x480 15fps 로 되돌리고, 식사 중이면 손동작 실행기에 resume (홈 → 손 관찰 자세)
      └─ 나머지 → /gesture/request (ho_final 실행기, real_gesture task_request_topic:=/gesture/request)
  /rl/status       RL 실행기 결과 (assist_arm rl_service)
  /assist/state    손동작 실행기 상태 (바쁜지)
  /conductor/phase String JSON {phase, rl_busy, gesture_busy, camera}

두 실행기가 같은 로봇을 동시에 움직이지 않게 한 번에 하나만 보낸다. 안전 정지(/safety/stop)는 두 실행기가 직접 받는다.
"""
import json
import os
import signal
import subprocess
import threading
import time

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String

from assist_arm_msgs.msg import TaskRequest
from assist_conductor import routing as R

try:
    from rclpy.parameter_client import AsyncParameterClient
except ImportError:  # pragma: no cover (jazzy 에는 있음)
    AsyncParameterClient = None

TERMINAL = ('done', 'blocked', 'failed', 'cancelled', 'aborted')


class Conductor(Node):
    def __init__(self):
        super().__init__('conductor')
        p = self.declare_parameter
        p('start_phase', R.READY)
        p('voice_only_tasks', [''])              # 손동작으로 오면 무시할 작업 (기본 없음. gesture_water:=false → [pour_water])
        p('after_done_tasks', ['wipe_table'])    # 정리 끝(DONE) 뒤에도 받는 작업
        p('allow_gesture_any_phase', False)   # true: 상차림 없이도 손동작 작업 허용 (손동작만 시험할 때)
        p('seat_presets_json', '{"1": [400.0, -265.0], "2": [400.0, 265.0], "3": [670.0, 0.0]}')
        p('switch_camera', True)
        p('camera_node', '/camera')
        p('own_camera', True)                 # 지휘자가 RealSense 프로세스를 직접 띄우고, 해상도는 껐다 다시 띄워서 바꿈
        p('camera_info_topic', '/camera/color/camera_info')
        p('depth_info_topic', '/camera/aligned_depth_to_color/camera_info')   # 깊이까지 나와야 준비 끝
        p('camera_ready_sec', 20.0)
        p('rl_color_profile', '1280x720x15')
        p('rl_depth_profile', '848x480x15')
        p('gesture_color_profile', '640x480x15')
        p('gesture_depth_profile', '640x480x15')
        p('camera_settle_sec', 2.0)
        p('pause_vision', True)               # RL 작업 중 손동작 비전 컨테이너(640 기준 후처리)를 멈춤
        p('vision_container', 'vision-final')
        p('resume_after_rl', True)
        p('rl_timeout_sec', 900.0)
        # 치우기 연습 모드 (12-03): 식탁에 그릇을 손으로 차려 두고 clear_all 만 되풀이. 정리가 끝나도 DONE 이 아니라
        #   MEAL 로 돌아가 바로 또 치울 수 있음. practice_seats 를 RL 에 넘겨 '세팅한 자리' 로 저장(세팅 없이 정리)
        p('clear_practice', False)
        p('practice_seats', [1, 2])
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.g = g
        self.phase = g('start_phase')
        self.presets = {int(k): v for k, v in json.loads(g('seat_presets_json')).items()}
        self.gesture_state, self.ho_busy, self.rl_busy = '', False, False
        self.camera_mode = 'gesture'
        self.rl_event, self.rl_result = threading.Event(), None
        self.lock = threading.Lock()
        cbg = ReentrantCallbackGroup()
        self.gesture_pub = self.create_publisher(TaskRequest, '/gesture/request', 10)
        self.rl_pub = self.create_publisher(TaskRequest, '/rl/request', 10)
        self.say_pub = self.create_publisher(String, '/assist/announce', 10)
        self.phase_pub = self.create_publisher(String, '/conductor/phase', 10)
        self.done_pub = self.create_publisher(String, '/assist/task_done', 10)   # world_bridge action_log 닫기 (RL 작업)
        self.create_subscription(TaskRequest, '/assist/request', self.on_request, 10, callback_group=cbg)
        self.create_subscription(String, '/rl/status', self.on_rl_status, 10, callback_group=cbg)
        self.create_subscription(String, '/assist/state', self.on_gesture_state, 10, callback_group=cbg)
        self.create_timer(1.0, self.publish_phase, callback_group=cbg)
        self.cam_proc, self.cam_info, self.cam_lock = None, (0, 0, 0.0), threading.Lock()
        self.depth_t = 0.0
        self.create_subscription(CameraInfo, g('depth_info_topic'), self.on_depth_info, 5, callback_group=cbg)
        self.create_subscription(CameraInfo, g('camera_info_topic'), self.on_cam_info, 5, callback_group=cbg)
        self.cam_cli = (AsyncParameterClient(self, g('camera_node'), callback_group=cbg)
                        if AsyncParameterClient and g('switch_camera') and not g('own_camera') else None)
        if g('own_camera'):
            threading.Thread(target=self._start_camera, args=(g('gesture_color_profile'), g('gesture_depth_profile')),
                             daemon=True).start()
        if g('clear_practice'):
            self.phase = R.MEAL
            self.get_logger().info(f'치우기 연습 모드: 자리 {list(g("practice_seats"))}, 정리만 되풀이 (V / "다 치워줘" / clear_now.sh)')
        self.get_logger().info(f'지휘자 시작: 단계 {self.phase}')

    # ------------------------------------------------------------------ 상태
    def say(self, text):
        self.get_logger().info(f'[안내] {text}')
        self.say_pub.publish(String(data=text))

    def set_phase(self, phase):
        if phase != self.phase:
            self.get_logger().info(f'단계 {self.phase} → {phase}')
            self.phase = phase
        self.publish_phase()

    def publish_phase(self):
        self.phase_pub.publish(String(data=json.dumps({
            'phase': self.phase, 'rl_busy': self.rl_busy, 'gesture_busy': self.ho_busy,
            'camera': self.camera_mode})))

    def on_gesture_state(self, m):
        self.gesture_state = m.data
        self.ho_busy = R.gesture_busy(m.data)

    def on_rl_status(self, m):
        try:
            st = json.loads(m.data)
        except ValueError:
            return
        if st.get('state') in TERMINAL:
            self.rl_result = st
            self.rl_event.set()

    # ------------------------------------------------------------------ 요청
    def on_request(self, m):
        target, why = R.route(m.task, self.phase, self.g('allow_gesture_any_phase'), m.source,
                              list(self.g('voice_only_tasks') or []), list(self.g('after_done_tasks') or []))
        if target == 'both':
            self.rl_pub.publish(m)
            self.gesture_pub.publish(m)
            return
        if target == 'reject':
            self.get_logger().info(f'거절 {m.task} ({m.source}) 단계 {self.phase}: {why}')
            if m.source != 'gesture' and why:         # 손동작 오인식마다 말하지 않음 (음성·텍스트만 대답)
                self.say(why)
            return
        with self.lock:
            busy = self.rl_busy or self.ho_busy        # resume 도 로봇을 움직이므로 바쁠 때는 안 보냄
            if busy:
                self.get_logger().info(f'바쁨 → 무시 {m.task} (rl {self.rl_busy}, 손동작 {self.gesture_state!r})')
                if m.source != 'gesture':
                    self.say('지금 다른 일을 하고 있어요')
                return
            if target == 'gesture':
                self.ho_busy = True                    # /assist/state 가 오기 전 틈에 두 번 보내지 않게
                self.gesture_pub.publish(m)
                return
            self.rl_busy = True
        threading.Thread(target=self.run_rl, args=(m,), daemon=True).start()

    def run_rl(self, m):
        task = m.task
        try:
            args = json.loads(m.args or '{}')
        except ValueError:
            args = {}
        if task == 'seat_setting':
            nums = R.seat_numbers(args, self.presets)
            if not nums:
                self.say('몇 명 자리인지 모르겠어요')
                self.rl_busy = False
                return
            args = {'target_seats': nums, 'people_count': len(nums)}
        if task == 'clear_all' and self.g('clear_practice') and not args.get('target_seats'):
            args['target_seats'] = [int(n) for n in self.g('practice_seats')]
        prev = self.phase
        if task == 'seat_setting':
            self.set_phase(R.SETUP)
        elif task == 'clear_all':
            self.set_phase(R.CLEAR)
        try:
            self.camera('rl')
            self.rl_event.clear()
            self.rl_result = None
            self.rl_pub.publish(TaskRequest(task=task, args=json.dumps(args), source=m.source, raw=m.raw))
            if not self.rl_event.wait(float(self.g('rl_timeout_sec'))):
                self.get_logger().error(f'RL {task} 응답 없음 (rl_timeout_sec) — RL 스택이 떠 있는지 확인')
                self.rl_pub.publish(TaskRequest(task='cancel', args='{}', source='conductor'))
                state, msg = 'failed', 'timeout'
            else:
                state, msg = self.rl_result.get('state'), self.rl_result.get('msg', '')
            self.get_logger().info(f'RL {task} → {state} {msg}')
            self.done_pub.publish(String(data=json.dumps({'task': task, 'ok': state == 'done', 'reason': msg},
                                                         ensure_ascii=False)))
            if state == 'failed' and msg and msg != 'timeout':
                self.say(msg)                          # rl_service 는 실패 이유를 말하지 않음 (예: '목적지 근처에 다른 물체가 있어요')
            elif state == 'failed':
                self.say('잘 안 됐어요')
            nxt = R.after_rl(task, state) if not (task == 'move_dish' and prev != R.MEAL) else prev
            if self.g('clear_practice') and nxt == R.DONE:
                nxt = R.MEAL
                self.say('다 치웠어요. 다시 차려 두고 V 하면 또 치울게요')
            self.set_phase(nxt)
        finally:
            self.camera('gesture')
            self.rl_busy = False
        if self.phase in (R.MEAL, R.DONE) and self.g('resume_after_rl'):
            # RL 이 로봇을 옮겼으므로 손동작 실행기는 홈 → 손 관찰 자세로 다시 (at_observe 갱신, RealSense 손동작 다시 켜짐)
            # 12-04: 다 치운 뒤(DONE)도 — 닦기(wipe_table)를 받으므로 스캔 뒤와 같은 손 관찰 자세에서 기다림
            self.ho_busy = True
            self.gesture_pub.publish(TaskRequest(task='resume', args='{}', source='conductor', raw='after_rl'))
        if self.phase == R.DONE:
            self.say('오늘 식사 정리를 마쳤어요')

    # ------------------------------------------------------------------ 카메라·비전
    def camera(self, mode):
        if mode == self.camera_mode:
            return
        g = self.g
        if g('pause_vision') and mode == 'rl':
            self._docker('pause', g('vision_container'))
        color, depth = ((g('rl_color_profile'), g('rl_depth_profile')) if mode == 'rl'
                        else (g('gesture_color_profile'), g('gesture_depth_profile')))
        if g('switch_camera') and g('own_camera'):
            ok = self._restart_camera(color, depth)
            self.get_logger().info(f'RealSense → {mode} ({color} / {depth}) ' + ('완료' if ok else '실패'))
            time.sleep(float(g('camera_settle_sec')))          # 자동 노출 자리 잡을 틈
        elif self.cam_cli is not None:
            ok = self._set_camera(color, depth)
            self.get_logger().info(f'RealSense → {mode} ({color} / {depth}) ' + ('완료' if ok else '실패 — 해상도 그대로'))
            time.sleep(float(g('camera_settle_sec')))
        self.camera_mode = mode
        if g('pause_vision') and mode == 'gesture':
            self._docker('unpause', g('vision_container'))
        self.publish_phase()

    # ---- 카메라 프로세스 (12-03 실물: 실행 중 enable_color/depth 를 껐다 켜면 realsense2_camera 가
    #      'Depth stream start failure' 뒤 멈춤(영상·파라미터 응답 없음) → 프로세스를 끄고 새 해상도로 다시 띄움)
    def on_cam_info(self, m):
        self.cam_info = (int(m.width), int(m.height), time.monotonic())

    def on_depth_info(self, _m):
        self.depth_t = time.monotonic()

    @staticmethod
    def _wh(profile):
        w, h, f = (int(v) for v in str(profile).replace(',', 'x').split('x'))
        return w, h, f

    def _start_camera(self, color, depth, reset=True):
        with self.cam_lock:
            cw, ch, cf = self._wh(color)
            dw, dh, df = self._wh(depth)
            cmd = ['ros2', 'launch', 'realsense2_camera', 'rs_launch.py', 'camera_namespace:=/',
                   'align_depth.enable:=true', 'enable_sync:=true', f'initial_reset:={str(reset).lower()}',
                   f'rgb_camera.color_profile:={cw},{ch},{cf}', f'depth_module.depth_profile:={dw},{dh},{df}']
            self.get_logger().info(f'RealSense 켜기 {color} / {depth}' + (' (장치 리셋)' if reset else ''))
            t0 = time.monotonic()
            self.cam_proc = subprocess.Popen(cmd, start_new_session=True)
            deadline = t0 + float(self.g('camera_ready_sec'))
            while time.monotonic() < deadline:
                w, h, t = self.cam_info
                if t > t0 and (w, h) == (cw, ch) and self.depth_t > t0:
                    self.get_logger().info(f'RealSense 영상 {w}x{h} + 깊이 확인 ({time.monotonic() - t0:.1f} s)')
                    return True
                if self.cam_proc.poll() is not None:
                    break
                time.sleep(0.2)
            self.get_logger().error(f'RealSense {cw}x{ch} 영상·깊이가 안 나옴 (마지막 {self.cam_info[0]}x{self.cam_info[1]}, '
                                    f'깊이 {"있음" if self.depth_t > t0 else "없음"})')
            return False

    def _stop_camera(self):
        with self.cam_lock:
            p, self.cam_proc = self.cam_proc, None
            if p is None or p.poll() is not None:
                return
            for sig, wait in ((signal.SIGINT, 8.0), (signal.SIGTERM, 4.0), (signal.SIGKILL, 2.0)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    return
                try:
                    p.wait(wait)
                    break
                except subprocess.TimeoutExpired:
                    self.get_logger().warn(f'RealSense 가 안 꺼짐 → {sig.name}')
            time.sleep(1.0)                                  # USB 장치 닫힐 틈

    def _restart_camera(self, color, depth):
        # 12-03: 다시 켤 때 'Depth stream start failure' 로 깊이만 안 나오는 일이 있음 → 장치 리셋(initial_reset)으로 다시
        for attempt in (1, 2):
            self._stop_camera()
            if self._start_camera(color, depth, reset=attempt > 1):
                return True
            self.get_logger().warn(f'RealSense 다시 켜기 실패 ({attempt}/2)')
        return False

    def _set_camera(self, color, depth):
        if not self.cam_cli.wait_for_services(timeout_sec=3.0):
            self.get_logger().warn(f"카메라 노드 {self.g('camera_node')} 파라미터 서비스 없음")
            return False
        # realsense2_camera 4.59: 프로필만 바꾸면 're-enable the stream for the change to take effect' 경고만 내고
        # 그대로 640x480 으로 나옴 (12-03 실물: RL 이 640x480 15fps 로 돌았음) → 스트림을 껐다 켜야 새 해상도로 열림
        steps = [[Parameter('enable_color', value=False), Parameter('enable_depth', value=False)],
                 [Parameter('rgb_camera.color_profile', value=color),
                  Parameter('depth_module.depth_profile', value=depth)],
                 [Parameter('enable_color', value=True), Parameter('enable_depth', value=True)]]
        for params in steps:
            fut = self.cam_cli.set_parameters(params)
            done = threading.Event()
            fut.add_done_callback(lambda _f: done.set())
            if not done.wait(10.0) or fut.result() is None:
                self.get_logger().warn(f'카메라 파라미터 응답 없음: {[p.name for p in params]}')
                return False
            bad = [r.reason for r in fut.result().results if not r.successful]
            if bad:
                self.get_logger().warn(f'카메라 파라미터 거부 {[p.name for p in params]}: {bad}')
                return False
            time.sleep(0.5)
        return True

    def _docker(self, verb, name):
        r = subprocess.run(['docker', verb, name], capture_output=True, text=True, check=False)
        if r.returncode != 0 and 'not paused' not in r.stderr and 'already paused' not in r.stderr:
            self.get_logger().warn(f'docker {verb} {name}: {r.stderr.strip()}')


def main(args=None):
    rclpy.init(args=args)
    node = Conductor()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._stop_camera()
        ex.shutdown()
        node.destroy_node()
