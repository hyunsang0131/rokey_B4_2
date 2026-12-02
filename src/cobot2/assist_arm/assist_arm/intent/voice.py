"""음성 명령 → /voice/command (std_msgs/String) 및 /assist/announce TTS 브릿지.

voice_dev/main.py 파이프라인(웨이크워드 '자비스', Silero VAD, Whisper STT, 한국어 정지 감지, TTS)을
프로젝트 전용 가상환경(.venv/bin/python, PYTHONPATH 제거) 서브프로세스로 실행해 stdout/stdin을 연동한다.
"""
import json
import os
import re
import subprocess
import threading

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from assist_arm_msgs.msg import TaskRequest

_STOP_EVENT_TYPE_RE = re.compile(r'\btype=(STOP_POUR|STOP)\b')
_INTENT_TO_TASK = {
    'SET_TABLE': 'seat_setting',
    'POUR': 'pour_water',
    'CLEAR_TABLE': 'clear_all',
    'WIPE_TABLE': 'wipe_table',
    'FETCH_TISSUE': 'fetch_tissue',
    'SELECT_OBJECT': 'select_object',
    'MOVE_OBJECT': 'move_object',
    'CANCEL': 'cancel',
}


def _is_voice_dev_root(path: str) -> bool:
    return bool(path) and os.path.isfile(os.path.join(path, 'voice_dev', 'main.py'))


def _walk_up(start_path: str):
    cur = os.path.abspath(start_path)
    if os.path.isfile(cur):
        cur = os.path.dirname(cur)
    while True:
        yield cur
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent


def _discover_voice_dev_root() -> str | None:
    """현재 워크스페이스에서 voice_dev/main.py 를 포함하는 루트 디렉터리를 자동 탐색한다."""
    seeds = [__file__, os.getcwd()]
    try:
        from ament_index_python.packages import get_package_prefix
        seeds.append(get_package_prefix('assist_arm'))
    except Exception:  # noqa: BLE001
        pass
    for entry in os.environ.get('COLCON_PREFIX_PATH', '').split(os.pathsep):
        if entry:
            seeds.append(entry)

    seen: set[str] = set()
    for seed in seeds:
        for candidate in _walk_up(seed):
            if candidate in seen:
                continue
            seen.add(candidate)
            if _is_voice_dev_root(candidate):
                return candidate
    return None


def _parse_virtual_command(line: str) -> tuple[str | None, tuple[str, dict, str] | None]:
    """[VIRTUAL COMMAND] JSON에서 /voice/command 텍스트와 /assist/request 요청을 추출한다."""
    stripped = line.strip()
    if not stripped.startswith('[VIRTUAL COMMAND] '):
        return None, None
    raw_json = stripped[len('[VIRTUAL COMMAND] '):].strip()
    try:
        payload = json.loads(raw_json)
    except ValueError:
        return None, None

    intent = payload.get('intent')
    raw_text = str(payload.get('raw_text') or '').strip()
    if intent == 'STOP':
        return '정지', None
    if intent == 'STOP_POUR':
        return '그만 따라', None

    voice_text = raw_text or None
    task = _INTENT_TO_TASK.get(intent)
    if task is None:
        return voice_text, None

    args = {
        k: v for k, v in {
            'command_id': payload.get('command_id'),
            'people_count': payload.get('people_count'),
            'target_seats': payload.get('target_seats'),
            'object_id': payload.get('object_id'),
            'target_region': payload.get('target_region'),
            'object_selection': payload.get('object_selection'),
            'beverage': payload.get('beverage'),
            'target_ratio': payload.get('target_ratio'),
            'pour_mode': payload.get('pour_mode'),
        }.items() if v not in (None, [])
    }
    return voice_text, (task, args, raw_text)


def _extract_command(line: str) -> str | None:
    """voice_dev stdout 한 줄에서 /voice/command 로 발행할 텍스트를 추출한다."""
    stripped = line.strip()
    if stripped.startswith('[RESULT] '):
        text = stripped[len('[RESULT] '):].strip()
        return text or None

    if stripped.startswith('[VIRTUAL COMMAND] '):
        voice_text, _ = _parse_virtual_command(stripped)
        return voice_text

    if stripped.startswith('[STOP EVENT] '):
        match = _STOP_EVENT_TYPE_RE.search(stripped)
        if match is not None:
            return '그만 따라' if match.group(1) == 'STOP_POUR' else '정지'

    return None


class VoiceCommand(Node):
    def __init__(self):
        super().__init__('voice_command_node')
        self.declare_parameter('enabled', False)        # true 면 마이크 사용 (get_keyword 와 동시 사용 금지)
        self.declare_parameter('record_sec', 3)         # 인터페이스 호환용 유지
        self.declare_parameter('voice_dev_root', '')    # 비우면 워크스페이스 루트 자동 탐색
        self.declare_parameter('input_name', '')
        self.declare_parameter('tts_device', '')
        self.declare_parameter('enable_stop_detector', True)
        self.declare_parameter('experimental_korean_stop', True)
        self.declare_parameter('enable_tts', True)
        self.declare_parameter('enable_llm', True)
        self.declare_parameter('debug', False)

        self.pub = self.create_publisher(String, '/voice/command', 10)
        self.req_pub = self.create_publisher(TaskRequest, '/assist/request', 10)
        self.create_subscription(String, '/assist/announce', self._on_announce, 10)
        self.create_subscription(String, '/assist/state', self._on_assist_state, 10)
        self.thread: threading.Thread | None = None
        self.proc: subprocess.Popen[str] | None = None
        self._stop_event = threading.Event()
        self._stdin_lock = threading.Lock()
        self._last_op_state = 'idle'

    def _build_command(self, python_bin: str, main_py: str) -> list[str]:
        cmd = [python_bin, '-u', main_py, 'run', '--stdin-control']
        if self.get_parameter('enable_stop_detector').value:
            cmd.append('--enable-stop-detector')
            if self.get_parameter('experimental_korean_stop').value:
                cmd.append('--experimental-korean-stop')
        if self.get_parameter('enable_tts').value:
            cmd.append('--enable-tts')
        if self.get_parameter('enable_llm').value:
            cmd.append('--enable-llm')
        if self.get_parameter('debug').value:
            cmd.append('--debug')

        input_name = str(self.get_parameter('input_name').value).strip()
        if input_name:
            cmd.extend(['--input-name', input_name])

        tts_device = str(self.get_parameter('tts_device').value).strip()
        if tts_device:
            cmd.extend(['--tts-device', tts_device])
        return cmd

    def _send_stdin(self, line: str, label: str):
        with self._stdin_lock:
            proc = self.proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write(f'{line}\n')
                proc.stdin.flush()
            except OSError as e:
                self.get_logger().warn(f'{label} 전달 실패: {e}')

    def _send_op_state(self, op_state: str):
        if op_state == self._last_op_state:
            return
        self._last_op_state = op_state
        self._send_stdin(f'op_state {op_state}', '/assist/state')

    def _on_assist_state(self, msg: String):
        """ROS 2 /assist/state 를 voice_dev 정지 감지기 상태로 동기화한다."""
        head = msg.data.strip().split(' ', 1)[0].upper()
        if not head or head in {'IDLE', 'HOME', 'OBSERVING', 'STOPPED'}:
            self._send_op_state('idle')
        elif head.startswith('POUR'):
            self._send_op_state('pouring')
        else:
            self._send_op_state('moving')

    def _on_announce(self, msg: String):
        """ROS 2 /assist/announce 메시지를 voice_dev TTS stdin 으로 전달한다."""
        if not self.get_parameter('enable_tts').value:
            return
        text = ' '.join(msg.data.splitlines()).strip()
        if not text:
            return
        self._send_stdin(f'say {text}', '/assist/announce TTS')

    def start(self):
        """voice_dev 서브프로세스와 stdout 브릿지 스레드를 시작. 준비 실패하면 False"""
        if self.proc is not None and self.proc.poll() is None:
            return True

        configured_root = str(self.get_parameter('voice_dev_root').value).strip()
        root = os.path.expanduser(configured_root) if configured_root else _discover_voice_dev_root()
        if not root or not _is_voice_dev_root(root):
            self.get_logger().error(
                f'voice_dev 루트 디렉터리를 찾을 수 없음 → 음성 꺼짐 (voice_dev_root={configured_root!r})'
            )
            return False

        python_bin = os.path.join(root, '.venv', 'bin', 'python')
        main_py = os.path.join(root, 'voice_dev', 'main.py')

        if not os.path.isfile(python_bin):
            self.get_logger().error(f'voice_dev 가상환경 파이썬을 찾을 수 없음 → 음성 꺼짐: {python_bin}')
            return False

        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env['PYTHONUNBUFFERED'] = '1'
        cmd = self._build_command(python_bin, main_py)

        try:
            self._stop_event.clear()
            self.proc = subprocess.Popen(
                cmd,
                cwd=root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding='utf-8',
                errors='replace',
                bufsize=1,
            )
        except Exception as e:  # noqa: BLE001
            self.get_logger().error(f'voice_dev 서브프로세스 시작 실패 → 음성 꺼짐: {e}')
            self.proc = None
            return False

        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()
        self.get_logger().info(f"voice_dev 파이프라인 시작 (root={root}, '자비스' 호출 후 명령)")
        return True

    def _loop(self):
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                if self._stop_event.is_set() or not rclpy.ok():
                    break
                stripped = line.rstrip('\r\n')
                if stripped.startswith('[ERROR]') or self.get_parameter('debug').value:
                    self.get_logger().info(f'[voice_dev] {stripped}')
                voice_text, task_req = _parse_virtual_command(stripped)
                if task_req is not None:
                    task, args, raw_text = task_req
                    msg = TaskRequest(
                        task=task,
                        args=json.dumps(args, ensure_ascii=False),
                        source='voice',
                        raw=raw_text,
                    )
                    msg.header.stamp = self.get_clock().now().to_msg()
                    self.req_pub.publish(msg)
                    if task != 'cancel':
                        self._send_op_state('pouring' if task == 'pour_water' else 'moving')
                    self.get_logger().info(f'voice_dev 요청: {task} {args}')
                    if voice_text:
                        self.pub.publish(String(data=voice_text))
                    continue
                text = voice_text if voice_text is not None else _extract_command(stripped)
                if text:
                    self.get_logger().info(f'음성: {text}')
                    self.pub.publish(String(data=text))
        except Exception as e:  # noqa: BLE001
            if not self._stop_event.is_set():
                self.get_logger().error(f'voice_dev 출력 브릿지 오류: {e}')
        finally:
            code = proc.poll()
            if code is not None and code != 0 and not self._stop_event.is_set() and rclpy.ok():
                self.get_logger().error(f'voice_dev 프로세스가 비정상 종료됨 (code={code})')

    def stop(self):
        self._stop_event.set()
        with self._stdin_lock:
            proc = self.proc
            self.proc = None
            if proc is not None and proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:  # noqa: BLE001
                pass

    def destroy_node(self):
        self.stop()
        return super().destroy_node()
