"""voice_gate: 음성 문장 → (검사) → gesture 와 같은 /assist/request (assist_arm_msgs/TaskRequest).

voice 는 보조라 config/voice_commands.yaml 의 두 명령만 실행한다.
  table_full_setup ("전체 세팅" …)  → seat_setting {seats}   (세 손가락 자리 세팅과 같은 작업)
  table_full_clear ("전체 치우기" …) → clear_all {}         (V 손동작과 같은 작업)
동작 로직은 실행기(task_manager)에만 있다. 이 노드는 요청을 고르고 막는 일만 한다.

입력
  /voice/stt_text   String  voice_dev_bridge(마이크 STT) 원문
  /voice/text_in    String  마이크 없이 시험용. 평문 또는 JSON {"text": "...", "confidence": 0.9}
  /voice/intent_request  TaskRequest  voice_dev 자체 의도 결과 (실행하지 않고 로그만)
  /user/gesture, /assist/request(음성 외), /assist/select_state  → gesture 우선 판단
  /assist/state     실행기 상태 (OBSERVING/IDLE/HOME 이 아니면 동작 중 → 새 명령 거부, 큐 없음)
  /assist/world/objects  world DB 스냅샷 (자리 좌표 seats)
출력
  /assist/request   TaskRequest(source='voice')   — gesture 와 같은 경로
  /assist/announce  확인 질문·거부 안내 (실행기와 같은 안내 토픽 → TTS)
  /voice/command    STT 원문 전달 (safety_monitor 의 '멈춰/계속' 처리용, forward_to_safety)
  /voice/gate_log   String JSON — 판단 기록 (실행/거부 이유)

규칙
  1) 안전 단어("멈춰/정지")는 명령으로 실행하지 않음 (정지는 safety_monitor 담당)
  2) 신뢰도 < min_confidence, 부정("치우지 마"), 두 명령이 비슷하게 맞음 → 실행 안 함
  3) gesture 우선: 최근 gesture_priority_sec 안에 확정 손동작·손동작 요청이 있었거나 콕 선택 중이면 거부.
     일치해도 voice_hold_sec 동안 기다렸다가 그 사이 손동작이 오면 거부
  4) 실행기가 동작 중이면 거부하고 로그 (큐에 쌓지 않음). 실행기도 같은 규칙으로 한 번 더 거부한다
  5) require_confirmation:=true 면 long_actions 명령은 '네' 대답을 받은 뒤 실행 (confirm_timeout_sec)
"""
import json
import os
import time

import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String

from assist_arm_msgs.msg import Gesture, TaskRequest
from assist_voice.matcher import CommandMatcher

SPOKEN = {'table_full_setup': '테이블 전체 세팅', 'table_full_clear': '전체 치우기'}


class VoiceGate(Node):
    def __init__(self):
        super().__init__('voice_gate')
        p = self.declare_parameter
        p('commands_file', '')
        p('min_confidence', 0.75)          # 이 미만이면 실행 안 함 (0~1)
        p('ambiguity_margin', 0.15)        # 두 명령 점수 차가 이보다 작으면 애매 → 실행 안 함
        p('require_confirmation', False)   # true: long_actions 는 '네' 를 들은 뒤 실행
        p('confirm_timeout_sec', 8.0)
        p('gesture_priority_sec', 2.0)     # 손동작 뒤 이 시간 동안 음성 명령 거부
        p('voice_hold_sec', 0.5)           # 일치 후 이만큼 기다렸다가 발행 (그 사이 손동작 오면 손동작 우선)
        p('duplicate_window_sec', 3.0)     # 같은 명령이 이 안에 또 오면 무시 (STT 중복 출력)
        p('idle_states', ['OBSERVING', 'IDLE', 'HOME'])
        p('forward_to_safety', True)       # STT 원문을 /voice/command 로 (safety_monitor 가 '멈춰' 정지·'계속' 재개)
        p('seats_file', '~/data/assist_arm/seats.yaml')
        p('stt_topic', '/voice/stt_text')
        p('text_in_topic', '/voice/text_in')
        g = self.g
        path = g('commands_file') or os.path.join(get_package_share_directory('assist_voice'),
                                                  'config', 'voice_commands.yaml')
        with open(os.path.expanduser(path)) as f:
            self.matcher = CommandMatcher(yaml.safe_load(f) or {})
        self.state = None                  # 실행기 상태 머리 단어 (None = 아직 모름)
        self.selecting = False             # 검지 콕 선택 대기 중 (/assist/select_state)
        self.last_gesture_t = -1e9
        self.last_gesture_what = ''
        self.world_seats = None
        self.pending = None                # 발행 대기 {'cmd','task','args','text','conf','t_match','t_emit'}
        self.confirm = None                # 확인 대기 {'cmd','task','args','text','conf','deadline'}
        self.last_cmd = {}

        self.req_pub = self.create_publisher(TaskRequest, '/assist/request', 10)
        self.say_pub = self.create_publisher(String, '/assist/announce', 10)
        self.safety_pub = self.create_publisher(String, '/voice/command', 10)
        self.log_pub = self.create_publisher(String, '/voice/gate_log', 10)
        self.create_subscription(String, g('stt_topic'), lambda m: self.on_text(m.data, 'stt'), 10)
        self.create_subscription(String, g('text_in_topic'), lambda m: self.on_text(m.data, 'text_in'), 10)
        self.create_subscription(TaskRequest, '/voice/intent_request', self.on_voice_intent, 10)
        self.create_subscription(Gesture, '/user/gesture', self.on_gesture, 10)
        self.create_subscription(TaskRequest, '/assist/request', self.on_request, 10)
        self.create_subscription(String, '/assist/select_state', self.on_select, 10)
        self.create_subscription(String, '/assist/state', self.on_state, 10)
        self.create_subscription(String, '/assist/world/objects', self.on_world, 10)
        self.create_timer(0.05, self.tick)
        cmds = ', '.join(f"{k}→{v['task']} {v['phrases']}" for k, v in self.matcher.commands.items())
        self.get_logger().info(f'voice_gate 시작: {cmds} | min_confidence={g("min_confidence")} '
                               f'require_confirmation={g("require_confirmation")}')

    def g(self, name):
        return self.get_parameter(name).value

    # ------------------------------------------------------------------ 기록
    def log(self, decision, text='', origin='', **kw):
        rec = {'t': round(time.time(), 3), 'decision': decision, 'text': text, 'origin': origin, **kw}
        self.log_pub.publish(String(data=json.dumps(rec, ensure_ascii=False)))
        msg = f'[voice] {decision}: "{text}" ' + ' '.join(f'{k}={v}' for k, v in kw.items())
        if decision in ('emit', 'confirm_ask', 'confirmed'):
            self.get_logger().info(msg)
        else:
            self.get_logger().warn(msg)

    def say(self, text):
        self.say_pub.publish(String(data=text))

    # ------------------------------------------------------------------ 상태 입력
    def on_gesture(self, m):
        if m.confirmed and m.label not in ('', 'idle'):
            self._gesture_event(f'gesture:{m.label}')

    def on_request(self, m):
        if m.source not in ('voice', 'startup'):          # 손동작·콕·수동 요청 (음성 자기 것·시작 스캔 제외)
            self._gesture_event(f'request:{m.task}({m.source})')

    def _gesture_event(self, what):
        self.last_gesture_t = time.monotonic()
        self.last_gesture_what = what
        for slot in ('pending', 'confirm'):
            item = getattr(self, slot)
            if item is not None:
                setattr(self, slot, None)
                self.log('reject', item['text'], item.get('origin', ''), command=item['cmd'],
                         reason='gesture_priority', by=what)

    def on_select(self, m):
        try:
            self.selecting = json.loads(m.data).get('state') == 'selected'
        except (ValueError, AttributeError):
            pass

    def on_state(self, m):
        head = m.data.strip().split(' ', 1)[0].upper()
        self.state = head or None

    def on_world(self, m):
        try:
            seats = json.loads(m.data).get('seats') or {}
            self.world_seats = [seats[k] for k in sorted(seats, key=lambda s: int(s))]
        except (ValueError, AttributeError, TypeError):
            pass

    def on_voice_intent(self, m):
        """voice_dev 자체 의도 해석 (LLM 등). 실행 경로로 쓰지 않음 — 비교용 로그만"""
        self.get_logger().info(f'[voice] voice_dev 의도(실행 안 함): {m.task} {m.args} "{m.raw}"')

    # ------------------------------------------------------------------ 판단
    def blocked(self):
        """음성 명령을 지금 받으면 안 되는 이유 (없으면 None)"""
        now = time.monotonic()
        if now - self.last_gesture_t < self.g('gesture_priority_sec'):
            return 'gesture_priority', self.last_gesture_what
        if self.selecting:
            return 'gesture_in_progress', 'poke_selected'
        if self.state is not None and self.state not in self.g('idle_states'):
            return 'busy', self.state
        return None

    def seats(self):
        if self.world_seats:
            return [[float(v) for v in s[:2]] for s in self.world_seats], 'world_db'
        try:
            with open(os.path.expanduser(self.g('seats_file'))) as f:
                s = (yaml.safe_load(f) or {}).get('seats') or []
            if s:
                return [[float(v) for v in x[:2]] for x in s], 'seats_file'
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return [], ''

    @staticmethod
    def parse(raw):
        """평문 또는 JSON {"text", "confidence"}"""
        raw = (raw or '').strip()
        if raw.startswith('{'):
            try:
                d = json.loads(raw)
                return str(d.get('text', '')), float(d.get('confidence', 1.0))
            except (ValueError, TypeError):
                pass
        return raw, 1.0

    def on_text(self, raw, origin):
        text, stt_conf = self.parse(raw)
        if origin == 'stt' and self.g('forward_to_safety') and text:
            self.safety_pub.publish(String(data=text))     # safety_monitor: stop_words → 정지, resume_words → 재개
        if not text:
            return
        if self.confirm is not None:
            ans = self.matcher.answer(text)
            if self.matcher.is_stop(text) or ans == 'no':
                c, self.confirm = self.confirm, None
                self.log('reject', c['text'], origin, command=c['cmd'], reason='confirm_denied', answer=text)
                self.say('알겠어요, 하지 않을게요')
                return
            if ans == 'yes':
                c, self.confirm = self.confirm, None
                self.log('confirmed', c['text'], origin, command=c['cmd'], answer=text)
                self._schedule(c, origin)
                return
            self.log('ignore', text, origin, reason='awaiting_confirmation', command=self.confirm['cmd'])
            return
        r = self.matcher.match(text, stt_conf, self.g('ambiguity_margin'), self.g('min_confidence'))
        info = {'command': r.command, 'confidence': r.confidence, 'scores': r.scores}
        if r.reason == 'stop_word':
            self.pending = None
            self.log('ignore', text, origin, reason='stop_word(safety_monitor 담당)')
            return
        if r.reason in ('empty', 'no_match'):
            self.log('ignore', text, origin, reason=r.reason, **info)
            return
        if r.reason:
            self.log('reject', text, origin, reason=r.reason, **info)
            return
        if r.confidence < self.g('min_confidence'):
            self.log('reject', text, origin, reason='low_confidence',
                     threshold=self.g('min_confidence'), **info)
            return
        now = time.monotonic()
        if now - self.last_cmd.get(r.command, -1e9) < self.g('duplicate_window_sec'):
            self.log('ignore', text, origin, reason='duplicate', **info)
            return
        b = self.blocked()
        if b:
            self.log('reject', text, origin, reason=b[0], detail=b[1], **info)
            if b[0] == 'busy':
                self.say('지금 다른 일을 하고 있어요')
            return
        args = {}
        if r.task == 'seat_setting':
            seats, src = self.seats()
            if not seats:
                self.log('reject', text, origin, reason='no_seats', **info)
                self.say('먼저 세 손가락으로 자리를 알려 주세요')
                return
            args = {'seats': seats}
            info['seats_from'] = src
        self.last_cmd[r.command] = now
        item = {'cmd': r.command, 'task': r.task, 'args': args, 'text': text, 'conf': r.confidence,
                'origin': origin}
        if self.g('require_confirmation') and r.command in self.matcher.long_actions:
            item['deadline'] = now + self.g('confirm_timeout_sec')
            self.confirm = item
            self.log('confirm_ask', text, origin, **info)
            self.say(f"{SPOKEN.get(r.command, r.command)} 할까요? 네 또는 아니오로 대답해 주세요")
            return
        self._schedule(item, origin)

    def _schedule(self, item, origin):
        now = time.monotonic()
        item.update(t_match=now, t_emit=now + self.g('voice_hold_sec'), origin=origin)
        self.pending = item

    def tick(self):
        now = time.monotonic()
        if self.confirm is not None and now > self.confirm['deadline']:
            c, self.confirm = self.confirm, None
            self.log('reject', c['text'], c['origin'], command=c['cmd'], reason='confirm_timeout')
            self.say('대답이 없어서 하지 않을게요')
        if self.pending is None or now < self.pending['t_emit']:
            return
        item, self.pending = self.pending, None
        b = self.blocked()                                  # 기다리는 사이 손동작·동작 시작 → 거부
        if b:
            self.log('reject', item['text'], item['origin'], command=item['cmd'], reason=b[0], detail=b[1])
            return
        m = TaskRequest(task=item['task'], args=json.dumps(item['args'], ensure_ascii=False),
                        source='voice', raw=item['text'])
        m.header.stamp = self.get_clock().now().to_msg()
        self.req_pub.publish(m)
        self.log('emit', item['text'], item['origin'], command=item['cmd'], task=item['task'],
                 args=item['args'], confidence=item['conf'])


def main(args=None):
    rclpy.init(args=args)
    node = VoiceGate()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
