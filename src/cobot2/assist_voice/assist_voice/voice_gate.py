"""voice_gate: 음성 문장 → (검사) → gesture 와 같은 /assist/request (assist_arm_msgs/TaskRequest).

voice 는 보조라 config/voice_commands.yaml 의 명령만 실행한다 (12-03: 세팅·치우기·물).
  table_full_setup ("전체 세팅", "식사 준비" …) → seat_setting {people_count: N, target_seats: [1..N]}
     상엽 님 번호 상차림(voice 브랜치 e1d1162a)과 같은 요청: 1명 → 1번, 2명 → 1·2번, 3명 → 1·2·3번.
     자리·식기 좌표는 실행기가 assist_arm/config/table_layout.yaml numbered_seating(사진 환산 좌표)에서 읽는다.
     인원을 말하지 않으면 default_people, 0 이면 "몇 명 준비할까요?" 를 묻고 대답을 기다린다.
  table_full_clear ("전체 치우기" …) → clear_all {}         (V 손동작과 같은 작업)
  water ("1번 자리에 물 놔줘" …)       → pour_water {seat: 1}  (컵을 그 자리에. 번호가 없으면 "몇 번 자리?" 를 묻는다)
동작 로직은 실행기(task_manager)에만 있다. 이 노드는 요청을 고르고 막는 일만 한다.

입력
  /voice/stt_text   String  voice_dev_bridge(마이크 STT) 원문
  /voice/text_in    String  마이크 없이 시험용. 평문 또는 JSON {"text": "...", "confidence": 0.9}
  /voice/intent_request  TaskRequest  voice_dev 자체 의도 결과 (실행하지 않고 로그만)
  /user/gesture, /assist/request(음성 외), /assist/select_state  → gesture 우선 판단
  /assist/state     실행기 상태 (OBSERVING/IDLE/HOME 이 아니면 동작 중 → 새 명령 거부, 큐 없음)
출력
  /assist/request   TaskRequest(source='voice')   — gesture 와 같은 경로
  /assist/announce  확인 질문·거부 안내 (실행기와 같은 안내 토픽 → TTS)
  /voice/command    안전 단어가 든 STT 문장만 전달 (safety_monitor 의 '멈춰/계속'. 다른 문장은 보내지 않음 —
                    request_router 도 /voice/command 를 해석하므로 보내면 같은 명령이 두 번 나간다)
  /voice/gate_log   String JSON — 판단 기록 (실행/거부 이유)

규칙
  1) 안전 단어("멈춰/정지")는 명령으로 실행하지 않음 (정지는 safety_monitor 담당)
  2) 신뢰도 < min_confidence, 부정("치우지 마"), 두 명령이 비슷하게 맞음 → 실행 안 함
  3) gesture 우선: 최근 gesture_priority_sec 안에 확정 손동작·손동작 요청이 있었거나 콕 선택 중이면 거부.
     일치해도 voice_hold_sec 동안 기다렸다가 그 사이 손동작이 오면 거부
  4) 실행기가 동작 중이면 거부하고 로그 (큐에 쌓지 않음). 실행기도 같은 규칙으로 한 번 더 거부한다
  5) require_confirmation:=true 면 long_actions 명령은 '네' 대답을 받은 뒤 실행 (confirm_timeout_sec)
"""
import re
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
from assist_voice.matcher import CommandMatcher, parse_people, parse_seat

SPOKEN = {'table_full_setup': '테이블 전체 세팅', 'table_full_clear': '전체 치우기', 'water': '물 따르기'}
# 12-04: "2명 세팅해줘"·"물 따라줘"·"전체 치워줘" 를 받아 /assist/request 로 보낼 때 하는 대답.
#   voice.py TTS 는 정해진 문장만 말하므로 voice_bridge 가 이 문장도 말하게 허용한다 (tts_extra)
ACK_TEXT = '네, 알겠습니다. 확인하였습니다.'



WAKE_RE = re.compile(r'^\s*(자\s*비\s*스|쟈\s*비\s*스|자\s*비|jarvis)[\s,.!?~]*', re.I)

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
        p('forward_to_safety', True)       # 안전 단어 든 STT 문장을 /voice/command 로 (safety_monitor 정지·재개)
        p('default_people', 0)             # 세팅 인원을 말하지 않았을 때 (0 = "몇 명 준비할까요?" 묻기)
        p('stt_topic', '/voice/stt_text')
        p('text_in_topic', '/voice/text_in')
        p('ack_text', ACK_TEXT)            # 12-04: 음성 명령을 실행기로 보낼 때 대답 (TTS). 빈 문자열 = 대답 안 함
        g = self.g
        path = g('commands_file') or os.path.join(get_package_share_directory('assist_voice'),
                                                  'config', 'voice_commands.yaml')
        with open(os.path.expanduser(path)) as f:
            cfg = yaml.safe_load(f) or {}
        self.matcher = CommandMatcher(cfg)
        self.max_people = int(cfg.get('max_people') or 3)
        self.max_seats = int(cfg.get('max_seats') or 3)
        self.seat_tasks = set(cfg.get('seat_tasks') or [])
        self.default_seat = int(cfg.get('default_seat') or 0)
        self.safety_words = [w.lower() for w in cfg.get('safety_words') or []]
        self.state = None                  # 실행기 상태 머리 단어 (None = 아직 모름)
        self.selecting = False             # 검지 콕 선택 대기 중 (/assist/select_state)
        self.last_gesture_t = -1e9
        self.last_gesture_what = ''
        self.pending = None                # 발행 대기 {'cmd','task','args','text','conf','t_match','t_emit'}
        self.confirm = None                # 확인 대기 {'cmd','task','args','text','conf','deadline'}
        self.ask_people = None             # "몇 명?" 대답 대기 (item + deadline)
        self.ask_seat = None               # "몇 번 자리?" 대답 대기 (물 따르기)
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
        if decision in ('emit', 'confirm_ask', 'confirmed', 'ask_people', 'people', 'ask_seat', 'seat'):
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
        for slot in ('pending', 'confirm', 'ask_people', 'ask_seat'):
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

    def _setup_args(self, n, text, origin, info):
        """인원 → seat_setting args (실행기 번호 상차림). 인원 초과면 안내하고 None"""
        if not 1 <= n <= self.max_people:
            self.log('reject', text, origin, reason='people_limit', people=n, **info)
            self.say(f'한 명부터 {self.max_people}명까지 말씀해 주세요')
            return None
        return {'people_count': n, 'target_seats': list(range(1, n + 1))}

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
        if origin == 'stt':                                 # 12-03: 녹음에 섞인 호출어 떼기 ("자비스, 다 치워줘")
            text = WAKE_RE.sub('', text or '').strip()
        if (origin == 'stt' and self.g('forward_to_safety') and text
                and any(w in text.lower() for w in self.safety_words)):
            self.safety_pub.publish(String(data=text))     # safety_monitor: stop_words → 정지, resume_words → 재개
        if not text:
            return
        if self.ask_seat is not None:
            a = self.ask_seat
            if self.matcher.is_stop(text) or self.matcher.answer(text) == 'no':
                self.ask_seat = None
                self.log('reject', a['text'], origin, command=a['cmd'], reason='seat_denied', answer=text)
                self.say('알겠어요, 하지 않을게요')
                return
            n = parse_seat(text, bare=True)
            if not n:
                self.log('ignore', text, origin, reason='awaiting_seat', command=a['cmd'])
                return
            self.ask_seat = None
            if not self._seat_ok(n, a['text'], origin, {'command': a['cmd'], 'answer': text}):
                return
            a['args'] = {'seat': n}
            self.log('seat', a['text'], origin, command=a['cmd'], answer=text, seat=n)
            self._after_args(a, origin)
            return
        if self.ask_people is not None:
            a = self.ask_people
            n = parse_people(text, bare=True)
            if self.matcher.is_stop(text) or self.matcher.answer(text) == 'no':
                self.ask_people = None
                self.log('reject', a['text'], origin, command=a['cmd'], reason='people_denied', answer=text)
                self.say('알겠어요, 하지 않을게요')
                return
            if not n:
                self.log('ignore', text, origin, reason='awaiting_people', command=a['cmd'])
                return
            self.ask_people = None
            args = self._setup_args(n, a['text'], origin, {'command': a['cmd'], 'answer': text})
            if args is None:
                return
            a['args'] = args
            self.log('people', a['text'], origin, command=a['cmd'], answer=text, people=n)
            self._after_args(a, origin)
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
        self.last_cmd[r.command] = now
        item = {'cmd': r.command, 'task': r.task, 'args': {}, 'text': text, 'conf': r.confidence,
                'origin': origin}
        if r.task == 'seat_setting':
            n = parse_people(text)
            n = n or int(self.g('default_people'))
            if not n:
                item['deadline'] = now + self.g('confirm_timeout_sec')
                self.ask_people = item
                self.log('ask_people', text, origin, **info)
                self.say(f'몇 명 준비할까요? {self.max_people}명까지 가능해요')
                return
            item['args'] = self._setup_args(n, text, origin, info)
            if item['args'] is None:
                return
        elif r.task in self.seat_tasks:
            n = parse_seat(text) or self.default_seat
            if not n:
                item['deadline'] = now + self.g('confirm_timeout_sec')
                self.ask_seat = item
                self.log('ask_seat', text, origin, **info)
                self.say(f'몇 번 자리에 놓을까요? 1번부터 {self.max_seats}번까지 있어요')
                return
            if not self._seat_ok(n, text, origin, info):
                return
            item['args'] = {'seat': n}
        self._after_args(item, origin, info)

    def _seat_ok(self, n, text, origin, info):
        if 1 <= n <= self.max_seats:
            return True
        self.log('reject', text, origin, reason='seat_limit', seat=n, **info)
        self.say(f'1번부터 {self.max_seats}번 자리까지 말씀해 주세요')
        return False

    def _after_args(self, item, origin, info=None):
        """(확인 단계) → 발행 대기"""
        if self.g('require_confirmation') and item['cmd'] in self.matcher.long_actions:
            item['deadline'] = time.monotonic() + self.g('confirm_timeout_sec')
            self.confirm = item
            self.log('confirm_ask', item['text'], origin,
                     **{**(info or {}), 'command': item['cmd'], 'args': item['args']})
            what = SPOKEN.get(item['cmd'], item['cmd'])
            if item['args'].get('people_count'):
                what = f"{item['args']['people_count']}명 자리 세팅"
            elif item['args'].get('seat'):
                what = f"{item['args']['seat']}번 자리에 물 따르기"
            self.say(f"{what} 할까요? 네 또는 아니오로 대답해 주세요")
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
        if self.ask_seat is not None and now > self.ask_seat['deadline']:
            a, self.ask_seat = self.ask_seat, None
            self.log('reject', a['text'], a['origin'], command=a['cmd'], reason='seat_timeout')
            self.say('대답이 없어서 하지 않을게요')
        if self.ask_people is not None and now > self.ask_people['deadline']:
            a, self.ask_people = self.ask_people, None
            self.log('reject', a['text'], a['origin'], command=a['cmd'], reason='people_timeout')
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
        if self.g('ack_text'):
            self.say(self.g('ack_text'))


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
