"""음성 문장 → 명령 이름 + 신뢰도 (ROS 없이 테스트 가능한 순수 로직).

신뢰도 = 문구 일치 점수 × STT 신뢰도(있을 때)
  · 공백·문장부호를 지운 문장 안에 문구가 그대로 들어 있으면 1.0
  · 아니면 문구 길이 ±1 글자 창으로 문장을 훑어 가장 비슷한 부분의 SequenceMatcher 비율
"""
import difflib
import re
from dataclasses import dataclass, field

_STRIP = re.compile(r"[\s.,!?~·…\"'“”‘’()\[\]{}:;\-]+")
RESERVED = {'tasks', 'long_actions', 'negation_words', 'stop_words', 'confirm_yes', 'confirm_no',
            'max_people', 'setup_count_verbs', 'safety_words', 'max_seats', 'seat_tasks', 'default_seat'}
DEFAULT_TASKS = {'table_full_setup': 'seat_setting', 'table_full_clear': 'clear_all'}

# 인원 (상엽 님 번호 상차림과 같게: N명 → 자리 1..N)
_NUM_WORD = {'한': 1, '하나': 1, '일': 1, '두': 2, '둘': 2, '이': 2, '세': 3, '셋': 3, '삼': 3,
             '네': 4, '넷': 4, '사': 4, '다섯': 5, '오': 5}
_PEOPLE = re.compile(r'(\d+|다섯|하나|한|두|둘|세|셋|네|넷|일|이|삼|사|오)(?:명|사람|분)')
_BARE_COUNT = {'하나': 1, '한': 1, '둘': 2, '두': 2, '셋': 3, '세': 3, '넷': 4,
               '1': 1, '2': 2, '3': 3, '4': 4}


def norm(text):
    return _STRIP.sub('', str(text or '')).lower()


def _num(tok):
    return int(tok) if tok.isdigit() else _NUM_WORD.get(tok)


def parse_people(text, bare=False):
    """'두 명', '3명', '세 분' → 인원 수. bare=True 면 대답으로 온 '둘'·'2' 만 있어도 인정 (몇 명? 질문의 대답)"""
    t = norm(text)
    m = _PEOPLE.search(t)
    if m:
        return _num(m.group(1))
    if bare and t in _BARE_COUNT:
        return _BARE_COUNT[t]
    return None


_SEAT = re.compile(r'(\d+|일|이|삼|한|두|세|첫)(?:번째|번)')
_SEAT_WORD = {'일': 1, '첫': 1, '한': 1, '이': 2, '두': 2, '삼': 3, '세': 3}


def parse_seat(text, bare=False):
    """'1번 자리', '두 번째 자리', '삼번' → 자리 번호. bare=True 면 대답으로 온 '1'·'일'·'하나' 도 인정"""
    t = norm(text)
    m = _SEAT.search(t)
    if m:
        tok = m.group(1)
        return int(tok) if tok.isdigit() else _SEAT_WORD.get(tok)
    if bare:
        if t in _BARE_COUNT:
            return _BARE_COUNT[t]
        if t in ('일', '이', '삼'):
            return _SEAT_WORD[t]
    return None


def phrase_score(text_n, phrase_n):
    """정규화된 문장과 문구의 일치 점수 0~1"""
    if not phrase_n or not text_n:
        return 0.0
    if phrase_n in text_n:
        return 1.0
    n = len(phrase_n)
    if len(text_n) < n - 1:
        return difflib.SequenceMatcher(None, text_n, phrase_n).ratio()
    best = 0.0
    for w in (n - 1, n, n + 1):
        if w <= 0 or w > len(text_n):
            continue
        for i in range(len(text_n) - w + 1):
            best = max(best, difflib.SequenceMatcher(None, text_n[i:i + w], phrase_n).ratio())
    return best


@dataclass
class MatchResult:
    command: str | None = None
    task: str | None = None
    confidence: float = 0.0
    reason: str = ''               # '' = 일치, negated / ambiguous / no_match / stop_word / empty
    scores: dict = field(default_factory=dict)


class CommandMatcher:
    def __init__(self, cfg):
        cfg = cfg or {}
        tasks = {**DEFAULT_TASKS, **(cfg.get('tasks') or {})}
        self.commands = {}
        for name, phrases in cfg.items():
            if name in RESERVED or not isinstance(phrases, list):
                continue
            if name not in tasks:
                raise ValueError(f'명령 {name} 의 작업(tasks)이 없음')
            self.commands[name] = {'task': tasks[name], 'phrases': list(phrases),
                                   'norm': [norm(p) for p in phrases if norm(p)]}
        if not self.commands:
            raise ValueError('음성 명령이 하나도 없음')
        self.long_actions = set(cfg.get('long_actions') or [])
        self.negation = [norm(w) for w in cfg.get('negation_words') or [] if norm(w)]
        self.stop = [norm(w) for w in cfg.get('stop_words') or [] if norm(w)]
        self.yes = [norm(w) for w in cfg.get('confirm_yes') or [] if norm(w)]
        self.no = [norm(w) for w in cfg.get('confirm_no') or [] if norm(w)]
        # "두 명 준비해 줘" 처럼 인원 + 이 말이 있으면 table_full_setup 으로 본다
        self.count_verbs = [norm(w) for w in cfg.get('setup_count_verbs') or [] if norm(w)]

    @staticmethod
    def _has(text_n, words):
        return any(w in text_n for w in words)

    def is_stop(self, text):
        return self._has(norm(text), self.stop)

    def answer(self, text):
        """확인 질문 대답: 'yes' / 'no' / None. '아니'가 '네'보다 우선 (부정이 섞이면 실행 안 함)"""
        t = norm(text)
        if self._has(t, self.no) or self._has(t, self.negation):
            return 'no'
        if self._has(t, self.yes):
            return 'yes'
        return None

    def match(self, text, stt_confidence=1.0, ambiguity_margin=0.15, min_confidence=0.0):
        t = norm(text)
        if not t:
            return MatchResult(reason='empty')
        if self._has(t, self.stop):
            return MatchResult(reason='stop_word')
        scores = {name: max((phrase_score(t, p) for p in c['norm']), default=0.0)
                  for name, c in self.commands.items()}
        if ('table_full_setup' in scores and self._has(t, self.count_verbs)
                and parse_people(t) is not None):
            scores['table_full_setup'] = 1.0
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        name, top = ranked[0]
        conf = round(top * max(0.0, min(1.0, float(stt_confidence))), 3)
        res = MatchResult(command=name, task=self.commands[name]['task'], confidence=conf,
                          scores={k: round(v, 3) for k, v in scores.items()})
        if self._has(t, self.negation):
            res.reason = 'negated'
        elif top <= 0.0:
            res.reason = 'no_match'
        elif len(ranked) > 1 and ranked[1][1] >= min_confidence > 0 and top - ranked[1][1] < ambiguity_margin:
            res.reason = 'ambiguous'
        return res
