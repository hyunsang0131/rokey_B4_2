"""배포 정책 선택(planner_mode)과 패키지 정책 무결성 (3f, Claude)."""

import hashlib
from pathlib import Path

from assist_arm.execution.planner_policy import NumpyPolicy, expose_rule
from assist_arm.execution.task_manager import DEFAULT_POLICY, default_policy_path, select_planner_policy

POLICIES = Path(__file__).resolve().parents[1] / 'policies'


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text):
        self.lines.append(('info', text))

    def warning(self, text):
        self.lines.append(('warning', text))


def test_packaged_policy_matches_hash_and_loads():
    path = POLICIES / DEFAULT_POLICY
    expected = (POLICIES / f'{DEFAULT_POLICY}.sha256').read_text().split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    policy = NumpyPolicy(path)
    assert policy.version == 5 and policy.K == 48           # 3g A (특징 v5)
    assert Path(default_policy_path()).name == DEFAULT_POLICY


def test_planner_modes():
    log = Log()
    assert isinstance(select_planner_policy('rl', '', log), NumpyPolicy)
    assert select_planner_policy('expose_rule', '', log) is expose_rule
    assert select_planner_policy('rule', '', log) is None
    assert select_planner_policy('없는모드', '', log) is None
    assert select_planner_policy('rl', '/nonexistent.npz', log) is None
    assert sum(level == 'warning' for level, _ in log.lines) == 2


def test_expose_rule_is_recorded_as_rule():
    assert getattr(expose_rule, 'planner_kind') == 'rule'
