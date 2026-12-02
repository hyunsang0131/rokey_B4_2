"""통합 시험용 대체 모듈 (2026-11-30, 형님 통합 복사본 전용).

현상 님 docs/env-robot-spec 브랜치는 RL 정책(planner_policy.py, policies/)을 빼고 올렸다.
task_manager 가 이 모듈을 import 하므로, 없으면 노드가 뜨지 않는다.
여기서는 정책을 불러오지 못한 것으로 처리 → select_planner_policy 가 규칙 플래너로 실행.
현상 님 진짜 planner_policy.py 가 올라오면 이 파일을 지우고 그걸 쓴다.
"""


class NumpyPolicy:
    def __init__(self, path):
        raise ValueError('RL 정책 모듈이 아직 공개되지 않음 (통합 대체 모듈)')


expose_rule = None
