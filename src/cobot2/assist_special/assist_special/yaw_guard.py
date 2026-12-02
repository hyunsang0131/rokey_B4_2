"""6축 감김 방지 (임시, 2026-11-30): 수직 하향 자세에서 그리퍼를 180° 돌려도 같은 파지면, 지금 손목에 가까운 쪽을 고른다.

문제: 인식 자세(table_detect_views, 6축 −155°/−183°)에서 계획된 잡기 각도로 바로 직선 이동하면 6축이 −360° 를 넘어
      알람 1908 (RViz 에뮬레이터에서 재현). 현상 님 정책 수정 전까지의 임시 방어.
규칙
  - 수직 하향(ZYZ b≈180) 자세만. 이때 도구 yaw = a − c.
  - 물건을 안 들고 있으면: yaw 와 yaw+180 중 지금 yaw 에 가까운 쪽 (회전 ≤ 90°) → 그 선택(flip)을 기억.
  - 들고 있으면: 잡을 때의 flip 을 그대로 (잡을 때 180° 돌렸으면 놓을 때도 180° 돌려야 물건 방향이 계획과 같음).
  - RG2 두 손가락은 대칭이라 파지는 같다. 손가락 가운데 치우침(grip_center_offset 1.25 mm)만 반대쪽으로 2.5 mm 달라짐.
"""
import numpy as np


def wrap(a):
    return (float(a) + 180.0) % 360.0 - 180.0


def is_vertical(pose, tol=1.0):
    return abs(abs(wrap(pose[4])) - 180.0) < tol


def tool_yaw(pose):
    return wrap(pose[3] - pose[5])


def with_flip(pose, flip):
    p = np.asarray(pose, float).copy()
    if flip:
        p[5] = wrap(p[5] - 180.0)          # yaw = a − c → c 를 180 빼면 yaw +180
    return p


def choose(pose, current, holding, last_flip):
    """→ (새 자세, flip). 수직 하향이 아니면 그대로 (flip 은 들고 있을 때만 유지)."""
    pose = np.asarray(pose, float)
    if pose.shape != (6,) or not is_vertical(pose):
        return pose, last_flip if holding else False
    if holding:
        return with_flip(pose, last_flip), last_flip
    if current is None or len(current) < 6 or not is_vertical(current, tol=20.0):
        return pose, False
    d = abs(wrap(tool_yaw(pose) - tool_yaw(current)))
    flip = d > 90.0
    return with_flip(pose, flip), flip
