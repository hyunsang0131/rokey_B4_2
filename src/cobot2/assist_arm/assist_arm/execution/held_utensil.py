"""쥔 수저 높이 재기 (2026-11-30 Claude). ROS 없이 numpy 만.

들어 올린 뒤 손목 카메라로 쥔 수저 윗면을 보고, 미리 찍어 둔 '기준'(바닥에 평평하게 누운 수저를 집었을 때 — 손잡이
아랫면이 손끝보다 몇 mm 아래인지 정확히 앎)과 비교해, 이번에 손잡이를 손끝 기준 어디에 쥐었는지 구한다.
손목 카메라는 손가락 축이 화면 아래 가장자리라 수저의 한쪽 절반(공구 +y 쪽)만 보인다. 그래서 보이는 쪽이
머리인지 손잡이 끝인지에 따라 기준을 따로 둔다 (키 '<종류>:head' / '<종류>:handle').
같은 카메라·같은 거리로 기준과 비교하므로 깊이 치우침·손눈 보정 오차는 상쇄된다.

좌표: 공구(TCP) 좌표. z 는 손끝 쪽(+, 아래), 손끝은 z = tip_below_tcp(72).
  s  = 수저 축 위 거리 (공구 축에서 머리 쪽 +)
  zt = 그 위치 윗면 z (카메라에 가까운 쪽 = 작은 z, 하위 10 %)
"""
import math

import numpy as np

BIN_MM = 4.0
LATERAL_MM = 25.0


def head_dir_in_tool(handle_in_tool):
    """머리 쪽 수평 단위벡터 (공구 xy). handle_in_tool: 머리→손잡이 방향(공구 좌표)."""
    v = -np.asarray(handle_in_tool, float)[:2]
    n = float(np.linalg.norm(v))
    return np.array([0.0, 1.0]) if n < 1e-6 else v / n


def profile(points_tool, head_dir, bin_mm=BIN_MM, lateral_mm=LATERAL_MM, min_pts=8):
    """공구 좌표 점 → {구간 중심 s: 윗면 z}. 수저 축에서 lateral_mm 밖의 점은 버린다."""
    p = np.asarray(points_tool, float).reshape(-1, 3)
    d = np.asarray(head_dir, float)
    s = p[:, :2] @ d
    lat = np.abs(p[:, 0] * d[1] - p[:, 1] * d[0])
    keep = lat <= lateral_mm
    s, z = s[keep], p[keep, 2]
    out = {}
    for k in np.unique(np.floor(s / bin_mm)):
        sel = np.floor(s / bin_mm) == k
        if sel.sum() >= min_pts:
            out[round(float((k + 0.5) * bin_mm), 1)] = float(np.percentile(z[sel], 10))
    return out


def axial_grip(points_tool, head_dir, side, length, lateral_mm=LATERAL_MM, end_q=99.0, min_pts=40):
    """12-03 실물: 그릇 안에 기운 수저를 집으면 '머리에서 잡은 거리' 계산값과 실제가 달라 선반에 놓을 때 수저 전체가
    축 방향(−y)으로 밀렸다. 쥔 수저 윗면 점(공구 좌표)에서 보이는 쪽 끝까지 축 거리로 실제 값을 구한다.
    head: 머리 끝 s 가 곧 잡은 점 → 머리 거리. handle: 손잡이 끝 s(−) 로 길이 − |s|. → mm 또는 None (점 부족·모름)."""
    p = np.asarray(points_tool, float).reshape(-1, 3)
    d = np.asarray(head_dir, float)
    s = p[:, :2] @ d
    lat = np.abs(p[:, 0] * d[1] - p[:, 1] * d[0])
    s = s[lat <= lateral_mm]
    if len(s) < min_pts or side not in ('head', 'handle'):
        return None
    if side == 'head':
        return float(np.percentile(s, end_q))
    if not length:
        return None
    return float(length) + float(np.percentile(s, 100.0 - end_q))


def visible_side(prof):
    """보이는 쪽: s 중앙값이 + 면 머리, − 면 손잡이 끝."""
    if not prof:
        return None
    return 'head' if float(np.median(list(prof.keys()))) > 0 else 'handle'


def compare(meas, ref, min_bins=4, outlier_mm=2.0):
    """meas − ref 를 a + b·s 로 맞춘다 (겹치는 구간). → dict(a, b, n, rms) 또는 None.
    a: 공구 축(s=0)에서 높이 차 (− 면 이번이 더 위로, 즉 카메라 쪽으로 쥐어짐). b: 기울기 차 (mm/mm)."""
    keys = sorted(set(meas) & set(ref))
    if len(keys) < min_bins:
        return None
    s = np.array(keys, float)
    dz = np.array([meas[k] - ref[k] for k in keys])
    keep = np.ones(len(s), bool)
    for _ in range(2):
        A = np.column_stack((np.ones(keep.sum()), s[keep]))
        coef, *_ = np.linalg.lstsq(A, dz[keep], rcond=None)
        res = dz - (coef[0] + coef[1] * s)
        new = np.abs(res) <= max(outlier_mm, 2.5 * float(np.std(res[keep])))
        if new.sum() < min_bins or (new == keep).all():
            break
        keep = new
    A = np.column_stack((np.ones(keep.sum()), s[keep]))
    coef, *_ = np.linalg.lstsq(A, dz[keep], rcond=None)
    res = dz[keep] - A @ coef
    return {'a': float(coef[0]), 'b': float(coef[1]), 'n': int(keep.sum()), 'rms': float(np.sqrt(np.mean(res ** 2)))}


def check_tilt(plan, fit, side, max_diff_deg=5.0):
    """잰 손 안 기울기가 계획(비전 손잡이 기울기 − 숙임 = rel_pitch)과 크게 다르면 쓰지 않는다 → (써도 되나, 메모).
    12-01 실물: 손잡이 쪽 측정은 계획과 0.3° 안(포크 10.9/11.1, 숟가락 21.0/21.3)인데 포크 머리 쪽 측정은 16.0° 로
    계획 9.2° 와 7° 달라, 그대로 수평 보정하자 놓인 포크가 기울었다. 머리(갈퀴·목 굽음)는 모양이 있어서 기준을 잴 때와
    잡은 점이 다르면 같은 s 가 다른 부분을 가리켜 거짓 기울기가 생김. 높이(a)도 그 기울기로 맞춘 값이라 같이 버린다."""
    if fit is None or 'rel_pitch' not in plan:
        return True, ''
    meas = math.degrees(math.atan(fit['b']))
    want = abs(float(plan['rel_pitch']))
    if abs(meas - want) > max_diff_deg:
        return False, (f'손 안 기울기 {meas:+.1f}° 가 계획 {want:.1f}° 와 {abs(meas - want):.1f}° 달라 안 씀'
                       f' ({side} 쪽, 계획 높이로 놓음)')
    return True, ''


def apply(plan, fit, ref_bottom_above_tip, max_shift=15.0, max_rms=1.5):
    """비교 결과로 plan 의 bottom_above_tip·handle_in_tool 을 고친다. 믿기 어려우면 그대로 두고 이유를 돌려준다.
    → (고쳤나, 메모)."""
    if fit is None:
        return False, '겹치는 구간 부족'
    if fit['rms'] > max_rms:
        return False, f"맞춤 오차 큼 (rms {fit['rms']:.1f} mm)"
    if abs(fit['a']) > max_shift:
        return False, f"높이 차가 너무 큼 ({fit['a']:+.1f} mm)"
    old = plan.get('bottom_above_tip')
    plan['bottom_above_tip'] = float(ref_bottom_above_tip) - fit['a']
    hax = np.asarray(plan.get('handle_in_tool', [0.0, -1.0, 0.0]), float)
    h_xy = hax[:2] / max(1e-9, float(np.linalg.norm(hax[:2])))
    # 머리 쪽으로 갈수록 z 가 b 만큼 커짐(아래로) → 손잡이 쪽(반대)으로는 −b. 기준은 손 안에서 수평.
    v = np.array([h_xy[0], h_xy[1], -fit['b']])
    plan['handle_in_tool'] = v / np.linalg.norm(v)
    plan['held_measured'] = {'a': round(fit['a'], 2), 'b_deg': round(math.degrees(math.atan(fit['b'])), 2),
                             'rms': round(fit['rms'], 2), 'n': fit['n'],
                             'bottom_above_tip_plan': None if old is None else round(float(old), 2)}
    note = f"손잡이 아랫면 = 손끝 {plan['bottom_above_tip']:+.1f} mm"
    if old is not None:
        note += f" (계획 {float(old):+.1f})"
    return True, note + f", 손 안 기울기 {math.degrees(math.atan(fit['b'])):+.1f}°"
