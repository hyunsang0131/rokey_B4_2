"""C3 비교·판정. 정답(scenes.py)과 인식 결과(베이스 좌표 dict, perception_v2.parse_v2 형식)를 맞춰 오차를 잰다.

판정 기준 (실행 전 고정, 2026-11-28, 노션 '인식 v2' 5절·8-5절):
  위치 xy 오차 95% 분위 ≤ 5 mm
  윗면 높이 z_top 오차 95% 분위 ≤ 5 mm (목표 ≤ 3 mm)
  손잡이 방향 yaw 오차 95% 분위 ≤ 10°
  포갬 위아래(stack_state) 정답률 ≥ 95 %, 종류 정답률 ≥ 95 %
  필수 물체 누락률 ≤ 2 %
"""

import numpy as np

CRITERIA = {'xy_p95_mm': 5.0, 'z_p95_mm': 5.0, 'z_target_p95_mm': 3.0, 'yaw_p95_deg': 10.0,
            'stack_acc': 0.95, 'class_acc': 0.95, 'miss_rate': 0.02}
MATCH_XY_MM = 40.0
BOWLS = ('rice_bowl', 'soup_bowl')


def _compatible(truth_cls, det_cls):
    return det_cls == truth_cls or (det_cls == 'bowl' and truth_cls in BOWLS)


def angle_diff(a, b):
    """두 방향(도)의 차이 0~180."""
    d = (float(a) - float(b) + 180.0) % 360.0 - 180.0
    return abs(d)


def match(objects, dets):
    """정답 물체마다 인식 결과 하나를 짝짓는다(같은 종류, xy 40 mm 안). 위 물체(z 높은 것)부터 높이가 가까운 것.
    반환: [(정답, 인식 또는 None)], 짝 없는 인식 목록."""
    free = list(range(len(dets)))
    pairs = []
    for o in sorted(objects, key=lambda o: -o['z_top']):
        best = None
        for j in free:
            d = dets[j]
            if not _compatible(o['cls'], d['cls']):
                continue
            dxy = float(np.linalg.norm(np.asarray(d['xyz'][:2], float) - np.asarray(o['xy'], float)))
            if dxy > MATCH_XY_MM:
                continue
            cost = dxy + 0.5 * abs(float(d['xyz'][2]) - o['z_top'])
            if best is None or cost < best[0]:
                best = (cost, j)
        if best is None:
            pairs.append((o, None))
        else:
            free.remove(best[1])
            pairs.append((o, dets[best[1]]))
    return pairs, [dets[j] for j in free]


def score_scene(scene, dets):
    """한 번 본 결과 → 물체별 기록 목록."""
    rows = []
    pairs, extra = match(scene['objects'], dets)
    for o, d in pairs:
        row = {'scene': scene['id'], 'cls': o['cls'], 'required': o['required'], 'found': d is not None}
        if d is not None:
            row['class_ok'] = d['cls'] == o['cls']
            row['xy_err'] = float(np.linalg.norm(np.asarray(d['xyz'][:2], float) - np.asarray(o['xy'], float)))
            if o['check_z']:
                row['z_err'] = abs(float(d['xyz'][2]) - o['z_top'])
            if o['yaw'] is not None and d.get('yaw') is not None:
                row['yaw_err'] = angle_diff(d['yaw'], o['yaw'])
            if o['stack_state'] in (1, 2) and 'stack_state' in d:
                row['stack_ok'] = int(d['stack_state']) == int(o['stack_state'])
            row['uncertain'] = bool(d.get('uncertain'))
        rows.append(row)
    for d in extra:
        rows.append({'scene': scene['id'], 'cls': d['cls'], 'false_positive': True})
    return rows


def _p95(values):
    return float(np.percentile(values, 95)) if values else None


def summarize(rows):
    real = [r for r in rows if not r.get('false_positive')]
    found = [r for r in real if r['found']]
    req = [r for r in real if r['required']]
    xy = [r['xy_err'] for r in found]
    z = [r['z_err'] for r in found if 'z_err' in r]
    yaw = [r['yaw_err'] for r in found if 'yaw_err' in r]
    stack = [r['stack_ok'] for r in found if 'stack_ok' in r]
    cls = [r['class_ok'] for r in found]
    s = {'samples': len(real), 'found': len(found), 'false_positives': sum(1 for r in rows if r.get('false_positive')),
         'miss_rate': (sum(not r['found'] for r in req) / len(req)) if req else 0.0,
         'xy_p95_mm': _p95(xy), 'xy_max_mm': max(xy) if xy else None,
         'z_p95_mm': _p95(z), 'z_max_mm': max(z) if z else None,
         'yaw_p95_deg': _p95(yaw), 'yaw_max_deg': max(yaw) if yaw else None,
         'stack_acc': (sum(stack) / len(stack)) if stack else None,
         'class_acc': (sum(cls) / len(cls)) if cls else None,
         'uncertain_rate': (sum(r['uncertain'] for r in found) / len(found)) if found else None,
         'counts': {'xy': len(xy), 'z': len(z), 'yaw': len(yaw), 'stack': len(stack)}}
    c = CRITERIA
    s['pass'] = {
        'xy': s['xy_p95_mm'] is not None and s['xy_p95_mm'] <= c['xy_p95_mm'],
        'z': s['z_p95_mm'] is not None and s['z_p95_mm'] <= c['z_p95_mm'],
        'z_target': s['z_p95_mm'] is not None and s['z_p95_mm'] <= c['z_target_p95_mm'],
        'yaw': s['yaw_p95_deg'] is not None and s['yaw_p95_deg'] <= c['yaw_p95_deg'],
        'stack': s['stack_acc'] is not None and s['stack_acc'] >= c['stack_acc'],
        'class': s['class_acc'] is not None and s['class_acc'] >= c['class_acc'],
        'miss': s['miss_rate'] <= c['miss_rate'],
    }
    s['all_pass'] = all(v for k, v in s['pass'].items() if k != 'z_target')
    return s


def report(summary, by_scene=None):
    """사람이 읽는 표 (마크다운)."""
    s, c = summary, CRITERIA
    ok = lambda b: '통과' if b else '미달'  # noqa: E731
    f = lambda v, d=1: '—' if v is None else f'{v:.{d}f}'  # noqa: E731
    lines = ['| 항목 | 결과 | 기준 | 판정 |', '|---|---|---|---|',
             f"| 위치 xy 95% | {f(s['xy_p95_mm'])} mm (최대 {f(s['xy_max_mm'])}) | ≤ {c['xy_p95_mm']} mm | {ok(s['pass']['xy'])} |",
             f"| 윗면 높이 95% | {f(s['z_p95_mm'])} mm (최대 {f(s['z_max_mm'])}) | ≤ {c['z_p95_mm']} mm (목표 {c['z_target_p95_mm']}) | {ok(s['pass']['z'])}{' (목표 달성)' if s['pass']['z_target'] else ''} |",
             f"| 손잡이 방향 95% | {f(s['yaw_p95_deg'])}° (최대 {f(s['yaw_max_deg'])}) | ≤ {c['yaw_p95_deg']}° | {ok(s['pass']['yaw'])} |",
             f"| 포갬 위아래 정답률 | {f(None if s['stack_acc'] is None else 100 * s['stack_acc'])} % | ≥ {100 * c['stack_acc']:.0f} % | {ok(s['pass']['stack'])} |",
             f"| 종류 정답률 | {f(None if s['class_acc'] is None else 100 * s['class_acc'])} % | ≥ {100 * c['class_acc']:.0f} % | {ok(s['pass']['class'])} |",
             f"| 필수 물체 누락률 | {100 * s['miss_rate']:.1f} % | ≤ {100 * c['miss_rate']:.0f} % | {ok(s['pass']['miss'])} |",
             f"| 오검출 / 애매 표시 | {s['false_positives']}개 / {f(None if s['uncertain_rate'] is None else 100 * s['uncertain_rate'])} % | 참고 | — |",
             '', f"**종합: {'통과' if s['all_pass'] else '미달'}** (표본 {s['samples']}개, 검출 {s['found']}개)"]
    if by_scene:
        lines += ['', '| 장면 | 물체 | xy | z | yaw | 위아래 |', '|---|---|---|---|---|---|']
        for r in by_scene:
            if r.get('false_positive'):
                lines.append(f"| {r['scene']} | 오검출 {r['cls']} | | | | |")
            elif not r['found']:
                lines.append(f"| {r['scene']} | {r['cls']} {'누락' if r['required'] else '(가려짐)'} | | | | |")
            else:
                lines.append(f"| {r['scene']} | {r['cls']}{'' if r['class_ok'] else ' (종류 틀림)'} | {r['xy_err']:.1f} | "
                             f"{f(r.get('z_err'))} | {f(r.get('yaw_err'))} | {'' if 'stack_ok' not in r else ('O' if r['stack_ok'] else 'X')} |")
    return '\n'.join(lines)


def fake_detections(scene, rng, sigma_xy=1.5, sigma_z=1.5, sigma_yaw=3.0, drop_hidden=True):
    """정답 + 잡음 → 가짜 인식 결과 (스크립트·판정 검증용)."""
    out = []
    for o in scene['objects']:
        if drop_hidden and not o['required']:
            continue
        xyz = [o['xy'][0] + rng.normal(0, sigma_xy), o['xy'][1] + rng.normal(0, sigma_xy), o['z_top'] + rng.normal(0, sigma_z)]
        d = {'cls': o['cls'], 'xyz': np.array(xyz), 'score': 0.9, 'stack_state': o['stack_state'], 'uncertain': False}
        if o['yaw'] is not None:
            d['yaw'] = o['yaw'] + rng.normal(0, sigma_yaw)
        out.append(d)
    return out


