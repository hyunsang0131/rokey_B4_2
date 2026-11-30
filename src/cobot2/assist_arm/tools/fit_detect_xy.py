"""인식 위치 보정식 맞추기 (2026-11-30 Claude).

utensil_check 의 t(가리키기) 기록에서 '비전 원래 위치(target_raw_xy) → 실제 위치(target + 맞춘 양)' 쌍을 모아
닮음(이동+회전+배율) 또는 아핀 보정식을 맞추고, 남는 오차를 보여 준다. --apply 면 table_layout.yaml 에 쓴다.

  python3 tools/fit_detect_xy.py --since 14:20                # 오늘 14:20 이후 기록, 결과만 보기
  python3 tools/fit_detect_xy.py --since 14:20 --apply        # table_layout.yaml detect_xy_affine 에 반영
  옵션: --pose table_detect_j (기본) | table_view_j, --model similarity (기본) | affine | shift, --date 20261130
"""
import argparse
import glob
import os
from pathlib import Path

import numpy as np
import yaml

CFG = Path(__file__).resolve().parents[1] / 'config' / 'table_layout.yaml'


def load_pairs(date, since, pose):
    pairs = []
    for f in sorted(glob.glob(os.path.expanduser(f'~/data/assist_arm/utensil_check/{date}_*.yaml'))):
        for r in yaml.safe_load(open(f)) or []:
            if 'point' not in r or r.get('actual_minus_target_mm') is None or 'target_raw_xy' not in r:
                continue
            if r['time'] < since:
                continue
            want = 'observe' if pose == 'table_view_j' else 'detect'
            if r.get('detect_pose', 'detect') != want:
                continue
            raw = np.array(r['target_raw_xy'], float)
            actual = np.array(r['target_xy'], float) + np.array(r['actual_minus_target_mm'], float)
            # 수저는 손잡이 옆 방향만 눈으로 맞출 수 있다 → 길이 방향을 안 움직였으면 옆 방향만 제약으로
            n = None
            if r.get('finger_A_dir') is not None and not r.get('err_along_to_handle_end_mm'):
                n = np.array(r['finger_A_dir'], float)
                n = n / np.linalg.norm(n)
            pairs.append((raw, actual, f'{Path(f).stem} {r["time"]}', n))
    return pairs


def fit_dirs(raw, act, dirs, model):
    """방향 제약(n·실제 = n·예측)이 섞인 최소제곱. dirs[i] 가 None 이면 x·y 둘 다."""
    rows, rhs = [], []
    for (x, y), ac, n in zip(raw, act, dirs):
        if model == 'shift':
            J = np.array([[1, 0], [0, 1]], float)
            base = np.array([x, y], float)
        else:
            J = np.array([[x, -y, 1, 0], [y, x, 0, 1]], float)
            base = np.zeros(2)
        if n is None:
            rows += list(J); rhs += list(ac - base)
        else:
            rows.append(n @ J); rhs.append(n @ (ac - base))
    p = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    if model == 'shift':
        return np.array([[1.0, 0.0, p[0]], [0.0, 1.0, p[1]]])
    a, c, tx, ty = p
    return np.array([[a, -c, tx], [c, a, ty]])


def fit(raw, act, model):
    n = len(raw)
    if model == 'shift' or n < 3:
        t = (act - raw).mean(0)
        return np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]]])
    if model == 'affine' and n >= 4:
        X = np.c_[raw, np.ones(n)]
        M, *_ = np.linalg.lstsq(X, act, rcond=None)
        return M.T
    A, b = [], []                                   # 닮음: [a −c; c a] + t
    for (x, y), (u, v) in zip(raw, act):
        A += [[x, -y, 1, 0], [y, x, 0, 1]]
        b += [u, v]
    a, c, tx, ty = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)[0]
    return np.array([[a, -c, tx], [c, a, ty]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', default=None)
    ap.add_argument('--since', default='00:00')
    ap.add_argument('--pose', default='table_detect_j')
    ap.add_argument('--model', default='similarity', choices=['shift', 'similarity', 'affine'])
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    import datetime as dt
    date = a.date or f'{dt.date.today():%Y%m%d}'
    pairs = load_pairs(date, a.since, a.pose)
    if not pairs:
        print('기록 없음 (utensil_check 의 t 로 잰 점이 필요)')
        return
    raw = np.array([p[0] for p in pairs])
    act = np.array([p[1] for p in pairs])
    dirs = [p[3] for p in pairs]
    model = a.model
    if any(d is not None for d in dirs):
        if model == 'affine':
            model = 'similarity'                         # 옆 방향만 아는 점으로는 아핀(6개)이 불안정
        M = fit_dirs(raw, act, dirs, model)
    else:
        M = fit(raw, act, model)
    pred = raw @ M[:, :2].T + M[:, 2]

    def err(v, d):
        return abs(float(v @ d)) if d is not None else float(np.linalg.norm(v))
    before = np.array([err(ac - r, d) for r, ac, d in zip(raw, act, dirs)])
    after = np.array([err(ac - pr, d) for pr, ac, d in zip(pred, act, dirs)])
    print('(수저 점은 손잡이 옆 방향 오차만 셈)')
    for (r, ac, tag, _), e0, e1 in zip(pairs, before, after):
        print(f'  {tag}: 비전 {np.round(r, 1).tolist()} → 실제 {np.round(ac, 1).tolist()}  오차 {e0:.1f} → {e1:.1f} mm')
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    print(f'점 {len(pairs)}개, 모델 {model}: 배율 {scale:.4f}, 회전 {rot:+.2f}°, 이동 {np.round(M[:, 2], 1).tolist()}')
    print(f'오차 평균 {before.mean():.1f} → {after.mean():.1f} mm, 최대 {before.max():.1f} → {after.max():.1f} mm')
    if len(pairs) < 6:
        print('주의: 점이 6개보다 적으면 보정식이 불안정해요. 화면 여러 곳·여러 방향으로 더 재 주세요')
    used = [d for d in dirs if d is not None]
    if used and len(used) == len(dirs):
        spread = np.linalg.svd(np.array(used), compute_uv=False)
        if spread.min() < 0.35 * spread.max():
            print('주의: 수저 방향이 한쪽으로 몰려 있어요. 가로·세로·대각선으로 골고루 놓아 주세요')
    if a.apply:
        text = CFG.read_text()
        data = yaml.safe_load(text)
        cur = (data.get('detect_xy_affine') or {}).copy()
        cur[a.pose] = [[round(float(v), 6) for v in row] for row in M]
        block = 'detect_xy_affine:                    # 인식 자세별 위치 보정식 (실제 = A·비전 + t), tools/fit_detect_xy.py\n'
        for k, m in cur.items():
            block += f'  {k}: {m}\n'
        if 'detect_xy_affine:' in text:
            lines = text.split('\n')
            i = next(k for k, l in enumerate(lines) if l.startswith('detect_xy_affine:'))
            j = i + 1
            while j < len(lines) and lines[j].startswith('  '):
                j += 1
            lines[i:j] = block.rstrip('\n').split('\n')
            text = '\n'.join(lines)
        else:
            text = text.replace('grip_preopen:', block + 'grip_preopen:', 1)
        CFG.write_text(text)
        print(f'반영: {CFG} detect_xy_affine.{a.pose}')


if __name__ == '__main__':
    main()
