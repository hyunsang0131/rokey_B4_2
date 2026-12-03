"""은상 시간 안정화(tableware_seg_depth_amodal 노드의 temporal 단계)를 서비스 요청 한 번 안에서 돌린다 (12-01).

은상 노드는 영상이 올 때마다(10 fps) 필터를 갱신하고 '안정' 물체를 토픽으로 낸다. 서비스는 요청 때만 1초 영상을
모으므로, 그 영상들을 10 fps 간격으로 골라 같은 순서로 넣는다. 12-01: 마지막 갱신 하나가 아니라, 갱신마다 안정이었던
물체를 세어 절반(vote_frac) 이상에서 안정이었던 물체를 쓴다 (서비스는 2초 = 20장). 로봇은 인식 중 멈춰
있으므로 stationary=True. 단계(은상 코드 그대로):
  1. 영상마다 YOLO 분할 결과 → 기록 (종류, 확신도, 상자, 마스크)
  1a. filter_contained_duplicates (12-01 은상 Final_model 의 containment_filter_v2, 노드 containment_enable):
     큰 그릇 안에 같은 종류의 작은 '조각' 검출이 숟가락 경계를 따라 생기고 깊이가 이어지면 그 조각만 뺀다
     (조각 때문에 겹침 애매로 그릇이 통째로 빠지던 경우). 근거가 모자라면 둘 다 둔다
  1b. merge_fragments (run_debug_ours.sh 의 occlusion_merge_enable): 숟가락 등에 가려 둘로 나뉜 둥근 그릇 조각을
     깊이로 앞뒤가 맞을 때만 하나로
  1b'. cross_class_dedupe (11-30 dedupe_cross_class 를 12-01 겹침 판정 앞으로): 같은 그릇을 다른 그릇 종류로 동시에 본
     검출(상자 IoU ≥ 0.8)은 확신도 높은 하나만. 뒤에 두면 separate_overlaps 가 같은 깊이라 앞뒤를 못 가려 둘 다
     '겹침 애매'로 버린 뒤라 소용없음 (12-01 실물: 잘린 +y 밥그릇이 rice_bowl·soup_bowl 둘로 → 둘 다 빠짐)
  1c. utensils_on_top (12-01 우리 규칙): 수저와 그릇·접시가 겹치면 겹친 곳은 수저가 위다 (수저가 그릇 밑에 깔리지
     않음) → 그릇 마스크에서 수저 화소를 뺀다. 평평한 숟가락은 접시보다 3~5 mm 만 높아, 그릇 밖으로 손잡이가 나온
     기울어진 포크는 깊이 차이가 기준 근처라, 은상 깊이 기준(5 mm)으로 앞뒤를 못 가려 둘 다 '겹침 애매'로 빠지던
     문제 (12-01 실물: 접시, +y 밥그릇 3번 중 2번)
  1d. bowls_nested_on_top (12-02 우리 규칙): 다른 종류의 큰 그릇 안에 든 작은 그릇이 위다 → 큰 그릇 마스크에서
     작은 그릇 화소를 뺀다 (오목한 그릇은 안쪽 바닥이 바깥 그릇 테두리보다 멀어 깊이로 앞뒤를 못 가림)
  2. separate_overlaps: 두 마스크가 크게 겹치면 깊이로 앞뒤가 확인될 때만 앞 물체에 겹친 화소를 주고,
     아니면 둘 다 '겹침 애매' (그 영상에서 위치 무효)
  3. mask_xyz_m: 마스크(겹친 화소 뺀) 안 깊이 중 가까운 쪽 무리의 3D 중앙값 = 보이는 윗면 위치 (카메라 m)
     — 은상 필터의 흔들림·깊이 판정에만 쓴다. 서비스가 돌려주는 위치는 상자 중심 (stable_detections 설명)
  4. OcclusionTemporalFilter.update: 마스크·상자·중심·깊이로 영상 사이 같은 물체를 잇고, 창(5장) 중 3장 이상,
     종류 투표, 확신도 EMA, 3D 중앙값(흔들림 25 mm 안), 면적 급변·겹침 애매면 탈락
ROS 없이 numpy/OpenCV 만 (시험 가능).
"""
from collections import Counter

import cv2
import numpy as np

from .containment_filter_v2 import ContainmentConfig, filter_contained_duplicates
from .occlusion_merge import merge_fragments
from .temporal_occlusion import ROUND, UTENSIL, OcclusionTemporalFilter, separate_overlaps

# 은상 Final_model README 실행값 (window 5, min_hits 3, temporal_ema_alpha 0.15) + 은상 노드 기본값
DEFAULTS = dict(window=5, min_hits=3, ema_alpha=0.15, max_center_spread_px=35.0, max_xyz_spread_m=0.025,
                min_depth_ratio=0.20, max_depth_spread_m=0.080,
                min_depth_m=0.12, max_depth_m=2.0, min_valid_pixels=15, min_valid_ratio=0.03,
                fps=10.0, occlusion_merge=True, occlusion_max_gap_px=60.0, occlusion_depth_tol_m=0.025,
                occlusion_front_margin_m=0.002, containment=True, utensil_on_top=True,
                cross_class_dedupe=True, cross_class_iou=0.8, vote_frac=0.5, nested_bowl_on_top=True)


def mask_xyz_m(mask, depth_m, intr, min_depth_m, max_depth_m, min_valid_pixels, min_valid_ratio):
    """은상 tableware_seg_depth_amodal.mask_xyz_m 과 같은 계산 (CameraInfo 대신 fx·fy·ppx·ppy 사전)."""
    binary = (mask > 0).astype(np.uint8)
    inner = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
    if int(inner.sum()) >= max(20, min_valid_pixels):
        binary = inner
    area = int(binary.sum())
    if area == 0:
        return {'valid': False, 'reason': 'empty_mask', 'valid_pixels': 0, 'valid_ratio': 0.0}
    ys, xs = np.nonzero(binary)
    z = depth_m[ys, xs]
    good = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    count = int(good.sum())
    ratio = count / area
    result = {'valid': False, 'valid_pixels': count, 'mask_pixels': area, 'valid_ratio': round(ratio, 3)}
    if count < min_valid_pixels or ratio < min_valid_ratio:
        result['reason'] = 'insufficient_valid_depth'
        return result
    ys, xs, z = ys[good], xs[good], z[good].astype(np.float64)
    q20 = float(np.quantile(z, 0.20))
    near = (z >= q20 - 0.012) & (z <= q20 + 0.030)
    if np.count_nonzero(near) >= min_valid_pixels:
        xs, ys, z = xs[near], ys[near], z[near]
    fx, fy, cx, cy = float(intr['fx']), float(intr['fy']), float(intr['ppx']), float(intr['ppy'])
    px = ((xs.astype(np.float64) - cx) / fx) * z
    py = ((ys.astype(np.float64) - cy) / fy) * z
    result.update({'valid': True,
                   'camera_xyz_m': [round(float(np.median(px)), 5), round(float(np.median(py)), 5),
                                    round(float(np.median(z)), 5)],
                   'depth_spread_m': round(float(np.quantile(z, 0.90) - np.quantile(z, 0.10)), 4)})
    return result


def pick_frames(n, stamps_s=None, fps=10.0):
    """1초 동안 모은 n 장 중 은상 노드(max_fps 10)처럼 1/fps 간격으로 고른 번호들. 시각을 모르면 고르게."""
    if n <= 0:
        return []
    if stamps_s is None:
        k = max(1, min(n, int(round(fps))))
        return sorted(set(np.linspace(0, n - 1, k).round().astype(int).tolist()))
    out, last = [], None
    for i, t in enumerate(stamps_s):
        if last is None or t - last >= 1.0 / fps - 1e-3:
            out.append(i)
            last = t
    return out


DISH_GROUP = ('rice_bowl', 'soup_bowl', 'plate', 'bowl', 'side_dish', 'side_dish_bowl', 'cup')


def _box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_size_box(a, b, ratio=0.9):
    """두 상자의 가로·세로가 각각 ratio 이상 같은가. 포갠 밥그릇(지름 110)·국그릇(140)은 0.79 라 다르다고 본다."""
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    return min(wa, wb) >= ratio * max(wa, wb) and min(ha, hb) >= ratio * max(ha, hb)


def cross_class_dedupe(records, iou_min=0.8):
    """같은 물체를 다른 그릇 종류로 동시에 본 기록(상자 IoU ≥ iou_min 이고 가로·세로가 거의 같음)은 확신도 높은 하나만.
    → (기록들, 뺀 수). 포갠 밥그릇·국그릇은 크기가 달라 둘 다 남는다 — 12-01 실물: 화면 끝에서 둘 다 잘리면 상자
    IoU 가 0.8 을 넘어 안쪽 밥그릇이 빠짐 → 크기 비교를 더함."""
    order = sorted(range(len(records)), key=lambda i: -float(records[i]['confidence']))
    keep = []
    for i in order:
        r = records[i]
        if r['label'] in DISH_GROUP and any(records[j]['label'] in DISH_GROUP and records[j]['label'] != r['label']
                                            and _box_iou(records[j]['bbox'], r['bbox']) >= iou_min
                                            and same_size_box(records[j]['bbox'], r['bbox']) for j in keep):
            continue
        keep.append(i)
    return [records[i] for i in sorted(keep)], len(records) - len(keep)


def utensils_on_top(records, larger=1.2):
    """수저와 겹치는 그릇·접시(수저보다 larger 배 이상 큰 것)의 마스크에서 겹친 수저 화소를 뺀 새 기록들.
    수저 마스크·다른 기록은 그대로. → (기록들, 바꾼 그릇 수)"""
    out, n = list(records), 0
    ut = [np.asarray(r['mask'], bool) for r in records if r['label'] in UTENSIL]
    if not ut:
        return out, 0
    for i, r in enumerate(records):
        if r['label'] not in ROUND:
            continue
        m = np.asarray(r['mask'], bool)
        cut = np.zeros_like(m)
        for u in ut:
            nu = int(u.sum())
            if nu and (m & u).any() and m.sum() >= larger * nu:
                cut |= m & u
        if cut.any():
            out[i] = {**r, 'mask': (m & ~cut).astype(np.uint8)}
            n += 1
    return out, n


def bowls_nested_on_top(records, contain=0.9, larger=1.2):
    """12-02 실물: 국그릇 안 밥그릇을 바로 위에서 보면 밥그릇 마스크 깊이(안쪽 바닥, 식탁 위 ~17 mm)가 둘레의 국그릇
    테두리·안벽(~30–46 mm)보다 멀어 separate_overlaps 가 앞뒤를 못 가리고 둘 다 '겹침 애매'로 버렸다 (식탁에 남았는데
    '다 치움'). 오목한 그릇은 깊이 중앙값으로 앞뒤를 가릴 수 없으므로 수저 규칙(utensils_on_top)처럼 모양으로 정한다:
    둥근 식기 마스크가 다른 종류의 더 큰(larger 배) 둥근 식기 마스크 안에 contain 이상 들어 있으면 작은 쪽이 위
    (안에 담김) → 큰 쪽 마스크에서 겹친 화소를 뺀다. 같은 종류는 조각일 수 있어 건드리지 않음.
    → (기록들, 바꾼 바깥 식기 수)"""
    out, n = list(records), 0
    masks = [np.asarray(r['mask'], bool) for r in records]
    for i, r in enumerate(records):
        if r['label'] not in ROUND:
            continue
        m = masks[i]
        cut = np.zeros_like(m)
        for j, q in enumerate(records):
            if j == i or q['label'] not in ROUND or q['label'] == r['label']:
                continue
            inner = masks[j]
            k = int(inner.sum())
            if k and m.sum() >= larger * k and int((m & inner).sum()) >= contain * k:
                cut |= m & inner
        if cut.any():
            out[i] = {**r, 'mask': (m & ~cut).astype(np.uint8)}
            n += 1
    return out, n


def _finish(o, last_masks, flt):
    """안정 물체에 위치용 정보를 붙인다 (그 갱신의 마스크·추적 기록으로)."""
    # 가운데 깊이를 잴 때 뺄 화소: 그 장에서 이 물체보다 작은 다른 물체 마스크 (12-01 실물: 밥그릇 가운데를
    # 지나는 숟가락 손잡이 윗면을 재서 밥그릇이 ~20 mm 높게 나옴). 더 큰 물체(밖 그릇)는 빼지 않음
    own = int(o.get('source_detection_id', -1))
    if 0 <= own < len(last_masks):
        area = int(last_masks[own].sum())
        ex = np.zeros_like(last_masks[own])
        for j, m in enumerate(last_masks):
            if j != own and int(m.sum()) < area:
                ex |= m
        o['center_exclude'] = ex
        o['own_mask'] = last_masks[own]
    # 위치용 상자: 창 안 상자들의 좌표별 중앙값 (12-01)
    tr = flt.tracks.get(int(o['track_id']))
    boxes = [v['bbox_xyxy'] for v in (tr.history if tr is not None else []) if v is not None]
    o['bbox_median'] = [round(float(v), 1) for v in np.median(np.asarray(boxes, float), axis=0)] if boxes \
        else list(o['bbox_xyxy'])


def stable_objects(records_per_frame, depths_m, intr, cfg=None):
    """records_per_frame: 영상마다 [{'label', 'confidence', 'bbox':[x1,y1,x2,y2], 'mask'(원본 크기 0/1)}].
    depths_m: 영상마다 정렬 깊이 (m). → (안정 물체들, 마지막 영상 후보 상태 Counter, 조각 병합 최대 수).
    안정 물체: {'class', 'confidence'(EMA), 'bbox_xyxy'(마지막), 'camera_xyz_m'(중앙값), 'class_votes', ...}"""
    c = {**DEFAULTS, **(cfg or {})}
    flt = OcclusionTemporalFilter(window=int(c['window']), min_hits=int(c['min_hits']), ema_alpha=float(c['ema_alpha']),
                                  max_center_spread_px=float(c['max_center_spread_px']),
                                  max_xyz_spread_m=float(c['max_xyz_spread_m']),
                                  min_depth_ratio=float(c['min_depth_ratio']),
                                  max_depth_spread_m=float(c['max_depth_spread_m']))
    stable, info, merged, last_masks, dup, amb_last, xdup = [], [], 0, [], 0, [], 0
    seen, votes = {}, Counter()
    ccfg = ContainmentConfig()                       # 은상 노드 기본값 그대로
    step_ns = int(1e9 / float(c['fps']))
    for f, (records, depth) in enumerate(zip(records_per_frame, depths_m)):
        records = [{**r, 'source_index': i, 'external_id': None} for i, r in enumerate(records)]
        if c['containment'] and records:
            n0 = len(records)
            records, _audit = filter_contained_duplicates(records, depth, ccfg)
            dup = max(dup, n0 - len(records))
        if c['cross_class_dedupe'] and records:
            records, n = cross_class_dedupe(records, float(c['cross_class_iou']))
            xdup = max(xdup, n)
        if c['occlusion_merge'] and records:
            records, n = merge_fragments(records, depth, float(c['occlusion_max_gap_px']),
                                         float(c['occlusion_depth_tol_m']), float(c['occlusion_front_margin_m']))
            merged = max(merged, n)
        if c['utensil_on_top'] and records:
            records, _n = utensils_on_top(records)
        if c['nested_bowl_on_top'] and records:
            records, _n = bowls_nested_on_top(records)
        exclusive, ambiguous, supported, _ = separate_overlaps(records, depth) if records else ([], set(), set(), None)
        amb_last = [(records[i]['label'], [int(round(v)) for v in records[i]['bbox']]) for i in sorted(ambiguous)]
        objects, masks = [], []
        for idx, rec in enumerate(records):
            mask = exclusive[idx]
            measure = mask_xyz_m(mask, depth, intr, float(c['min_depth_m']), float(c['max_depth_m']),
                                 int(c['min_valid_pixels']), float(c['min_valid_ratio']))
            obj = {'id': idx, 'class': rec['label'], 'confidence': round(float(rec['confidence']), 4),
                   'bbox_xyxy': [round(float(v), 1) for v in rec['bbox']], **measure}
            if idx in ambiguous:
                obj.update(overlap_ambiguous=True, uncertain=True)
            elif idx in supported:
                obj.update(overlap_depth_supported=True, uncertain=True)
            if rec.get('merged'):
                obj.update(occlusion_merged=True, uncertain=True)
            objects.append(obj)
            masks.append(mask)
        stable, info = flt.update(objects, masks, (f + 1) * step_ns, stationary=True)
        last_masks = [np.asarray(r['mask'], bool) for r in records]
        for o in stable:                                # 12-01 다수결: 갱신마다 안정이었던 물체를 추적 번호별로 센다
            o = dict(o)
            _finish(o, last_masks, flt)
            tid = int(o['track_id'])
            seen[tid] = o                               # 그 추적의 가장 최근 안정 모습
            votes[tid] += 1
    # 다수결 (12-01 실물: 화면 끝 포갠 국·밥그릇이 1초 중 마지막 창에서만 흔들려 3번 중 1번 통째로 빠짐): 안정 판정이
    # 날 수 있는 갱신(min_hits 번째 장부터) 중 vote_frac 이상에서 안정이었던 물체. 같은 물체가 추적 번호가 바뀌어 둘로
    # 셈해지면 (같은 종류·상자 IoU ≥ 0.5) 표가 많은 쪽
    possible = max(1, len(records_per_frame) - int(c['min_hits']) + 1)
    need = max(1, int(np.ceil(float(c['vote_frac']) * possible)))
    picked = sorted((t for t in seen if votes[t] >= need), key=lambda t: -votes[t])
    stable = []
    for t in picked:
        o = seen[t]
        if any(p['class'] == o['class'] and _box_iou(p['bbox_xyxy'], o['bbox_xyxy']) >= 0.5 for p in stable):
            continue
        o['votes'] = f'{votes[t]}/{possible}'
        stable.append(o)
    status = Counter(i['status'] for i in info)
    if dup:
        status['contained_duplicate_removed'] = dup   # 영상 한 장에서 뺀 포갬 조각 수의 최대
    if xdup:
        status['cross_class_duplicate_removed'] = xdup   # 같은 그릇을 다른 종류로 본 검출을 뺀 수 (한 장 최대)
    for label, box in amb_last:                         # 마지막 장에서 '겹침 애매'로 빠진 물체 (종류·상자, 로그 확인용)
        status[f'애매:{label}{box}'] += 1
    return stable, status, merged


def stable_detections(stable, class_ids, w, h, margin, min_score):
    """은상 안정 물체 → 서비스 검출 [{label, box, box_med, score, edge, xyz_mm}]. 확신도는 EMA (min_score 미만 버림).
    box(마지막 장)는 가장자리 판단·채움 정도용, box_med(창 중앙값)는 위치용, exclude 는 가운데 깊이에서 뺄 화소. xyz_mm(마스크 윗면 중앙값)은 참고용:
    12-01 실물 — 밥그릇이 한쪽으로 치우쳐 들어 있는 국그릇은 보이는 초승달만 마스크라 중심이 ~30 mm 끌려감
    → 서비스는 위치를 상자 중심 광선으로 계산한다 (예전 all: 과 같음, 로봇 쪽 테두리 높이 보정이 이걸 전제)."""
    out = []
    for o in stable:
        cid = class_ids.get(o['class'])
        if cid is None or float(o['confidence']) < min_score:
            continue
        x1, y1, x2, y2 = o['bbox_xyxy']
        edge = ((1 if x1 < margin else 0) | (2 if y1 < margin else 0)
                | (4 if x2 > w - 1 - margin else 0) | (8 if y2 > h - 1 - margin else 0))
        out.append({'label': cid, 'box': [float(v) for v in o['bbox_xyxy']], 'exclude': o.get('center_exclude'),
                    'own_mask': o.get('own_mask'),
                    'box_med': [float(v) for v in o.get('bbox_median', o['bbox_xyxy'])], 'score': float(o['confidence']),
                    'edge': edge, 'xyz_mm': [1000.0 * float(v) for v in o['camera_xyz_m']],
                    'merged': bool(o.get('occlusion_merged'))})
    return out


def held_rim_band(masks, depth, near_max=420.0, inset_px=3, band_px=8, min_near_frac=0.3, min_pixels=60):
    """12-03: 쥔 그릇·접시의 테두리 띠 화소 (us, vs, z mm) — 손목 카메라에서 위로 보이는 외곽선이 테두리라, 마스크를
    inset 만큼 깎고 그 안쪽 band 폭만 남긴 띠의 깊이(near_max 안). 쥔 식기 = 가까운 화소가 가장 많은 마스크. 없으면 None.
    로봇은 이 점들로 테두리 평면을 맞춰 손 안에서 식기가 얼마나 기울었는지 잰다 (벽이 벌어져 수직 손가락에 맞춰 돎)."""
    best, best_n = None, 0
    k = lambda r: np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    for m in masks:
        m = np.asarray(m, np.uint8)
        inner = cv2.erode(m, k(inset_px)) if inset_px else m
        core = cv2.erode(inner, k(band_px))
        band = (inner > 0) & ~(core > 0)
        vs, us = np.nonzero(band)
        if len(us) < min_pixels:
            continue
        z = np.asarray(depth, float)[vs, us]
        ok = (z > 0) & (z < near_max)
        if ok.sum() < min_pixels or ok.mean() < min_near_frac:
            continue
        if ok.sum() > best_n:
            best, best_n = (us[ok], vs[ok], z[ok]), int(ok.sum())
    return best


def ring_depth(depth, own_mask, exclude, min_pixels=30):
    """12-02: 바닥 깊이를 못 잴 때(안에 다른 그릇이 들어 마스크가 테두리 고리뿐) 보이는 마스크 깊이의 중앙값. 없으면 None."""
    if own_mask is None:
        return None
    m = np.asarray(own_mask, bool)
    if exclude is not None:
        m = m & ~np.asarray(exclude, bool)
    v = np.asarray(depth, float)[m]
    v = v[np.isfinite(v) & (v > 0)]
    return float(np.median(v)) if v.size >= min_pixels else None


def floor_depth(depth, box, own_mask, exclude, inner_frac=0.75, erode_px=5, quantile=80.0, min_pixels=50, info=None):
    """그릇 안쪽 바닥 깊이 (깊이 단위 그대로, 없으면 None). 12-01: 로봇은 그릇 z 를 '안쪽 바닥' 으로 쓴다
    (robot_io.dish_rims: 받침 = z − (높이 − 안쪽 깊이)). 상자 가운데 한 점은 그 위를 덮은 숟가락 윗면이나 안에 포갠 작은
    그릇의 바닥을 재서 밥그릇 +20 mm · 국그릇 +8 mm 로 높게 나왔다. → 이 물체 마스크에서 더 작은 물체 마스크를 빼고,
    테두리 섞임을 피하려 깎은 뒤 상자 중심 둘레 타원(반지름의 inner_frac) 안의 깊이 중 먼 쪽(quantile %) = 보이는 가장 낮은 면."""
    if own_mask is None:
        return None
    m = np.asarray(own_mask, bool)
    if exclude is not None:
        m = m & ~np.asarray(exclude, bool)
    if erode_px > 0:
        m = cv2.erode(m.astype(np.uint8), np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)).astype(bool)
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, max(1.0, inner_frac * (x2 - x1) / 2), max(1.0, inner_frac * (y2 - y1) / 2)
    yy, xx = np.ogrid[:m.shape[0], :m.shape[1]]
    m &= ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
    v = np.asarray(depth, float)[m]
    total = int(v.size)
    v = v[np.isfinite(v) & (v > 0)]
    if info is not None:                 # 12-02: 깊이 구멍 확인용 (재는 영역 화소 수, 깊이 있는 화소 수, 가까운·먼 쪽)
        info.update(total=total, valid=int(v.size),
                    near=float(np.percentile(v, 10.0)) if v.size else None,
                    far=float(np.percentile(v, 90.0)) if v.size else None)
    if v.size < min_pixels:
        return None
    return float(np.percentile(v, quantile))
