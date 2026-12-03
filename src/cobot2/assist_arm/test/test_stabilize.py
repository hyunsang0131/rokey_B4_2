"""은상 시간 안정화를 assist_detection 에 옮긴 것 (yolo_container/assist_yolo/stabilize.py): 합성 영상으로 (12-01)."""
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'yolo_container' / 'assist_yolo'))
from assist_yolo import stabilize as stb  # noqa: E402

INTR = {'fx': 909.5, 'fy': 909.1, 'ppx': 640.0, 'ppy': 360.0}
W, H = 1280, 720
TABLE = 0.55


def _disk(cx, cy, r):
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (cx, cy), r, 1, -1)
    return m


def _scene(objs, jitter=0):
    """objs: [(label, conf, cx, cy, r, 윗면 깊이 m)] → (기록들, 깊이 m). 물체 안은 그 깊이, 나머지는 식탁."""
    depth = np.full((H, W), TABLE, np.float32)
    recs = []
    for label, conf, cx, cy, r, z in objs:
        cx, cy = cx + jitter, cy
        m = _disk(cx, cy, r)
        depth[m > 0] = z
        recs.append({'label': label, 'confidence': conf, 'bbox': [cx - r, cy - r, cx + r, cy + r], 'mask': m})
    return recs, depth


def _run(frames):
    recs, depths = zip(*frames)
    return stb.stable_objects(list(recs), list(depths), INTR)


def test_steady_object_becomes_stable_with_surface_median_xyz():
    stable, status, _ = _run([_scene([('soup_bowl', 0.9, 700, 400, 80, 0.50)], jitter=i % 2) for i in range(8)])
    assert len(stable) == 1 and stable[0]['class'] == 'soup_bowl'
    x, y, z = stable[0]['camera_xyz_m']
    assert abs(z - 0.50) < 1e-3
    assert abs(x - (700.5 - 640) / 909.5 * 0.5) < 0.003 and abs(y - (400 - 360) / 909.1 * 0.5) < 0.003
    assert status['stable'] == 1


def test_object_seen_in_too_few_frames_is_not_stable():
    frames = [_scene([('plate', 0.8, 500, 300, 90, 0.54)] if i in (3, 7) else []) for i in range(8)]
    frames[-1] = _scene([('plate', 0.8, 500, 300, 90, 0.54)])
    stable, _, _ = _run(frames)
    assert stable == []                                   # 창 5장 중 2장뿐


def test_class_vote_picks_majority_label():
    lab = ['rice_bowl', 'rice_bowl', 'soup_bowl', 'rice_bowl', 'rice_bowl', 'rice_bowl']
    stable, _, _ = _run([_scene([(l, 0.8, 600, 350, 60, 0.51)]) for l in lab])
    # 은상 OcclusionTemporalFilter 는 종류가 바뀌면 같은 물체로 잇지 않는다 → 마지막 5장 중 국그릇 1장은 다른 추적
    assert [o['class'] for o in stable] == ['rice_bowl']


def test_stable_detections_edge_flags_and_min_score():
    stable = [{'class': 'rice_bowl', 'confidence': 0.7, 'bbox_xyxy': [0.0, 100.0, 80.0, 180.0], 'camera_xyz_m': [0.1, 0.0, 0.5]},
              {'class': 'plate', 'confidence': 0.3, 'bbox_xyxy': [300.0, 300.0, 400.0, 400.0], 'camera_xyz_m': [0, 0, 0.5]},
              {'class': 'spoon', 'confidence': 0.9, 'bbox_xyxy': [500.0, 600.0, 560.0, 719.0], 'camera_xyz_m': [0, 0.1, 0.5]}]
    out = stb.stable_detections(stable, {'rice_bowl': 0, 'plate': 2, 'spoon': 4}, W, H, 3, 0.4)
    assert [(d['label'], d['edge']) for d in out] == [(0, 1), (4, 8)]
    assert out[0]['xyz_mm'] == [100.0, 0.0, 500.0]


def test_pick_frames_is_about_ten_per_second():
    stamps = [i / 30.0 for i in range(30)]
    idx = stb.pick_frames(30, stamps)
    assert 9 <= len(idx) <= 11 and idx[0] == 0
    assert stb.pick_frames(4, None) == [0, 1, 2, 3]


def test_bowl_nested_in_bowl_keeps_both():
    def nested():
        recs, d = _scene([('soup_bowl', 0.95, 700, 400, 80, 0.50)])
        inner, _ = _scene([('rice_bowl', 0.7, 700, 400, 55, 0.49)])
        d[inner[0]['mask'] > 0] = 0.49
        return recs + inner, d
    stable, _, _ = _run([nested() for _ in range(8)])
    assert sorted(o['class'] for o in stable) == ['rice_bowl', 'soup_bowl']


def test_same_class_fragment_without_spoon_evidence_drops_both():
    """같은 종류 조각이 안에 있어도 숟가락 경계 근거가 없으면 포갬 중복 제거(containment)는 둘 다 둔다 →
    '겹침 애매'로 둘 다 빠진다 (두 개로 세지는 않음)."""
    def frag():
        recs, d = _scene([('rice_bowl', 0.8, 700, 400, 70, 0.50)])
        recs.append({'label': 'rice_bowl', 'confidence': 0.6, 'bbox': [700, 370, 760, 430], 'mask': _disk(730, 400, 30)})
        return recs, d
    stable, status, _ = _run([frag() for _ in range(8)])
    assert stable == [] and status['ambiguous_overlap_depth'] == 2


def test_fragment_along_spoon_is_removed_and_whole_bowl_kept_12_01():
    """12-01 실물 사례(밥그릇 전체 + 숟가락 옆 안쪽 조각): 은상 Final_model containment_filter_v2 로 조각만 빠지고
    밥그릇 하나가 남는다. 조각 = 숟가락 한쪽 반원(둥글지 않음), 깊이는 이어짐."""
    def frag():
        recs, d = _scene([('rice_bowl', 0.8, 700, 400, 70, 0.50)])
        spoon = np.zeros((H, W), np.uint8)
        spoon[392:408, 600:800] = 1                      # 그릇을 가로지르는 손잡이
        d[spoon > 0] = 0.48
        part = _disk(700, 400, 45)
        part[:408, :] = 0                                # 손잡이 아래쪽 반원만 → 경계가 손잡이를 따라감
        ys, xs = np.nonzero(part)
        recs.append({'label': 'rice_bowl', 'confidence': 0.6,
                     'bbox': [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], 'mask': part})
        recs.append({'label': 'spoon', 'confidence': 0.9, 'bbox': [600, 392, 800, 408], 'mask': spoon})
        return recs, d
    stable, status, _ = _run([frag() for _ in range(8)])
    assert sorted(o['class'] for o in stable) == ['rice_bowl', 'spoon']
    assert status['contained_duplicate_removed'] == 1


def test_offset_nested_bowl_position_uses_box_not_visible_crescent():
    """12-01 실물: 밥그릇이 아래로 치우쳐 든 국그릇은 위쪽 초승달만 보여 마스크 중앙값이 ~30 mm 끌려갔다
    (숟가락 그릇 안 잡기가 inside_wall 로 거부). 위치는 창 상자 중앙값(테두리 전체)의 중심을 쓴다."""
    def scene():
        soup = _disk(845, 560, 118)
        rice = _disk(853, 592, 97)
        d = np.full((H, W), TABLE, np.float32)
        d[soup > 0], d[rice > 0] = 0.50, 0.49
        return [{'label': 'soup_bowl', 'confidence': 0.95, 'bbox': [727, 442, 963, 678], 'mask': soup},
                {'label': 'rice_bowl', 'confidence': 0.8, 'bbox': [756, 495, 950, 689], 'mask': rice}], d
    stable, _, _ = _run([scene() for _ in range(8)])
    soup = next(o for o in stable if o['class'] == 'soup_bowl')
    mask_cy = soup['camera_xyz_m'][1] / soup['camera_xyz_m'][2] * 909.1 + 360    # 마스크 중앙값의 화면 y
    assert mask_cy < 560 - 30                                                    # 초승달 쪽으로 끌림 (예전 문제)
    out = stb.stable_detections(stable, {'soup_bowl': 1, 'rice_bowl': 0}, W, H, 3, 0.4)
    b = next(d for d in out if d['label'] == 1)['box_med']
    assert abs((b[1] + b[3]) / 2 - 560) < 1 and abs((b[0] + b[2]) / 2 - 845) < 1


def test_floor_depth_ignores_spoon_over_bowl_centre_and_inner_bowl():
    """12-01 실물: 숟가락 손잡이가 밥그릇 가운데를 지나 가운데 한 점 깊이가 손잡이 윗면(밥그릇 +20 mm)을 쟀다.
    국그릇은 가운데가 안에 포갠 밥그릇 바닥이라 +8 mm. → 자기 마스크 − 더 작은 마스크의 보이는 가장 낮은 면."""
    soup, rice = _disk(845, 560, 118), _disk(853, 592, 97)
    spoon = np.zeros((H, W), np.uint8)
    cv2.line(spoon, (800, 600), (1010, 552), 1, 18)
    d = np.full((H, W), 550.0)                         # mm, 식탁
    d[soup > 0] = 544.0                                # 국그릇 안쪽 바닥 (식탁 위 6)
    d[rice > 0] = 537.0                                # 밥그릇 안쪽 바닥 (국그릇 바닥 위 7)
    d[spoon > 0] = 517.0                               # 숟가락 윗면
    old = d[592, 853]
    assert old == 517.0                                # 가운데 한 점 = 숟가락
    rice_box = [756, 495, 950, 689]
    assert stb.floor_depth(d, rice_box, rice, spoon.astype(bool)) == 537.0
    soup_box = [727, 442, 963, 678]
    ex = rice.astype(bool) | spoon.astype(bool)
    assert stb.floor_depth(d, soup_box, soup, ex) == 544.0
    assert stb.floor_depth(d, rice_box, None, None) is None                        # 마스크 없으면 예전 방식으로


def test_flat_spoon_on_plate_keeps_both_12_01():
    """12-01 실물: 접시 가운데 평평한 숟가락(접시보다 3 mm 높음) → 은상 깊이 기준(5 mm)으로는 둘 다 '겹침 애매'로 빠졌다.
    수저가 그릇·접시 안에 들어가 있으면 수저가 위 → 접시·숟가락 둘 다 안정."""
    def scene():
        recs, d = _scene([('plate', 0.97, 600, 400, 150, 0.570)])
        spoon = np.zeros((H, W), np.uint8)
        spoon[330:470, 590:612] = 1
        d[spoon > 0] = 0.567
        recs.append({'label': 'spoon', 'confidence': 0.94, 'bbox': [590, 330, 612, 470], 'mask': spoon})
        return recs, d
    stable, status, _ = _run([scene() for _ in range(8)])
    assert sorted(o['class'] for o in stable) == ['plate', 'spoon']
    assert status.get('ambiguous_overlap_depth', 0) == 0
    no_rule = stb.stable_objects(*map(list, zip(*[scene() for _ in range(8)])), INTR, {'utensil_on_top': False})
    assert no_rule[0] == [] and no_rule[1]['ambiguous_overlap_depth'] == 2      # 규칙 없으면 예전처럼 둘 다 빠짐


def test_fork_sticking_out_of_bowl_keeps_bowl_12_01():
    """12-01 실물: +y 밥그릇 안 포크, 손잡이가 그릇 밖으로 나옴 (안에 든 비율 < 90%) · 깊이 차 3 mm → 예전 규칙으론
    둘 다 '겹침 애매'. 겹친 곳은 수저가 위 → 밥그릇 안정."""
    def scene():
        recs, d = _scene([('rice_bowl', 0.85, 600, 400, 70, 0.540)])
        fork = np.zeros((H, W), np.uint8)
        fork[392:408, 560:700] = 1                       # 왼쪽 40 px 은 그릇 안, 30 px 은 그릇 밖
        d[fork > 0] = 0.537
        recs.append({'label': 'fork', 'confidence': 0.93, 'bbox': [560, 392, 700, 408], 'mask': fork})
        return recs, d
    stable, status, _ = _run([scene() for _ in range(8)])
    assert sorted(o['class'] for o in stable) == ['fork', 'rice_bowl']


def test_same_bowl_seen_as_two_dish_classes_keeps_one_12_01():
    """12-01 실물: 잘린 +y 밥그릇을 rice_bowl·soup_bowl 로 동시에 (상자 1~4 px 차이) → 같은 깊이라 은상 겹침 규칙이
    둘 다 '겹침 애매'로 버림. 겹침 판정 앞에서 확신도 높은 하나만 남긴다. 포갠 밥·국그릇(크기 다름)은 둘 다 남음."""
    def scene():
        recs, d = _scene([('rice_bowl', 0.62, 700, 400, 70, 0.54)])
        recs.append({'label': 'soup_bowl', 'confidence': 0.55, 'bbox': [631, 331, 771, 470],
                     'mask': _disk(701, 400, 70)})
        return recs, d
    stable, status, _ = _run([scene() for _ in range(8)])
    assert [o['class'] for o in stable] == ['rice_bowl'] and status['cross_class_duplicate_removed'] == 1


def test_vote_keeps_object_that_flickers_at_the_end_12_01():
    """12-01 실물: 화면 끝 포갠 그릇이 1초 중 마지막 창에서만 흔들려 통째로 빠짐. 2초(20장) 동안 안정이었던 갱신이
    절반 이상이면 넣는다. 처음 몇 장만 보인 물체는 여전히 뺀다."""
    frames = []
    for i in range(20):
        objs = []
        if i < 15:                                       # 마지막 5장은 안 보임
            objs.append(('soup_bowl', 0.9, 700, 400, 80, 0.50))
        if i < 6:                                        # 처음 6장만 보임
            objs.append(('plate', 0.9, 300, 300, 100, 0.55))
        frames.append(_scene(objs))
    stable, _, _ = _run(frames)
    assert [o['class'] for o in stable] == ['soup_bowl']
    last5 = stb.stable_objects(*map(list, zip(*frames[10:])), INTR)[0]   # 10장 중 앞 5장만 보이면 표가 모자라 빠짐
    assert [o['class'] for o in last5] == []


def test_nested_bowls_both_cut_at_edge_are_not_deduped_12_01():
    """12-01 실물: 화면 위 끝에 함께 잘린 국그릇(지름 140)·안쪽 밥그릇(110) → 상자 IoU 0.8 을 넘어 밥그릇이 '같은 물체'로
    빠짐. 가로 크기가 달라(0.79) 둘 다 남긴다. 같은 그릇을 두 종류로 본 것(크기 같음)만 하나로."""
    soup = {'label': 'soup_bowl', 'confidence': 0.95, 'bbox': [500, 0, 640, 120], 'mask': _disk(570, 50, 70)}
    rice = {'label': 'rice_bowl', 'confidence': 0.80, 'bbox': [515, 0, 625, 110], 'mask': _disk(570, 50, 55)}
    assert stb._box_iou(soup['bbox'], rice['bbox']) >= 0.7
    out, n = stb.cross_class_dedupe([soup, rice], 0.7)
    assert n == 0 and len(out) == 2
    twin = {**rice, 'bbox': [502, 0, 641, 118]}
    out, n = stb.cross_class_dedupe([soup, twin], 0.7)
    assert n == 1 and out[0]['label'] == 'soup_bowl'


def test_rice_bowl_in_soup_bowl_seen_from_above_keeps_both_12_02():
    """12-02 실물 (바로 위에서 본 국그릇 안 밥그릇): 밥그릇 마스크 깊이 중앙값은 밥그릇 안쪽 바닥이라 둘레의 국그릇
    테두리·안벽보다 카메라에서 멀다 → 예전에는 둘 다 '겹침 애매'로 빠져 식탁에 남았다. 모양(안에 담김)으로 위를 정한다."""
    cam_table = 0.40                                     # 카메라 ~ 식탁 400 mm

    def scene():
        soup, rice = _disk(640, 400, 150), _disk(640, 400, 110)
        rice_rim = rice & ~_disk(640, 400, 100)
        d = np.full((H, W), cam_table, np.float32)
        d[soup > 0] = cam_table - 0.038                  # 국그릇 테두리·안벽 (식탁 위 ~38 mm)
        d[rice > 0] = cam_table - 0.017                  # 밥그릇 안쪽 바닥 (식탁 위 ~17 mm)
        d[rice_rim > 0] = cam_table - 0.068              # 밥그릇 테두리 (식탁 위 ~68 mm)
        return [{'label': 'soup_bowl', 'confidence': 0.9, 'bbox': [490, 250, 790, 550], 'mask': soup},
                {'label': 'rice_bowl', 'confidence': 0.85, 'bbox': [530, 290, 750, 510], 'mask': rice}], d
    recs, d = scene()
    _, amb, _, _ = stb.separate_overlaps(recs, d)
    assert amb == {0, 1}                                 # 규칙 없이는 둘 다 애매 (실물과 같은 상황)
    stable, status, _ = _run([scene() for _ in range(8)])
    assert sorted(o['class'] for o in stable) == ['rice_bowl', 'soup_bowl']
    assert status['ambiguous_overlap_depth'] == 0


def test_nested_rule_leaves_same_class_and_utensils_alone_12_02():
    big, small = _disk(640, 400, 150), _disk(640, 400, 100)
    recs = [{'label': 'rice_bowl', 'confidence': 0.9, 'bbox': [0, 0, 1, 1], 'mask': big},
            {'label': 'rice_bowl', 'confidence': 0.6, 'bbox': [0, 0, 1, 1], 'mask': small},
            {'label': 'spoon', 'confidence': 0.9, 'bbox': [0, 0, 1, 1], 'mask': _disk(640, 400, 20)}]
    out, n = stb.bowls_nested_on_top(recs)
    assert n == 0 and all(o['mask'] is r['mask'] for o, r in zip(out, recs))
    recs[1]['label'] = 'soup_bowl'
    out, n = stb.bowls_nested_on_top(recs)
    assert n == 1 and not (np.asarray(out[0]['mask'], bool) & small.astype(bool)).any()


def test_ring_depth_for_outer_bowl_whose_floor_is_hidden_12_02():
    """12-02 실물: 밥그릇이 든 국그릇을 바로 위에서 보면 바닥 깊이 영역이 비어(유효 0/0) 국그릇이 빠졌다 → 고리 깊이."""
    soup, rice = _disk(640, 400, 150).astype(bool), _disk(640, 400, 110).astype(bool)
    d = np.full((H, W), 0.40, np.float32)
    d[soup] = 0.36
    d[rice] = 0.0                                        # 밥그릇 바닥은 깊이 구멍
    assert stb.floor_depth(d, [490, 250, 790, 550], soup, rice) is None
    assert abs(stb.ring_depth(d, soup, rice) - 0.36) < 1e-6
    assert stb.ring_depth(d, rice, None) is None         # 깊이가 없으면 None


def test_held_rim_band_takes_near_outline_of_held_dish_12_03():
    near, far = _disk(640, 400, 120), _disk(300, 300, 60)
    d = np.full((H, W), 600.0, np.float32)
    d[near > 0] = 230.0
    got = stb.held_rim_band([far, near], d, near_max=420.0)
    us, vs, z = got
    r = np.hypot(us - 640, vs - 400)
    assert np.all(z == 230.0) and r.min() > 100 and r.max() < 120 - 3 + 1                 # 외곽 안쪽 띠만
    assert stb.held_rim_band([far], d) is None                                          # 먼 식기는 쥔 것 아님
