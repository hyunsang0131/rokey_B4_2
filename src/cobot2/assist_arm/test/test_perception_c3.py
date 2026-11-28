"""C3 인식 기하 정확도 판정 (tools/perception_c3)."""
import os

import numpy as np
import pytest
import yaml

from tools.perception_c3 import evaluate as ev, scenes as sc

LAYOUT = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'table_layout.yaml')))


def test_scene_list_uses_measured_stack_heights():
    S = sc.build(LAYOUT)
    assert len(S) == 27 and len({s['id'] for s in S}) == 27
    table, shelf = sc.surfaces(LAYOUT)
    soup_on_rice = next(s for s in S if s['note'] == '포갬 soup_bowl/rice_bowl')
    top = max(soup_on_rice['objects'], key=lambda o: o['z_top'])
    assert top['cls'] == 'soup_bowl' and top['z_top'] == pytest.approx(table + 105.0)
    hidden = min(soup_on_rice['objects'], key=lambda o: o['z_top'])
    assert hidden['cls'] == 'rice_bowl' and not hidden['required']          # 국그릇에 완전히 가려짐
    for s in S:                                                               # 모든 정답이 판정 대상 시점을 가짐
        assert s['view'] in ('table', 'shelf_utensil', 'shelf_ab', 'shelf_c')


def test_match_orders_same_class_stack_by_height_and_scores_errors():
    scene = {'id': 'X', 'objects': [sc.obj('rice_bowl', (450, 100), 50.2, stack_state=2, check_z=False, required=False),
                                     sc.obj('rice_bowl', (450, 100), 68.7, stack_state=1)]}
    dets = [{'cls': 'rice_bowl', 'xyz': np.array([452.0, 101.0, 70.7]), 'stack_state': 1}]
    rows = ev.score_scene(scene, dets)
    top = next(r for r in rows if r['found'])
    assert top['xy_err'] == pytest.approx(np.hypot(2, 1)) and top['z_err'] == pytest.approx(2.0) and top['stack_ok']
    miss = next(r for r in rows if not r['found'])
    assert not miss['required']
    assert ev.summarize(rows)['miss_rate'] == 0.0                     # 가려진 아래 그릇은 누락으로 세지 않음


def test_bowl_class_counts_as_class_error_and_yaw_is_circular():
    scene = {'id': 'Y', 'objects': [sc.obj('soup_bowl', (400, 0), 47.2), sc.obj('fork', (450, 60), 3.2, yaw=-170.0)]}
    dets = [{'cls': 'bowl', 'xyz': np.array([401.0, 0.0, 47.0])},
            {'cls': 'fork', 'xyz': np.array([450.0, 60.0, 3.0]), 'yaw': 175.0},
            {'cls': 'spoon', 'xyz': np.array([600.0, 0.0, 3.0])}]
    rows = ev.score_scene(scene, dets)
    assert [r.get('class_ok') for r in rows if r.get('found')] == [False, True] or \
           sorted(r.get('class_ok') for r in rows if r.get('found')) == [False, True]
    fork = next(r for r in rows if r.get('cls') == 'fork' and r.get('found'))
    assert fork['yaw_err'] == pytest.approx(15.0)                   # −170° 과 175° 는 15° 차이
    assert sum(1 for r in rows if r.get('false_positive')) == 1


def test_criteria_pass_small_noise_and_fail_large_noise():
    S = sc.build(LAYOUT)
    rng = np.random.default_rng(1)
    small = [r for s in S for _ in range(3) for r in ev.score_scene(s, ev.fake_detections(s, rng))]
    large = [r for s in S for _ in range(3) for r in
             ev.score_scene(s, ev.fake_detections(s, rng, sigma_xy=6, sigma_z=6, sigma_yaw=15))]
    assert ev.summarize(small)['all_pass']
    s = ev.summarize(large)
    assert not s['all_pass'] and not s['pass']['xy'] and not s['pass']['z'] and not s['pass']['yaw']
    assert '종합: 미달' in ev.report(s)
