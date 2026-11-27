"""작업 3g: 밀기 후보 쉴드, 자리 장애물 치우기, 특징 v5, 시뮬레이터 밀기 (Claude)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from assist_arm.execution.planner_features import TASK3G_FEATURE_VERSION, TASK3G_K, candidate_width, encode
from assist_arm.execution.table_planner import ACT, TablePlanner

LAYOUT = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config' / 'table_layout.yaml').read_text())
EMPTY = {'stack_A': [], 'stack_B': [], 'stack_C': [], **{f'U{i}': [] for i in range(1, 7)}}


def det(i, cls, xy, z=0.0):
    return {'id': i, 'cls': cls, 'xyz': [float(xy[0]), float(xy[1]), float(z)], 'fill': 0.0}


def planner(nudge=True, obstacles=True):
    layout = dict(LAYOUT, nudge=dict(LAYOUT['nudge'], enabled=nudge), set_clear_obstacles=obstacles)
    return TablePlanner(layout, LAYOUT['planner_workspace'])


def test_runtime_defaults_match_3g_A_training():
    assert LAYOUT['nudge']['enabled'] is False and LAYOUT['nudge']['calibrated'] is False
    assert LAYOUT['set_clear_obstacles'] is True           # 3g A 배포: 학습 조건(장애물 치우기 켬, 밀기 끔)과 같게


def test_blocked_bowl_gets_safe_nudge_candidates_only_when_enabled():
    bowl, spoon = det(1, 'rice_bowl', (420, -40)), det(2, 'spoon', (372, -36))
    off = planner(nudge=False).next_action([bowl, spoon], EMPTY, {}, mode='clear')
    assert all(c.kind != 'nudge' for c in [off.action])
    p = planner()
    p.next_action([bowl, spoon], EMPTY, {}, mode='clear', use_policy=False)
    cands = [c for c in getattr(p, '_last_candidates', [])] or []
    options = p.nudge_options(bowl, 'rice_bowl', [bowl, spoon])
    assert options
    for obj, cls, u, mm, before, after in options:
        radial = np.asarray(obj['xyz'][:2]) / np.linalg.norm(obj['xyz'][:2])
        assert float(np.dot(u, radial)) <= LAYOUT['nudge']['outward_max_dot'] + 1e-9   # 사람 쪽으로 밀지 않음
        assert after >= before + LAYOUT['nudge']['min_gap_gain_mm']


def test_bowl_with_utensil_inside_is_never_nudged():
    bowl, inside, blocker = det(1, 'rice_bowl', (420, -40)), det(2, 'spoon', (422, -38)), det(3, 'fork', (372, -36))
    options = planner().nudge_options(bowl, 'rice_bowl', [bowl, inside, blocker])
    assert all(obj is not bowl and obj is not inside for obj, *_ in options)


def test_set_mode_clears_obstacle_on_seat_slot():
    from assist_arm.execution.table_planner import seat_slots
    seats = {1: {'xy': [340.0, 80.0]}}
    slot = next(xy for item, xy in seat_slots(LAYOUT, seats[1]['xy'], rack_only=False) if item == 'rice_bowl')
    storage = dict(EMPTY, stack_A=['soup_bowl'], stack_B=['rice_bowl'], stack_C=['plate'],
                   U1=['spoon'], U4=['fork'])
    cup = det(9, 'cup', slot)
    r = planner().next_action([cup], storage, seats, mode='set_table', use_policy=False)
    assert r.status == ACT
    off = planner(obstacles=False).next_action([cup], storage, seats, mode='set_table', use_policy=False)
    assert off.action is None or off.action.kind != 'clear_obstacle'


def test_feature_v5_width_and_nudge_columns():
    from assist_arm.execution.table_planner import Action
    a = Action('rice_bowl', 'seat1', [420, -40], 'nudge', [420, -10], 'nudge', det=det(1, 'rice_bowl', (420, -40)),
               kind='nudge', nudge_vec=(0.0, 1.0), nudge_mm=30.0, gap_before=5.0, gap_after=40.0)
    obs = dict(mode='clear', storage={}, storage_config=LAYOUT['storage'], seats={}, remaining=(), dets=[])
    vector, mask = encode(obs, [a], K=TASK3G_K, version=TASK3G_FEATURE_VERSION)
    width = candidate_width(TASK3G_FEATURE_VERSION)
    row = vector[-TASK3G_K * width:].reshape(TASK3G_K, width)[0]
    end = candidate_width(4)
    assert list(row[end:end + 4]) == pytest.approx([1.0, 0.0, 1.0, 0.3])
    assert mask.sum() == 1


def test_env_nudge_moves_detection_and_counts():
    gym = pytest.importorskip('gymnasium')  # noqa: F841
    from tools.rl.table_env import TableEnv
    from tools.rl.benchmark_3b import episode
    env = TableEnv(scenario='exceptions', feature_version=TASK3G_FEATURE_VERSION, variant='B')
    seen = 0
    for seed in range(60):
        row, path = episode(env, seed, 'rule')
        assert row['shield_violations'] == 0
        seen += sum(a.kind == 'nudge' for a in path)
    assert seen > 0
