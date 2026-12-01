"""Shared feature and symbolic transition regression tests."""

from copy import deepcopy

import numpy as np
import pytest

from assist_arm.execution.planner_features import (
    CANDIDATE_WIDTH, FEATURE_VERSION, GLOBAL_WIDTH, encode,
)
from assist_arm.execution.planner_policy import HIDDEN, NumpyPolicy
from assist_arm.execution.table_planner import BLOCKED, Action, TablePlanner
from test_executor import FakeTM, LAYOUT, SEAT1
from assist_arm.common.datadb import DataDB
from assist_arm.execution.executor import Executor


def test_temp_metrics_for_rule_with_preexisting_stock(monkeypatch):
    pytest.importorskip('gymnasium')
    import tools.rl.table_env as TE
    from tools.rl.benchmark_3b import episode
    from tools.rl.table_env import TableEnv
    # 이 시험의 설정(test_executor LAYOUT)은 예전 식탁 기준 → 자리 후보도 예전 값으로 (11-30 새 식탁 자리와 분리)
    monkeypatch.setattr(TE, 'SEAT_ANCHORS', ((605.0, -175.0), (615.0, 225.0), (340.0, 80.0)))

    env = TableEnv(layout=LAYOUT, scenario='ood_inventory')
    env.reset(seed=1)
    assert env.storage['temp_1'] == ['cup']
    assert env.temp_metrics() == {'clear_temp': 0, 'end_temp': 0}

    info, moves = episode(env, 1, 'rule')
    deposits = [(move.item, move.dst) for move in moves if move.dst_site == 'temp']
    assert deposits == [('soup_bowl', 'temp_3')]
    assert any(move.src == 'temp_3' and move.item == 'soup_bowl' for move in moves)
    assert env.storage['temp_1'] == ['cup']
    assert 'temp_3' not in env.storage
    assert (info['clear_temp'], info['end_temp']) == (1, 0)


def test_temp_metrics_follow_original_object_instead_of_slot_or_type():
    pytest.importorskip('gymnasium')
    from tools.rl.table_env import TableEnv

    env = TableEnv(layout=LAYOUT, scenario='ood_inventory')
    env.reset(seed=1)
    env._apply(Action('cup', 'temp_1', [150, -400], 'temp_2', [150, -550], 'temp', kind='relocate'))
    assert env.temp_metrics() == {'clear_temp': 0, 'end_temp': 0}

    other_cup = {'id': 'new-cup', 'cls': 'cup', 'xyz': [500, 0, 0]}
    env.objects['new-cup'] = other_cup
    env._apply(Action('cup', 'table', [500, 0], 'temp_1', [150, -400], 'temp', det=other_cup))
    env._apply(Action('cup', 'temp_2', [150, -550], 'seat1:cup', [500, 0], 'table'))
    assert env.temp_metrics() == {'clear_temp': 1, 'end_temp': 1}
    env._apply(Action('cup', 'temp_1', [150, -400], 'seat2:cup', [500, 100], 'table'))
    assert env.temp_metrics() == {'clear_temp': 1, 'end_temp': 0}


def test_clear_policy_candidates_are_in_rule_order():
    observed = []

    def capture(obs, candidates):
        observed.extend(candidates)
        return -1

    capture.rule_ordered_candidates = True
    dets = [{'cls': 'plate', 'xyz': [700, 200, 0]}, {'cls': 'rice_bowl', 'xyz': [500, 0, 0]}]
    planner = TablePlanner(LAYOUT)
    rule = planner.next_action(dets, {}).action
    planner.policy = capture
    fallback = planner.next_action(dets, {}).action
    assert observed[0] == rule == fallback
    assert [planner._clear_key(action) for action in observed] == sorted(map(planner._clear_key, observed))


def test_encoding_truncates_without_reordering_and_masks_padding():
    obs = {'mode': 'set_table', 'storage': {'stack_A': ['soup_bowl', 'rice_bowl']},
           'storage_config': LAYOUT['storage'], 'holding': 'fork', 'seats': {1: {'xy': SEAT1}},
           'remaining': [(1, 'spoon'), ('center', 'plate')], 'dets': [{'cls': 'cup'}]}
    candidates = [Action('rice_bowl', 'stack_A', [300, -400], 'seat1:rice_bowl', [520, -150], 'table'),
                  Action('cup', 'stack_B', [450, -400], 'temp_1', [150, -400], 'temp',
                         kind='relocate', source_depth=2)]
    small, truncated = encode(obs, candidates, 1)
    large, mask = encode(obs, candidates, 3)
    assert mask.tolist() == [True, True, False]
    assert truncated.tolist() == [True]
    assert small.shape == (GLOBAL_WIDTH + CANDIDATE_WIDTH,)
    np.testing.assert_array_equal(small, large[:len(small)])
    assert large[GLOBAL_WIDTH - 1] == 1
    np.testing.assert_allclose(large[-CANDIDATE_WIDTH - 6:-CANDIDATE_WIDTH], [2 / 3, 1, 0.5, 0.3, 0, 1])
    assert not large[-CANDIDATE_WIDTH:].any()

    obs['reachable'] = lambda xy: xy[1] < -200
    clipped, _ = encode(obs, candidates, 2)
    assert clipped[GLOBAL_WIDTH + CANDIDATE_WIDTH - 1] == 0
    assert clipped[-1] == 1


def test_uncovering_move_cannot_place_on_unreachable_slot():
    workspace = dict(min=[100.0, -640.0], max=[800.0, 0.0])
    planner = TablePlanner(LAYOUT, workspace=workspace)
    seats = {1: {'xy': [600.0, 0.0]}}
    result = planner.next_action([], {'stack_A': ['soup_bowl', 'rice_bowl']}, seats, mode='set_table')
    assert result.status == BLOCKED
    assert 'rice_bowl:out_of_workspace' in result.reason


@pytest.mark.parametrize('version', [1, 2, 3])
def test_numpy_policy_ignores_masked_logits_and_records_truncation(tmp_path, version):
    from assist_arm.execution.planner_features import candidate_width
    path = tmp_path / 'policy.npz'
    widths = (GLOBAL_WIDTH + candidate_width(version), *HIDDEN, 1)
    data = dict(version=version, K=3, prior=np.array([1, 3, 99], np.float32))
    for i, (fan_in, fan_out) in enumerate(zip(widths, widths[1:])):
        data[f'w{i}'] = np.zeros((fan_out, fan_in), dtype=np.float32)
        data[f'b{i}'] = np.zeros(fan_out, dtype=np.float32)
    np.savez(path, **data)
    policy = NumpyPolicy(path)
    assert policy.version == version
    action = Action('fork', 'table', [500, 0], 'holder_fork', [300, -585], 'holder')
    obs = {'mode': 'clear', 'storage': {}}
    assert policy(obs, [action, action]) == 1
    assert policy(obs, [action] * 6) == 2
    assert (policy.truncated_states, policy.dropped_candidates) == (1, 3)
    assert policy(obs, []) == -1

    data['w0'][0, 0] = np.nan
    np.savez(path, **data)
    with pytest.raises(ValueError, match='w0'):
        NumpyPolicy(path)
    path.write_text('not a policy')
    with pytest.raises(ValueError):
        NumpyPolicy(path)


@pytest.mark.parametrize('scenario,seed', [('original', s) for s in (1, 13, 26, 58)] +
                         [('contained', s) for s in (1, 13, 26, 58)])
def test_table_env_matches_executor_for_same_actions(scenario, seed, tmp_path):
    pytest.importorskip('gymnasium')
    from tools.rl.table_env import TableEnv

    env = TableEnv(layout=LAYOUT, scenario=scenario)
    env.reset(seed=seed)
    db = DataDB(str(tmp_path / 'parity.db'), quiet=True)
    tm = FakeTM(db, deepcopy(env.detections))
    for name, stock in env.storage.items():
        assert db.inventory_set(name, stock)
    tm.observe_table()
    tm.planner.policy = lambda obs, cands: selected_index
    tm.planner.policy.rule_ordered_candidates = True
    phase = env.mode
    active = Executor(tm, phase, db.start_episode(phase, 'rl'))
    set_dets = None
    rng = np.random.default_rng(seed)
    done = False
    while not done:
        seats = deepcopy(env.seats)
        selected_index = int(rng.choice(np.flatnonzero(env.action_masks())))
        dets = set_dets if phase == 'set_table' else tm.detect_all(tm.planner.clear_classes)
        result = tm.planner.next_action(dets, db.inventory(), seats, tm.holding, phase, active.history)
        if phase == 'clear':
            active.history.prev_dets = deepcopy(dets)
        assert result.action == env.candidates[selected_index]
        before = env.history
        active.execute(result.action)
        _, _, done, _, _ = env.step(selected_index)
        assert db.inventory() == env.storage
        assert active.history.picked == before.picked
        assert active.history.placed == before.placed
        assert tm.detect_all(tm.planner.clear_classes) == env.detections
        if phase != env.mode:
            phase = env.mode
            set_dets = tm.detect_all(tm.planner.clear_classes)
            active = Executor(tm, phase, db.start_episode(phase, 'rl'))
    assert not env.action_masks().any()


def test_mixed_partial_optimum_and_expose_rule():
    pytest.importorskip('gymnasium')
    from tools.rl.benchmark_3b import episode
    from tools.rl.oracle import solve
    from tools.rl.table_env import TableEnv

    env = TableEnv(layout=LAYOUT, scenario='mixed_partial')
    seat = (340, 80)
    rule, path = episode(env, 0, 'rule', demo_seat=seat)
    expose, _ = episode(env, 0, 'expose_rule', demo_seat=seat)
    env.reset(seed=0, options={'demo_seat': seat})
    assert rule['completed'] and (rule['actions'], rule['relocates']) == (6, 1)
    assert expose['completed'] and (expose['actions'], expose['relocates']) == (5, 0)
    shortest = solve(env, path)
    assert len(shortest) == 5
    for action in shortest:
        assert action in env.candidates
        _, _, done, _, outcome = env.step_action(action)
    assert done and outcome['status'] == {'set_table': 'DONE'}


def test_task3b_features_distinguish_which_stack_is_uncovered():
    pytest.importorskip('gymnasium')
    from assist_arm.execution.planner_features import TASK3B_FEATURE_VERSION, candidate_width
    from tools.rl.table_env import TableEnv

    env = TableEnv(layout=LAYOUT, scenario='mixed_partial', feature_version=TASK3B_FEATURE_VERSION)
    vector, _ = env.reset(seed=0, options={'demo_seat': (340, 80)})
    rows = vector[GLOBAL_WIDTH:].reshape(env.K, candidate_width(TASK3B_FEATURE_VERSION))
    rice = {candidate.src: row for candidate, row in zip(env.candidates, rows)
            if candidate.item == 'rice_bowl' and candidate.dst_site == 'table'}
    assert rice['stack_A'][-1] == 0
    assert rice['stack_B'][-1] == 1
    assert not np.array_equal(rice['stack_A'][CANDIDATE_WIDTH:-1], rice['stack_B'][CANDIDATE_WIDTH:-1])


def test_containment_overflow_keeps_rule_in_first_slot():
    pytest.importorskip('gymnasium')
    from assist_arm.execution.planner_features import candidate_width
    from tools.rl.table_env import TableEnv

    env = TableEnv(layout=LAYOUT, scenario='ood_full', feature_version=3)
    overflow = False
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            assert env.rule_action is env.candidates[0]
            assert env.action_masks()[0]
            rows = obs[GLOBAL_WIDTH:].reshape(env.K, candidate_width(3))
            for row, action in zip(rows, env.candidates):
                np.testing.assert_array_equal(row[-3:], [action.contained_count == 1, bool(action.contained_in),
                                                        max(0, action.contained_count - 1) / 2])
            overflow |= len(env.candidates) > env.K
            obs, _, done, _, _ = env.step(0)
    assert overflow
