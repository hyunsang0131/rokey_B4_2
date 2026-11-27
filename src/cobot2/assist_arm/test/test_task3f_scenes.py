"""작업 3f: 실제 재고 장면과 고정 판정 기준."""

from collections import Counter

import pytest

gym = pytest.importorskip('gymnasium')

from tools.rl import benchmark_3f  # noqa: E402
from tools.rl.table_env import DEMO_INVENTORY, TableEnv  # noqa: E402


def test_demo_inventory_matches_real_stock_and_is_completable_by_rule():
    env = TableEnv(scenario='demo_inventory')
    for seed in range(70):
        env.reset(seed=500_000 + seed)
        stock = Counter(d['cls'] for d in env.detections)
        for items in env.storage.values():
            stock.update(items)
        assert stock == Counter(DEMO_INVENTORY)
        assert not any(d['cls'] in ('cup', 'bowl') for d in env.detections)


def test_completion_interval_handles_ties_and_regressions():
    same = [dict(completed=True)] * 10
    assert benchmark_3f.completion_ci(same, same) == [0.0, 0.0]
    worse = [dict(completed=False)] * 2 + [dict(completed=True)] * 8
    low, high = benchmark_3f.completion_ci(worse, same)
    assert low < benchmark_3f.COMPLETION_MARGIN < high


def test_validation_and_final_seeds_do_not_overlap():
    final = [set(r) for r in benchmark_3f.FINAL.values()]
    for span in benchmark_3f.VALIDATION.values():
        assert all(not (set(span) & f) for f in final)
