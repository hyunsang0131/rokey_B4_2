"""ROS 없이 시험: 현상 님 실제 datadb.py·table_layout.yaml 로 만든 DB 를 읽기 전용으로 옮기는지."""
import hashlib
import os
import sqlite3
import sys

import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
TEAM_PKG = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'assist_arm')   # src/cobot2/assist_arm
HAVE_TEAM = os.path.isdir(os.path.join(TEAM_PKG, 'assist_arm'))
if HAVE_TEAM:
    sys.path.insert(0, TEAM_PKG)

from assist_world.team_sync import TeamSync, open_team_db_readonly, seat_slots  # noqa: E402
from assist_world.world_store import WorldStore  # noqa: E402

pytestmark = pytest.mark.skipif(not HAVE_TEAM, reason='assist_arm(현상 님 패키지)이 같은 src 에 없음')


@pytest.fixture
def env(tmp_path):
    from assist_arm.common.datadb import DataDB
    layout_path = os.path.join(TEAM_PKG, 'config', 'table_layout.yaml')
    layout = yaml.safe_load(open(layout_path))
    team = DataDB(str(tmp_path / 'assist_arm.db'), quiet=True)
    for loc, items in layout['initial_inventory'].items():
        team.inventory_set(loc, items)
    seats = tmp_path / 'seats.yaml'
    seats.write_text(yaml.safe_dump({'seats': [[650.0, 0.0]], 'saved': 'test'}))
    store = WorldStore(str(tmp_path / 'world_state.db'))
    sync = TeamSync(store, layout_path, str(seats), str(tmp_path / 'assist_arm.db'))
    return team, store, sync, layout


def table(store, cls=None):
    rows = store.query("SELECT * FROM objects WHERE place='table'")
    return [r for r in rows if cls is None or r['cls'] == cls]


def storage(store, loc):
    return [r['cls'] for r in store.query("SELECT cls FROM objects WHERE place='storage' AND location=? "
                                          "ORDER BY level", (loc,))]


def test_initial_storage_copied_exactly(env):
    team, store, sync, layout = env
    sync.sync_all()
    for loc, items in layout['initial_inventory'].items():
        assert storage(store, loc) == items                       # 선반 재고 하나도 안 빠짐
        assert [r['object_type'] for r in store.query(
            'SELECT object_type FROM storage_mirror WHERE location=? ORDER BY level', (loc,))] == items
    assert store.location('stack_B')['type'] == 'rice_bowl'      # 보관 자리 이름·종류·좌표 복사
    assert store.seats() == {1: [650.0, 0.0]}


def test_set_then_clear_follows_task_log(env):
    team, store, sync, layout = env
    sync.sync_all()
    ep = team.start_episode('set_table')
    # 현상 님 executor 와 같은 순서: pick 기록 → inventory_pop → place 기록
    team.log_task(ep, 'pick', 'rice_bowl', 'stack_B', '')
    team.inventory_pop('stack_B')
    team.log_task(ep, 'place', 'rice_bowl', 'stack_B', 'seat1:rice_bowl')
    r = sync.sync_all()
    assert r['task_rows'] == 2
    assert storage(store, 'stack_B') == ['rice_bowl']
    bowl = table(store, 'rice_bowl')
    assert len(bowl) == 1 and bowl[0]['location'] == 'seat1:rice_bowl'
    want = dict(seat_slots(layout, [650.0, 0.0]))['rice_bowl']
    assert bowl[0]['x_mm'] == pytest.approx(want[0]) and bowl[0]['y_mm'] == pytest.approx(want[1])

    # 관찰: 같은 그릇이 20 mm 옆 → 같은 물체로 보정, 컵은 새 물체
    store.observe([{'cls': 'bowl', 'xyz': [want[0] + 20, want[1], 30]},
                   {'cls': 'cup', 'xyz': [500, -200, 50]}])
    bowl = table(store, 'rice_bowl')
    assert len(bowl) == 1 and bowl[0]['x_mm'] == pytest.approx(want[0] + 20)   # 'bowl' 검출이어도 종류 유지
    assert len(table(store, 'cup')) == 1

    # 정리: seat1 에서 집어 stack_B 에 포개기
    team.log_task(ep, 'pick', 'rice_bowl', 'seat1', '')
    team.log_task(ep, 'place_stack', 'rice_bowl', 'seat1', 'stack_B', 'rice_bowl')
    team.inventory_push('stack_B', 'rice_bowl')
    sync.sync_all()
    assert table(store, 'rice_bowl') == []
    assert storage(store, 'stack_B') == ['rice_bowl', 'rice_bowl']
    assert not store.query("SELECT * FROM objects WHERE place='held'")       # 두 번 세지 않음
    assert sync.sync_all()['task_rows'] == 0                                # 같은 줄 다시 안 읽음


def test_center_plate_gets_planner_position_and_is_not_duplicated(env):
    """12-02 (현상 로컬 수정): 'center:plate' 도 좌표를 받아, 다음 관찰이 새 물체를 만들지 않고 그 줄을 보정한다."""
    from assist_arm.execution.table_planner import TablePlanner
    team, store, sync, layout = env
    sync.sync_all()
    ep = team.start_episode('set_table')
    team.log_task(ep, 'pick', 'plate', 'stack_C', '')
    team.inventory_pop('stack_C')
    team.log_task(ep, 'place', 'plate', 'stack_C', 'center:plate')
    sync.sync_all()
    want = TablePlanner(layout, layout['planner_workspace']).center_xy({1: {'xy': [650.0, 0.0]}})
    plate = table(store, 'plate')
    assert len(plate) == 1 and plate[0]['location'] == 'center:plate'
    assert plate[0]['x_mm'] == pytest.approx(want[0]) and plate[0]['y_mm'] == pytest.approx(want[1])
    store.observe([{'cls': 'plate', 'xyz': [want[0] + 15, want[1] - 10, 10]}])
    assert len(table(store, 'plate')) == 1                                  # 두 장이 되지 않음
    team.log_task(ep, 'pick', 'plate', 'seat1', '')
    team.log_task(ep, 'place_stack', 'plate', 'seat1', 'stack_C', 'plate')
    team.inventory_push('stack_C', 'plate')
    sync.sync_all()
    assert table(store, 'plate') == []


def test_failed_rows_do_not_move(env):
    team, store, sync, _ = env
    sync.sync_all()
    team.log_task(None, 'pick', 'soup_bowl', 'stack_A', '', success=False, error_code='UNREACHABLE')
    sync.sync_all()
    assert not store.query("SELECT * FROM objects WHERE place='held'")


def test_missing_rule(env):
    _, store, sync, _ = env
    sync.sync_all()
    store.observe([{'cls': 'cup', 'xyz': [500, -200, 50]}])
    store.observe([])
    assert table(store, 'cup')[0]['status'] == 'active'
    r = store.observe([])
    assert r['missing'] and table(store, 'cup')[0]['status'] == 'missing'
    store.observe([{'cls': 'cup', 'xyz': [510, -200, 50]}])                  # 다시 보이면 복구
    assert table(store, 'cup')[0]['status'] == 'active'


def test_lookup_refine_and_skill_move(env):
    _, store, sync, _ = env
    sync.sync_all()
    store.observe([{'cls': 'cup', 'xyz': [500, -200, 50]}, {'cls': 'bottle', 'xyz': [450, 250, 0]}])
    cup = store.lookup('cup')
    assert store.refine(cup['id'], [{'cls': 'cup', 'xyz': [530, -190, 50]}]) == [530, -190, 50]
    assert store.refine(cup['id'], [{'cls': 'cup', 'xyz': [700, 0, 50]}]) is None        # 60 mm 밖 → 못 믿음
    oid = store.record_move('cup', [530, -190], [600, 100, -2.8], label='near_hand')
    assert oid == cup['id'] and store.lookup('cup')['x_mm'] == 600
    store.log_skill('pour_water', True, {'h_mm': 42})
    assert store.query('SELECT skill FROM skill_log')[0]['skill'] == 'pour_water'


def test_team_db_is_never_written(env, tmp_path):
    team, store, sync, _ = env
    path = str(tmp_path / 'assist_arm.db')
    team.log_task(None, 'pick', 'plate', 'stack_C', '')

    def dump():   # 내용 비교 (파일 바이트는 현상 님 쪽 연결이 닫힐 때 WAL 정리로 바뀔 수 있어 내용으로 봄)
        c = open_team_db_readonly(path)
        text = '\n'.join(c.iterdump())
        c.close()
        return hashlib.md5(text.encode()).hexdigest()

    before = dump()
    sync.sync_all()
    sync.sync_all()
    assert dump() == before
    c = open_team_db_readonly(path)
    with pytest.raises(sqlite3.OperationalError):
        c.execute("INSERT INTO meta(key, value) VALUES ('x', 'y')")
    c.close()
