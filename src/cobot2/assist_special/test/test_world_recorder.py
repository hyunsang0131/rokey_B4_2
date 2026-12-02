"""식기 인스턴스 추적: 같은 종류가 여러 개여도 실행기가 집은 그 물체의 좌표만 바뀌는지"""
import types

from assist_world.world_store import WorldStore
from assist_special.world_recorder import WorldRecorder


class _Log:
    def info(self, *a, **k):
        pass

    warn = info


def _tm(store):
    tm = types.SimpleNamespace(world=store, table_z=-2.8, _cur_task='move_dish')
    tm.get_logger = lambda: _Log()
    return tm


def test_three_bowls_only_picked_one_moves(tmp_path):
    st = WorldStore(str(tmp_path / 'w.db'))
    st.observe([{'cls': 'rice_bowl', 'xyz': [500, y, 20]} for y in (-150, 0, 150)], full_view=True)
    ids = {round(r['y_mm']): r['id'] for r in st.objects_of('rice_bowl')}
    rec = WorldRecorder(_tm(st))
    rec.picked('rice_bowl', [503, 4, 40], 'table')
    rec.placed('rice_bowl', 'seat1:rice_bowl', xy=[620, 60])
    rows = {r['id']: r for r in st.objects_of('rice_bowl')}
    assert (rows[ids[0]]['x_mm'], rows[ids[0]]['y_mm'], rows[ids[0]]['location']) == (620, 60, 'seat1:rice_bowl')
    assert (rows[ids[-150]]['x_mm'], rows[ids[-150]]['y_mm']) == (500, -150)
    assert (rows[ids[150]]['x_mm'], rows[ids[150]]['y_mm']) == (500, 150)
    ev = st.query('SELECT event, ref FROM object_events WHERE object_id=? ORDER BY id', (ids[0],))
    assert [e['event'] for e in ev][-2:] == ['picked', 'placed'] and ev[-1]['ref'] == 'exec:move_dish'


def test_from_storage_to_seat_and_back(tmp_path):
    st = WorldStore(str(tmp_path / 'w.db'))
    st.upsert_locations({'storage': {'stacks': {'stack_B': {'type': 'rice_bowl', 'pos': [300, -400], 'z_mm': -8}}}})
    rec = WorldRecorder(_tm(st))
    rec.picked('rice_bowl', None, 'stack_B')               # 선반 더미 맨 위에서 꺼냄 → 손에 든 새 줄
    rec.placed('rice_bowl', 'seat2:rice_bowl', xy=[450, 200])
    t = st.objects_of('rice_bowl')
    assert len(t) == 1 and (t[0]['x_mm'], t[0]['y_mm'], t[0]['location']) == (450, 200, 'seat2:rice_bowl')
    rec.picked('rice_bowl', [452, 198, 30], 'table')
    rec.placed('rice_bowl', 'stack_B', storage=True)        # 정리: 선반으로 → 식탁 줄 없어짐 (재고는 현상 님 DB)
    assert st.objects_of('rice_bowl') == [] and st.objects_of('rice_bowl', place='held') == []


def test_action_log(tmp_path):
    st = WorldStore(str(tmp_path / 'w.db'))
    st.action_start('seat_setting', 'gesture', {'seats': [[670, 0]]})
    st.action_end('seat_setting', True)
    st.action_end('clear_all', False, 'cancel')
    rows = st.query('SELECT task, ok, ts_end FROM action_log ORDER BY id')
    assert [(r['task'], r['ok']) for r in rows] == [('seat_setting', 1), ('clear_all', 0)] and rows[0]['ts_end']
