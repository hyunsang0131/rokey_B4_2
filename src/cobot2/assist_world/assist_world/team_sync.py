"""team_sync: 현상 님 데이터를 **읽기만 해서** 형님 DB(WorldStore)로 옮긴다 (ROS 없음, 단위 시험 가능).

읽는 것 (모두 읽기 전용, 현상 님 파일·표는 바꾸지 않음)
  - table_layout.yaml        보관 자리 이름·종류·좌표 → locations
  - seats.yaml               세팅 자리 → seats
  - assist_arm.db            storage_inventory → storage_mirror (+ objects 의 선반 줄)
                             task_log (id 가 지난번보다 큰 줄만) → 집기·놓기를 objects 에 반영
task_log 의 src / dst 형식 (현상 님 executor.py · table_planner.py)
  src: 'seat1' / 'table' / 보관 자리 이름(stack_B, U1, temp_1 …)
  dst: 보관 자리 이름 또는 'seat1:rice_bowl' (세팅 자리) — 세팅 자리 좌표는 table_planner.seat_slots 와 같은 식으로 계산
"""
import os
import sqlite3

import numpy as np
import yaml

PICK_SKILLS = ('pick',)
PLACE_SKILLS = ('place', 'place_stack', 'place_holder')


def seat_slots(layout, seat_xy):
    """현상 님 table_planner.seat_slots 를 그대로 쓴다. 못 불러오면 같은 식의 복사본."""
    try:
        from assist_arm.execution.table_planner import seat_slots as team_seat_slots
        return team_seat_slots(layout, seat_xy)
    except Exception:  # noqa: BLE001 — assist_arm 이 없는 환경(단위 시험 등)
        s = np.array(seat_xy, float)
        u = -s / (np.linalg.norm(s) + 1e-6)
        v = np.array([-u[1], u[0]])
        out = []
        for it in layout.get('seat_layout', []):
            if it.get('from', 'rack') != 'rack':
                continue
            off = it.get('offset', [0.0, 0.0])
            out.append((it.get('rack', it['item']), list(s + off[0] * u + off[1] * v)))
        return out


def load_yaml(path):
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return yaml.safe_load(f) or {}


def open_team_db_readonly(path):
    """현상 님 DB 를 읽기 전용으로 연다 (쓰기 불가 → 충돌·손상 없음). 파일이 없으면 None."""
    path = os.path.expanduser(path)
    if not os.path.exists(path):
        return None
    c = sqlite3.connect(f'file:{path}?mode=ro', uri=True, timeout=2.0)
    c.row_factory = sqlite3.Row
    c.execute('PRAGMA busy_timeout=2000')
    return c


class TeamSync:
    def __init__(self, store, layout_path, seats_path, team_db_path, table_z_mm=None):
        self.store = store
        self.layout_path, self.seats_path, self.team_db_path = layout_path, seats_path, team_db_path
        self.layout = {}
        self._mtimes = {}
        self.table_z = table_z_mm

    # -------------------------------------------------------------- 설정 파일
    def _changed(self, key, path):
        path = os.path.expanduser(path)
        try:
            m = os.path.getmtime(path)
        except OSError:
            return False
        if self._mtimes.get(key) == m:
            return False
        self._mtimes[key] = m
        return True

    def sync_layout(self, force=False):
        if not (self._changed('layout', self.layout_path) or force):
            return False
        self.layout = load_yaml(self.layout_path) or {}
        if self.table_z is None:
            self.table_z = float(self.layout.get('table_z_mm', 0.0))
        self.store.upsert_locations(self.layout)
        return True

    def sync_seats(self, force=False):
        if not (self._changed('seats', self.seats_path) or force):
            return False
        d = load_yaml(self.seats_path) or {}
        self.store.set_seats(d.get('seats', []), saved_at=str(d.get('saved', '')))
        return True

    # -------------------------------------------------------------- 현상 님 DB
    def sync_team_db(self):
        """→ {'task_rows': n, 'storage_changed': n} ; DB 가 없거나 잠겨 있으면 다음 번에 다시."""
        out = {'task_rows': 0, 'storage_changed': 0}
        try:
            c = open_team_db_readonly(self.team_db_path)
        except sqlite3.Error:
            return out
        if c is None:
            return out
        try:
            last = int(self.store.get_state('last_task_log_id', 0) or 0)
            try:
                rows = [dict(r) for r in c.execute('SELECT * FROM task_log WHERE id > ? ORDER BY id', (last,))]
            except sqlite3.OperationalError:          # 표가 아직 없음
                rows = []
            try:
                inv = [dict(r) for r in c.execute('SELECT location, level, object_type, updated_at '
                                                  'FROM storage_inventory ORDER BY location, level')]
            except sqlite3.OperationalError:
                inv = None
        finally:
            c.close()
        for r in rows:                                # task_log 먼저 (식탁·손), 그다음 선반 재고
            self.apply_task_row(r)
            self.store.set_state('last_task_log_id', r['id'])
            out['task_rows'] += 1
        if inv is not None:
            out['storage_changed'] = self.store.mirror_storage(inv)
        return out

    def apply_task_row(self, r):
        if not r.get('success'):
            return                                    # 실패한 동작은 위치를 바꾸지 않음 (다음 관찰이 보정)
        skill, cls = r.get('skill'), r.get('object_type')
        ref = f"task_log:{r['id']}"
        if skill in PICK_SKILLS:
            src = r.get('src') or 'table'
            near = self.seat_xy(src)
            self.store.pick(cls, near, src, ref=ref)
        elif skill in PLACE_SKILLS:
            dst = r.get('dst') or ''
            if self.store.location(dst):
                self.store.place(cls, None, dst, ref=ref)
            else:
                xyz, label = self.dst_xyz(dst, cls), dst
                self.store.place(cls, xyz, 'table', label=label, ref=ref)

    def seat_xy(self, name):
        """'seat2' 또는 'seat2:rice_bowl' → 자리 좌표. 아니면 None."""
        if not str(name).startswith('seat'):
            return None
        try:
            k = int(str(name).split(':')[0].replace('seat', ''))
        except ValueError:
            return None
        return self.store.seats().get(k)

    def center_xy(self):
        """가운데 공용 식기 자리 (12-02 Claude, 현상 로컬 수정): 현상 님 TablePlanner.center_xy 를 그대로 부른다.
        자리가 없거나 assist_arm 이 없으면 None."""
        seats = self.store.seats()
        if not seats:
            return None
        try:
            from assist_arm.execution.table_planner import TablePlanner
            planner = TablePlanner(self.layout, self.layout.get('planner_workspace'))
            xy = planner.center_xy({k: {'xy': list(v)} for k, v in seats.items()})
        except Exception:  # noqa: BLE001 — assist_arm 이 없는 환경
            return None
        return None if xy is None else [float(xy[0]), float(xy[1])]

    def dst_xyz(self, dst, cls):
        """세팅 자리 'seatK:item' → seat_slots 로 계산한 [x, y, 식탁 z]. 'center:item' → 가운데 자리.
        모르면 None (다음 관찰에서 채움)."""
        if str(dst).startswith('center'):
            xy = self.center_xy()
            return None if xy is None else [xy[0], xy[1], float(self.table_z or 0.0)]
        seat = self.seat_xy(dst)
        if seat is None:
            return None
        item = dst.split(':', 1)[1] if ':' in dst else cls
        for kind, xy in seat_slots(self.layout, seat):
            if kind == item:
                return [float(xy[0]), float(xy[1]), float(self.table_z or 0.0)]
        return None

    def sync_all(self):
        self.sync_layout()
        self.sync_seats()
        return self.sync_team_db()
