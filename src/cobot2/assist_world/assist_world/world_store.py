"""world_store: 형님(호연) DB — 식탁·선반 위 모든 물체의 '지금 위치'를 한곳에 모은다 (파이썬 내장 sqlite3, ROS 없음).

원칙
  - 현상 님 DB(assist_arm.db)·설정 파일은 **읽기만** 한다. 이 모듈은 별도 파일 world_state.db 에만 쓴다.
  - 선반 더미·수저통 안 내용은 현상 님 storage_inventory 가 기준(팀 문서 6.6) → storage_mirror 에 그대로 복사하고,
    objects 의 place='storage' 줄도 그 복사본에 맞춘다 (두 번 세지 않게 한 트랜잭션).
  - 식탁 위 물체는 처음 관찰에서 만들고, 옮길 때마다(task_log·형님 skill) 좌표를 갱신하고, 다시 볼 때마다 보정한다.
  - 다음 동작은 lookup() 으로 '마지막으로 알려진 위치'를 받고, 잡기 직전 재인식 값으로 refine() 한다.
단위: mm (두산 베이스 좌표). 시각: ISO 문자열.
"""
import json
import os
import sqlite3
import time

import numpy as np

DEFAULT_DB = os.path.expanduser(os.environ.get('ASSIST_WORLD_DB', '~/data/assist_arm/world_state.db'))
SCHEMA_VERSION = 1

BOWL_TYPES = ('rice_bowl', 'soup_bowl')
UNKNOWN_BOWL = 'bowl'

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS locations (            -- table_layout.yaml 의 보관 자리 (읽어서 복사)
  name TEXT PRIMARY KEY, kind TEXT, type TEXT, x_mm REAL, y_mm REAL, z_mm REAL, max INTEGER,
  diameter_mm REAL, extra_json TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS seats (                -- seats.yaml (세팅할 때 콕 찍은 자리, 읽어서 복사)
  seat INTEGER PRIMARY KEY, x_mm REAL, y_mm REAL, saved_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS storage_mirror (       -- 현상 님 storage_inventory 그대로 복사
  location TEXT NOT NULL, level INTEGER NOT NULL, object_type TEXT NOT NULL, src_updated_at TEXT, synced_at TEXT,
  PRIMARY KEY (location, level));
CREATE TABLE IF NOT EXISTS objects (              -- 지금 알려진 모든 물체 (한 줄 = 물체 하나)
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  cls TEXT NOT NULL,
  place TEXT NOT NULL CHECK (place IN ('table', 'storage', 'held')),
  location TEXT,                                  -- storage: 자리 이름, table: 'seat1:rice_bowl' 같은 이름 또는 NULL
  level INTEGER,                                  -- storage 에서 아래부터 0
  x_mm REAL, y_mm REAL, z_mm REAL,
  status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'missing')),
  source TEXT,                                    -- observed / task_log / skill / storage
  seen_count INTEGER DEFAULT 0, miss_count INTEGER DEFAULT 0,
  fill REAL, last_seen_at TEXT, created_at TEXT, updated_at TEXT);
CREATE INDEX IF NOT EXISTS idx_obj_place ON objects(place, cls);
CREATE TABLE IF NOT EXISTS object_events (        -- 바뀐 이력 (지워진 물체도 여기 남음)
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, object_id INTEGER, event TEXT, cls TEXT,
  from_loc TEXT, to_loc TEXT, x_mm REAL, y_mm REAL, z_mm REAL, ref TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS sync_state (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS action_log (           -- 실행 동작 로그: 요청 하나 = 한 줄 (손동작·음성 → 작업, 결과)
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts_start TEXT, ts_end TEXT, task TEXT, source TEXT, args_json TEXT,
  ok INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS skill_log (            -- 형님 특수 동작 결과 (물 따르기·휴지·닦기)
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, skill TEXT, success INTEGER, result_json TEXT);
"""


def now_iso():
    return time.strftime('%Y-%m-%dT%H:%M:%S')


def same_kind(a, b):
    """검출 종류 a 와 기록 종류 b 가 같은 물체일 수 있나. 'bowl'(종류 모름)은 밥·국그릇 둘 다와 맞는다."""
    if a == b:
        return True
    return (a == UNKNOWN_BOWL and b in BOWL_TYPES) or (b == UNKNOWN_BOWL and a in BOWL_TYPES)


class WorldStore:
    def __init__(self, path=DEFAULT_DB, match_radius_mm=60.0, miss_limit=2):
        self.path = os.path.expanduser(path)
        self.match_radius = float(match_radius_mm)
        self.miss_limit = int(miss_limit)
        os.makedirs(os.path.dirname(self.path) or '.', exist_ok=True)
        with self._conn() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.executescript(SCHEMA)
            c.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=5.0)
        c.row_factory = sqlite3.Row
        c.execute('PRAGMA busy_timeout=5000')
        return c

    # ------------------------------------------------------------------ 공통
    def query(self, sql, params=()):
        with self._conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def get_state(self, key, default=None):
        rows = self.query('SELECT value FROM sync_state WHERE key=?', (key,))
        return rows[0]['value'] if rows else default

    def set_state(self, key, value, c=None):
        sql, p = 'INSERT OR REPLACE INTO sync_state(key, value) VALUES (?, ?)', (key, str(value))
        if c is not None:
            c.execute(sql, p)
        else:
            with self._conn() as cc:
                cc.execute(sql, p)

    @staticmethod
    def _event(c, object_id, event, cls, from_loc=None, to_loc=None, xyz=None, ref='', note=''):
        x, y, z = (list(xyz) + [None, None, None])[:3] if xyz is not None else (None, None, None)
        c.execute('INSERT INTO object_events (ts, object_id, event, cls, from_loc, to_loc, x_mm, y_mm, z_mm, ref, note) '
                  'VALUES (?,?,?,?,?,?,?,?,?,?,?)', (now_iso(), object_id, event, cls, from_loc, to_loc,
                                                     _f(x), _f(y), _f(z), ref, note))

    # ------------------------------------------------------------------ 1. 보관 자리·자리 (설정 파일 → 복사)
    def upsert_locations(self, layout):
        """table_layout.yaml 의 storage.stacks / holders / temp_slots → locations. z 는 식탁 기준 z_mm 그대로."""
        st = (layout or {}).get('storage', {}) or {}
        rows = []
        for kind, key in (('stack', 'stacks'), ('holder', 'holders'), ('temp', 'temp_slots')):
            for name, cfg in (st.get(key) or {}).items():
                pos = list(cfg.get('pos', [None, None]))
                extra = {k: v for k, v in cfg.items() if k not in ('type', 'pos', 'z_mm', 'max', 'diameter_mm')}
                rows.append((name, kind, cfg.get('type'), _f(pos[0]), _f(pos[1]), _f(cfg.get('z_mm')),
                             cfg.get('max'), _f(cfg.get('diameter_mm')), json.dumps(extra, ensure_ascii=False),
                             now_iso()))
        with self._conn() as c:
            c.executemany('INSERT OR REPLACE INTO locations VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
        return len(rows)

    def location(self, name):
        rows = self.query('SELECT * FROM locations WHERE name=?', (name,))
        return rows[0] if rows else None

    def set_seats(self, seats, saved_at=''):
        """seats: [[x, y], ...] (seats.yaml 순서 = 1번부터). 통째로 바꾼다."""
        with self._conn() as c:
            c.execute('DELETE FROM seats')
            c.executemany('INSERT INTO seats VALUES (?,?,?,?,?)',
                          [(i + 1, float(s[0]), float(s[1]), saved_at, now_iso()) for i, s in enumerate(seats)])

    def seats(self):
        return {r['seat']: [r['x_mm'], r['y_mm']] for r in self.query('SELECT * FROM seats ORDER BY seat')}

    # ------------------------------------------------------------------ 2. 선반 재고 (현상 님 storage_inventory → 복사)
    def mirror_storage(self, rows):
        """rows: [{'location','level','object_type','updated_at'}] (현상 님 표 전체).
        storage_mirror 를 통째로 바꾸고, objects 의 place='storage' 도 같은 트랜잭션에서 맞춘다. → 바뀐 자리 수"""
        new = {}
        for r in rows:
            new.setdefault(r['location'], []).append((int(r['level']), r['object_type'], r.get('updated_at')))
        changed = 0
        with self._conn() as c:
            c.execute('DELETE FROM storage_mirror')
            c.executemany('INSERT INTO storage_mirror VALUES (?,?,?,?,?)',
                          [(loc, lv, t, u, now_iso()) for loc, items in new.items() for lv, t, u in items])
            old = {}
            for r in c.execute("SELECT id, location, level, cls FROM objects WHERE place='storage' ORDER BY level"):
                old.setdefault(r['location'], []).append(dict(r))
            for loc in set(old) | set(new):
                want = [t for _, t, _ in sorted(new.get(loc, []))]
                have = old.get(loc, [])
                if [h['cls'] for h in have] == want:
                    continue
                changed += 1
                pos = c.execute('SELECT x_mm, y_mm, z_mm FROM locations WHERE name=?', (loc,)).fetchone()
                xyz = [pos['x_mm'], pos['y_mm'], pos['z_mm']] if pos else [None, None, None]
                # 아래부터 같은 것은 그대로 두고, 처음 달라진 층부터 위를 다시 만든다 (포갠 순서 유지)
                k = 0
                while k < min(len(have), len(want)) and have[k]['cls'] == want[k]:
                    k += 1
                for h in have[k:]:
                    c.execute('DELETE FROM objects WHERE id=?', (h['id'],))
                    self._event(c, h['id'], 'left_storage', h['cls'], from_loc=loc, ref='storage_inventory')
                for lv in range(k, len(want)):
                    cur = c.execute('INSERT INTO objects (cls, place, location, level, x_mm, y_mm, z_mm, source, '
                                    'created_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)',
                                    (want[lv], 'storage', loc, lv, *xyz, 'storage', now_iso(), now_iso()))
                    self._event(c, cur.lastrowid, 'entered_storage', want[lv], to_loc=loc, xyz=xyz,
                                ref='storage_inventory')
        return changed

    # ------------------------------------------------------------------ 3. 관찰 (처음 위치 따기 + 다시 볼 때 보정)
    def observe(self, dets, full_view=True, source='observed', ref=''):
        """dets: [{'cls', 'xyz' (mm), 'fill'?}] — 식탁 위 검출. 같은 종류 + match_radius 안이면 같은 물체로 보고 좌표 갱신,
        아니면 새 물체. full_view(관찰 자세에서 식탁 전체를 본 경우)일 때만, 안 보인 물체의 miss_count 를 올린다.
        miss_count 가 miss_limit 이상이면 status='missing' (팀 문서 6.7: 집은 기록 없이 사라짐 → 확인 필요).
        → {'matched': n, 'created': n, 'missing': [id...]}"""
        out = {'matched': 0, 'created': 0, 'missing': []}
        with self._conn() as c:
            objs = [dict(r) for r in c.execute("SELECT * FROM objects WHERE place='table'")]
            used = set()
            # 가까운 쌍부터 짝짓기 (한 물체에 검출 두 개가 붙지 않게)
            pairs = []
            for i, d in enumerate(dets):
                p = np.asarray(d['xyz'][:2], float)
                for o in objs:
                    if o['x_mm'] is None or not same_kind(d['cls'], o['cls']):
                        continue
                    dist = float(np.linalg.norm(p - [o['x_mm'], o['y_mm']]))
                    if dist <= self.match_radius:
                        pairs.append((dist, i, o['id']))
            det_to_obj = {}
            for dist, i, oid in sorted(pairs):
                if i in det_to_obj or oid in used:
                    continue
                det_to_obj[i] = oid
                used.add(oid)
            t = now_iso()
            for i, d in enumerate(dets):
                xyz = [float(v) for v in d['xyz'][:3]]
                fill = d.get('fill')
                if i in det_to_obj:
                    oid = det_to_obj[i]
                    o = next(o for o in objs if o['id'] == oid)
                    cls = o['cls'] if d['cls'] == UNKNOWN_BOWL else d['cls']   # 종류를 이미 알면 유지
                    c.execute('UPDATE objects SET cls=?, x_mm=?, y_mm=?, z_mm=?, status=\'active\', miss_count=0, '
                              'seen_count=seen_count+1, fill=COALESCE(?, fill), last_seen_at=?, updated_at=? WHERE id=?',
                              (cls, *xyz, _f(fill), t, t, oid))
                    self._event(c, oid, 'observed', cls, xyz=xyz, ref=ref or source)
                    out['matched'] += 1
                else:
                    cur = c.execute('INSERT INTO objects (cls, place, x_mm, y_mm, z_mm, source, seen_count, fill, '
                                    'last_seen_at, created_at, updated_at) VALUES (?,?,?,?,?,?,1,?,?,?,?)',
                                    (d['cls'], 'table', *xyz, source, _f(fill), t, t, t))
                    self._event(c, cur.lastrowid, 'created', d['cls'], to_loc='table', xyz=xyz, ref=ref or source)
                    out['created'] += 1
            if full_view:
                for o in objs:
                    if o['id'] in used:
                        continue
                    miss = int(o['miss_count'] or 0) + 1
                    status = 'missing' if miss >= self.miss_limit else o['status']
                    c.execute('UPDATE objects SET miss_count=?, status=?, updated_at=? WHERE id=?',
                              (miss, status, t, o['id']))
                    if status == 'missing' and o['status'] != 'missing':
                        self._event(c, o['id'], 'missing', o['cls'], from_loc=o['location'] or 'table',
                                    ref=ref or source, note=f'{miss}번 연속 안 보임')
                        out['missing'].append(o['id'])
        return out

    # ------------------------------------------------------------------ 4. 옮김 (task_log 또는 형님 skill)
    def pick(self, cls, near_xy=None, src='table', ref='', c=None):
        """식탁 위 물체를 집음 → place='held'. 보관 자리에서 꺼낸 것이면 새 held 줄을 만든다
        (보관 자리 줄은 mirror_storage 가 정리). → object id"""
        own = c is None
        c = c or self._conn()
        try:
            if src in ('table', None) or str(src).startswith('seat'):
                o = self._nearest(c, cls, near_xy, place='table')
                if o is not None:
                    c.execute("UPDATE objects SET place='held', location=NULL, level=NULL, updated_at=? WHERE id=?",
                              (now_iso(), o['id']))
                    self._event(c, o['id'], 'picked', o['cls'], from_loc=o['location'] or src,
                                xyz=[o['x_mm'], o['y_mm'], o['z_mm']], ref=ref)
                    oid = o['id']
                else:                                   # 관찰 전이라 모르는 물체 → 손에 든 것으로 새로 기록
                    oid = self._insert_held(c, cls, ref, note=f'{src} 에서 집음 (위치 기록 없음)')
            else:
                oid = self._insert_held(c, cls, ref, note=f'{src} 에서 꺼냄')
            if own:
                c.commit()
            return oid
        finally:
            if own:
                c.close()

    def place(self, cls, xyz=None, dst='table', label=None, ref='', c=None):
        """손에 든 물체를 놓음. dst 가 보관 자리 이름이면 held 줄을 지운다(보관 내용은 mirror 가 기준).
        식탁이면 place='table' + 좌표. → object id (보관 자리면 None)"""
        own = c is None
        c = c or self._conn()
        try:
            held = c.execute("SELECT * FROM objects WHERE place='held' ORDER BY updated_at DESC").fetchall()
            h = next((dict(r) for r in held if same_kind(cls, r['cls'])), None)
            is_storage = c.execute('SELECT 1 FROM locations WHERE name=?', (dst,)).fetchone() is not None
            if is_storage:
                if h is not None:
                    c.execute('DELETE FROM objects WHERE id=?', (h['id'],))
                    self._event(c, h['id'], 'stored', h['cls'], to_loc=dst, ref=ref)
                oid = None
            else:
                xyz = [None, None, None] if xyz is None else [float(v) for v in list(xyz)[:3]] + [None] * (3 - len(xyz))
                if h is None:
                    cur = c.execute('INSERT INTO objects (cls, place, source, created_at, updated_at) '
                                    'VALUES (?, \'table\', ?, ?, ?)', (cls, 'task_log' if ref else 'skill',
                                                                       now_iso(), now_iso()))
                    oid = cur.lastrowid
                else:
                    oid = h['id']
                c.execute("UPDATE objects SET place='table', location=?, level=NULL, x_mm=?, y_mm=?, "
                          "z_mm=COALESCE(?, z_mm), status='active', miss_count=0, updated_at=? WHERE id=?",
                          (label, *xyz[:3], now_iso(), oid))
                self._event(c, oid, 'placed', cls, to_loc=label or dst, xyz=xyz, ref=ref)
            if own:
                c.commit()
            return oid
        finally:
            if own:
                c.close()

    def record_move(self, cls, from_xy, to_xyz, label=None, ref='skill'):
        """형님 skill(물통 원위치, 컵 갖다주기 등)이 한 번에 옮긴 것 기록: 집기 + 놓기를 한 트랜잭션으로."""
        with self._conn() as c:
            self.pick(cls, from_xy, 'table', ref=ref, c=c)
            return self.place(cls, to_xyz, 'table', label=label, ref=ref, c=c)

    def _insert_held(self, c, cls, ref, note=''):
        cur = c.execute("INSERT INTO objects (cls, place, source, created_at, updated_at) VALUES (?, 'held', ?, ?, ?)",
                        (cls, 'task_log' if ref else 'skill', now_iso(), now_iso()))
        self._event(c, cur.lastrowid, 'picked', cls, ref=ref, note=note)
        return cur.lastrowid

    def _nearest(self, c, cls, near_xy, place='table'):
        rows = [dict(r) for r in c.execute('SELECT * FROM objects WHERE place=?', (place,))]
        rows = [r for r in rows if same_kind(cls, r['cls'])]
        if not rows:
            return None
        if near_xy is None:
            return min(rows, key=lambda r: (r['status'] != 'active', r['updated_at'] or ''))
        p = np.asarray(near_xy[:2], float)
        return min(rows, key=lambda r: float('inf') if r['x_mm'] is None
                   else float(np.linalg.norm(p - [r['x_mm'], r['y_mm']])))

    # ------------------------------------------------------------------ 5. 다음 동작에서 쓰기
    def lookup(self, cls, near_xy=None, place='table'):
        """'마지막으로 알려진 위치' → dict 또는 None. 잡기 전에는 반드시 다시 인식해서 refine() 할 것."""
        with self._conn() as c:
            return self._nearest(c, cls, near_xy, place)

    def refine(self, object_id, fresh_dets):
        """잡기 직전 재인식 결과로 그 물체 좌표를 고친다. match_radius 안 같은 종류가 없으면 None (= 다시 보거나 멈춤)."""
        rows = self.query('SELECT * FROM objects WHERE id=?', (object_id,))
        if not rows:
            return None
        o = rows[0]
        p = np.asarray([o['x_mm'], o['y_mm']], float)
        best = None
        for d in fresh_dets:
            if not same_kind(d['cls'], o['cls']):
                continue
            dist = float(np.linalg.norm(np.asarray(d['xyz'][:2], float) - p))
            if dist <= self.match_radius and (best is None or dist < best[0]):
                best = (dist, d)
        if best is None:
            return None
        xyz = [float(v) for v in best[1]['xyz'][:3]]
        with self._conn() as c:
            c.execute("UPDATE objects SET x_mm=?, y_mm=?, z_mm=?, status='active', miss_count=0, "
                      "seen_count=seen_count+1, last_seen_at=?, updated_at=? WHERE id=?",
                      (*xyz, now_iso(), now_iso(), object_id))
            self._event(c, object_id, 'refined', o['cls'], xyz=xyz, ref='pre_grasp', note=f'{best[0]:.1f} mm 보정')
        return xyz

    # ------------------------------------------------------------------ 6. 실행 동작 로그 (2026-11-30)
    def action_start(self, task, source='', args=None):
        with self._conn() as c:
            cur = c.execute('INSERT INTO action_log (ts_start, task, source, args_json) VALUES (?,?,?,?)',
                            (now_iso(), task, source, json.dumps(args or {}, ensure_ascii=False)))
            return cur.lastrowid

    def action_end(self, task, ok, note=''):
        """가장 최근에 시작하고 아직 안 끝난 같은 작업 줄을 닫는다 (없으면 새 줄)"""
        with self._conn() as c:
            r = c.execute('SELECT id FROM action_log WHERE task=? AND ts_end IS NULL ORDER BY id DESC LIMIT 1',
                          (task,)).fetchone()
            if r is None:
                c.execute('INSERT INTO action_log (ts_start, ts_end, task, ok, note) VALUES (?,?,?,?,?)',
                          (now_iso(), now_iso(), task, int(bool(ok)), note))
            else:
                c.execute('UPDATE action_log SET ts_end=?, ok=?, note=? WHERE id=?',
                          (now_iso(), int(bool(ok)), note, r['id']))

    def objects_of(self, cls=None, place='table', status='active'):
        """지금 알려진 물체들 (인스턴스별 id·좌표). cls 가 None 이면 전부"""
        sql, p = 'SELECT * FROM objects WHERE place=?', [place]
        if status:
            sql += ' AND status=?'
            p.append(status)
        rows = self.query(sql + ' ORDER BY id', tuple(p))
        return [r for r in rows if cls is None or same_kind(cls, r['cls'])]

    def log_skill(self, skill, success, result):
        with self._conn() as c:
            c.execute('INSERT INTO skill_log (ts, skill, success, result_json) VALUES (?,?,?,?)',
                      (now_iso(), skill, int(bool(success)), json.dumps(result, ensure_ascii=False)))

    def snapshot(self):
        """토픽 발행용 전체 상태 (mm)."""
        objs = self.query('SELECT id, cls, place, location, level, x_mm, y_mm, z_mm, status, fill, last_seen_at, '
                          'updated_at FROM objects ORDER BY place, location, level, id')
        return {'stamp': time.time(), 'frame': 'base', 'unit': 'mm', 'objects': objs, 'seats': self.seats(),
                'last_task_log_id': int(self.get_state('last_task_log_id', 0) or 0)}


def _f(v):
    return None if v is None else float(v)
