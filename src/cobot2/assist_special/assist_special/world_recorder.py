"""world_recorder: 식기 하나하나(인스턴스)의 좌표를 형님 world DB 에 실행기에서 직접 기록 (2026-11-30).

왜: 현상 님 task_log 에는 좌표가 없다 (src 'table' / dst 'seat1:rice_bowl' 같은 이름만). 밥그릇이 3개면 task_log 만으로는
    '어느 밥그릇'을 집었는지 모른다. 실행기는 집는 순간 그 물체의 검출 좌표(xyz)와 놓는 좌표(dst_xy)를 정확히 안다.
어떻게: 현상 님 Executor 의 _after_pick / _after_place / _nudge (물체가 실제로 떠나고 놓인 뒤 부르는 곳)를
    실행 중에만 감싸서 (파일은 안 바꿈) WorldStore.pick / place / record_move 를 부른다.
    실행기 밖에서 tm.pick / tm.place 를 직접 부르는 작업(예전 방식 skills)은 SpecialTaskManager 가 같은 식으로 기록.
    world_bridge 는 apply_task_log:=false 로 띄워 task_log 로 한 번 더 옮기지 않게 한다 (선반 재고 복사는 그대로).
DB 에 남는 것
  objects        물체마다 한 줄: id, 종류, 자리(table/storage/held), 이름(seat1:rice_bowl, temp_1 …), 좌표, 상태
  object_events  좌표 로그: picked / placed / observed / refined / missing … (시각, 좌표, 어떤 작업에서)
  action_log     실행 동작 로그: 요청(손동작·음성) 시작·끝·결과 (world_bridge)
"""
import numpy as np


class WorldRecorder:
    def __init__(self, tm):
        self.tm = tm

    @property
    def store(self):
        return getattr(self.tm, 'world', None)

    def _ref(self):
        return f"exec:{getattr(self.tm, '_cur_task', '') or ''}"

    def _z(self, xy, z=None):
        return float(z) if z is not None else float(self.tm.table_z)

    def picked(self, cls, xyz=None, src='table'):
        if self.store is None:
            return
        try:
            near = None if xyz is None else [float(xyz[0]), float(xyz[1])]
            oid = self.store.pick(cls, near, src or 'table', ref=self._ref())
            self.tm.get_logger().info(f'world DB: 집음 {cls} id={oid} ({src} {np.round(near, 0).tolist() if near else ""})')
        except Exception as e:  # noqa: BLE001 — 기록 실패로 동작이 멈추지 않게
            self.tm.get_logger().warn(f'world DB 집기 기록 실패: {e}')

    def placed(self, cls, dst, xy=None, z=None, storage=False):
        if self.store is None:
            return
        try:
            if storage:
                self.store.place(cls, None, dst, ref=self._ref())
                where = dst
            else:
                xyz = None if xy is None else [float(xy[0]), float(xy[1]), self._z(xy, z)]
                oid = self.store.place(cls, xyz, 'table', label=dst or None, ref=self._ref())
                where = f"{dst or 'table'} id={oid} {np.round(xyz, 0).tolist() if xyz else ''}"
            self.tm.get_logger().info(f'world DB: 놓음 {cls} → {where}')
        except Exception as e:  # noqa: BLE001
            self.tm.get_logger().warn(f'world DB 놓기 기록 실패: {e}')

    def moved(self, cls, from_xy, to_xy, label=None):
        if self.store is None:
            return
        try:
            self.store.record_move(cls, list(from_xy[:2]), [float(to_xy[0]), float(to_xy[1]), self._z(to_xy)],
                                   label=label, ref=self._ref())
        except Exception as e:  # noqa: BLE001
            self.tm.get_logger().warn(f'world DB 이동 기록 실패: {e}')

    def observed(self, dets, source='vision_task'):
        """작업 중 인식 결과로 좌표 보정 (부분 보기: 안 보인 물체를 없어졌다고 세지 않음)"""
        if self.store is None or not dets:
            return
        try:
            self.store.observe([{'cls': d['cls'], 'xyz': [float(v) for v in d['xyz'][:3]], 'fill': d.get('fill')}
                                for d in dets], full_view=False, source=source, ref=self._ref())
        except Exception as e:  # noqa: BLE001
            self.tm.get_logger().warn(f'world DB 관찰 기록 실패: {e}')


STORAGE_SITES = ('stack', 'holder', 'temp')


def install_executor_hooks():
    """현상 님 Executor 를 실행 중에만 감싼다 (한 번만)."""
    from assist_arm.execution import executor as ex
    E = ex.Executor
    if getattr(E, '_world_hooked', False):
        return
    orig_execute, orig_pick, orig_place, orig_nudge = E.execute, E._after_pick, E._after_place, E._nudge

    def execute(self, a):
        self.tm._in_exec = True
        try:
            return orig_execute(self, a)
        finally:
            self.tm._in_exec = False

    def _after_pick(self, a, xyz):
        orig_pick(self, a, xyz)
        rec = getattr(self.tm, 'world_rec', None)
        if rec is not None:
            if a.det is not None:                       # 식탁 위 물체 → 그 좌표에 가장 가까운 같은 종류 인스턴스
                rec.picked(a.item, xyz, 'table')
            else:                                       # 보관 자리(선반 더미·수저 칸) 맨 위
                rec.picked(a.item, None, a.src)

    def _after_place(self, a):
        orig_place(self, a)
        rec = getattr(self.tm, 'world_rec', None)
        if rec is not None:
            if a.dst_site in STORAGE_SITES:
                rec.placed(a.item, a.dst, storage=True)
            else:
                rec.placed(a.item, a.dst, xy=list(a.dst_xy))

    def _nudge(self, a):
        r = orig_nudge(self, a)
        rec = getattr(self.tm, 'world_rec', None)
        if rec is not None and a.det is not None:
            rec.moved(a.item, a.det['xyz'], a.dst_xy, label='nudge')
        return r

    E.execute, E._after_pick, E._after_place, E._nudge = execute, _after_pick, _after_place, _nudge
    E._world_hooked = True
