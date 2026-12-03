"""실행기 (v2.2 6.7·7·8장): 관찰 → table_planner 결정 → 스킬 실행 → DB 기록 → 반복.

skills.py 의 정리(clear_dish / clear_empty / clear_all)·세팅(seat_setting)이 run_plan() 을 부른다.
ROS 를 직접 쓰지 않고 tm(TaskManager) 의 메서드만 쓰므로, 가짜 tm 으로 단위 시험할 수 있다.

tm 에 필요한 것
  observe_table(), detect_all(classes), pick(item, xyz, z_offset=0), place(item, xy, slow=False, z_offset=0),
  recover_holding(), say(text), state_note(s, extra=''), check(), g(name), holding, layout,
  planner(TablePlanner), db(DataDB), dry_removed(set)
예외
  TaskFailed      한 동작 실패 → task_log 에 실패 기록, 다시 관찰해서 계속 (연속 실패가 많으면 중단)
  SafetyAbort / TaskCancelled → episode 를 ABORTED 로 닫고 그대로 위로 던짐 (task_manager 가 처리)
"""
import os
import time

import numpy as np
import yaml

from assist_arm.execution.perception_v2 import (STACK_TOP, assign_shelf_utensils, check_shelf_stacks, free_utensil_x,
                                                infer_stack, merge_reobserve, pack_count, plan_local_space,
                                                utensil_segment,
                                                needs_reobserve, utensil_grip_point)
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed, neighbor_gap
from assist_arm.execution.table_planner import (ACT, Action, BLOCKED, DONE, EATING, PERCEPTION_FAIL, SEAT_DONE,
                                                CONTAINABLE, CONTAINERS, CONTAINED_NOTICE, CONTAINED_UNCALIBRATED, History,
                                                STACK_UNMEASURED_NOTICE)

REASON_KO = {'out_of_workspace': '손이 닿지 않아', 'no_space': '놓을 자리가 없어',
             'out_of_stock': '그릇이 모자라', 'holding': '들고 있는 것이 있어',
             'keepout': '임시 칸과 겹쳐', 'uncertain': '잘 안 보여', 'utensil_under': '수저가 겹쳐 있어',
             'utensil_stack_unknown': '수저가 겹쳐 있어'}


def load_seats(tm, done=None):
    """자리 파일(seat_setting 이 저장) → {번호: {'xy', 'state'}}. done 에 있는 번호만 DONE, 나머지 EATING.
    done 이 None 이면 모든 자리 DONE (사람이 '치워' 라고 했으므로)."""
    path = os.path.expanduser(tm.g('seats_file'))
    try:
        with open(path) as f:
            pts = (yaml.safe_load(f) or {}).get('seats', [])
    except OSError:
        pts = []
    out = {}
    for i, xy in enumerate(pts, start=1):
        state = SEAT_DONE if done is None or i in done else EATING
        out[i] = {'xy': [float(v) for v in xy[:2]], 'state': state}
    return out


def _error_code(e):
    if isinstance(e, (SafetyAbort, TaskCancelled)):
        return 'ABORTED'
    msg = str(e)
    if '탐지' in msg or '못 찾' in msg:
        return 'PERCEPTION_FAIL'
    if '1206' in msg or 'workspace' in msg.lower():
        return 'OUT_OF_WORKSPACE'
    return 'TASK_FAILED'


def stack_top_offset(tm, stack):
    """Height added above the top item's single-item rim height."""
    heights = (tm.layout.get('storage', {}) or {}).get('stack_height_mm', {})
    if not any(isinstance(value, dict) for value in heights.values()):
        return sum(float(heights.get(item, 15.0)) for item in stack[:-1])
    if not stack:
        return 0.0
    if len(stack) == 1:
        return 0.0
    rise = 0.0
    for below, above in zip(stack, stack[1:]):
        try:
            rise += float(heights[above][below])
        except KeyError as error:
            raise TaskFailed(f'포갬 높이를 확인할 수 없음: {below} 위 {above}') from error
    items = tm.layout['items']
    return float(items[stack[0]]['rim']['height_mm']) + rise - float(items[stack[-1]]['rim']['height_mm'])


def _loc_z(tm, name):
    """보관 자리의 높이 (식탁 기준 mm, 선반은 -2). 테이블 위 자리('seat1:...')는 0"""
    return float(tm.planner.location(name).get('z_mm', 0.0))


def neighbor_center_dist(n, p):
    """이웃 식기 중심(수저는 중심선)까지 거리 (멀리 있는 것은 놓기 검사에서 뺌)."""
    return neighbor_gap(p, dict(n, radius=0.0))


def _deep_rim(items, cls, min_height_mm=40.0):
    """안에 다른 그릇이 들어가는 깊은 그릇인지 (국·밥그릇 O, 접시 X). 포갠 그릇 밀기는 깊은 바깥 그릇에서만."""
    return float(((items.get(cls) or {}).get('rim') or {}).get('height_mm', 0.0)) >= min_height_mm


def _flag(tm, name):
    """인식 v2 기능 스위치 (기본 꺼짐). 가짜 tm 에 없으면 False."""
    try:
        return bool(tm.g(name))
    except Exception:      # noqa: BLE001
        return False


def utensil_shape(layout):
    return ((layout.get('storage', {}) or {}).get('utensil_shape')) or {}


def utensil_zone(layout):
    """선반 수저 구역. utensil_shape 가 있으면 머리 끝을 맞추는 식탁쪽 변(head_edge_y_mm)에서 −y 로 수저 길이
    (+여유 20 mm), 없으면 예전 규칙(칸 집기점에서 +49 / −91). x 는 칸 x ±17.5."""
    holders = (layout.get('storage', {}) or {}).get('holders') or {}
    xs = [cfg['pos'][0] for cfg in holders.values()]
    ys = [cfg['pos'][1] for cfg in holders.values()]
    if not xs:
        return None
    shape = utensil_shape(layout)
    if 'head_edge_y_mm' in shape:
        edge, length = float(shape['head_edge_y_mm']), float(shape.get('length_mm', 142.0))
        return ((min(xs) - 17.5, max(xs) + 17.5), (edge - length - 20.0, edge + 20.0))
    return ((min(xs) - 17.5, max(xs) + 17.5), (min(ys) - 91.0, max(ys) + 49.0))


def _blocked_text(reason, mode):
    if 'utensil_slots_unconfirmed' in reason.split(';'):
        return '수저를 정해진 칸에 놓아 주세요'
    if reason == CONTAINED_UNCALIBRATED:
        return CONTAINED_NOTICE
    if any(r.endswith(':stack_top_unmeasured') for r in reason.split(';')):
        return STACK_UNMEASURED_NOTICE
    if reason.startswith('shelf_stack_unknown'):
        return '선반 그릇 더미를 제대로 못 봤어요. 더미를 확인해 주세요'
    if reason.startswith('shelf_stack_mismatch'):
        return '선반 그릇 더미가 기록과 달라요. 확인해 주세요'
    if reason == 'shelf_utensil_overflow':
        return '선반 수저 구역에 수저가 너무 많아요'
    kinds = {r.split(':')[-1] for r in reason.split(';') if r}
    why = ', '.join(sorted({REASON_KO.get(k, k) for k in kinds}))
    what = '정리' if mode == 'clear' else '세팅'
    return f'일부는 {why} {what}하지 못했어요' if why else f'더 {what}할 수 없어요'


def _point_group(planner, dets, point, radius, origin):
    def distance(det):
        return float(np.linalg.norm(np.asarray(det['xyz'][:2]) - point))

    if origin is None:
        near = [d for d in dets if distance(d) <= radius]
        target = min(near, key=lambda d: (distance(d), d['cls'] not in CONTAINERS), default=None)
    else:
        point = np.asarray(origin['xyz'][:2])
        identity = origin.get('id')
        matching = [d for d in dets if d['cls'] == origin['cls']
                    and (d.get('id') == identity if identity is not None else distance(d) < planner.vanish_mm)]
        target = min(matching, key=distance, default=None)
    if target is None:
        return None, []
    links = planner.containment(dets)
    return target, [target, *(d for d in dets if links.get(id(d)) is target)]


class Executor:
    def __init__(self, tm, mode, episode_id, max_fail=3):
        self.tm, self.mode, self.ep = tm, mode, episode_id
        self.history = History()
        self.n_ok, self.n_fail, self.max_fail = 0, 0, max_fail
        self.shelf_blocked = 0          # 인식 v2: 겹침·애매로 집지 않는 선반 수저 수
        self.shelf_dirty = False        # 위에 걸친 수저를 집었으면 선반을 다시 본다

    # ------------------------------------------------------------------ 기록 보조
    def _log(self, skill, a, dst='', success=True, code='OK', t0=None):
        self.tm.db.log_task(self.ep, skill, a.item, a.src, dst, a.dst_top_type if dst else '', success, code,
                            None if t0 is None else round(time.monotonic() - t0, 2))

    # ------------------------------------------------------------------ 한 동작 = 집기 + 놓기
    def execute(self, a):
        tm = self.tm
        if a.kind == 'nudge':
            return self._nudge(a)
        tm.state_note(self.mode.upper(), f'{a.item}: {a.src} → {a.dst}')
        if self._needs_shelf_spot(a) and not tm.holding and not getattr(self, 'shelf_arranged', False):
            if getattr(self, 'shelf_segments', None) is None:
                self._look_shelf_utensils()            # 집기 전에 (쥔 수저가 손목 카메라를 가리지 않게)
            self._arrange_shelf_if_needed(a)           # 식탁 수저가 다 안 들어가면 넣을 자리 옆 수저만 비켜 놓음
            self.shelf_arranged = True
        place_z_offset = _loc_z(tm, a.dst)
        if a.dst_site == 'stack':
            place_z_offset += stack_top_offset(tm, [*tm.db.inventory(a.dst), a.item])
        # 집기
        t0 = time.monotonic()
        handle_yaw = None
        if a.det is not None and hasattr(tm, 'refine_target'):   # 12-01 집기 직전 그 물체 바로 위에서 다시 보기
            a.det, refined = tm.refine_target(a.det, getattr(self, 'dets', None) or [])
            if getattr(self, 'dets', None) is not None:
                self.dets = refined
        line = a.det.get('line') if a.det is not None and a.item in CONTAINABLE else None
        if line is not None:                           # 3D 축을 아는 수저 (기울어짐·그릇 안·포갬 위)
            xyz = np.array(a.det['xyz'], float)
            try:
                tm.pick_utensil_line(a.item, a.det, getattr(self, 'dets', None) or [])
            except (TaskFailed, SafetyAbort, TaskCancelled) as e:
                self._log('pick', a, success=False, code=_error_code(e), t0=t0)
                if tm.holding == a.item:
                    self._after_pick(a, xyz)
                raise
            self._log('pick', a, t0=t0)
            self._after_pick(a, xyz)
            return self._place_after_pick(a, place_z_offset)
        self.pick_inward_mm = 0.0                      # 12-02 포갠 안쪽 그릇이면 잡는 점을 그릇 안쪽으로 (아래 밀기 함수가 정함)
        if a.det is not None:                          # 테이블 위 물체 (정리)
            xyz = np.array(a.det['xyz'], float)
            if a.contained_in and not getattr(tm, 'contained_grasp_allowed', False):
                raise TaskFailed(CONTAINED_NOTICE)
            if a.stack_lift_unmeasured and not getattr(tm, 'unmeasured_stack_grasp_allowed', False):
                raise TaskFailed(STACK_UNMEASURED_NOTICE)   # 포갬 높이를 모르면 실물에서 집지 않는다
            z_off = a.pick_z_offset
            handle_yaw = a.det.get('yaw')              # 인식 v2: 식탁 수저의 손잡이 방향 (없으면 None)
            if self._push_nested_on_table(a):          # 12-02 포갠 그릇: 틈이 모자라면 안에서 밀고 다시 본 뒤 집는다
                xyz = np.array(a.det['xyz'], float)
        else:                                          # 보관 자리 맨 위 (세팅)
            inventory = tm.db.inventory(a.src)
            if not inventory or inventory[-1] != a.item:
                raise TaskFailed('보관 더미 맨 위의 식기가 계획과 달라요')
            xyz = np.array(list(a.src_xy) + [0.0], float)
            z_off = _loc_z(tm, a.src) + stack_top_offset(tm, inventory)
            moved = self._push_nested_on_shelf(a, inventory, z_off)   # 12-02 선반 국그릇 안 밥그릇
            if moved is not None:
                xyz = np.array([*moved, 0.0], float)
            shelf = (getattr(tm, 'shelf_poses', None) or {}).get(a.src)
            if shelf is not None and shelf.get('line') is not None:   # 선반 수저 3D 축 (grasp:) → 식탁 수저와 같은 잡기
                xyz = np.array(shelf['xyz'], float)
                if shelf.get('stack_state') == STACK_TOP:
                    self.shelf_dirty = True
                try:
                    tm.pick_utensil_line(a.item, shelf, getattr(tm, 'shelf_dets', None) or [])
                except (TaskFailed, SafetyAbort, TaskCancelled) as e:
                    self._log('pick', a, success=False, code=_error_code(e), t0=t0)
                    if tm.holding == a.item:
                        self._after_pick(a, xyz)
                    raise
                self._log('pick', a, t0=t0)
                self._after_pick(a, xyz)
                self.tm.shelf_poses.pop(a.src, None)    # 집은 칸은 비었다 (다시 보기 전까지 같은 자세로 또 집지 않음)
                return self._place_after_pick(a, place_z_offset)
            if shelf is not None:                      # 인식 v2: 선반 수저를 실제 인식 위치·방향으로 집는다
                shape = utensil_shape(tm.layout)
                xyz = np.array(list(utensil_grip_point(
                    shelf, default_len=float(shape.get('length_mm', 140.0)),
                    from_head_mm=(shape.get('grip_from_head_mm') or {}).get(a.item))) + [0.0], float)
                handle_yaw = shelf.get('yaw')
                if shelf.get('stack_state') == STACK_TOP:
                    self.shelf_dirty = True            # 아래 수저가 드러나므로 다음에 선반을 다시 본다
        tm.grip_inward_mm = self.pick_inward_mm
        try:
            tm.pick(a.item, xyz, z_offset=z_off, **({'handle_yaw': handle_yaw} if handle_yaw is not None else {}))
        except (TaskFailed, SafetyAbort, TaskCancelled) as e:
            self._log('pick', a, success=False, code=_error_code(e), t0=t0)
            if tm.holding == a.item:                    # 쥔 뒤 들어올리다 끊김 → 이미 출발지를 떠남
                self._after_pick(a, xyz)
            raise
        finally:
            tm.grip_inward_mm = 0.0
        self._log('pick', a, t0=t0)
        self._after_pick(a, xyz)
        return self._place_after_pick(a, place_z_offset)

    # ------------------------------------------------------------------ 포갠 그릇 자동 밀기 (12-02)
    def _nested_cfg(self, key):
        cfg = self.tm.layout.get('nested_push') or {}
        return bool(cfg.get(key, True)) and hasattr(self.tm, 'push_nested_if_needed')

    def _push_nested_on_table(self, a):
        """식탁에서 집을 그릇이 더 큰 그릇 안에 포개져 있고 로봇 쪽 틈이 모자라면, 안에서 먼 쪽으로 민 뒤 바로 위에서
        다시 보고 a.det 를 바꾼다 (utensil_check 'n' 과 같은 계산). → 밀었으면 True."""
        tm = self.tm
        items = tm.layout.get('items') or {}
        if not self._nested_cfg('auto_table') or not ((items.get(a.item) or {}).get('rim')):
            return False
        from assist_arm.execution.dish_nudge import nested_pairs
        dets = [d for d in (getattr(self, 'dets', None) or []) if 'xyz' in d and d.get('cls') not in CONTAINABLE]
        if not any(d is a.det for d in dets):
            dets.append(a.det)
        outer = next((o for i, o in nested_pairs(dets, items) if i is a.det), None)
        if outer is None or not _deep_rim(items, outer['cls']):   # 접시 위에 놓인 그릇은 밀지 않음
            return False
        self.pick_inward_mm = float(self._nested_cfg_value('grip_inward_mm', 0.0))
        inner_cls = a.det['cls'] if a.det['cls'] in items else a.item
        floor = self._nested_floor_z(inner_cls, outer['cls'], float(a.det['xyz'][2]))
        before_xy = np.asarray(a.det['xyz'][:2], float)
        t0 = time.monotonic()
        try:
            new_xy = tm.push_nested_if_needed(inner_cls, a.det['xyz'][:2], outer['cls'], outer['xyz'][:2], floor,
                                              where='식탁')
        except (TaskFailed, SafetyAbort, TaskCancelled) as e:
            self._log('nested_push', a, 'nested_push', success=False, code=_error_code(e), t0=t0)
            raise
        if new_xy is None:
            return False
        self._log('nested_push', a, 'nested_push', t0=t0)
        moved = dict(a.det, xyz=np.array([*new_xy, float(a.det['xyz'][2])], float))
        dets = [moved if d is a.det else d for d in (getattr(self, 'dets', None) or [])]
        if hasattr(tm, 'refine_target'):
            a.det, dets = tm.refine_target(moved, dets)   # 밀린 자리를 바로 위에서 다시 본다 (11-30 실물 교훈)
        else:
            a.det = moved
        if getattr(self, 'dets', None) is not None:
            self.dets = dets
        # 12-02 실물: 손끝이 밥그릇 테두리보다 높아 허공을 밀었는데 (힘 변화로는 못 가림 — 제대로 밀어도 0~1 N)
        # 그대로 집으러 갔다. 다시 본 자리가 계획한 만큼 안 움직였으면 집지 않는다 (다음 시도에서 다시 보고 다시 민다)
        if a.det is not moved:                           # 다시 보기에서 찾았을 때만 (못 찾으면 계획값이라 비교 못 함)
            plan = float(np.linalg.norm(np.asarray(new_xy, float) - before_xy))
            got = float(np.linalg.norm(np.asarray(a.det['xyz'][:2], float) - before_xy))
            ratio = float(self._nested_cfg_value('min_moved_ratio', 0.4))
            if plan > 1e-6 and got < ratio * plan:
                self._log('nested_push', a, 'nested_push', success=False, code='TASK_FAILED', t0=t0)
                raise TaskFailed(f'포갠 {inner_cls} 를 {plan:.0f} mm 밀었는데 {got:.0f} mm 만 움직였어요 (허공을 민 듯)')
        # 12-02 실물: 민 뒤 잡다가 바깥 국그릇 테두리를 건드림 (틈 여유 3 mm 를 넓게 본 국그릇 위치 오차·덜 밀림이 넘음)
        # → 다시 본 두 그릇 위치로 손끝 높이 틈을 다시 재고, 모자라면 잡지 않는다
        if self._nested_cfg_value('regrip_gap_check', True) and hasattr(tm, 'inside_push_plan'):
            now = [d for d in (getattr(self, 'dets', None) or []) if 'xyz' in d and d.get('cls') not in CONTAINABLE]
            if not any(d is a.det for d in now):
                now.append(a.det)
            out2 = next((o for i, o in nested_pairs(now, items) if i is a.det), None)
            if out2 is not None:
                pl = tm.inside_push_plan(inner_cls, a.det['xyz'][:2], out2['cls'], out2['xyz'][:2])
                if hasattr(tm, 'get_logger'):
                    tm.get_logger().info(f"포갠 {inner_cls} 민 뒤 잡는 쪽 틈 {pl['gap_before']:.1f} mm "
                                         f"(필요 {pl['need']:.0f}, 손끝 높이 안벽 기준)")
                if pl['gap_before'] < pl['need']:
                    self._log('nested_push', a, 'nested_push', success=False, code='TASK_FAILED', t0=t0)
                    raise TaskFailed(f"포갠 {inner_cls}: 민 뒤 잡는 쪽 틈 {pl['gap_before']:.0f} mm < 필요 "
                                     f"{pl['need']:.0f} mm → 바깥 그릇 테두리에 닿을 수 있어 잡지 않음")
        return True

    def _nested_cfg_value(self, key, default):
        return (self.tm.layout.get('nested_push') or {}).get(key, default)

    def _nested_floor_z(self, inner_cls, outer_cls, measured):
        """12-02 실물: 국그릇 안 밥그릇 바닥을 바로 위에서 다시 재니 58 mm(테두리 근처, 깊이 구멍 추정)가 나와 손끝(+15)이
        밥그릇 테두리(67)보다 높았다. 모양으로 계산한 안쪽 바닥(지지면 + 바깥 테두리 높이 + 포갬 높이 − 안쪽 깊이)과
        floor_tol_mm 넘게 다르면 잰 값 대신 계산값을 쓴다."""
        items = self.tm.layout.get('items') or {}
        ri, ro = (items.get(inner_cls) or {}).get('rim') or {}, (items.get(outer_cls) or {}).get('rim') or {}
        nest = ((self.tm.layout.get('storage') or {}).get('stack_height_mm') or {}).get(inner_cls, {}).get(outer_cls)
        if nest is None or 'inner_depth_mm' not in ri or 'height_mm' not in ro:
            return measured
        expect = float(self.tm.table_z) + float(ro['height_mm']) + float(nest) - float(ri['inner_depth_mm'])
        tol = float(self._nested_cfg_value('floor_tol_mm', 15.0))
        if abs(measured - expect) > tol:
            if hasattr(self.tm, 'get_logger'):
                self.tm.get_logger().warn(f'포갠 {inner_cls} 안쪽 바닥: 잰 값 {measured:.1f} mm 가 계산값 {expect:.1f} mm 와 '
                                          f'{measured - expect:+.0f} mm 달라 계산값으로 밂')
            return expect
        return measured

    def _push_nested_on_shelf(self, a, inventory, z_off):
        """선반 더미 맨 위 그릇이 바로 아래의 더 큰 그릇 안에 있으면(국그릇 안 밥그릇) 가운데 놓였다고 보고 같은 계산으로
        민다. 카메라로 다시 보지 않으므로 계획한 만큼 옮긴 xy 로 집는다. → 새 xy 또는 None."""
        tm = self.tm
        items = tm.layout.get('items') or {}
        if not self._nested_cfg('auto_shelf') or len(inventory) < 2:
            return None
        ri = (items.get(inventory[-1]) or {}).get('rim') or {}
        ro = (items.get(inventory[-2]) or {}).get('rim') or {}
        if not ri or not ro or float(ro.get('radius_mm', 0)) <= float(ri.get('radius_mm', 0)) \
                or 'inner_depth_mm' not in ri or not _deep_rim(items, inventory[-2]):
            return None
        self.pick_inward_mm = float(self._nested_cfg_value('grip_inward_mm', 0.0))
        xy = np.asarray(a.src_xy[:2], float)
        floor = float(tm.table_z) + float(z_off) + float(ri['height_mm']) - float(ri['inner_depth_mm'])
        t0 = time.monotonic()
        try:
            new_xy = tm.push_nested_if_needed(inventory[-1], xy, inventory[-2], xy, floor, where=f'선반 {a.src}')
        except (TaskFailed, SafetyAbort, TaskCancelled) as e:
            self._log('nested_push', a, 'nested_push', success=False, code=_error_code(e), t0=t0)
            raise
        if new_xy is not None:
            self._log('nested_push', a, 'nested_push', t0=t0)
        return new_xy

    def _free_utensil_spot(self, a):
        """정리 때 수저를 선반 칸(U1~U6)에 놓을 자리. 칸은 가상이고 사람이 수저를 아무 순서로 놓으므로
        (12-02 실물: 빈 칸 U6 자리에 이미 다른 포크가 있어 겹쳐 놓음), 수저 구역을 한 번 보고 다른 수저와
        충분히 떨어진 x 중 그 칸 x 에 가장 가까운 곳에 놓는다. 이번 정리에서 놓은 수저도 기억한다."""
        tm = self.tm
        if not self._needs_shelf_spot(a):
            return a.dst_xy
        shape = utensil_shape(tm.layout)
        zone = utensil_zone(tm.layout)
        if getattr(self, 'shelf_segments', None) is None:
            self._look_shelf_utensils()
        edge, length = float(shape['head_edge_y_mm']), float(shape.get('length_mm', 142.0))
        gap = float(shape.get('free_gap_mm', 48.0))
        want = float(a.dst_xy[0])
        planned = list(getattr(self, 'shelf_planned_spots', None) or [])
        if planned:                                     # 12-02: 비켜 놓아 만든 자리부터 쓴다
            want = min(planned, key=lambda v: abs(v - want))
            self.shelf_planned_spots.remove(want)
        holders = ((tm.layout.get('storage') or {}).get('holders') or {})
        x = free_utensil_x(zone, edge, length, want, self.shelf_segments, gap_mm=gap,
                           slot_xs=sorted({float(c['pos'][0]) for c in holders.values()}),
                           min_gap_mm=float(shape.get('free_gap_min_mm', 36.0)),
                           reserve=self._table_utensils_left(exclude=a.det))
        if x is None:
            raise TaskFailed('선반 수저 구역에 놓을 빈자리가 없어요')
        self.shelf_segments.append((np.array([x, edge]), np.array([x, edge - length])))
        if abs(x - float(a.dst_xy[0])) > 1.0:
            tm.state_note('SHELF_FREE', f'{a.item}: {a.dst} x {a.dst_xy[0]:.0f} → 빈자리 x {x:.0f}')
        return [x, float(a.dst_xy[1])]

    def _needs_shelf_spot(self, a):
        return (self.mode == 'clear' and a.dst_site == 'holder' and a.item in CONTAINABLE
                and _flag(self.tm, 'shelf_perception') and 'head_edge_y_mm' in utensil_shape(self.tm.layout)
                and utensil_zone(self.tm.layout) is not None)

    def _look_shelf_utensils(self):
        """선반 수저 구역을 보고 놓인 수저 중심선을 기억 (빈손일 때: 쥔 수저가 손목 카메라를 가리지 않게)."""
        tm = self.tm
        layout = tm.layout
        shape = utensil_shape(layout)
        zone = utensil_zone(layout)
        wp = getattr(tm, 'wp', None) or {}
        view = wp.get('shelf_detect_view', 'shelf_utensil_view_j')
        dets = tm.detect_shelf(['spoon', 'fork'], view)
        fallback = wp.get('shelf_utensil_fallback_view', 'shelf_utensil_view_j')
        if getattr(tm, 'shelf_cut', None) and fallback != view and fallback in wp:
            dets = tm.detect_shelf(['spoon', 'fork'], fallback)
        (x0, x1), (y0, y1) = zone
        dets = [d for d in dets if d.get('cls') in CONTAINABLE
                and x0 - 30 <= float(d['xyz'][0]) <= x1 + 30 and y0 - 30 <= float(d['xyz'][1]) <= y1 + 30]
        length = float(shape.get('length_mm', 142.0))
        self.shelf_segments = [utensil_segment(d, length) for d in dets]
        self.shelf_utensils = dets
        tm.get_logger().info(f'선반 수저 구역: 수저 {len(dets)}개 보임 (정리 놓을 자리 계산)')

    def _table_utensils_left(self, exclude=None):
        """식탁에 남은 수저 수 (지금 옮기는 것 제외) — 선반에 그만큼 자리가 남아야 한다."""
        # 12-02 실물: 끝내 다시 못 본 잘린 포크(로봇 받침 옆 (106, 163), 집지 않는 애매한 물체)까지 세어 선반 자리를
        # 하나 더 남기려다 '빈자리 없음' → 숟가락이 임시 칸 두 곳을 오감. 치울 수 있는 수저만 센다
        return sum(1 for d in (getattr(self, 'dets', None) or [])
                   if d is not exclude and d.get('cls') in CONTAINABLE and not d.get('uncertain'))

    def _arrange_shelf_if_needed(self, a=None):
        """12-02 사용자 요청: 정리에서 수저를 처음 선반에 놓기 전(빈손), 지금 선반 배치로는 식탁 수저가 다 안 들어가면
        넣을 자리를 먼저 정하고 그 자리 양옆 수저만 필요한 만큼 비켜 놓는다 (예전: 선반 수저를 칸 U1~U6 에 전부 맞춰
        다시 놓음 — 몇 mm 차이도 다 옮김). 밀지 않고 집어서 옮긴다. 수저끼리 위아래를 모르면 옮기지 않는다."""
        tm = self.tm
        layout = tm.layout
        shape = utensil_shape(layout)
        zone = utensil_zone(layout)
        edge, length = float(shape['head_edge_y_mm']), float(shape.get('length_mm', 142.0))
        gap = float(shape.get('free_gap_mm', 48.0))
        gap_min = float(shape.get('free_gap_min_mm', 36.0))
        need = self._table_utensils_left()
        room = pack_count(zone, edge, length, self.shelf_segments, gap_min)
        self.shelf_planned_spots = []
        if room >= need or not hasattr(tm, 'pick_utensil_line'):
            return
        dets = list(getattr(self, 'shelf_utensils', []) or [])
        if any(d.get('stack_state') not in (None, 0) or d.get('uncertain') or d.get('line') is None for d in dets):
            tm.get_logger().warn(f'선반 수저 자리 {room}개 < 식탁 수저 {need}개인데, 겹치거나 모르는 수저가 있어 옮기지 않음')
            return
        holders = (layout.get('storage', {}) or {}).get('holders') or {}
        want = float(a.dst_xy[0]) if a is not None and a.dst_xy is not None else float(np.mean(zone[0]))
        plan = plan_local_space(zone, edge, length, self.shelf_segments, want, count=need, gap_mm=gap, min_gap_mm=gap_min)
        if plan is None:
            tm.get_logger().warn(f'선반 수저 자리 {room}개 < 식탁 수저 {need}개, 옆 수저를 비켜도 자리를 못 만듦')
            return
        spots, moves = plan
        self.shelf_planned_spots = list(spots)
        tm.get_logger().info(f"선반 수저 자리 {room}개 < 식탁 수저 {need}개 → 넣을 자리 x "
                             f"{', '.join(f'{x:.0f}' for x in spots)}, 옆 수저 {len(moves)}개만 비켜 놓음")
        for i, x in moves:
            d = dets[i]
            hy = next((float(c['pos'][1]) for c in holders.values() if c.get('type') == d['cls']), -563.0)
            tm.state_note('SHELF_ARRANGE', f"{d['cls']}: x {np.mean([self.shelf_segments[i][0][0], self.shelf_segments[i][1][0]]):.0f} → {x:.0f}")
            tm.pick_utensil_line(d['cls'], d, [o for o in dets if o is not d])
            tm.place_handle_dir = None
            try:
                tm.place(d['cls'], [x, hy])
            finally:
                tm.place_handle_dir = None
            self.shelf_segments[i] = (np.array([x, edge]), np.array([x, edge - length]))
        tm.get_logger().info(f'선반 수저 비켜 놓은 뒤 자리 {pack_count(zone, edge, length, self.shelf_segments, gap_min)}개')

    def _place_after_pick(self, a, place_z_offset):
        tm = self.tm
        # 놓기
        t1 = time.monotonic()
        skill = {'stack': 'place_stack', 'holder': 'place_holder'}.get(a.dst_site, 'place')
        dst_xy = self._free_utensil_spot(a)            # 12-02: 선반 수저 구역은 실제 놓인 수저를 보고 빈자리에
        tm.place_handle_dir = self.last_handle_dir = self._seat_handle_dir(a)
        tm.place_neighbors = self._place_neighbors(a)  # 12-02: 놓을 때 그리퍼가 옆 식기에 닿지 않게 쥔 쪽을 돌림
        try:
            tm.place(a.item, list(dst_xy), z_offset=place_z_offset)
        except (TaskFailed, SafetyAbort, TaskCancelled) as e:
            released = not tm.holding                   # 놓은 뒤 물러나다 끊김 → 목적지에 있음
            self._log(skill, a, a.dst, success=released and not isinstance(e, TaskFailed),
                      code=('RELEASED_' if released else '') + _error_code(e), t0=t1)
            if released:
                self._after_place(a)
            raise
        finally:
            tm.place_handle_dir = None
            tm.place_neighbors = None
        self._log(skill, a, a.dst, t0=t1)
        self._after_place(a)

    def _place_neighbors(self, a):
        """놓을 자리 근처의 식기 외곽: 이번 작업에서 놓은 것(placed_items) + 지금 아는 식탁 검출(옮기는 물체 제외)."""
        items = self.tm.layout.get('items') or {}
        length = float(utensil_shape(self.tm.layout).get('length_mm', 142.0))
        out = []
        for d in list(getattr(self, 'placed_items', [])) + [d for d in (getattr(self, 'dets', None) or [])
                                                              if d is not a.det and 'xyz' in d]:
            cls = d.get('cls')
            if cls in CONTAINABLE:
                if d.get('line') is not None:
                    p0, p1 = utensil_segment(d, length)
                else:
                    hd = np.asarray(d.get('handle') or [0.0, -1.0], float)
                    c = np.asarray(d['xyz'][:2], float)
                    p0, p1 = c - hd * length / 2.0, c + hd * length / 2.0
                out.append({'seg': (p0, p1), 'radius': 10.0})
            else:
                r = float(((items.get(cls) or {}).get('rim') or {}).get('radius_mm', 40.0))
                out.append({'xy': list(d['xyz'][:2]), 'radius': r})
        dst = np.asarray(a.dst_xy[:2], float)
        return [n for n in out if neighbor_center_dist(n, dst) < 300.0]

    def _seat_handle_dir(self, a):
        """12-02 실물: 자리 3(맞은편)에 수저를 손잡이 −y 로 놓아 머리가 +y, 숟가락·포크가 같은 x 줄에 겹침.
        자리 수저는 손잡이가 사람 쪽(자리 좌표계 −u)을 보게 놓는다 (seat_layout 의 수저 오프셋도 이 좌표계)."""
        if a.item not in CONTAINABLE or not str(a.dst).startswith('seat'):
            return None
        try:
            k = int(str(a.dst).split(':')[0][4:])
        except ValueError:
            return None
        seat = (getattr(self, 'seats', None) or {}).get(k)
        if seat is None:
            return None
        from assist_arm.execution.table_planner import seat_frame
        _, u, _ = seat_frame(seat['xy'], self.tm.layout)
        return [-float(u[0]), -float(u[1])]

    def _nudge(self, a):
        """3g: 식기를 a.nudge_vec 방향으로 a.nudge_mm 밀어 테두리 파지 틈을 만든다. 들지 않으므로 재고는 그대로."""
        tm = self.tm
        tm.state_note(self.mode.upper(), f'{a.item}: 밀기 {a.nudge_mm:.0f} mm')
        xyz = np.array(a.det['xyz'], float)
        t0 = time.monotonic()
        try:
            tm.nudge(a.item, xyz, a.nudge_vec, a.nudge_mm)
        except (TaskFailed, SafetyAbort, TaskCancelled) as e:
            self._log('nudge', a, 'nudge', success=False, code=_error_code(e), t0=t0)
            raise
        self._log('nudge', a, 'nudge', t0=t0)
        self.history.picked.append((a.item, list(xyz[:2])))      # 원래 자리에서 사라진 것을 '없어짐'으로 보지 않게
        if a.det.get('id') is not None:
            tm.dry_relocations[a.det['id']] = [*a.dst_xy, a.det['xyz'][2]]

    def _after_pick(self, a, xyz):
        """물체가 출발지를 떠났을 때의 기록 (재고·가짜 검출)"""
        tm = self.tm
        self.history.picked.append((a.item, list(xyz[:2])))
        if a.det is not None and a.det.get('id') is not None:
            tm.dry_removed.add(a.det['id'])             # dry_run 가짜 검출에서 치운 것 빼기
        if a.det is None:
            tm.db.inventory_pop(a.src)

    def _after_place(self, a):
        """물체를 목적지에 놓았을 때의 기록 (재고·세팅 이력·가짜 검출)"""
        tm = self.tm
        if a.dst_site in ('stack', 'holder', 'temp'):
            tm.db.inventory_push(a.dst, a.item)
        elif a.det is None and a.kind == 'move':        # 최종 세팅만 완료로 기록
            prefix = a.dst.split(':')[0]
            seat = int(prefix[4:]) if prefix.startswith('seat') else prefix      # 'center' = 가운데 공용 식기
            self.history.placed.add((seat, a.item))
            self.placed_items = getattr(self, 'placed_items', []) + [{
                'cls': a.item, 'xyz': [*a.dst_xy, 0.0], 'handle': getattr(self, 'last_handle_dir', None)}]
            det_id = f'placed:{self.ep}:{len(tm.dry_placed)}'
            tm.dry_placed[det_id] = {'id': det_id, 'cls': a.item, 'xyz': [*a.dst_xy, 0.0], 'fill': 0.0}
        elif a.det is not None and a.det.get('id') is not None:  # 가짜 검출의 이동 위치
            det_id = a.det['id']
            tm.dry_relocations[det_id] = [*a.dst_xy, a.det['xyz'][2]]
            tm.dry_removed.discard(det_id)

    # ------------------------------------------------------------------ 반복
    def run(self, seats, target_xy=None, radius=120.0, max_actions=None, max_steps=30):
        tm, planner = self.tm, self.tm.planner
        self.seats = seats                             # 12-02: 자리에 수저를 놓을 때 손잡이 방향(사람 쪽)
        self.placed_items = []                         # 12-02: 이번에 식탁에 놓은 식기 (놓을 때 그리퍼 간섭 검사)
        recheck = 0
        set_dets = None                                # 세팅: 시작할 때 한 번 본 식탁 (이미 놓인 것·막힌 자리)
        point_origin = None
        shelf_synced = False
        for _ in range(max_steps):
            tm.check()
            if tm.holding:                             # 6.4 들고 있으면 복구 먼저
                tm.recover_holding()
            # 12-02: 정리도, 이번 실행에서 선반을 아직 본 적이 없으면(예: 켜자마자 clear) 먼저 선반을 보고 DB 재고를 맞춘다.
            #   (실물: 시작 재고를 U1~U6 가득으로 넣은 채 정리 → DB 상 수저 칸이 다 차서 숟가락을 임시 칸으로 보냄)
            # 12-03 실물: 같은 실행에서 두 번째 정리는 선반을 안 봐 DB 상 더미 B 가 가득(사람이 그새 손으로 다시 차림)
            #   → 밥그릇을 임시 칸으로 보냄. 정리도 세팅처럼 명령마다 처음에 선반을 본다
            sync_now = (self.mode == 'set_table' and (not shelf_synced or self.shelf_dirty)) or \
                (self.mode == 'clear' and not shelf_synced)
            if sync_now and _flag(tm, 'shelf_perception'):
                reason = self._sync_shelf(stack_check=not shelf_synced)
                shelf_synced, self.shelf_dirty = True, False
                if reason:
                    return self._finish(BLOCKED, reason)
                tm.shelf_db_synced = True
            dets = None
            if self.mode == 'clear' or set_dets is None:
                getattr(tm, 'observe_detect', tm.observe_table)()
                try:
                    dets = tm.detect_all(planner.clear_classes)
                except TaskFailed:
                    dets = None
                if dets and _flag(tm, 'perception_v2') and needs_reobserve(dets) and hasattr(tm, 'observe_table_alt'):
                    tm.observe_table_alt()             # 애매·위아래 모름이 있으면 다른 자세에서 한 번 더 본다
                    try:
                        dets = merge_reobserve(dets, tm.detect_all_alt(planner.clear_classes))
                    except TaskFailed:
                        pass
                if self.mode == 'set_table':
                    set_dets = dets
            else:
                dets = set_dets
            clear_context = None
            if self.mode == 'clear' and dets is not None and target_xy is not None:
                clear_context = dets
                target, dets = _point_group(planner, dets, np.asarray(target_xy[:2]), radius, point_origin)
                if point_origin is None:
                    if target is None:
                        return self._finish(BLOCKED, 'point:no_object', '가리킨 곳 근처에 그릇이 없어요')
                    point_origin = target
                    if len(dets) > 1:
                        max_actions = len(dets)
            inventory = tm.db.inventory(with_confirmed_empty=planner.fixed_utensil_slots)
            planner.allow_unmeasured_stack = bool(getattr(tm, 'unmeasured_stack_grasp_allowed', False))
            planner.nest_by_size = True                # 12-02: 다른 종류 그릇 포갬은 작은 쪽이 위 (실물 검출 z 로는 못 가림)
            planner.clear_pick_reach_only = True       # 12-03: 정리 도달 검사는 실제 집는 점만
            if self.mode == 'clear' and dets:
                dets = self._drop_temp_stored(dets, inventory)
            self.dets = dets
            # 12-03 실물: 끝내 다시 못 본 잘린 포크(애매, 집지 않음 — 3D 축 없음)까지 세어 '수저 3D 축이 다 있지 않음'
            # → 그릇 안 수저 잡기를 막음. 집을 수 있는(애매하지 않은) 수저만 본다
            utensil_lines = bool(dets) and all(d.get('line') is not None for d in dets
                                               if d['cls'] in CONTAINABLE and not d.get('unresolved'))
            res = planner.next_action(dets, inventory, seats=seats,
                                      holding=tm.holding, mode=self.mode, history=self.history,
                                      use_policy=not (self.mode == 'clear' and target_xy is not None),
                                      allow_contained=getattr(tm, 'contained_grasp_allowed', False) or utensil_lines,
                                      clear_context=clear_context)
            # RL 팀 원래 처리 그대로: 다시 보기(PERCEPTION_FAIL) 때도 새 검출로 prev_dets 를 바꿔서, 다음 판단에서 같은 물체를
            #   또 '사라짐' 으로 보지 않고 진행한다. 예외는 하나 — 검출이 통째로 빈 경우(카메라 영상 끊김)만 덮지 않음
            #   (12-03: 빈 결과로 덮어 '다 치웠어요' 가 났던 것). 12-03 저녁: 모든 다시 보기에서 안 덮게 했더니
            #   잘린 숟가락이 매번 vanished → 2번 다시 보고 PERCEPTION_FAIL 로 정리가 멈춤 → 이렇게 좁힘
            if dets is not None and self.mode == 'clear' and (dets or res.status != PERCEPTION_FAIL):
                self.history.prev_dets = [dict(d) for d in dets]
            if res.status == ACT:
                recheck = 0
                try:
                    self.execute(res.action)
                    self.n_ok += 1
                    self.n_fail = 0
                    if self.mode == 'set_table' and res.action.det is not None:
                        set_dets = None                # 자리 장애물을 치웠으면 식탁을 다시 본다 (3g)
                except TaskFailed as e:
                    self.n_fail += 1
                    if hasattr(tm, 'get_logger'):       # 12-02: 실패 이유를 남긴다 (예전엔 '잘 안 됐어요' 만)
                        tm.get_logger().warn(f'동작 실패 ({res.action.item}: {res.action.src} → {res.action.dst}): {e}')
                    tm.say('잘 안 됐어요. 다시 볼게요')
                    if self.n_fail >= self.max_fail:
                        return self._finish(BLOCKED, f'too_many_failures:{e}', '여러 번 실패해서 멈출게요')
                if max_actions is not None and self.n_ok >= max_actions:
                    return self._finish(DONE, '', '치웠어요' if self.mode == 'clear' else '놓았어요')
                continue
            if res.status == PERCEPTION_FAIL and recheck < 2:
                recheck += 1
                if hasattr(tm, 'get_logger'):
                    tm.get_logger().info(f'다시 보기 ({recheck}/2): {res.reason}')
                if not dets:
                    time.sleep(1.0)                    # 영상이 끊겼으면(빈 검출) 잠깐 기다렸다가
                tm.at_observe = False                 # 다시 관찰 (6.7)
                continue
            if res.status == BLOCKED and self.shelf_blocked and 'out_of_stock' in res.reason:
                return self._finish(res.status, res.reason, '선반 수저가 겹쳐 있어요. 겹친 수저를 떼어 주세요')
            if res.status == DONE and self.mode == 'clear' and target_xy is None:
                try:
                    moved = self._temp_to_storage(inventory)
                except TaskFailed as e:
                    if hasattr(tm, 'get_logger'):
                        tm.get_logger().warn(f'임시 칸 식기를 보관 자리로 못 옮김: {e}')
                    moved = False
                if moved:
                    continue
            return self._finish(res.status, res.reason)
        return self._finish(BLOCKED, 'max_steps', '너무 오래 걸려서 멈출게요')

    def _temp_slot_items(self, inventory):
        """DB 상 식기가 든 임시 칸 → [(이름, 종류, xy)]."""
        out = []
        for name, cfg in ((self.tm.layout.get('storage') or {}).get('temp_slots') or {}).items():
            inv = list(inventory.get(name, []) or [])
            if inv:
                out.append((name, inv[-1], [float(v) for v in cfg['pos'][:2]]))
        return out

    def _drop_temp_stored(self, dets, inventory):
        """12-03 실물: 정리 중 임시 칸(temp_2)에 둔 밥그릇을 다음 단계에서 '식탁 자리 2 밥그릇'으로 보고 temp_1 로,
        또 그것을 자리 1 밥그릇으로 보고 자리가 없어 멈춤. DB 에 그 임시 칸 재고로 있는 식기가 그 자리에서 보이면
        식탁 물체가 아니라 보관 재고로 보고 계획에서 뺀다 (보관 더미에 자리가 나면 _temp_to_storage 가 옮김)."""
        items = (self.tm.layout.get('items') or {})
        out, used = list(dets), set()
        for name, item, xy in self._temp_slot_items(inventory):
            r = float(((items.get(item) or {}).get('rim') or {}).get('radius_mm', 40.0)) + 30.0
            near = [(float(np.hypot(*(np.asarray(d['xyz'][:2], float) - xy))), i) for i, d in enumerate(out)
                    if i not in used and 'xyz' in d and (d['cls'] == item or (d['cls'] in CONTAINERS and item in CONTAINERS))]
            near = [t for t in near if t[0] < r]
            if near:
                used.add(min(near)[1])
                if name not in getattr(self, '_temp_noted', set()) and hasattr(self.tm, 'get_logger'):
                    self.tm.get_logger().info(f'{name} 의 {item} 은 임시 칸 재고 → 식탁 물체에서 뺌')
                    self.__dict__.setdefault('_temp_noted', set()).add(name)
        return [d for i, d in enumerate(out) if i not in used]

    def _temp_to_storage(self, inventory):
        """식탁을 다 치운 뒤 임시 칸 식기를 자리가 난 보관 더미·수저 칸으로 옮긴다 (임시 칸끼리는 안 옮김).
        → 하나 옮겼으면 True."""
        planner = self.tm.planner
        for name, item, xy in self._temp_slot_items(inventory):
            dsts = [d for d in planner.destinations(item, inventory, exclude=name) if d[1] != 'temp']
            if not dsts:
                continue
            dst = dsts[0]
            a = Action(item=item, src=name, src_xy=list(xy), dst=dst[0], dst_xy=list(dst[2]), dst_site=dst[1],
                       dst_count=dst[3], dst_top_type=dst[4])
            if hasattr(self.tm, 'get_logger'):
                self.tm.get_logger().info(f'임시 칸 {name} 의 {item} → {dst[0]} (자리가 남)')
            self.execute(a)
            self.n_ok += 1
            return True
        return False

    def _sync_shelf(self, stack_check):
        """세팅 전 선반 확인. 수저: 선반 관찰 자세(waypoints.shelf_detect_view, 기본 교시 shelf_top)에서 3D 축으로 보고
        종류별 가상 칸(U1~U6)에 배정해 DB 재고를 맞춘다. 화면 끝에 걸린 수저가 있으면 예전 수저 자세로 한 번 더.
        그릇 더미(12-02): 더미마다 바로 위에서 내려다보고 맨 위 종류·국그릇 안 밥그릇·높이로 구성을 정해 DB 를 맞춘다.
        반환: '' 또는 BLOCKED 사유."""
        tm = self.tm
        layout = tm.layout
        storage = layout.get('storage', {}) or {}
        holders = storage.get('holders') or {}
        wp = getattr(tm, 'wp', None) or {}
        view = wp.get('shelf_detect_view', 'shelf_utensil_view_j')
        dets = tm.detect_shelf(['spoon', 'fork'], view)
        fallback = wp.get('shelf_utensil_fallback_view', 'shelf_utensil_view_j')
        if getattr(tm, 'shelf_cut', None) and fallback != view and fallback in wp:
            tm.get_logger().info(f'{view}: 수저 {len(tm.shelf_cut)}개가 화면 끝에 걸림 → {fallback} 에서 다시 봄')
            dets = tm.detect_shelf(['spoon', 'fork'], fallback)
        inventory, poses, blocked, reason = assign_shelf_utensils(dets, holders, utensil_zone(layout))
        if reason == 'shelf_utensil_overflow':
            return reason
        for name, items in inventory.items():
            tm.db.inventory_set(name, items)
        tm.shelf_poses = poses
        tm.shelf_dets = dets                       # 아래 깔린 수저 높이 (수저 잡기 바닥)
        if self.mode == 'clear':                   # 정리 빈자리 계산에 그대로 쓴다 (선반을 다시 보러 가지 않게)
            zone = utensil_zone(layout)
            length = float(utensil_shape(layout).get('length_mm', 142.0))
            if zone is not None:
                (x0, x1), (y0, y1) = zone
                self.shelf_utensils = [d for d in dets if d.get('cls') in CONTAINABLE
                                       and x0 - 30 <= float(d['xyz'][0]) <= x1 + 30
                                       and y0 - 30 <= float(d['xyz'][1]) <= y1 + 30]
                self.shelf_segments = [utensil_segment(d, length) for d in self.shelf_utensils]
                self.shelf_arranged = False
        self.shelf_blocked = blocked
        if stack_check and _flag(tm, 'shelf_stack_check'):
            if hasattr(tm, 'look_down_at') and not tm.use_fake_detections():
                return self._sense_stacks()
            classes = ['rice_bowl', 'soup_bowl', 'plate', 'bowl']
            seen = tm.detect_shelf(classes, view)
            stacks = storage.get('stacks') or {}
            z_mm = float(next(iter(stacks.values()), {}).get('z_mm', 0.0)) if stacks else 0.0
            surface = float(layout.get('table_z_mm', 0.0)) + z_mm
            problems = check_shelf_stacks(seen, stacks, tm.db.inventory(), layout.get('items', {}),
                                          storage.get('stack_height_mm', {}), surface)
            if problems:
                return 'shelf_stack_mismatch:' + ';'.join(problems)
        return ''

    def _sense_stacks(self):
        """12-02: 그릇 더미마다 바로 위(선반 + shelf_stack_camera_above_mm)에서 보고 구성을 정해 DB 재고로 쓴다.
        못 정하면 BLOCKED (사람이 확인). DB 와 다르면 인식 결과를 따른다 (선반은 사람이 미리 채우므로)."""
        tm = self.tm
        layout = tm.layout
        storage = layout.get('storage', {}) or {}
        stacks = storage.get('stacks') or {}
        items = layout.get('items', {})
        above = float((getattr(tm, 'wp', None) or {}).get('shelf_stack_camera_above_mm', 480.0))
        classes = ['rice_bowl', 'soup_bowl', 'plate', 'bowl']
        problems = []
        for name, cfg in sorted(stacks.items()):
            surface = float(tm.table_z) + float(cfg.get('z_mm', 0.0))
            radius = float(((items.get(cfg.get('type')) or {}).get('rim') or {}).get('radius_mm', 60.0))
            try:
                seen = tm.look_down_at(cfg['pos'][:2], above, classes, name=f'shelf_{name}')
            except TaskFailed as e:
                problems.append(f'{name}:view_failed')
                tm.get_logger().warn(f'선반 {name} 위로 못 감: {e}')
                continue
            before = tm.db.inventory(name)
            stack, desc = infer_stack(seen, cfg, items, storage.get('stack_height_mm', {}), surface,
                                      storage.get('stack_on', {}), radius_mm=max(radius, 60.0), prior=before)
            tm.get_logger().info(f'선반 {name}: {desc} (DB {before})')
            if stack is None:
                problems.append(f'{name}:unknown')
                continue
            if stack != list(before):
                tm.state_note('SHELF_SYNC', f'{name}: DB {before} → 인식 {stack}')
                tm.db.inventory_set(name, stack)
        return 'shelf_stack_unknown:' + ';'.join(problems) if problems else ''

    def _finish(self, status, reason='', text=None):
        if text is None:
            text = {DONE: '다 치웠어요' if self.mode == 'clear' else '세팅 다 했어요',
                    PERCEPTION_FAIL: '그릇이 잘 안 보여요. 확인해 주세요'}.get(status) or \
                _blocked_text(reason, self.mode)
        self.tm.say(text)
        self.tm.state_note(f'PLAN_{status}', reason)
        self.tm.db.finish_episode(self.ep, status, reason=reason, n_actions=self.n_ok)
        return status


def run_plan(tm, mode, seats=None, target_xy=None, max_actions=None):
    """정리(mode='clear') 또는 세팅(mode='set_table') 한 번. 반환: DONE / BLOCKED / PERCEPTION_FAIL"""
    use_policy = tm.planner.policy is not None and not (mode == 'clear' and target_xy is not None)
    planner_kind = getattr(tm.planner.policy, 'planner_kind', 'rl') if use_policy else 'rule'
    seats = seats if seats is not None else load_seats(tm)
    if mode == 'set_table' and hasattr(tm.planner, 'fit_seat') and tm.layout.get('table_rect_mm'):
        for seat in seats.values():                    # 콕 찍은 자리 → 식기가 식탁 안·팔 닿는 곳이 되도록 안쪽으로
            seat['xy'] = tm.planner.fit_seat(seat['xy'])
    ep = tm.db.start_episode(mode, planner_kind, people=len(seats) or None)
    ex = Executor(tm, mode, ep)
    try:
        return ex.run(seats, target_xy=target_xy, radius=float(tm.g('poke_radius_mm')), max_actions=max_actions)
    except (SafetyAbort, TaskCancelled) as e:
        tm.db.finish_episode(ep, 'ABORTED', reason=type(e).__name__, n_actions=ex.n_ok)
        raise
    except TaskFailed as e:
        tm.db.finish_episode(ep, BLOCKED, reason=str(e), n_actions=ex.n_ok)
        raise
