"""table_planner: 세팅·정리에서 '다음에 무엇을 어디로 옮길지' 정하는 결정 모듈 (v2.2, docs/ARCHITECTURE_v2.2.md 3.5·6.7).

ROS 에 의존하지 않는 순수 파이썬이라 로봇·카메라 없이 단위 시험과 RL 학습 환경에서 그대로 쓴다.
task_manager(skills.py) 가 관찰 → next_action() → 실행 → 다시 관찰을 반복한다.

결정 방식
  - 기본은 규칙 기반 (rule): 지금 코드처럼 '로봇에 가까운 것부터', 목적지는 종류별 보관 자리
  - RL 정책은 policy(obs, candidates) → 후보 번호 를 넘기면 같은 자리에서 바뀐다 (후보 = 가능한 행동만, 마스킹 효과)

반환 PlanResult(status, action, reason)
  ACT              action 하나 실행
  DONE             대상이 하나도 없고, 사라진 물체는 모두 집기 성공 기록이 있음
  BLOCKED          대상은 남았지만 가능한 행동이 없음 (작업 범위 밖, 보관 자리 가득, 재고 없음 …)
  PERCEPTION_FAIL  검출 실패, 또는 집은 기록 없이 사라진 물체가 있음 (task_manager 가 재관측 후 다시 부름)

좌표 단위: mm (두산 베이스 좌표, docs 1.1)
"""
from collections import Counter
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

ACT, DONE, BLOCKED, PERCEPTION_FAIL = 'ACT', 'DONE', 'BLOCKED', 'PERCEPTION_FAIL'
NEST_SIZE_GAP_MM = 10.0   # 12-02 포갬 위아래를 크기로 정할 때 두 그릇 반경 최소 차 (밥 55 · 국 69.5)
NEST_CENTER_TOL_MM = 5.0  # 12-02 작은 그릇이 큰 그릇 테두리 안에 다 들어갔다고 볼 중심 거리 여유 (반경 차 + 이만큼)
EMPTY, EATING, SEAT_DONE = 'EMPTY', 'EATING', 'DONE'

BOWL_TYPES = ('rice_bowl', 'soup_bowl')
UNKNOWN_BOWL = 'bowl'          # YOLO 가 종류를 모를 때의 클래스 (위치로 판정, 안 되면 임시 자리)
CONTAINERS = (*BOWL_TYPES, UNKNOWN_BOWL, 'plate')
CONTAINABLE = ('spoon', 'fork')
CONTAIN_RADIUS = {kind: (90.0 if kind == 'plate' else 55.0) for kind in CONTAINERS}
CONTAINED_GRASP = {kind: (20.0 if kind == 'plate' else 45.0) for kind in CONTAINERS}
CONTAINED_UNCALIBRATED = 'contained_utensil:uncalibrated'
CONTAINED_NOTICE = '그릇 안 수저를 먼저 빼 주세요'
STACK_UNMEASURED_NOTICE = '포개진 그릇의 위 그릇을 먼저 내려 주세요'   # 포갬 높이 미측정 조합 (실물)


@dataclass
class Action:
    item: str                  # 판정된 종류 (rice_bowl, soup_bowl, plate, spoon, fork, cup …)
    src: str                   # 'seat1' / 'table' / 보관 자리 이름 (stack_B, holder_spoon …)
    src_xy: list               # 집을 위치 [x, y] (mm)
    dst: str                   # 보관 자리 이름 또는 'seat1:rice_bowl' 같은 세팅 자리
    dst_xy: list               # 놓을 위치 [x, y] (mm)
    dst_site: str              # 'stack' | 'holder' | 'temp' | 'table'
    dst_count: int = 0         # 놓기 전 목적지에 있는 개수 (포개기 높이 계산용)
    dst_top_type: str = ''     # 놓기 전 목적지 맨 위 종류 ('' = 비어 있음)
    det: Optional[dict] = None  # 정리 때 원래 검출 결과
    kind: str = 'move'          # move = 목적지로 이동, relocate = 필요한 식기를 꺼내기 위한 임시 이동
    source_depth: int = 0     # relocate가 드러내려는 식기 위의 개수. 집는 식기는 항상 맨 위.
    contained_in: str = ''
    contained_count: int = 0
    pick_z_offset: float = 0.0
    # 3g: 밀기(kind='nudge')·포갬 위 식기·자리 장애물 치우기(kind='clear_obstacle')
    nudge_vec: tuple = ()
    nudge_mm: float = 0.0
    gap_before: float = 0.0
    gap_after: float = 0.0
    was_top: bool = False
    stack_lift_unmeasured: bool = False   # 식탁 위 포갬의 위 식기인데 포갬 높이를 실측하지 않은 조합


@dataclass
class PlanResult:
    status: str
    action: Optional[Action] = None
    reason: str = ''


@dataclass
class History:
    """한 작업(episode) 동안의 기록. task_manager 가 동작마다 갱신한다."""
    picked: list = field(default_factory=list)      # 집기에 성공한 위치 [(종류, [x, y])]
    placed: set = field(default_factory=set)        # 세팅에서 놓은 (자리 번호, 종류)
    prev_dets: list = field(default_factory=list)   # 직전 관찰의 검출 결과


def _slot_name(k):
    """자리 키 → 목적지 이름 앞부분: 1 → 'seat1', 'center' → 'center'"""
    return k if isinstance(k, str) else f'seat{k}'


def seat_frame(seat_xy, layout=None):
    """자리 좌표계: u = 자리에서 식탁 안쪽(사람이 바라보는 방향), v = u 를 왼쪽으로 90°.
    layout.table_rect_mm 가 있으면 자리에서 가장 가까운 식탁 가장자리(로봇 쪽 x 최소 변 제외)의 안쪽 법선
    (11-30: 맞은편 +x 끝 → −x, +y 쪽 → −y, −y 쪽 → +y). 없으면 예전 규칙(자리 → 로봇 베이스 방향)."""
    s = np.array(seat_xy, float)
    rect = (layout or {}).get('table_rect_mm')
    if rect:
        (x0, x1), (y0, y1) = rect['x'], rect['y']
        edges = [(abs(x1 - s[0]), np.array([-1.0, 0.0])), (abs(s[1] - y0), np.array([0.0, 1.0])),
                 (abs(y1 - s[1]), np.array([0.0, -1.0]))]
        u = min(edges, key=lambda e: e[0])[1]
    else:
        u = -s / (np.linalg.norm(s) + 1e-6)
    return s, u, np.array([-u[1], u[0]])


def seat_slots(layout, seat_xy, rack_only=True):
    """자리 템플릿 → [(종류, [x, y])]. 기본은 보관 재고로 세팅하는 항목만."""
    s, u, v = seat_frame(seat_xy, layout)
    out = []
    for it in layout.get('seat_layout', []):
        if rack_only and it.get('from', 'rack') != 'rack':
            continue
        off = it.get('offset', [0.0, 0.0])
        out.append((it.get('rack', it['item']), list(s + off[0] * u + off[1] * v)))
    return out


def temp_slot_gap(layout, item, xy, slot, jitter_mm=0.0):
    """Signed XY gap from a temp circle to an item's tabletop footprint."""
    delta = np.abs(np.asarray(xy, float) - np.asarray(slot['pos'][:2], float))
    radius = float(slot['diameter_mm']) / 2.0
    if item in ('spoon', 'fork', 'chopsticks'):
        # Placement yaw 0 has the utensil along base Y. Use the full head width for its footprint.
        delta = np.maximum(delta - [17.5 + jitter_mm, 70.0 + jitter_mm], 0.0)
        return float(np.linalg.norm(delta)) - radius
    item_radius = layout.get('items', {}).get(item, {}).get('rim', {}).get('radius_mm', 50.0)
    delta = np.maximum(delta - jitter_mm, 0.0)
    return float(np.linalg.norm(delta)) - radius - float(item_radius)


def _xy(det):
    return np.array(det['xyz'][:2], float)


def _destination_rank(item, site, top, stack_type):
    if site == 'temp':
        return 2
    if site == 'stack' and not top and stack_type != item:
        return 3
    return int(bool(top) and top != item)


class TablePlanner:
    def __init__(self, layout, workspace=None, policy: Optional[Callable] = None):
        """layout: table_layout.yaml 내용, workspace: waypoints.yaml 의 workspace {min, max} (mm)"""
        self.layout = layout
        self.storage = layout.get('storage', {})
        self.radius = float(layout.get('type_match_radius_mm', 60.0))
        self.seat_check_radius = float(layout.get('seat_check_radius_mm', 80.0))   # 세팅 자리 점유 판정
        default_classes = list(BOWL_TYPES) + [UNKNOWN_BOWL, 'plate', 'spoon', 'fork']
        self.clear_classes = list(layout.get('clear_classes', default_classes))
        self.workspace = workspace
        self.reach_model = layout.get('reach_model')
        self.nudge_cfg = dict(layout.get('nudge') or {})
        self.allow_nudge = bool(self.nudge_cfg.get('enabled', False))
        self.policy = policy
        self.vanish_mm = 50.0
        self.contain_radius = CONTAIN_RADIUS | layout.get('contain_radius_mm', {})
        self.contained_grasp = CONTAINED_GRASP | layout.get('contained_grasp_z_mm', {})
        self.fixed_utensil_slots = {name: cfg['type'] for name, cfg in self._places('holders').items()
                                    if 'handle_toward' in cfg}
        self.table_keepout_margin = float(layout.get('table_keepout_margin_mm', 20.0))
        self.table_keepouts = tuple(cfg for cfg in self._places('temp_slots').values()
                                    if cfg.get('z_mm', 0.0) == 0 and 'diameter_mm' in cfg)

    def intersects_table_keepout(self, item, xy, jitter_mm=0.0):
        return any(temp_slot_gap(self.layout, item, xy, cfg, jitter_mm) < self.table_keepout_margin
                   for cfg in self.table_keepouts)

    def utensil_slots_unconfirmed(self, items, storage):
        return any(kind in items and storage.get(name) not in ([], [kind])
                   for name, kind in self.fixed_utensil_slots.items())

    def footprint_radius(self, cls):
        """식탁 위 외곽 반경(mm). 테두리 식기는 실측 rim 반경, 수저는 길이 140의 절반, 그 밖은 기본값."""
        cfg = self._item_cfg(cls)
        if cfg.get('rim'):
            return float(cfg['rim']['radius_mm'])
        if cls in ('spoon', 'fork', 'chopsticks'):
            return 70.0
        return float(cfg.get('footprint_radius_mm', 50.0))

    def dish_stacks(self, dets):
        """식탁 위에서 포개진 식기 쌍. 반환: (아래 식기 id 집합, 위·아래를 모르는 식기 id 집합).
        판정: 작은 식기 중심이 큰 식기 안쪽(큰 반경 − 작은 반경/2)에 있으면 포갬으로 본다.
        접시+그릇 → 그릇이 위. 그릇+그릇 → 검출 높이(z)가 stack_top_dz_mm 이상 높은 쪽이 위, 아니면 모름."""
        dishes = [d for d in dets if d['cls'] in CONTAINERS]
        dz_min = float(self.layout.get('stack_top_dz_mm', 5.0))
        under, unknown = set(), set()
        self._stack_tops = set()
        self._stack_below = {}                       # 위 식기 id → 바로 아래 식기 (집기 높이 계산용)
        # allow_unmeasured_stack: 실행기가 실물에서 False 로 둔다. 시뮬레이터·학습은 기본 True 로 후보가 바뀌지 않는다.
        for i, a in enumerate(dishes):
            for b in dishes[i + 1:]:
                ra, rb = self.footprint_radius(a['cls']), self.footprint_radius(b['cls'])
                dist = float(np.linalg.norm(_xy(a) - _xy(b)))
                if dist + 0.5 * min(ra, rb) >= max(ra, rb):
                    continue
                if (a['cls'] == 'plate') != (b['cls'] == 'plate'):
                    under.add(id(a if a['cls'] == 'plate' else b))
                    self._stack_tops.add(id(b if a['cls'] == 'plate' else a))
                    self._stack_below[id(b if a['cls'] == 'plate' else a)] = a if a['cls'] == 'plate' else b
                    continue
                za, zb = float(a['xyz'][2]), float(b['xyz'][2])
                inside = dist <= abs(ra - rb) + NEST_CENTER_TOL_MM   # 작은 그릇이 큰 그릇 테두리 안에 다 들어감
                if (abs(za - zb) < dz_min or inside) and getattr(self, 'nest_by_size', False) and a['cls'] != b['cls'] \
                        and abs(ra - rb) >= NEST_SIZE_GAP_MM and 'bowl' not in (a['cls'], b['cls']):
                    # 12-02 실물 (2): 밥그릇이 든 국그릇은 바닥이 가려 인식 z 가 고리(안벽) 깊이라 밥그릇보다 31 mm 높게
                    # 나와 '밥그릇 위 국그릇'으로 보고 국그릇을 49 mm 위(허공)에서 집었다. 작은 그릇이 큰 그릇 테두리 안에
                    # 다 들어가 있는데 둘 다 보이면 큰 그릇이 위일 수 없다 (큰 그릇이 위면 작은 그릇은 가려 안 보임)
                    # → 높이와 상관없이 작은 쪽이 위. 중심이 그보다 멀면 높이 차가 작을 때만 이 규칙
                    # 12-02 실물: 국그릇 안 밥그릇은 검출 높이가 둘 다 안쪽 바닥 근처라 z 차가 5 mm 미만 → '위아래 모름'
                    # 으로 막혔다. 높이로 못 가릴 때, 둘 다 보이면서 작은 그릇이 큰 그릇 안에 있으면 작은 쪽이 안에 담긴
                    # 위다 (큰 그릇이 위면 작은 그릇은 가려 거의 안 보이고, 높이 차도 큼). 높이 차가 뚜렷하면 예전처럼
                    # 높이를 따른다 (밥그릇 위 국그릇 49 mm). 실행기만 켠다 (시뮬레이터·학습은 예전 규칙 그대로)
                    top, bot = (a, b) if ra < rb else (b, a)
                    under.add(id(bot))
                    self._stack_tops.add(id(top))
                    self._stack_below[id(top)] = bot
                    continue
                if abs(za - zb) >= dz_min:
                    under.add(id(a if za < zb else b))
                    self._stack_tops.add(id(b if za < zb else a))
                    self._stack_below[id(b if za < zb else a)] = a if za < zb else b
                else:
                    unknown.update((id(a), id(b)))
        # 인식 v2: 인식이 위아래(stack_state)를 알려 주면 그것을 쓴다. 키가 없으면(시뮬레이터·기존 인식) 위 기하 판정 그대로
        for a in dishes:
            state = a.get('stack_state')
            if state == 2:
                under.add(id(a))
                unknown.discard(id(a))
            elif state == 3:
                unknown.add(id(a))
            elif state == 1:
                unknown.discard(id(a))
                self._stack_tops.add(id(a))
                ra = self.footprint_radius(a['cls'])
                below = [b for b in dishes if b is not a and b.get('stack_state') in (2, None)
                         and float(np.linalg.norm(_xy(a) - _xy(b))) + 0.5 * min(ra, self.footprint_radius(b['cls']))
                         < max(ra, self.footprint_radius(b['cls']))]
                if below:
                    b = min(below, key=lambda o: float(np.linalg.norm(_xy(a) - _xy(o))))
                    self._stack_below[id(a)] = b
                    under.add(id(b))
                    unknown.discard(id(b))
        return under, unknown

    def stack_lift(self, top, below):
        """식탁 위 포갬에서 위 식기가 혼자 놓였을 때보다 얼마나 높은지(mm). 실측 없는 조합이면 None.
        stack_height_mm(아래 테두리 → 위 테두리)와 각 식기 테두리 높이로 계산한다 (executor.stack_top_offset 과 같은 식)."""
        heights = self.storage.get('stack_height_mm', {}) or {}
        items = self.layout.get('items', {})
        try:
            rise = float(heights[top][below])
            return float(items[below]['rim']['height_mm']) + rise - float(items[top]['rim']['height_mm'])
        except (KeyError, TypeError):
            return None

    def stack_place_rise(self, entry, item, storage, unknown_mm=60.0):
        """보관 더미에 놓을 때 놓는 높이가 식탁에 혼자 놓을 때보다 얼마나 높은지 (mm): 더미 자리 높이(z_mm) +
        지금 더미 위에 포갠 높이 (executor.stack_top_offset 과 같은 식). 12-02: 예전엔 더미면 무조건 60 mm 로 봐서
        식탁 접시 → 접시 더미 C (실제 +0, 실물로 놓임) 를 '못 닿음'으로 거름. 모르는 조합이면 unknown_mm."""
        name, site = entry[0], entry[1]
        if site != 'stack':
            return 0.0
        cfg = self.location(name) or {}
        inv = list(storage.get(name, []))
        stack = inv + [item]
        if len(stack) == 1:
            return float(cfg.get('z_mm', 0.0))
        heights = self.storage.get('stack_height_mm', {}) or {}
        items = self.layout.get('items', {})
        try:
            rise = sum(float(heights[above][below]) for below, above in zip(stack, stack[1:]))
            top = float(items[stack[0]]['rim']['height_mm']) + rise - float(items[item]['rim']['height_mm'])
        except (KeyError, TypeError):
            return unknown_mm
        return float(cfg.get('z_mm', 0.0)) + top

    def _table_stack_lift(self, dish, seats):
        """dish 가 식탁 위 포갬의 위 식기면 (높이, 미측정 여부). 아니면 (0, False)."""
        below = getattr(self, '_stack_below', {}).get(id(dish)) if dish is not None else None
        if below is None:
            return 0.0, False
        lift = self.stack_lift(self.classify(dish, seats), self.classify(below, seats))
        return (0.0, True) if lift is None else (lift, False)

    def grip_gap(self, det, item, dets, exclude=(), center=None):
        """베이스 쪽 테두리 파지점(center 가 주어지면 그 위치 기준)과 이웃 외곽 사이 최소 간격(mm).
        테두리 식기가 아니면 inf."""
        rim = self._item_cfg(item).get('rim')
        if not rim:
            return float('inf')
        point = self._grip_points(item, _xy(det) if center is None else np.asarray(center, float))[0]
        gaps = [float(np.linalg.norm(_xy(o) - point)) - self.footprint_radius(o['cls'])
                for o in dets if o is not det and id(o) not in exclude]
        return min(gaps, default=float('inf'))

    def _push_radius(self, cls):
        """미는 손가락 위치 계산용 반경: 테두리 식기는 실측 반경, 수저 등은 손잡이 중앙을 미는 것으로 20 mm."""
        rim = self._item_cfg(cls).get('rim')
        return float(rim['radius_mm']) if rim else 20.0

    def nudge_options(self, det, item, dets, exclude=()):
        """3g 밀기 후보: [(밀 물체, 단위 벡터, 거리, 밀기 전 틈, 밀기 뒤 틈)]. 막힌 식기 자신 또는 파지점을 막은
        이웃 물체를 민다. 쉴드: 사람 쪽(바깥 반경 방향)·식탁 선반 쪽 가장자리·temp 금지 영역으로 밀지 않고,
        밀린 뒤 다른 물체와 겹치거나 손이 닿지 않으면 제외. 미는 손가락 자리(반대편)도 비어 있고 닿아야 함.
        담긴 수저가 있는 그릇·포갬 식기·그릇 안 수저는 밀지 않는다(호출 쪽과 아래에서 거름)."""
        cfg = self.nudge_cfg
        if not self.allow_nudge or not self._item_cfg(item).get('rim'):
            return []
        need = float(self.layout.get('grip_clearance_mm', 20.0))
        before = self.grip_gap(det, item, dets, exclude)
        grip = self._grip_points(item, _xy(det))[0]
        links = self.containment(dets)
        holders = {id(dish) for dish in links.values()}
        movable = [det] + [o for o in dets if o is not det and id(o) not in exclude and id(o) not in links
                           and id(o) not in holders
                           and float(np.linalg.norm(_xy(o) - grip)) - self.footprint_radius(o['cls']) < need]
        under, unknown = self.dish_stacks(dets)
        edge = self.layout.get('table_edge_y_mm')
        out = []
        for obj in movable:
            if id(obj) in under or id(obj) in unknown or id(obj) in getattr(self, '_stack_tops', ()):
                continue
            c = _xy(obj)
            cls = obj['cls'] if obj is not det else item
            r, rp = self.footprint_radius(cls), self._push_radius(cls)
            radial = c / (np.linalg.norm(c) + 1e-9)
            others = [o for o in dets if o is not obj]
            n_dir = int(cfg.get('directions', 8))
            for k in range(n_dir):
                ang = 2 * np.pi * k / n_dir
                u = np.array([np.cos(ang), np.sin(ang)])
                if float(np.dot(u, radial)) > float(cfg.get('outward_max_dot', 0.3)):
                    continue
                contact = c - (rp + float(cfg.get('contact_standoff_mm', 15.0))) * u
                if any(float(np.linalg.norm(_xy(o) - contact)) - self.footprint_radius(o['cls'])
                       < float(cfg.get('contact_clearance_mm', 15.0)) for o in others if o is not det or obj is det):
                    continue
                if not self.reachable(contact, item):
                    continue
                for mm in cfg.get('distances_mm', [30.0, 50.0]):
                    moved = c + float(mm) * u
                    if edge is not None and moved[1] - (r if self._item_cfg(cls).get('rim') else 20.0) < float(edge) + 5.0:
                        continue
                    if not self.reachable(moved, cls) or self.intersects_table_keepout(cls, moved):
                        continue
                    if self._item_cfg(cls).get('rim') and any(
                            float(np.linalg.norm(_xy(o) - p)) - r - self.footprint_radius(o['cls']) < 5.0
                            and self._item_cfg(o['cls']).get('rim')
                            for o in others for p in (moved, (c + moved) / 2)):
                        continue
                    if obj is det:
                        after = self.grip_gap(det, item, others, center=moved)
                    else:
                        shifted = dict(obj, xyz=[float(moved[0]), float(moved[1]), obj['xyz'][2]])
                        after = self.grip_gap(det, item, [shifted if o is obj else o for o in dets], exclude)
                    if after < before + float(cfg.get('min_gap_gain_mm', 5.0)):
                        continue
                    out.append((obj, cls, u, float(mm), before, after))
        out.sort(key=lambda o: (-min(o[5], need * 3), o[3]))
        return out[:int(cfg.get('max_per_dish', 6))]

    def grip_blocked(self, det, item, dets, exclude=()):
        """식탁 위 테두리 식기를 실행기와 같은 쪽(베이스 쪽 테두리)에서 집을 때, 그 파지점과 이웃 물체
        외곽 사이가 grip_clearance_mm 보다 좁으면 True. 같은 그릇 안 수저 등 exclude 는 제외."""
        rim = self._item_cfg(item).get('rim')
        if not rim:
            return False
        point = self._grip_points(item, _xy(det))[0]
        need = float(self.layout.get('grip_clearance_mm', 20.0))
        for other in dets:
            if other is det or id(other) in exclude:
                continue
            gap = float(np.linalg.norm(_xy(other) - point)) - self.footprint_radius(other['cls'])
            if gap < need:
                return True
        return False

    def containment(self, dets):
        """Map the detected utensil to its nearest containing dish in this observation."""
        dishes = [d for d in dets if d['cls'] in CONTAINERS]
        result = {}
        if dishes:
            for utensil in dets:
                if utensil['cls'] not in CONTAINABLE:
                    continue
                ux, uy = utensil['xyz'][:2]
                best = float('inf')
                for dish in dishes:
                    dx, dy = dish['xyz'][:2]
                    distance_sq = (ux - dx) ** 2 + (uy - dy) ** 2
                    radius = self.contain_radius[dish['cls']]
                    if distance_sq <= radius ** 2 and distance_sq < best:
                        result[id(utensil)] = dish
                        best = distance_sq
        return result

    # ------------------------------------------------------------------ 보조
    def reachable(self, xy, item=None):
        return self.reach_failure(xy, item) is None

    def reach_failure(self, xy, item=None, pick_only=False):
        """None = 닿음. 'out_of_workspace' = planner_workspace 상자 밖.
        'out_of_reach' = item 이 주어졌을 때 실행기와 같은 수직 하향 자세로 손끝 접근점·조작점 중
        하나라도 IK 도달 모델(reach_model) 밖. item 없음 = 상자만 (보관 칸은 에뮬레이터로 따로 검증)"""
        p = np.array(xy[:2], float)
        if self.workspace:
            lo, hi = np.array(self.workspace['min'][:2], float), np.array(self.workspace['max'][:2], float)
            if not (np.all(p >= lo) and np.all(p <= hi)):
                return 'out_of_workspace'
        if item is None or not self.reach_model:
            return None
        points = self._grip_points(item, p)
        if pick_only:                                 # 12-03 실물: 정리는 베이스 쪽 테두리를 잡아 그대로 놓으므로 그 점만
            points = points[:1]
        ok = all(self._ik_reach(point, z) for point in points for z in self._tcp_heights(item))
        return None if ok else 'out_of_reach'

    def place_reachable(self, item, src_xy, from_storage, dst_xy, extra_z=0.0):
        """테두리 식기는 집을 때 잡은 쪽(식탁: 베이스 쪽 테두리, 선반: (0, +shelf_grip))을 놓을 때도 유지한다.
        그 치우친 손끝 목표(놓을 칸 + 잡은 오프셋)가 접근점·놓는 점 높이에서 닿는지 본다. reach_model 없으면 True.
        (3f 에뮬레이터: 식탁 (117, 299) 접시를 stack_C 에 놓을 때 손끝 목표 (440, −581) 로 IK 범위 밖)"""
        if not self.reach_model:
            return True
        rim = self._item_cfg(item).get('rim')
        dst = np.asarray(dst_xy[:2], float)
        if not rim:
            return all(self._ik_reach(dst, z + extra_z) for z in self._tcp_heights(item))
        r = float(rim['radius_mm'])
        src = np.asarray(src_xy[:2], float)
        if from_storage:
            offset = np.array([0.0, float(rim.get('shelf_grip_radius_mm', r))])
        else:
            norm = float(np.linalg.norm(src))
            offset = -r * src / norm if norm > 0 else np.zeros(2)
        if self._on_shelf(dst):                        # 선반은 실물 보정한 쥔 방향 그대로 (실행기도 안 돌림)
            point = dst + offset
            return all(self._ik_reach(point, z + extra_z) for z in self._tcp_heights(item))
        # 12-02: 식탁에서는 실행기가 쥔 모양을 그릇 가운데 기준으로 돌려 놓을 수 있다 (옆 식기·관절 한계) → 돌린 것 중 하나
        for phi in [0] + [s * d for d in range(15, 181, 15) for s in (1, -1)][:-1]:
            c, s_ = math.cos(math.radians(phi)), math.sin(math.radians(phi))
            point = dst + np.array([c * offset[0] - s_ * offset[1], s_ * offset[0] + c * offset[1]])
            if all(self._ik_reach(point, z + extra_z) for z in self._tcp_heights(item)):
                return True
        return False

    def _on_shelf(self, xy):
        b = self.layout.get('shelf_bounds_xy_mm')
        if not b:
            return False
        return b['min'][0] <= float(xy[0]) <= b['max'][0] and b['min'][1] <= float(xy[1]) <= b['max'][1]

    def _item_cfg(self, item):
        items = self.layout.get('items', {})
        return {**items.get('default', {}), **items.get(item, {})}

    def _grip_points(self, item, center):
        """식탁 위 식기의 TCP xy 후보. 테두리 식기는 실행기처럼 베이스 쪽 테두리(집기)와
        선반에서 쥔 오프셋 (0, +shelf_grip)(놓기) 둘 다 본다."""
        rim = self._item_cfg(item).get('rim')
        if not rim:
            return [center]
        r = float(rim['radius_mm'])
        norm = float(np.linalg.norm(center))
        toward = center - r * center / norm if norm > 0 else center
        return [toward, center + np.array([0.0, float(rim.get('shelf_grip_radius_mm', r))])]

    def _tcp_heights(self, item):
        c = self._item_cfg(item)
        rim = c.get('rim')
        heights = ([float(rim['height_mm']) - float(rim['depth_mm'])] if rim else
                   [float(c.get('grasp_z', 40.0)), float(c.get('place_z', c.get('grasp_z', 40.0)))])
        base = float(self.layout.get('table_z_mm', 0.0)) + float(self.layout.get('tip_below_tcp_mm', 0.0))
        lift = float(c.get('pre_lift', 120.0))
        return sorted({base + h + d for h in heights for d in (0.0, lift)})

    def _ik_reach(self, xy, z_tcp):
        """M0609 수직 하향 해석 IK (review-task3f/geometry.Arm.ik_down 과 같은 식, 에뮬레이터 격자 75점 일치).
        반경 margin_mm 만큼 바깥 점도 닿아야 하고, 5축은 wrist_margin_deg 이상, 3축은 한계 안."""
        m = self.reach_model
        x, y = float(xy[0]), float(xy[1])
        r = math.hypot(x, y)
        inner = float(m.get('inner_margin_mm', 0.0))
        if r > 0 and inner > 0 and not self._ik_reach_at(x * (r - inner) / r, y * (r - inner) / r, z_tcp):
            return False                               # 12-02: 로봇 쪽으로 inner_margin 만큼 가까운 점도 (J3 한계)
        if r > 0:
            scale = (r + float(m.get('margin_mm', 20.0))) / r
            x, y = x * scale, y * scale
        return self._ik_reach_at(x, y, z_tcp)

    def _ik_reach_at(self, x, y, z_tcp):
        m = self.reach_model
        radial_sq = x * x + y * y - m['lateral'] ** 2
        if radial_sq < 0:
            return False
        radial = math.sqrt(radial_sq)
        vertical = z_tcp + m['flange_to_tcp'] + m['wrist'] - m['base_z']
        upper, forearm = m['upper'], m['forearm']
        cc = (radial_sq + vertical ** 2 - upper ** 2 - forearm ** 2) / (2 * upper * forearm)
        if not -1.0 <= cc <= 1.0:
            return False
        for j3 in (math.acos(cc), -math.acos(cc)):
            j2 = math.atan2(radial, vertical) - math.atan2(forearm * math.sin(j3), upper + forearm * math.cos(j3))
            j5 = (math.pi - j2 - j3 + math.pi) % (2 * math.pi) - math.pi
            if abs(math.degrees(j3)) <= float(m.get('j3_limit_deg', 150.0)) and \
                    abs(math.degrees(j2)) <= float(m.get('j2_limit_deg', 360.0)) and \
                    float(m.get('wrist_margin_deg', 15.0)) <= abs(math.degrees(j5)) <= float(m.get('j5_limit_deg', 360.0)):
                return True
        return False

    def nearest_seat(self, xy, seats):
        if not seats:
            return None
        k = min(seats, key=lambda k: np.linalg.norm(np.array(seats[k]['xy'][:2], float) - xy))
        return k

    def classify(self, det, seats):
        """검출 클래스 → 종류. 'bowl' 이면 가장 가까운 자리 템플릿 위치(허용 반경 안)의 종류로 (docs 1.2)"""
        cls = det['cls']
        if cls != UNKNOWN_BOWL:
            return cls
        p, best, best_d = _xy(det), UNKNOWN_BOWL, self.radius
        for k in seats or {}:
            for item, xy in seat_slots(self.layout, seats[k]['xy']):
                if item in BOWL_TYPES:
                    d = float(np.linalg.norm(np.array(xy) - p))
                    if d <= best_d:
                        best, best_d = item, d
        return best

    def _places(self, kind):
        return self.storage.get(kind, {}) or {}

    def location(self, name):
        """보관 자리 이름 → 설정 (stacks / holders / temp_slots 어디든). 없으면 {}"""
        for kind in ('stacks', 'holders', 'temp_slots'):
            if name in self._places(kind):
                return self._places(kind)[name]
        return {}

    def storable(self):
        """보관 자리(더미·수저통)가 설정된 종류. 세팅은 이 종류만 맡는다 (예: 젓가락은 범위 밖 → 건너뜀)"""
        return {c.get('type') for kind in ('stacks', 'holders') for c in self._places(kind).values()}

    def destinations(self, item, storage, exclude=None):
        """도달 가능한 보관 후보. 더미는 실제 맨 위 종류와 stack_on 규칙으로 검사한다."""
        stack_on = self.storage.get('stack_on', {'rice_bowl': ['rice_bowl', 'soup_bowl'],
                                                  'soup_bowl': ['soup_bowl'], 'plate': ['plate']})
        out = []
        for site, kind in (('stack', 'stacks'), ('holder', 'holders'), ('temp', 'temp_slots')):
            for name, cfg in self._places(kind).items():
                if name == exclude or not self.reachable(cfg['pos']):
                    continue
                inv = storage.get(name, [])
                top = inv[-1] if inv else ''
                if site == 'temp':
                    fits = not inv
                elif site == 'holder':
                    fits = cfg.get('type') == item and all(it == item for it in inv)
                elif inv:
                    stack_types = {c.get('type') for c in self._places('stacks').values()}
                    fits = item in stack_types and top in stack_on.get(item, [item])
                else:
                    fits = True              # 빈 더미: 제 종류면 우선, 다른 종류면 임시 자리가 없을 때만 (순위 3)
                if fits and len(inv) < int(cfg.get('max', 1 if site == 'temp' else 4)):
                    out.append((name, site, list(cfg['pos'][:2]), len(inv), top))
        return sorted(out, key=lambda dst: self.destination_rank(item, dst[1], dst[4], dst[0]))

    def destination_rank(self, item, site, top, dst=None):
        """같은 종류 더미·수저통(0), 호환 더미(1), 임시 자리(2), 다른 종류의 빈 더미(3) 순서."""
        stack_type = self.location(dst).get('type') if site == 'stack' and not top and dst is not None else item
        return _destination_rank(item, site, top, stack_type)

    def clear_destination(self, item, storage):
        """기존 단일 목적지 호출자는 규칙상 첫 후보를 사용한다."""
        return next(iter(self.destinations(item, storage)), None)

    def plan_move_dish(self, det, dets, seats, storage, destination, to_xy=None):
        """사람이 지정한 그릇 하나의 이동 가능 여부를 확인한다."""
        src_xy = _xy(det)
        item = self.classify(det, seats)
        if not self.reachable(src_xy, item):
            return PlanResult(BLOCKED, reason='source_out_of_workspace')
        site, count, top = 'table', 0, ''
        if destination == 'shelf':
            slot = self.clear_destination(item, storage)
            if slot is None:
                return PlanResult(BLOCKED, reason='no_space')
            name, site, to_xy, count, top = slot
        elif to_xy is None:
            seat = next((seat for k, seat in seats.items() if f'seat{k}' == destination), None)
            if seat is None:
                return PlanResult(BLOCKED, reason='unknown_seat')
            to_xy = next((xy for kind, xy in seat_slots(self.layout, seat['xy'], rack_only=False)
                          if kind == item), None)
            if to_xy is None:
                return PlanResult(BLOCKED, reason='no_seat_slot')
            name = f'{destination}:{item}'
        else:
            name = f'point:{to_xy}'
        if not self.reachable(to_xy, item if site == 'table' else None):
            return PlanResult(BLOCKED, reason='destination_out_of_workspace')
        if site == 'table' and self.intersects_table_keepout(item, to_xy):
            return PlanResult(BLOCKED, reason='destination_keepout')
        if any(dish is det for dish in self.containment(dets).values()):
            return PlanResult(BLOCKED, reason='contains_utensil')
        if site == 'table':
            mine = self.footprint_radius(item)
            margin = float(self.layout.get('move_clearance_mm', 20.0))
            for other in dets:
                if other is det:
                    continue
                gap = float(np.linalg.norm(_xy(other) - np.asarray(to_xy, float))) - mine \
                    - self.footprint_radius(other['cls'])
                if gap < margin:
                    return PlanResult(BLOCKED, reason='destination_occupied')
        elif any(other is not det and np.linalg.norm(_xy(other) - to_xy) <= self.radius for other in dets):
            return PlanResult(BLOCKED, reason='destination_occupied')     # 보관 칸: 기존 중심 거리 검사 유지
        k = self.nearest_seat(src_xy, seats)
        return PlanResult(ACT, Action(item, f'seat{k}' if k is not None else 'table', list(src_xy),
                                      name, to_xy, site, count, top, det))

    def vanished(self, dets, history):
        """직전 관찰에 있었는데 지금 없는 물체 중 집기 기록이 없는 것"""
        out = []
        for p in history.prev_dets:
            if p['cls'] not in self.clear_classes:
                continue
            q = _xy(p)
            if any(d['cls'] == p['cls'] and np.linalg.norm(_xy(d) - q) < self.vanish_mm for d in dets):
                continue
            if any(c == p['cls'] or (p['cls'] == UNKNOWN_BOWL and c in BOWL_TYPES)
                   for c, xy in history.picked if np.linalg.norm(np.array(xy[:2]) - q) < self.vanish_mm):
                continue
            out.append(p)
        return out

    def _choose(self, cands, obs, use_policy=True):
        """후보 중 하나 고르기: RL 정책이 있으면 정책, 없으면 규칙(로봇에 가까운 것부터)"""
        if use_policy and self.policy is not None:
            policy_cands = self._protect_destinations(cands)
            if obs['mode'] == 'clear' and getattr(self.policy, 'rule_ordered_candidates', False):
                policy_cands = sorted(policy_cands, key=self._clear_key)
            i = int(self.policy(obs, policy_cands))
            if 0 <= i < len(policy_cands):
                return policy_cands[i]
        if obs['mode'] == 'set_table':
            return cands[0]
        return min(cands, key=self._clear_key)

    def _clear_key(self, action):
        return (self.destination_rank(action.item, action.dst_site, action.dst_top_type, action.dst),
                float(np.linalg.norm(action.src_xy)))

    def _protect_destinations(self, candidates):
        """다른 종류의 빈 더미는 같은 물체의 우선 목적지가 없을 때만 정책에 전달한다."""
        def source(action):
            return action.item, action.src, id(action.det)

        ranks = [self.destination_rank(a.item, a.dst_site, a.dst_top_type, a.dst) for a in candidates]
        preferred = {source(a) for a, rank in zip(candidates, ranks) if rank < 3}
        return [a for a, rank in zip(candidates, ranks) if rank < 3 or source(a) not in preferred]

    def _policy_obs(self, mode, dets, storage, seats, history, slots=None, occupied=None):
        obs = dict(mode=mode, dets=dets, storage=storage, seats=seats, history=history, holding=None,
                   storage_config=self.storage, reachable=self.reachable)
        if self.policy is not None:
            slots = self.table_slots(seats) if slots is None else slots
            occupied = self.seat_occupancy(dets, seats) if occupied is None else occupied
            storable = self.storable()
            obs['remaining'] = [(k, item) for k, item, _ in slots
                                if item in storable and (k, item) not in history.placed
                                and occupied.get((k, item)) != item]
        return obs

    # ------------------------------------------------------------------ 결정
    def next_action(self, dets, storage, seats=None, holding=None, mode='clear', history=None,
                    *, use_policy=True, allow_contained=True, clear_context=None) -> PlanResult:
        """dets: detect_all() 결과 [{cls, xyz(mm), ...}] 또는 None(검출 실패)
        storage: {보관 자리 이름: [아래 → 위 종류]} (DB inventory)
        seats: {자리 번호: {'xy': [x, y], 'state': EMPTY|EATING|DONE}}
        holding: 들고 있는 종류 또는 None — 들고 있으면 결정하지 않음 (task_manager 가 6.4 복구 먼저)"""
        history = history or History()
        seats = seats or {}
        storage = storage or {}
        if holding:
            return PlanResult(BLOCKED, reason=f'holding:{holding} (복구 먼저)')
        if dets is None:
            return PlanResult(PERCEPTION_FAIL, reason='detect_failed')
        if mode == 'clear':
            return self._next_clear(dets, storage, seats, history, use_policy, allow_contained, clear_context)
        if mode == 'set_table':
            return self._next_set(dets, storage, seats, history, use_policy)
        raise ValueError(f'모르는 mode: {mode}')

    def _next_clear(self, dets, storage, seats, history, use_policy, allow_contained, clear_context):
        lost = self.vanished(dets, history)
        if lost:
            return PlanResult(PERCEPTION_FAIL, reason='vanished:' + ','.join(d['cls'] for d in lost))
        targets = []
        for d in dets:
            if d['cls'] not in self.clear_classes:
                continue
            k = self.nearest_seat(_xy(d), seats)
            if k is not None and seats[k].get('state') == EATING:      # 먹는 중인 자리는 건드리지 않음
                continue
            targets.append((d, k))
        if not targets:
            return PlanResult(DONE)
        if self.utensil_slots_unconfirmed({d['cls'] for d, _ in targets}, storage):
            return PlanResult(BLOCKED, reason='utensil_slots_unconfirmed')
        links = self.containment(dets if clear_context is None else clear_context)
        counts = Counter(id(dish) for dish in links.values())
        if not allow_contained and any(id(d) in links or id(d) in counts for d, _ in targets):
            return PlanResult(BLOCKED, reason=CONTAINED_UNCALIBRATED)
        cands, why = [], []
        under, unknown = self.dish_stacks(dets if clear_context is None else clear_context)
        inside = {}
        for utensil_id, dish in links.items():
            inside.setdefault(id(dish), set()).add(utensil_id)
        everything = dets if clear_context is None else clear_context
        for d, k in targets:
            item = self.classify(d, seats)
            if id(d) in counts:
                why.append(f'{item}:contains_utensil')
                continue
            # 쉴드(3f+): 위에 식기가 얹힌 식기·위아래를 모르는 포갬·손가락 틈 없는 테두리는 집지 않는다
            # 인식 v2 쉴드: 애매한 물체, 다른 수저 아래·위아래 모르게 겹친 수저는 집지 않는다 (키가 있을 때만)
            if d.get('uncertain'):
                why.append(f'{item}:uncertain')
                continue
            if d['cls'] in CONTAINABLE and d.get('stack_state') in (2, 3):
                why.append(f"{item}:{'utensil_under' if d['stack_state'] == 2 else 'utensil_stack_unknown'}")
                continue
            if id(d) in under:
                why.append(f'{item}:under_dish')
                continue
            if id(d) in unknown:
                why.append(f'{item}:stacked_unknown')
                continue
            stacked_with = {id(o) for o in everything if o is not d and o['cls'] in CONTAINERS
                            and float(np.linalg.norm(_xy(o) - _xy(d))) + 0.5 * min(self.footprint_radius(o['cls']),
                                                                                  self.footprint_radius(d['cls']))
                            < max(self.footprint_radius(o['cls']), self.footprint_radius(d['cls']))}
            if self.grip_blocked(d, item, everything, exclude=inside.get(id(d), set()) | stacked_with):
                why.append(f'{item}:no_grip_clearance')
                if not stacked_with and id(d) not in inside:
                    for obj, cls, u, mm, before, after in self.nudge_options(d, item, everything):
                        moved = (_xy(obj) + mm * u).tolist()
                        cands.append(Action(item=cls, src=f'seat{k}' if k is not None else 'table',
                                            src_xy=list(_xy(obj)), dst='nudge', dst_xy=moved, dst_site='nudge',
                                            det=obj, kind='nudge', nudge_vec=(float(u[0]), float(u[1])),
                                            nudge_mm=mm, gap_before=before, gap_after=after))
                continue
            # 12-03 실물: 자리 2 쪽 끝(646 mm)의 국그릇 안 밥그릇을, 정리에선 쓰지 않는 '선반에서 쥔 쪽'(+y 테두리)
            # 접근점까지 닿아야 한다고 보아 out_of_reach 로 막음. 실행기만 집는 점(베이스 쪽 테두리)만 본다 (학습·평가는 그대로)
            failure = self.reach_failure(_xy(d), item, pick_only=getattr(self, 'clear_pick_reach_only', False))
            if failure:
                why.append(f'{item}:{failure}')
                continue
            destinations = self.destinations(item, storage)
            dish = links.get(id(d))
            if dish is not None:
                destinations = [entry for entry in destinations if entry[1] in ('holder', 'temp')]
            if not destinations:
                why.append(f'{item}:no_space')
                continue
            reachable_dst = [entry for entry in destinations
                             if self.place_reachable(item, _xy(d), False, entry[2],
                                                     extra_z=self.stack_place_rise(entry, item, storage))]
            if not reachable_dst:
                why.append(f'{item}:place_out_of_reach')
                continue
            lift, unmeasured = self._table_stack_lift(dish if dish is not None else d, seats)
            if unmeasured and not getattr(self, 'allow_unmeasured_stack', True):
                why.append(f'{item}:stack_top_unmeasured')   # 실물: 포갬 높이 미측정 → 이 식기만 건너뜀
                continue
            base_z = self.contained_grasp[dish['cls']] if dish is not None else 0.0
            for name, site, xy, n, top in reachable_dst:
                cands.append(Action(item=item, src=f'seat{k}' if k is not None else 'table', src_xy=list(_xy(d)),
                                    dst=name, dst_xy=xy, dst_site=site, dst_count=n, dst_top_type=top, det=d,
                                    contained_in=dish['cls'] if dish is not None else '',
                                    contained_count=counts[id(dish)] if dish is not None else 0,
                                    pick_z_offset=base_z + lift, stack_lift_unmeasured=unmeasured,
                                    was_top=id(d) in getattr(self, '_stack_tops', ())))
        if not cands:
            return PlanResult(BLOCKED, reason=';'.join(why) or 'no_action')
        obs = self._policy_obs('clear', dets, storage, seats, history)
        return PlanResult(ACT, self._choose(cands, obs, use_policy))

    def center_xy(self, seats):
        """식탁 가운데 공용 식기 위치. 자리들의 중앙에서 가까운 순으로 2D 격자(20 mm, 반경 center_pull_max_mm)를
        찾아, 모든 자리 식기와 테두리 간격 center_clearance_margin_mm 이상, 로봇 받침에서 center_min_base_mm 이상, 식탁 선반 쪽
        가장자리 안, 자리 중앙보다 로봇 쪽, 손이 닿고(reach_model), temp 금지 영역 밖인 첫 점. 못 찾으면 None.
        (3f 이전: 로봇 쪽 직선으로만 당겨 3인 배치에서 거의 실패하고, 1인 (340, 80)에서 받침 위 (126, 30)을 냈음)"""
        if not seats:
            return None
        key = tuple(sorted((k, round(float(v['xy'][0]), 1), round(float(v['xy'][1]), 1)) for k, v in seats.items()))
        cache = self.__dict__.setdefault('_center_cache', {})
        if key in cache:
            return cache[key]
        c = np.mean([np.array(seats[k]['xy'][:2], float) for k in seats], axis=0)
        slots = [(it, np.array(xy, float)) for k in seats for it, xy in seat_slots(self.layout, seats[k]['xy'], rack_only=False)]
        margin = float(self.layout.get('center_clearance_margin_mm', 20.0))   # 11-30: 고정 150 mm 중심거리 → 반경 합 + 여유
        legacy = float(self.layout.get('center_clearance_mm', 0.0))           # 예전 설정(중심거리 하한)이 있으면 함께 지킨다
        reach = float(self.layout.get('center_pull_max_mm', 300.0))
        min_base = float(self.layout.get('center_min_base_mm', 300.0))
        edge_y = self.layout.get('table_edge_y_mm')          # 선반 쪽 식탁 가장자리 (y 최솟값)
        rect = self.layout.get('table_rect_mm')
        items = [it['item'] for it in self.layout.get('center_layout', [])] or ['plate']
        radius = max(float(self._item_cfg(item).get('rim', {}).get('radius_mm', 0.0)) for item in items)
        steps = np.arange(-reach, reach + 1e-6, 10.0)          # 11-30: 20 → 10 (반경 기준 간격은 3인에서 틈이 좁다)
        offsets = sorted(((dx, dy) for dx in steps for dy in steps if dx * dx + dy * dy <= reach * reach),
                         key=lambda o: (o[0] ** 2 + o[1] ** 2, -o[0]))
        found = None
        toward = -c / (np.linalg.norm(c) + 1e-6)
        for dx, dy in offsets:
            p = c + (dx, dy)
            if float(np.dot(p - c, toward)) < -1e-6:      # 자리 중앙보다 사람 쪽(로봇에서 먼 쪽)에는 두지 않음
                continue
            if float(np.linalg.norm(p)) < min_base:
                continue
            if edge_y is not None and p[1] - radius < float(edge_y):
                continue
            if rect and not (rect['x'][0] + radius <= p[0] <= rect['x'][1] - radius
                             and rect['y'][0] + radius <= p[1] <= rect['y'][1] - radius):
                continue                                  # 11-30: 식탁(table_rect_mm) 밖으로 나가지 않음
            if any(float(np.linalg.norm(p - q)) < max(legacy, radius + self.footprint_radius(it) + margin)
                   for it, q in slots):
                continue
            if not all(self.reachable(p, item) for item in items):
                continue
            if any(self.intersects_table_keepout(item, p) for item in items):
                continue
            found = [float(p[0]), float(p[1])]
            break
        cache[key] = found
        return found

    def fit_seat(self, seat_xy, step=10.0, max_pull=400.0, reach_margin=0.0):
        """자리 식기가 모두 식탁 안(table_rect_mm, 식기 반경 여유)이고 팔이 닿을 때까지 자리를 식탁 안쪽(u)으로 당긴다.
        (11-30: 식탁은 하드웨어 스펙, 놓는 위치는 팔이 닿는 곳으로) 못 찾으면 원래 자리."""
        s, u, _ = seat_frame(seat_xy, self.layout)
        rect = self.layout.get('table_rect_mm')
        for k in range(int(max_pull / step) + 1):
            p = s + k * step * u
            ok = True
            for item, xy in seat_slots(self.layout, p):
                r = float(self._item_cfg(item).get('rim', {}).get('radius_mm', 0.0)) or \
                    (72.0 if item in CONTAINABLE else 20.0)   # 수저는 놓는 방향(손잡이 y)과 상관없이 길이 절반만큼 여유
                if rect and not (rect['x'][0] + r <= xy[0] <= rect['x'][1] - r and rect['y'][0] + r <= xy[1] <= rect['y'][1] - r):
                    ok = False
                    break
                probe = np.asarray(xy, float)
                if reach_margin:                         # 반경 바깥쪽으로 밀어 검사 (학습 환경의 식기 흔들림 여유)
                    probe = probe + reach_margin * probe / (np.linalg.norm(probe) + 1e-9)
                if not self.reachable(probe, item):
                    ok = False
                    break
            if ok:
                return [float(p[0]), float(p[1])]
        return [float(s[0]), float(s[1])]

    def table_slots(self, seats, rack_only=True):
        """[(자리 키, 종류, [x, y] 또는 None)] — 자리 번호별 템플릿 + 'center' 공용 식기"""
        out = [(k, item, xy) for k in seats for item, xy in seat_slots(self.layout, seats[k]['xy'], rack_only)]
        center = self.layout.get('center_layout', []) or []
        if center and seats:
            xy = self.center_xy(seats)
            out += [('center', it['item'], xy) for it in center]
        return out

    def _obstacle_candidates(self, obstacles, dets, storage, seats, why):
        """3g E6: 세팅할 자리 칸을 막은 물체를 보관 칸으로 치우는 후보 (kind='clear_obstacle').
        정리와 같은 쉴드(담김·포갬·손가락 틈·도달)를 적용한다."""
        out, seen = [], set()
        if not obstacles:
            return out
        under, unknown = self.dish_stacks(dets)
        links = self.containment(dets)
        counts = Counter(id(dish) for dish in links.values())
        for d in obstacles:
            if id(d) in seen or d['cls'] not in self.clear_classes:
                continue
            seen.add(id(d))
            item = self.classify(d, seats)
            if id(d) in counts or id(d) in under or id(d) in unknown or id(d) in links:
                continue
            if self.reach_failure(_xy(d), item) or self.grip_blocked(d, item, dets):
                continue
            for name, site, xy, n, top in self.destinations(item, storage):
                out.append(Action(item=item, src='table', src_xy=list(_xy(d)), dst=name, dst_xy=xy, dst_site=site,
                                  dst_count=n, dst_top_type=top, det=d, kind='clear_obstacle'))
        return out

    def seat_occupancy(self, dets, seats):
        """식탁 검출 → {(자리 번호, 템플릿 종류): 그 위치에 있는 종류}. 검출마다 가장 가까운 템플릿 위치 하나에만
        배정한다 (seat_check_radius_mm 안). 'bowl' 은 그 위치가 그릇 자리면 그 종류로 본다."""
        slots = [(k, item, np.array(xy, float)) for k, item, xy in self.table_slots(seats, rack_only=False)
                 if xy is not None]
        out = {}
        self._occupants = {}
        for d in dets or []:
            if not slots:
                break
            p = _xy(d)
            k, item, xy = min(slots, key=lambda s: float(np.linalg.norm(s[2] - p)))
            if float(np.linalg.norm(xy - p)) > self.seat_check_radius:
                continue
            cls = item if d['cls'] == UNKNOWN_BOWL and item in BOWL_TYPES else d['cls']
            if out.get((k, item)) != item:          # 맞는 종류가 하나라도 있으면 그것을 우선
                out[(k, item)] = cls
                self._occupants[(k, item)] = d
        return out

    def _next_set(self, dets, storage, seats, history, use_policy=True):
        # 먼 자리부터 놓는다 (놓인 그릇 위로 팔이 지나가지 않게, docs 7장)
        order = sorted(seats, key=lambda k: -float(np.linalg.norm(np.array(seats[k]['xy'][:2], float))))
        ok = self.storable()
        occupied = self.seat_occupancy(dets, seats)
        order = order + ['center']                   # 가운데 공용 식기는 자리 식기를 다 놓은 뒤
        slots = {}
        table_slots = self.table_slots(seats)
        for k, item, xy in table_slots:
            slots.setdefault(k, []).append((item, xy))
        need, why, obstacles = [], [], []
        for k in order:
            for item, xy in slots.get(k, []):
                if item not in ok or (k, item) in history.placed:
                    continue
                if xy is None:                       # 가운데 자리를 못 찾음 (자리 식기와 겹치거나 닿지 않음)
                    why.append(f'{k}:{item}:no_space')
                    continue
                if self.intersects_table_keepout(item, xy):
                    why.append(f'{_slot_name(k)}:{item}:keepout')
                    continue
                there = occupied.get((k, item))
                if there == item:                    # 이미 놓여 있음 (이전 세팅·사람이 놓음) → 건너뜀
                    continue
                if there is not None:                # 다른 물체가 그 자리에 있음 → 위에 놓지 않음
                    why.append(f'{_slot_name(k)}:{item}:occupied_by_{there}')
                    obstacle = getattr(self, '_occupants', {}).get((k, item))
                    if self.layout.get('set_clear_obstacles', False) and obstacle is not None:
                        obstacles.append(obstacle)
                    continue
                need.append((k, item, xy))
        obstacle_cands = self._obstacle_candidates(obstacles, dets, storage, seats, why)
        if not need and not obstacle_cands:
            return PlanResult(BLOCKED, reason=';'.join(why)) if why else PlanResult(DONE)
        if not need:
            obs = self._policy_obs('set_table', dets, storage, seats, history, table_slots, occupied)
            return PlanResult(ACT, self._choose(obstacle_cands, obs, use_policy))
        if self.utensil_slots_unconfirmed({item for _, item, _ in need}, storage):
            return PlanResult(BLOCKED, reason='utensil_slots_unconfirmed')
        ranked = {}
        for rank, (k, item, xy) in enumerate(need):
            failure = self.reach_failure(xy, item)
            if failure:
                why.append(f'{_slot_name(k)}:{item}:{failure}')
                continue
            found = False
            for name, inv in storage.items():
                cfg = self.location(name)
                if not cfg or item not in inv or not self.reachable(cfg['pos']):
                    continue
                found = True
                depth = inv[::-1].index(item)
                if depth == 0:
                    actions = [Action(item, name, list(cfg['pos'][:2]), f'{_slot_name(k)}:{item}', list(xy), 'table')]
                else:
                    # 위를 막은 식기도 아직 놓아야 하는 종류면 다른 더미로 옮기지 않고 바로 그 자리에 놓는다
                    other = next(((k2, it2, xy2) for k2, it2, xy2 in need if it2 == inv[-1]), None)
                    if other is not None:
                        k2, it2, xy2 = other
                        actions = []
                        if self.reachable(xy2, it2):
                            actions.append(Action(it2, name, list(cfg['pos'][:2]), f'{_slot_name(k2)}:{it2}',
                                                  list(xy2), 'table'))
                    else:
                        # 필요한 종류를 다른 더미에 다시 묻지 않는다. 같은 더미 내 이동은 후보에서 제외한다.
                        actions = [Action(inv[-1], name, list(cfg['pos'][:2]), dst, pos, site, n, top,
                                          kind='relocate', source_depth=depth)
                                   for dst, site, pos, n, top in self.destinations(inv[-1], storage, exclude=name)
                                   if item not in storage.get(dst, [])]
                    if not actions:
                        why.append(f'{_slot_name(k)}:{item}:no_space')
                for action in actions:
                    # 같은 자리에서는 파내기 횟수가 적은 것부터, 동률이면 템플릿 순서를 따른다.
                    key = (order.index(k), depth, rank,
                           self.destination_rank(action.item, action.dst_site, action.dst_top_type,
                                                 action.dst),
                           float(np.linalg.norm(np.array(action.src_xy) - action.dst_xy)))
                    pair = (action.src, action.dst)
                    if pair not in ranked or key < ranked[pair][0]:
                        ranked[pair] = (key, action)
            if not found:
                reason = ('utensil_slots_unconfirmed' if item in self.fixed_utensil_slots.values()
                          else f'{_slot_name(k)}:{item}:out_of_stock')
                why.append(reason)
        if not ranked and not obstacle_cands:
            return PlanResult(BLOCKED, reason=';'.join(why))
        cands = [action for _, action in sorted(ranked.values(), key=lambda pair: pair[0])] + obstacle_cands
        obs = self._policy_obs('set_table', dets, storage, seats, history, table_slots, occupied)
        return PlanResult(ACT, self._choose(cands, obs, use_policy))
