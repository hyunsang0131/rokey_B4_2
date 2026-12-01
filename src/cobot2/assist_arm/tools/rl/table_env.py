"""Symbolic clear → set_table environment. No ROS or robot connection."""

from collections import Counter
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from assist_arm.execution.planner_features import (
    DEFAULT_K, DISTANCE_MM, FEATURE_VERSION, TASK3E_FEATURE_VERSION, TASK3G_FEATURE_VERSION, TASK3G_K, action_distance,
    candidate_width, global_width, encode,
)
from assist_arm.execution.table_planner import (
    ACT, BLOCKED, BOWL_TYPES, DONE, SEAT_DONE, EMPTY, History, PlanResult, TablePlanner, seat_slots, temp_slot_gap,
)

LAYOUT_PATH = Path(__file__).resolve().parents[2] / 'config' / 'table_layout.yaml'
MAX_PHASE_ACTIONS = 30  # Executor.run max_steps
ACTION_COST = 1.0
RELOCATE_COST = 2.0
BURIAL_COST = 1.0
BLOCKED_COST = 20.0
COMPLETE_REWARD = 20.0
# 2026-11-30: 실제 식탁(x 0~900, y ±325) 기준 자리 — −y 쪽, +y 쪽, 맞은편(+x 끝). 식기가 식탁 안·팔 닿는 곳이 되도록
#   TablePlanner.fit_seat 로 당긴 값. [2] = 1인 시연 자리(맞은편). 예전: ((605, −175), (615, 225), (340, 80))
SEAT_ANCHORS = ((400.0, -265.0), (400.0, 265.0), (670.0, 0.0))   # 11-30 상차림 확정: 양옆 자리 450 → 400 (좌석끼리 겹침 방지)
RICE, SOUP = 'rice_bowl', 'soup_bowl'
DEMO_STACKS = ((SOUP, SOUP, RICE, RICE), (SOUP, RICE))
MIXED_PARTIAL_SHARE = 0.60
TASK3C_PROPORTIONS = {'contained': 0.4, 'mixed_partial': 0.3, 'original': 0.3}
# 작업 3f: 실제 시연 재고(국·밥·숟가락·포크 각 3, 접시 1, 컵 없음)를 주 분포로. 근거: 3e 기존 분포 실패의 다수가
# 재고에 없는 컵·종류 미상 그릇의 no_space 였음 (CLAUDE_REVIEW 3e 최종 검토).
TASK3F_PROPORTIONS = {'demo_inventory': 0.40, 'contained': 0.25, 'mixed_partial': 0.20, 'original': 0.15}
DEMO_INVENTORY = {'soup_bowl': 3, 'rice_bowl': 3, 'spoon': 3, 'fork': 3, 'plate': 1}
# 작업 3g: 3f 분포 60% + 예외 40% (정리→세팅 예외 30, 세팅 자리 장애물 10)
TASK3G_PROPORTIONS = {'demo_inventory': 0.24, 'contained': 0.15, 'mixed_partial': 0.12, 'original': 0.09,
                      'exceptions': 0.30, 'exceptions_set': 0.10}
NUDGE_EXTRA_COST = 0.2       # 밀기 1회 = 동작 −1 + 이만큼 (시간·위험)
NUDGE_SHORT_COST = 1.0       # 덜 밀림(5%)
NUDGE_SHORT_PROB = 0.05
NUDGE_NOISE_MM = 5.0
CONTAINED_SEATS = ((670.0, 0.0), (400.0, 265.0))   # 11-30 새 식탁 (예전 (600, −170), (600, 230))
SEAT_JITTER_MM = 12.0   # 11-30 상차림 확정: 24 → 12 (실제 자리는 고정, 3인 배치가 빠듯함)
ITEM_JITTER_MM = 9.0


class TableEnv(gym.Env):
    metadata = {'render_modes': []}
    rule_ordered_candidates = True
    max_phase_actions = MAX_PHASE_ACTIONS

    def __init__(self, layout=None, K=None, scenario='original', feature_version=None,
                 clear_temp_cost=0.0, variant=None):
        if layout is None:
            layout = yaml.safe_load(LAYOUT_PATH.read_text())
        if variant is not None:                       # 3g: 'A' 밀기 없음, 'B' 밀기 포함. 둘 다 자리 장애물 치우기
            if variant not in ('A', 'B'):
                raise ValueError(variant)
            layout = dict(layout, nudge=dict(layout.get('nudge') or {}, enabled=variant == 'B'),
                          set_clear_obstacles=True)
        self.variant = variant
        self.layout = layout
        if K is None:
            K = TASK3G_K if feature_version == TASK3G_FEATURE_VERSION else DEFAULT_K
        self.K = K
        self.planner = TablePlanner(layout, layout['planner_workspace'], policy=self)
        default_version = TASK3E_FEATURE_VERSION if self.planner.fixed_utensil_slots else FEATURE_VERSION
        self.feature_version = default_version if feature_version is None else feature_version
        self.clear_temp_cost = clear_temp_cost
        if scenario not in ('original', 'mixed_partial', 'training_3b', 'training_3c', 'training_3f', 'contained',
                             'ood_full', 'ood_inventory', 'ood_small', 'contained_demo', 'demo_inventory',
                             'training_3g', 'exceptions', 'exceptions_set'):
            raise ValueError(f'Unknown scenario: {scenario}')
        self.scenario = scenario
        self.action_space = spaces.Discrete(K)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (global_width(self.feature_version) + K * candidate_width(self.feature_version),), np.float32)
        self.temp_footprints = [cfg for cfg in self.planner.storage['temp_slots'].values() if 'diameter_mm' in cfg]
        self.homes = {}
        for group in ('stacks', 'holders'):
            for name, config in self.planner.storage[group].items():
                self.homes.setdefault(config['type'], []).append((name, int(config.get('max', 4))))

    @property
    def detections(self):
        return list(self.objects.values())

    def _overlaps_temp(self, item, xy, jitter_mm=0.0):
        return any(temp_slot_gap(self.layout, item, xy, cfg, jitter_mm) <= 0 for cfg in self.temp_footprints)

    def _put_in_home(self, stock, item):
        for name, limit in self.homes[item]:
            items = stock.setdefault(name, [])
            if len(items) < limit:
                items.append(item)
                return
        raise ValueError(f'검증 장면의 {item} 재고가 보관 용량을 초과했습니다')

    def _sample_seats(self, max_people=3, min_people=1):
        rng = self.np_random
        for _ in range(300):
            n = int(rng.integers(min_people, max_people + 1))
            anchors = rng.choice(len(SEAT_ANCHORS), n, replace=False)
            xy = np.array(SEAT_ANCHORS)[anchors] + rng.uniform(-SEAT_JITTER_MM, SEAT_JITTER_MM, (n, 2))
            if self.layout.get('table_rect_mm'):       # 실행과 같게: 식기가 식탁 안·팔 닿는 곳이 되도록 안쪽으로
                xy = np.array([self.planner.fit_seat(point, reach_margin=ITEM_JITTER_MM * 1.5) for point in xy])
            seats = {i: {'xy': point.tolist(), 'state': SEAT_DONE} for i, point in enumerate(xy, 1)}
            slots = self.planner.table_slots(seats)
            points = [point for _, _, point in slots]
            # 식기 지터(±ITEM_JITTER_MM)로 밀려나도 플래너가 닿고(반경 바깥쪽으로 밀어 검사)
            # 실행 금지 영역(temp 칸 + table_keepout_margin_mm)에 걸리지 않는 자리만 쓴다 — 플래너 판정과 같은 기준.
            if any(point is None or not self.planner.reachable(_push_out(point, ITEM_JITTER_MM * 1.5), item)
                   for _, item, point in slots):
                continue
            if any(self.planner.intersects_table_keepout(item, point, ITEM_JITTER_MM) for _, item, point in slots):
                continue
            # 11-30 상차림(숟가락·포크를 38 mm 간격으로 나란히): 수저끼리는 30 mm, 그 밖은 예전처럼 85 mm
            items = [item for _, item, _ in slots]
            if all(action_separation(a, b) >= (30 if {items[i], items[j]} <= {'spoon', 'fork'} else 85)
                   for i, a in enumerate(points) for j, b in enumerate(points[:i])):
                return seats
        raise ValueError('도달 가능하고 겹치지 않는 자리를 생성할 수 없습니다')

    def _sample_scene(self):
        rng = self.np_random
        self.seats = self._sample_seats()
        stock, objects = {}, {}
        config = self.planner.storage
        slots = self.planner.table_slots(self.seats)

        def add(item, xy):
            key = len(objects)
            objects[key] = {'id': key, 'cls': item, 'xyz': [float(xy[0]), float(xy[1]), 0.0], 'fill': 0.0}

        guaranteed = int(rng.integers(len(slots)))
        for i, (_, item, xy) in enumerate(slots):
            if item not in self.homes:
                continue
            if i == guaranteed or rng.random() < 0.55:
                xj, yj = np.asarray(xy) + rng.uniform(-ITEM_JITTER_MM, ITEM_JITTER_MM, 2)
                cls = 'bowl' if item in BOWL_TYPES and rng.random() < 0.24 else item
                add(cls, (xj, yj))
            else:
                self._put_in_home(stock, item)

        # Extra stock, including full stacks and a mix of compatible and incompatible layers.
        for name, cfg in config['stacks'].items():
            items = stock.setdefault(name, [])
            if rng.random() < 0.32:
                target = int(cfg['max']) if rng.random() < 0.35 else min(int(cfg['max']), len(items) + 1)
                items.extend([cfg['type']] * (target - len(items)))
        if rng.random() < 0.48:
            stacks = list(config['stacks'])
            source, dest = rng.choice(stacks, 2, replace=False)
            if stock[source] and len(stock[dest]) < config['stacks'][dest]['max']:
                stock[dest].append(stock[source].pop())
        if rng.random() < 0.33:
            name = rng.choice(list(config['stacks']))
            if len(stock[name]) < config['stacks'][name]['max']:
                stock[name].append('cup')
        for name in config['temp_slots']:
            if rng.random() < 0.12:
                stock[name] = [str(rng.choice(('cup', 'bowl', 'plate')))]
        for _ in range(int(rng.integers(0, 3))):
            for _ in range(12):
                xy = rng.uniform((390, -270), (750, 360))
                if all(action_separation(xy, d['xyz'][:2]) > 65 for d in objects.values()):
                    add(str(rng.choice(('cup', 'bowl', 'plate', 'spoon', 'fork'))), xy)
                    break
        if rng.random() < 0.045:
            add(str(rng.choice(('cup', 'plate', 'bowl'))), (830.0, float(rng.uniform(-300, 400))))

        self.storage = {name: stock[name] for name in sorted(stock) if stock[name]}
        self.objects = objects

    def _mixed_partial(self, demo_seat):
        if demo_seat is None:
            self.seats = self._sample_seats(max_people=2)
            storage = self.planner.storage
            options = []
            for rice_a, soup_a in product(range(4), repeat=2):
                a = (SOUP,) * soup_a + (RICE,) * rice_a
                b = (SOUP,) * (3 - soup_a) + (RICE,) * (3 - rice_a)
                compatible = all(bottom in storage['stack_on'].get(top, ())
                                 for stack in (a, b) for bottom, top in zip(stack, stack[1:]))
                if (compatible
                        and 0 < len(a) <= storage['stacks']['stack_A']['max']
                        and 0 < len(b) <= storage['stacks']['stack_B']['max']
                        and (len(set(a)) > 1 or len(set(b)) > 1)):
                    options.append((a, b))
            a, b = options[self.np_random.integers(len(options))]
        else:
            self.seats = {1: {'xy': list(demo_seat), 'state': EMPTY}}
            a, b = ((SOUP, RICE, RICE), (SOUP, SOUP, RICE)) if self.temp_footprints else DEMO_STACKS
        self.seats = {key: dict(seat, state=EMPTY) for key, seat in self.seats.items()}
        self.storage = {'stack_A': list(a), 'stack_B': list(b), 'stack_C': ['plate']}
        for kind in ('spoon', 'fork'):
            for _ in range(3):
                self._put_in_home(self.storage, kind)
        self.objects = {}

    def _contained_scene(self, scenario):
        rng = self.np_random
        demo = scenario == 'contained_demo'
        full = scenario == 'ood_full'
        variant = scenario == 'ood_inventory'
        if demo:
            self.seats = {i: {'xy': list(xy), 'state': SEAT_DONE} for i, xy in enumerate(CONTAINED_SEATS, 1)}
        elif full:
            self.seats = self._sample_seats(min_people=3)
        elif variant:
            self.seats = self._sample_seats(max_people=2)
        else:
            self.seats = self._sample_seats()
        n = len(self.seats)
        self.objects = {}

        def add(item, xy):
            i = len(self.objects)
            self.objects[i] = {'id': i, 'cls': item, 'xyz': [float(xy[0]), float(xy[1]), 0.0], 'fill': 0.0}
            return self.objects[i]

        placed = {}
        for seat, item, xy in self.planner.table_slots(self.seats):
            if variant and item in (RICE, SOUP) and seat != 1:
                continue
            placed[seat, item] = add(item, xy if demo else np.asarray(xy) + rng.uniform(-ITEM_JITTER_MM, ITEM_JITTER_MM, 2))

        def put_in(item, dish):
            item['xyz'] = list(dish['xyz'])
            if not demo and not full:
                offsets = rng.uniform(-12, 12, 2)
                item['xyz'][:2] = [float(a + b) for a, b in zip(item['xyz'][:2], offsets)]

        if demo:
            put_in(placed[1, 'spoon'], placed[1, SOUP])
            put_in(placed[2, 'fork'], placed[2, RICE])
        else:
            for seat in self.seats:
                for item in ('spoon', 'fork'):
                    if full or rng.random() < 0.5:
                        bowls = [placed[seat, kind] for kind in (RICE, SOUP) if (seat, kind) in placed]
                        if bowls:
                            put_in(placed[seat, item], bowls[rng.integers(len(bowls))])
            if rng.random() < 0.15:
                seat = int(rng.integers(1, n + 1))
                placed[seat, 'fork']['xyz'] = list(placed[seat, 'spoon']['xyz'])

        plate = placed['center', 'plate']
        if full and self.temp_footprints:
            placed[1, 'fork']['xyz'] = list(plate['xyz'])
        elif demo or full:
            add('fork', plate['xyz'])
        elif rng.random() < 0.30:
            put_in(placed[int(rng.integers(1, n + 1)), 'fork'], plate)

        stock = {'stack_A': [SOUP] * (3 - n), 'stack_B': [RICE] * (3 - n)}
        for kind, count in [('spoon', 3 - n), ('fork', 3 - n - int(demo))]:
            for _ in range(count):
                self._put_in_home(stock, kind)
        if variant:
            capacity = self.planner.storage['stacks']['stack_A']['max']
            stock['stack_A'] = [SOUP] * (capacity - 1) + [RICE]
            stock['stack_B'] = []
            stock['temp_1'] = ['cup']
            if not self.temp_footprints:
                stock['temp_2'] = ['cup']
        elif not demo and n < 3 and rng.random() < 0.5:
            # Mix meal leftovers without changing the available count or stacking constraints.
            move = int(rng.integers(1, 4 - n))
            room = self.planner.storage['stacks']['stack_A']['max'] - len(stock['stack_A'])
            move = min(move, room)                     # 11-30: 1인 장면에서 국그릇 더미가 4개가 되던 버그
            stock['stack_A'].extend(stock['stack_B'][-move:])
            del stock['stack_B'][-move:]
        self.storage = {slot: items for slot, items in stock.items() if items}

    def _demo_inventory_scene(self):
        """실제 재고만으로 만든 정리 → 세팅 장면. 식탁 위 식기는 자리 템플릿 근처(먹고 난 뒤),
        나머지는 보관 칸. 국·밥 더미는 stack_on 규칙 안에서 섞일 수 있고, 수저는 그릇·접시에 담길 수 있다."""
        rng = self.np_random
        self.seats = self._sample_seats()
        self.objects = {}

        def add(item, xy):
            i = len(self.objects)
            self.objects[i] = {'id': i, 'cls': item, 'xyz': [float(xy[0]), float(xy[1]), 0.0], 'fill': 0.0}
            return self.objects[i]

        left = dict(DEMO_INVENTORY)
        placed = {}
        slots = self.planner.table_slots(self.seats)
        guaranteed = int(rng.integers(len(slots)))
        for i, (seat, item, xy) in enumerate(slots):
            if left.get(item, 0) <= 0:
                continue
            if i == guaranteed or rng.random() < 0.7:
                xj = np.asarray(xy) + rng.uniform(-ITEM_JITTER_MM, ITEM_JITTER_MM, 2)
                placed[seat, item] = add(item, xj)
                left[item] -= 1
        # 수저가 같은 자리 그릇(또는 가운데 접시)에 담긴 경우
        for (seat, item), det in list(placed.items()):
            if item not in ('spoon', 'fork') or rng.random() >= 0.3:
                continue
            dishes = [placed[k] for k in ((seat, RICE), (seat, SOUP), ('center', 'plate')) if k in placed]
            if dishes:
                dish = dishes[int(rng.integers(len(dishes)))]
                det['xyz'][:2] = [float(a + b) for a, b in zip(dish['xyz'][:2], rng.uniform(-12, 12, 2))]

        stacks = self.planner.storage['stacks']
        on = self.planner.storage['stack_on']
        stock = {'stack_A': [SOUP] * left.pop(SOUP), 'stack_B': [RICE] * left.pop(RICE)}
        # 밥그릇 일부를 국그릇 더미 위로 (stack_on 이 허용하고 칸 여유가 있을 때)
        if stock['stack_A'] and stock['stack_B'] and SOUP in on.get(RICE, ()) and rng.random() < 0.5:
            move = int(rng.integers(1, len(stock['stack_B']) + 1))
            room = int(stacks['stack_A']['max']) - len(stock['stack_A'])
            move = min(move, room)
            if move > 0:
                stock['stack_A'].extend(stock['stack_B'][-move:])
                del stock['stack_B'][-move:]
        if left.pop('plate', 0):
            stock['stack_C'] = ['plate']
        for kind in ('spoon', 'fork'):
            for _ in range(left.pop(kind, 0)):
                self._put_in_home(stock, kind)
        self.storage = {slot: items for slot, items in stock.items() if items}

    # ------------------------------------------------------------------ 3g 예외 장면
    def _fits(self, allowed=()):
        """식탁 위 검출끼리 외곽이 겹치지 않는지(허용된 포갬 쌍 제외), 식탁 가장자리 안인지."""
        dets = self.detections
        edge = self.layout.get('table_edge_y_mm', -324.0)
        for i, a in enumerate(dets):
            ra = self.planner.footprint_radius(a['cls'])
            if a['cls'] not in ('spoon', 'fork') and a['xyz'][1] - ra < edge:
                return False
            for b in dets[i + 1:]:
                if {a['id'], b['id']} in allowed:
                    continue
                if a['cls'] in ('spoon', 'fork') or b['cls'] in ('spoon', 'fork'):
                    continue                           # 수저는 그릇 안·옆에 걸칠 수 있음
                gap = float(np.linalg.norm(np.subtract(a['xyz'][:2], b['xyz'][:2]))) - ra \
                    - self.planner.footprint_radius(b['cls'])
                if gap < -2.0:
                    return False
        return True

    def _exceptions_scene(self):
        """식사 뒤 정리→세팅. 위치 크게 변동(E1), 포갬(E2), 파지점 틈 부족(E3), 컵(E7) 중 1~3가지."""
        rng = self.np_random
        self._demo_inventory_scene()
        dets = list(self.objects.values())
        bowls = [d for d in dets if d['cls'] in (RICE, SOUP)]
        plates = [d for d in dets if d['cls'] == 'plate']
        kinds = [k for k in ('shift', 'stack', 'tight', 'cup') if rng.random() < 0.5] or ['shift']
        self.exception_kinds = tuple(kinds)
        allowed = set()
        if 'shift' in kinds:
            sigma = float(rng.uniform(40.0, 100.0))
            for d in dets:                             # 사람이 식기를 손 닿는 범위 밖으로 멀리 밀지는 않는다고 본다
                for _ in range(6):
                    moved = [float(v + rng.normal(0, sigma)) for v in d['xyz'][:2]]
                    if self.planner.reachable(moved, d['cls']):
                        d['xyz'][:2] = moved
                        break
            if len(bowls) >= 2 and rng.random() < 0.2:
                a, b = rng.choice(len(bowls), 2, replace=False)
                bowls[a]['xyz'][:2], bowls[b]['xyz'][:2] = list(bowls[b]['xyz'][:2]), list(bowls[a]['xyz'][:2])
        if 'stack' in kinds:
            pairs = [(t, u) for t in bowls for u in bowls + plates if t is not u
                     and (u['cls'] == 'plate' or (t['cls'], u['cls']) in ((RICE, SOUP), (SOUP, RICE), (RICE, RICE)))]
            if pairs:
                top, bottom = pairs[int(rng.integers(len(pairs)))]
                off = rng.uniform(-6, 6, 2) if bottom['cls'] != 'plate' else rng.uniform(-30, 30, 2)
                top['xyz'][:2] = [float(v + o) for v, o in zip(bottom['xyz'][:2], off)]
                known = rng.random() < 0.8
                top['xyz'][2] = 30.0 if known else 0.0
                bottom['xyz'][2] = 0.0
                allowed.add(frozenset((top['id'], bottom['id'])))
                for d in dets:                         # 위 그릇에 담겨 있던 수저도 같이 따라감
                    if d['cls'] in ('spoon', 'fork') and np.linalg.norm(np.subtract(d['xyz'][:2], bottom['xyz'][:2])) < 15:
                        d['xyz'][:2] = [float(v + 40) for v in d['xyz'][:2]]
        if 'tight' in kinds:
            dishes = [d for d in bowls + plates]
            if dishes:
                target = dishes[int(rng.integers(len(dishes)))]
                c = np.asarray(target['xyz'][:2], float)
                grip = self.planner._grip_points(target['cls'], c)[0]
                movers = [d for d in dets if d is not target and d['cls'] in ('spoon', 'fork', RICE, SOUP)]
                if movers:
                    m = movers[int(rng.integers(len(movers)))]
                    toward = grip - c
                    toward = toward / (np.linalg.norm(toward) + 1e-9)
                    side = np.array([-toward[1], toward[0]]) * float(rng.uniform(-40, 40))
                    gap = float(rng.uniform(0.0, 15.0))
                    rm = self.planner.footprint_radius(m['cls']) if m['cls'] not in ('spoon', 'fork') else 20.0
                    m['xyz'][:2] = (grip + toward * (rm + gap) + side).tolist()
        if 'cup' in kinds:
            for _ in range(10):
                xy = rng.uniform((300, -250), (650, 300))
                if all(np.linalg.norm(xy - np.asarray(d['xyz'][:2])) > 120 for d in dets):
                    i = len(self.objects)
                    self.objects[f'cup{i}'] = {'id': f'cup{i}', 'cls': 'cup', 'xyz': [float(xy[0]), float(xy[1]), 0.0],
                                               'fill': 0.0}
                    break
        return self._fits({frozenset(p) for p in allowed})

    def _exceptions_set_scene(self):
        """세팅 시작 때 자리 칸을 막은 물체(E6): 다른 종류 그릇·컵·수저 1~2개."""
        rng = self.np_random
        self._mixed_partial(None)
        slots = [(k, item, xy) for k, item, xy in self.planner.table_slots(self.seats) if xy is not None]
        if not slots:
            return False
        for _ in range(int(rng.integers(1, 3))):
            k, item, xy = slots[int(rng.integers(len(slots)))]
            cls = str(rng.choice(('cup', 'spoon', 'fork', RICE if item != RICE else SOUP)))
            i = len(self.objects)
            self.objects[f'obs{i}'] = {'id': f'obs{i}', 'cls': cls,
                                       'xyz': [float(xy[0] + rng.uniform(-15, 15)), float(xy[1] + rng.uniform(-15, 15)), 0.0],
                                       'fill': 0.0}
        return self._fits()

    def _small_clear(self):
        rng = self.np_random
        self.seats = {}
        self.storage = {}
        self.objects = {}
        count = int(rng.integers(1, 3))
        for i in range(count):
            self.objects[i] = dict(id=i, cls=str(rng.choice(self.planner.clear_classes)),
                                   xyz=[580.0 + 80 * i, float(rng.uniform(-180, 180)), 0.0], fill=0.0)
        if count == 2 and rng.random() < 0.5:
            self.objects[0]['cls'] = str(rng.choice((RICE, SOUP, 'bowl', 'plate')))
            self.objects[1].update(cls=str(rng.choice(('spoon', 'fork'))), xyz=list(self.objects[0]['xyz']))

    def __call__(self, obs, candidates):
        self.policy_obs = obs
        self.candidates = candidates
        return -1

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        demo_seat = (options or {}).get('demo_seat')
        scenario = 'mixed_partial' if demo_seat is not None else self.scenario
        if scenario == 'training_3b':
            scenario = 'mixed_partial' if self.np_random.random() < MIXED_PARTIAL_SHARE else 'original'
        if scenario == 'training_3c':
            roll = self.np_random.random()
            scenario = 'contained' if roll < 0.4 else 'mixed_partial' if roll < 0.7 else 'original'
        if scenario == 'training_3f':
            roll, acc = self.np_random.random(), 0.0
            for name, share in TASK3F_PROPORTIONS.items():
                acc += share
                if roll < acc:
                    scenario = name
                    break
        if scenario == 'training_3g':
            roll, acc = self.np_random.random(), 0.0
            for name, share in TASK3G_PROPORTIONS.items():
                acc += share
                if roll < acc:
                    scenario = name
                    break
        mixed = scenario in ('mixed_partial', 'exceptions_set')
        self.clear_only = scenario in ('ood_small', 'contained_demo')
        for _ in range(100):
            if scenario == 'exceptions':
                if not self._exceptions_scene():
                    continue
            elif scenario == 'exceptions_set':
                if not self._exceptions_set_scene():
                    continue
            elif mixed:
                self._mixed_partial(demo_seat)
            elif scenario == 'original':
                self._sample_scene()
            elif scenario == 'ood_small':
                self._small_clear()
            elif scenario == 'demo_inventory':
                self._demo_inventory_scene()
            else:
                self._contained_scene(scenario)
            slots = self.planner.table_slots(self.seats)
            if (any(xy is not None and self._overlaps_temp(item, xy) for _, item, xy in slots)
                    or any(self._overlaps_temp(d['cls'], d['xyz'][:2]) for d in self.detections)):
                if demo_seat is not None or scenario == 'contained_demo':
                    raise ValueError('고정 시연의 식기와 임시 칸이 겹칩니다')
                continue
            self.mode = 'set_table' if mixed else 'clear'
            self.history = History()
            self.set_dets = self.detections if mixed else None
            self.phase_actions = 0
            self.phase_status = {}
            self.terminated = False
            self.actions = self.relocates = self.buried_depth = 0
            self.clear_temp = 0
            self.nudges = 0
            self.nudge_short = False
            self.shield_violations = 0
            temp_slots = self.planner.storage.get('temp_slots') or {}
            self.initial_temp_stock = {slot: [slot in temp_slots] * len(stock)
                                       for slot, stock in self.storage.items()}
            self.initial_temp_detections = set()
            self.distance_mm = 0.0
            self.policy_calls = self.truncation_states = self.dropped_candidates = 0
            if self._plan().status == ACT:
                return self.vector.copy(), self._info()
        raise ValueError("첫 동작이 있는 상태를 생성할 수 없습니다")

    def _plan(self):
        dets = self.detections if self.mode == 'clear' else self.set_dets
        confirmed = {name: [] for name in self.planner.fixed_utensil_slots} | self.storage
        storage = dict(sorted(confirmed.items()))
        result = self.planner.next_action(dets, storage, seats=self.seats,
                                          mode=self.mode, history=self.history)
        if self.mode == 'clear':
            self.history.prev_dets = [dict(d) for d in dets]
        if result.status == ACT:
            self.rule_action = result.action
            self.policy_calls += 1
            excess = max(0, len(self.candidates) - self.K)
            self.truncation_states += bool(excess)
            self.dropped_candidates += excess
            self.vector, self.mask = encode(self.policy_obs, self.candidates, self.K, version=self.feature_version)
        else:
            self.rule_action = None
            self.candidates = []
            self.policy_obs = None
            self.mask = np.zeros(self.K, dtype=bool)
            self.vector = np.zeros(self.observation_space.shape, dtype=np.float32)
        return result

    def _apply(self, action):
        # Mirror Executor._after_pick/_after_place for a successful pick and place.
        self.history.picked.append((action.item, list(action.src_xy)))
        if action.kind == 'nudge':                     # 3g: 들지 않고 밀기. 거리 오차, 5% 덜 밀림
            det = self.objects[action.det['id']]
            u = np.asarray(action.nudge_vec, float)
            short = self.np_random.random() < NUDGE_SHORT_PROB
            mm = action.nudge_mm * (0.5 if short else 1.0) + float(self.np_random.normal(0.0, NUDGE_NOISE_MM))
            det['xyz'][:2] = (np.asarray(det['xyz'][:2], float) + mm * u).tolist()
            self.nudge_short = short
            self.nudges += 1
            return
        if action.det is None:
            source = self.storage[action.src]
            assert source[-1] == action.item
            source.pop()
            was_in_temp = self.initial_temp_stock[action.src].pop()
            if not source:
                del self.storage[action.src]
                del self.initial_temp_stock[action.src]
        else:
            det_id = action.det['id']
            self.objects.pop(det_id)
            was_in_temp = det_id in self.initial_temp_detections
            self.initial_temp_detections.discard(det_id)
            if self.mode == 'set_table':               # 3g E6: 세팅 중 자리 장애물을 치움 → 다시 관찰
                self.set_dets = self.detections
        if action.dst_site in ('stack', 'holder', 'temp'):
            self.storage.setdefault(action.dst, []).append(action.item)
            self.initial_temp_stock.setdefault(action.dst, []).append(was_in_temp)
            self.clear_temp += action.dst_site == 'temp' and action.kind != 'relocate'
        elif action.det is None and action.kind == 'move':
            prefix = action.dst.split(':', 1)[0]
            seat = int(prefix[4:]) if prefix.startswith('seat') else prefix
            det_id = f'placed:2:{len(self.history.placed)}'
            self.history.placed.add((seat, action.item))
            self.objects[det_id] = {'id': det_id, 'cls': action.item, 'xyz': [*action.dst_xy, 0.0], 'fill': 0.0}
            if was_in_temp:
                self.initial_temp_detections.add(det_id)

    def temp_metrics(self):
        temp_slots = self.planner.storage.get('temp_slots') or {}
        return dict(clear_temp=self.clear_temp,
                    end_temp=sum(not original for slot in temp_slots
                                 for original in self.initial_temp_stock.get(slot, ())))

    def _buried_depth(self):
        storable = self.planner.storable()
        occupied = self.planner.seat_occupancy(self.detections, self.seats)
        needed = Counter(item for seat, item, _ in self.planner.table_slots(self.seats)
                         if item in storable and occupied.get((seat, item)) != item)
        total = 0
        for item, count in needed.items():
            depths = []
            for name, stack in self.storage.items():
                cfg = self.planner.location(name)
                if cfg and self.planner.reachable(cfg['pos']):
                    blockers = 0
                    for entry in reversed(stack):
                        if entry == item:
                            depths.append(blockers)
                        else:
                            blockers += 1
            total += sum(sorted(depths)[:count])
        return total

    def action_masks(self):
        return self.mask.copy()

    def _info(self):
        return dict(mode=self.mode, status=dict(self.phase_status), actions=self.actions, relocates=self.relocates,
                    nudges=getattr(self, 'nudges', 0), shield_violations=getattr(self, 'shield_violations', 0),
                    distance_mm=self.distance_mm, buried_depth=self.buried_depth, policy_calls=self.policy_calls,
                    truncated_states=self.truncation_states, dropped_candidates=self.dropped_candidates,
                    **self.temp_metrics())

    def step(self, action):
        if self.terminated:
            raise RuntimeError('종료된 에피소드는 reset이 필요합니다')
        if not self.action_space.contains(action) or not self.mask[action]:
            # Gym's generic checker samples without a mask. No state transition for an invalid action.
            self.phase_status[self.mode] = BLOCKED
            self.terminated = True
            self.mask[:] = False
            return self.vector.copy(), -BLOCKED_COST, True, False, self._info()

        return self.step_action(self.candidates[action])

    def _audit_shield(self, action):
        """3g G3: 쉴드가 막아야 할 행동이 실제로 실행되는지 센다(설계상 0이어야 함)."""
        if action.det is None:
            return 0
        dets = self.detections
        under, unknown = self.planner.dish_stacks(dets)
        bad = action.kind != 'nudge' and any(d is action.det or d.get('id') == action.det.get('id')
                                             for d in dets if id(d) in under | unknown)
        if action.kind == 'nudge':
            c = np.asarray(action.src_xy, float)
            radial = c / (np.linalg.norm(c) + 1e-9)
            bad = bad or float(np.dot(np.asarray(action.nudge_vec, float), radial)) > \
                float(self.planner.nudge_cfg.get('outward_max_dot', 0.3)) + 1e-9
        return int(bool(bad))

    def step_action(self, selected):
        """Apply a candidate selected by a comparison planner that sees the full list."""
        self.shield_violations += self._audit_shield(selected)
        distance = action_distance(selected)
        relocated = selected.kind == 'relocate'
        self._apply(selected)
        self.actions += 1
        self.phase_actions += 1
        self.relocates += relocated
        self.distance_mm += distance
        reward = -ACTION_COST - distance / DISTANCE_MM - RELOCATE_COST * relocated
        if self.mode == 'clear' and selected.dst_site == 'temp' and not relocated:
            reward -= self.clear_temp_cost
        if selected.kind == 'nudge':
            reward -= NUDGE_EXTRA_COST + NUDGE_SHORT_COST * self.nudge_short
        result = self._plan() if self.phase_actions < self.max_phase_actions else PlanResult(BLOCKED, reason='max_steps')
        if self.mode == 'clear' and result.status != ACT and not self.clear_only:
            self.phase_status['clear'] = result.status
            if result.status != DONE:
                reward -= BLOCKED_COST
            self.buried_depth = self._buried_depth()
            reward -= BURIAL_COST * self.buried_depth
            self.mode = 'set_table'
            self.seats = {key: dict(seat, state=EMPTY) for key, seat in self.seats.items()}
            self.history = History()
            self.phase_actions = 0
            self.set_dets = self.detections
            result = self._plan()
        if result.status != ACT:
            self.phase_status[self.mode] = result.status
            self.terminated = True
            self.mask[:] = False
            if result.status == DONE and self.phase_status.get('clear', DONE) == DONE:
                reward += COMPLETE_REWARD
            elif result.status != DONE:
                reward -= BLOCKED_COST
        return self.vector.copy(), float(reward), self.terminated, False, self._info()


def _push_out(xy, mm):
    p = np.asarray(xy[:2], float)
    r = float(np.linalg.norm(p))
    return p if r == 0 else p * (r + mm) / r


def action_separation(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))
