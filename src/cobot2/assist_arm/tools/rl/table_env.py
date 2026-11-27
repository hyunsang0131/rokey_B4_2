"""Symbolic clear → set_table environment. No ROS or robot connection."""

from collections import Counter
from itertools import product
from pathlib import Path

import gymnasium as gym
import numpy as np
import yaml
from gymnasium import spaces

from assist_arm.execution.planner_features import (
    DEFAULT_K, DISTANCE_MM, FEATURE_VERSION, TASK3E_FEATURE_VERSION, action_distance, candidate_width, global_width, encode,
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
SEAT_ANCHORS = ((605.0, -175.0), (615.0, 225.0), (340.0, 80.0))
RICE, SOUP = 'rice_bowl', 'soup_bowl'
DEMO_STACKS = ((SOUP, SOUP, RICE, RICE), (SOUP, RICE))
MIXED_PARTIAL_SHARE = 0.60
TASK3C_PROPORTIONS = {'contained': 0.4, 'mixed_partial': 0.3, 'original': 0.3}
# 작업 3f: 실제 시연 재고(국·밥·숟가락·포크 각 3, 접시 1, 컵 없음)를 주 분포로. 근거: 3e 기존 분포 실패의 다수가
# 재고에 없는 컵·종류 미상 그릇의 no_space 였음 (CLAUDE_REVIEW 3e 최종 검토).
TASK3F_PROPORTIONS = {'demo_inventory': 0.40, 'contained': 0.25, 'mixed_partial': 0.20, 'original': 0.15}
DEMO_INVENTORY = {'soup_bowl': 3, 'rice_bowl': 3, 'spoon': 3, 'fork': 3, 'plate': 1}
CONTAINED_SEATS = ((600.0, -170.0), (600.0, 230.0))
SEAT_JITTER_MM = 24.0
ITEM_JITTER_MM = 9.0


class TableEnv(gym.Env):
    metadata = {'render_modes': []}
    rule_ordered_candidates = True
    max_phase_actions = MAX_PHASE_ACTIONS

    def __init__(self, layout=None, K=DEFAULT_K, scenario='original', feature_version=None,
                 clear_temp_cost=0.0):
        if layout is None:
            layout = yaml.safe_load(LAYOUT_PATH.read_text())
        self.layout = layout
        self.K = K
        self.planner = TablePlanner(layout, layout['planner_workspace'], policy=self)
        default_version = TASK3E_FEATURE_VERSION if self.planner.fixed_utensil_slots else FEATURE_VERSION
        self.feature_version = default_version if feature_version is None else feature_version
        self.clear_temp_cost = clear_temp_cost
        if scenario not in ('original', 'mixed_partial', 'training_3b', 'training_3c', 'training_3f', 'contained',
                             'ood_full', 'ood_inventory', 'ood_small', 'contained_demo', 'demo_inventory'):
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
            if all(action_separation(a, b) >= 85 for i, a in enumerate(points) for b in points[:i]):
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
        mixed = scenario == 'mixed_partial'
        self.clear_only = scenario in ('ood_small', 'contained_demo')
        for _ in range(100):
            if mixed:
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

    def step_action(self, selected):
        """Apply a candidate selected by a comparison planner that sees the full list."""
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
