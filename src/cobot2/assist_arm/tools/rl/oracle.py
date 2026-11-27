"""Bounded depth-first search of planner candidates for minimum move count."""

from collections import Counter, defaultdict
from functools import lru_cache

from assist_arm.execution.table_planner import ACT, DONE, EATING, History, TablePlanner


class CandidateCapture:
    rule_ordered_candidates = True

    def __call__(self, obs, candidates):
        self.candidates = candidates
        return -1


class SearchPlanner(TablePlanner):
    """Cache scene geometry. Candidate generation is inherited unchanged."""

    def __init__(self, layout, workspace, capture, protected):
        super().__init__(layout, workspace, capture)
        self.protected = protected
        self._reach = {}
        self._slots = {}
        self.stationary_occupancy = None

    def reachable(self, xy):
        key = tuple(xy[:2])
        if key not in self._reach:
            self._reach[key] = super().reachable(xy)
        return self._reach[key]

    def table_slots(self, seats, rack_only=True):
        if rack_only not in self._slots:
            self._slots[rack_only] = super().table_slots(seats, rack_only)
        return self._slots[rack_only]

    def seat_occupancy(self, dets, seats):
        if self.stationary_occupancy is None:
            return super().seat_occupancy(dets, seats)
        return self.stationary_occupancy

    def _policy_obs(self, mode, *args, **kwargs):
        return {'mode': mode}

    def _protect_destinations(self, candidates):
        return super()._protect_destinations(candidates) if self.protected else candidates


def _stock_key(storage):
    return tuple(sorted((name, tuple(items)) for name, items in storage.items() if items))


def solve(env, incumbent=None, *, protected=False):
    """Return an optimal completed action sequence, or None if completion is impossible.

    Search sees all planner candidates and the executor's phase limit.
    The protected variant supplies feasible demonstrations to the policy.
    A completed incumbent can only supply an upper bound.
    """
    capture = CandidateCapture()
    planner = SearchPlanner(env.layout, env.planner.workspace, capture, protected)
    seats = env.seats
    initial = tuple(env.detections)
    initial_storage = _stock_key(env.storage)
    targets = tuple(i for i, d in enumerate(initial)
                    if d['cls'] in planner.clear_classes and
                    seats.get(planner.nearest_seat(d['xyz'][:2], seats), {}).get('state') != EATING)
    target_ids = set(targets)
    set_dets = [d for i, d in enumerate(initial) if i not in target_ids] if env.mode == 'clear' else list(initial)
    occupied = planner.seat_occupancy(set_dets, seats)
    planner.stationary_occupancy = occupied
    storable = planner.storable()
    slots = [(key, item, xy) for key, item, xy in planner.table_slots(seats) if item in storable]
    missing = {(key, item) for key, item, _ in slots if occupied.get((key, item)) != item}
    if any(not planner.reachable(initial[i]['xyz']) for i in targets) and env.mode == 'clear':
        return None
    if any((key, item) in missing and ((key, item) in occupied or xy is None or not planner.reachable(xy))
           for key, item, xy in slots):
        return None
    available = Counter(item for _, items in initial_storage for item in items)
    groups = defaultdict(list)
    if env.mode == 'clear':
        for i in targets:
            groups[planner.classify(initial[i], seats)].append(i)
        available.update({item: len(indices) for item, indices in groups.items()})
    if Counter(item for _, item in missing) - available:
        return None

    item_order = tuple(groups)
    source_group = {id(initial[i]): index for index, item in enumerate(item_order) for i in groups[item]}
    remaining = tuple(len(groups[item]) for item in item_order)
    phase_limit = env.max_phase_actions
    lower = sum(remaining) + len(missing)
    upper = len(incumbent) if incumbent is not None else (phase_limit - 1) * (2 if env.mode == 'clear' else 1)
    config = planner.storage
    places = [(group, name, cfg) for group in ('stacks', 'holders', 'temp_slots')
              for name, cfg in config[group].items() if planner.reachable(cfg['pos'])]
    stackable = {cfg['type'] for cfg in config['stacks'].values()}

    @lru_cache(maxsize=32768)
    def clear_capacity(remaining, stock_key):
        """Optimistically allocate space, allowing compatible intermediate tops."""
        stock = dict(stock_key)
        available_types = {item for item, n in zip(item_order, remaining) if n}
        possible = Counter()
        total = 0
        for group, name, cfg in places:
            current = stock.get(name, ())
            free = int(cfg.get('max', 1 if group == 'temp_slots' else 4)) - len(current)
            if free <= 0:
                continue
            if group == 'temp_slots':
                if not current:
                    possible.update(available_types)
                    total += 1
            elif group == 'holders':
                item = cfg['type']
                if all(old == item for old in current):
                    possible[item] += free
                    total += free
            elif not current:
                possible.update({item: free if item in stackable else 1 for item in available_types})
                total += free
            else:
                tops = {current[-1]}
                reachable_tops = set()
                for _ in range(free):
                    tops = {item for item in available_types & stackable
                            if tops.intersection(config['stack_on'].get(item, (item,)))}
                    reachable_tops.update(tops)
                possible.update({item: free for item in reachable_tops})
                if reachable_tops:
                    total += free
        return sum(remaining) <= total and all(n <= possible[item] for item, n in zip(item_order, remaining))

    @lru_cache(maxsize=4096)
    def needed(placed):
        return Counter(item for _, item in missing - placed)

    @lru_cache(maxsize=32768)
    def unblock_lower_bound(remaining, stock_key, placed):
        demand = needed(placed)
        accessible = Counter(dict(zip(item_order, remaining)))
        for _, storage in stock_key:
            for item in reversed(storage):
                if not demand[item]:
                    break
                accessible[item] += 1
        # Count at most one mandatory unblock. Ignore competition for storage
        # and let every uncleared item be directly accessible in the relaxation.
        return int(bool(demand - accessible))

    @lru_cache(maxsize=32768)
    def plan(mode, remaining, stock_key, placed):
        storage = dict(stock_key)
        dets = set_dets
        if mode == 'clear':
            indices = sorted(groups[item][-count] for item, count in zip(item_order, remaining) if count)
            dets = [initial[i] for i in indices] + set_dets
        res = planner.next_action(dets, storage, seats=seats, mode=mode, history=History(placed=set(placed)))
        return res.status, tuple(capture.candidates) if res.status == ACT else ()

    @lru_cache(maxsize=262144)
    def search(mode, remaining, stock_key, placed, budget, phase_used):
        min_moves = sum(remaining) + len(missing - placed)
        if phase_used >= phase_limit or min_moves > budget:
            return None
        if min_moves == budget and unblock_lower_bound(remaining, stock_key, placed):
            return None
        if mode == 'clear' and not clear_capacity(remaining, stock_key):
            return None
        status, actions = plan(mode, remaining, stock_key, placed)
        if status == DONE:
            return () if mode == 'set_table' else search('set_table', (), stock_key, placed, budget, 0)
        if status != ACT or budget == 0:
            return None
        seen = set()
        for action in actions:
            # With fixed seats and exact observations, reachable detections
            # classified to the same item have identical storage transitions.
            identity = (action.item, action.src if action.det is None else 'table', action.dst)
            if identity in seen:
                continue
            seen.add(identity)
            left, done = remaining, placed
            stock = dict(stock_key)
            if action.det is not None:
                group = source_group[id(action.det)]
                left = tuple(n - (i == group) for i, n in enumerate(remaining))
            else:
                stock[action.src] = stock[action.src][:-1]
            if action.dst_site == 'table':
                prefix = action.dst.split(':', 1)[0]
                seat = int(prefix[4:]) if prefix.startswith('seat') else prefix
                done = placed | {(seat, action.item)}
            else:
                stock[action.dst] = (*stock.get(action.dst, ()), action.item)
            trail = search(mode, left, _stock_key(stock), done, budget - 1, phase_used + 1)
            if trail is not None:
                return (action, *trail)
        return None

    for budget in range(lower, upper + int(incumbent is None)):
        path = search(env.mode, remaining, initial_storage, frozenset(), budget, 0)
        if path is not None:
            return path
    return incumbent
