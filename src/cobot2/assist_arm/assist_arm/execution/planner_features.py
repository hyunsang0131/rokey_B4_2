"""Fixed-width policy input shared by training and task_manager."""

from collections import Counter

import numpy as np

from assist_arm.execution.table_planner import _destination_rank

DEFAULT_K = 32
FEATURE_VERSION = 1
TASK3B_FEATURE_VERSION = 2
TASK3C_FEATURE_VERSION = 3
TASK3E_FEATURE_VERSION = 4
TASK3G_FEATURE_VERSION = 5     # 3g: 밀기·포갬 위·자리 장애물 열 8개, K=48
TASK3G_K = 48
SUPPORTED_FEATURE_VERSIONS = (FEATURE_VERSION, TASK3B_FEATURE_VERSION, TASK3C_FEATURE_VERSION, TASK3E_FEATURE_VERSION,
                              TASK3G_FEATURE_VERSION)
TASK3G_EXTRA = 8
DISTANCE_MM = 1000.0
HEIGHT_MM = 100.0
COUNT_SCALE = 4.0
TABLE_COUNT_SCALE = 16.0
RANK_SCALE = 3.0
ITEMS = ('rice_bowl', 'soup_bowl', 'bowl', 'plate', 'cup', 'spoon', 'fork', 'chopsticks',
         'side_dish', 'side_dish_bowl', 'other')
ITEM_INDEX = {item: index for index, item in enumerate(ITEMS)}
N_ITEMS = len(ITEMS)
SITE_GROUPS = (('stacks', 3), ('holders', 2), ('temp_slots', 4))
TASK3E_SITE_GROUPS = (('stacks', 3), ('holders', 6), ('temp_slots', 2))
N_STORAGE = sum(capacity for _, capacity in SITE_GROUPS)
STORAGE_TYPES = tuple(index for index, (_, width) in enumerate(SITE_GROUPS) for _ in range(width))
MAX_SEATS = 3
N_DEST = N_STORAGE + MAX_SEATS + 2  # center and other table destinations
STORAGE_WIDTH = 2 * N_ITEMS + 1
GLOBAL_WIDTH = 2 + N_STORAGE * STORAGE_WIDTH + (MAX_SEATS + 2) * N_ITEMS + 1
CANDIDATE_WIDTH = N_ITEMS + 4 + N_DEST + 6


def _site_groups(version):
    return TASK3E_SITE_GROUPS if version >= TASK3E_FEATURE_VERSION else SITE_GROUPS


def global_width(version):
    slots = sum(capacity for _, capacity in _site_groups(version))
    return GLOBAL_WIDTH + (slots - N_STORAGE) * STORAGE_WIDTH


def candidate_width(version):
    if version == FEATURE_VERSION:
        return CANDIDATE_WIDTH
    if version == TASK3B_FEATURE_VERSION:
        return CANDIDATE_WIDTH + N_STORAGE + 1
    if version == TASK3C_FEATURE_VERSION:
        return candidate_width(TASK3B_FEATURE_VERSION) + 3
    if version == TASK3E_FEATURE_VERSION:
        slots = sum(capacity for _, capacity in TASK3E_SITE_GROUPS)
        return candidate_width(TASK3C_FEATURE_VERSION) + 2 * (slots - N_STORAGE)
    if version == TASK3G_FEATURE_VERSION:
        return candidate_width(TASK3E_FEATURE_VERSION) + TASK3G_EXTRA
    raise ValueError(f'지원하지 않는 특징 버전: {version}')


def _item_index(item):
    return ITEM_INDEX.get(item, ITEM_INDEX['other'])


def action_distance(action):
    return float(np.linalg.norm(np.subtract(action.dst_xy, action.src_xy)))


def _storage_sites(config, groups):
    for group, width in groups:
        sites = sorted((config.get(group) or {}).items())
        if len(sites) > width:
            raise ValueError(f'정책이 지원하는 보관 자리 수 초과: {group}')
        yield from sites
        yield from [(None, {})] * (width - len(sites))


def encode(obs, cands, K=DEFAULT_K, *, version=FEATURE_VERSION):
    """Encode the first K rule-ordered candidates. Padding stays zero and masked."""
    if K < 1:
        raise ValueError('K must be positive')
    config = obs.get('storage_config', {})
    storage = obs['storage']
    groups = _site_groups(version)
    sites = list(_storage_sites(config, groups))
    storage_width = len(sites)
    storage_types = tuple(index for index, (_, count) in enumerate(groups) for _ in range(count))
    context_width = global_width(version)
    base_width = CANDIDATE_WIDTH + storage_width - N_STORAGE
    site_index = {name: i for i, (name, _) in enumerate(sites) if name is not None}
    seat_keys = sorted(obs.get('seats', {}))
    if len(seat_keys) > MAX_SEATS:
        raise ValueError('정책이 지원하는 식탁 자리 수 초과')
    seat_index = {key: i for i, key in enumerate(seat_keys)}
    seat_names = {f'seat{key}': i for key, i in seat_index.items()}

    width = candidate_width(version)
    vector = np.zeros(context_width + K * width, dtype=np.float32)
    vector[int(obs['mode'] == 'set_table')] = 1.0
    stock = vector[2:2 + storage_width * STORAGE_WIDTH].reshape(storage_width, STORAGE_WIDTH)
    for index, (name, site_cfg) in enumerate(sites):
        if name is None:
            continue
        items = storage.get(name, ())
        for item, count in Counter(items).items():
            stock[index, _item_index(item)] += count / COUNT_SCALE
        if items:
            stock[index, N_ITEMS + _item_index(items[-1])] = 1.0
        limit = int(site_cfg.get('max', 1 if name in (config.get('temp_slots') or {}) else 4))
        stock[index, -1] = max(0, limit - len(items)) / COUNT_SCALE

    need_start = 2 + storage_width * STORAGE_WIDTH
    for seat, item in obs.get('remaining', ()):
        if seat == 'center':
            vector[context_width - 1] = 1.0
        elif seat in seat_index:
            vector[need_start + seat_index[seat] * N_ITEMS + _item_index(item)] = 1.0
    count_start = need_start + MAX_SEATS * N_ITEMS
    for det in obs.get('dets') or ():
        vector[count_start + _item_index(det['cls'])] += 1.0 / TABLE_COUNT_SCALE
    if obs.get('holding'):
        vector[count_start + N_ITEMS + _item_index(obs['holding'])] = 1.0

    mask = np.zeros(K, dtype=bool)
    mask[:min(K, len(cands))] = True
    candidates = vector[context_width:].reshape(K, width)
    heights = config.get('stack_height_mm', {})
    reachable = obs.get('reachable')
    needed = Counter(item for _, item in obs.get('remaining', ()))
    for row, action in zip(candidates, cands[:K]):
        row[_item_index(action.item)] = 1.0
        source = site_index.get(action.src)
        row[N_ITEMS + (3 if source is None else storage_types[source])] = 1.0
        destination = site_index.get(action.dst)
        if destination is None:
            prefix = action.dst.split(':', 1)[0]
            destination = storage_width + seat_names.get(
                prefix, MAX_SEATS if prefix == 'center' else MAX_SEATS + 1)
        row[N_ITEMS + 4 + destination] = 1.0
        height = 0.0
        if action.dst_site == 'stack':
            destination_stock = storage.get(action.dst, ())
            if version >= TASK3E_FEATURE_VERSION and destination_stock:
                stack = [*destination_stock, action.item]
                height = sum(heights.get(above, {}).get(below, 0.0) for below, above in zip(stack, stack[1:]))
            else:
                height = sum(float(heights.get(item, 15.0)) for item in destination_stock)
        stack_type = (config.get('stacks') or {}).get(action.dst, {}).get('type')
        rank = _destination_rank(action.item, action.dst_site, action.dst_top_type, stack_type)
        in_reach = reachable is None or (reachable(action.src_xy) and reachable(action.dst_xy))
        row[base_width - 6:base_width] = (
            rank / RANK_SCALE, action.kind == 'relocate', action.source_depth / COUNT_SCALE,
            action_distance(action) / DISTANCE_MM, height / HEIGHT_MM, in_reach)
        if version >= TASK3B_FEATURE_VERSION and source is not None:
            row[base_width + source] = 1.0
            stock_before = storage.get(action.src, ())
            if len(stock_before) >= 2:
                next_item = stock_before[-2]
                consumed = action.dst_site == 'table' and action.item == next_item
                row[base_width + storage_width] = needed[next_item] > int(consumed)
        if version >= TASK3C_FEATURE_VERSION:
            count = action.contained_count
            end = candidate_width(min(version, TASK3E_FEATURE_VERSION))
            row[end - 3:end] = count == 1, bool(action.contained_in), max(0, count - 1) / 2.0
        if version >= TASK3G_FEATURE_VERSION:
            end = candidate_width(TASK3E_FEATURE_VERSION)
            nudge = action.kind == 'nudge'
            ux, uy = (action.nudge_vec or (0.0, 0.0)) if nudge else (0.0, 0.0)
            clip = lambda v: float(np.clip(v, -50.0, 150.0)) / 100.0  # noqa: E731
            row[end:end + TASK3G_EXTRA] = (
                nudge, ux, uy, action.nudge_mm / 100.0,
                clip(action.gap_before) if nudge else 0.0, clip(action.gap_after) if nudge else 0.0,
                action.was_top, action.kind == 'clear_obstacle')
    return vector, mask
