"""인식 기하 정확도 검증(C3) 장면 목록. 각 장면은 사람이 놓을 물체와 정답(베이스 좌표)을 가진다.

정답 높이 z_top 은 실측 포갬 높이표(table_layout.yaml stack_height_mm, 2026-11-28)로 계산한다.
수저 정답 yaw 는 '손잡이 끝 쪽' 방향(베이스, 도). 놓는 위치는 실행 스크립트가 로봇 손끝으로 가리킨다.
"""

import copy
import math

ITEM_H = {'rice_bowl': 58.0, 'soup_bowl': 55.0, 'plate': 20.0, 'spoon': 11.0, 'fork': 11.0}
UTENSIL_LEN = 140.0


def surfaces(layout):
    table = float(layout.get('table_z_mm', -7.8))
    stacks = (layout.get('storage', {}) or {}).get('stacks') or {}
    shelf_dz = float(next(iter(stacks.values()), {}).get('z_mm', -3.0)) if stacks else -3.0
    return table, table + shelf_dz


def stack_top(layout, stack, surface):
    """아래 → 위 목록의 맨 위 테두리 높이(베이스 z). 실측 높이표 사용."""
    heights = layout['storage']['stack_height_mm']
    z = surface + ITEM_H[stack[0]]
    for below, above in zip(stack, stack[1:]):
        z += float(heights[above][below])
    return z


def obj(cls, xy, z_top, yaw=None, stack_state=0, check_z=True, required=True):
    """required=False: 위에서 가려져 안 보일 수 있는 물체 (검출되면 채점, 안 되면 누락으로 세지 않음)."""
    return {'cls': cls, 'xy': [float(xy[0]), float(xy[1])], 'z_top': float(z_top), 'yaw': yaw,
            'stack_state': stack_state, 'check_z': check_z, 'required': required}


def build(layout):
    """→ [{'id','view','note','objects':[...]}]. view: table / shelf_utensil / shelf_ab / shelf_c."""
    table, shelf = surfaces(layout)
    S = []

    def add(view, note, objects):
        S.append({'id': f'C3-{len(S) + 1:02d}', 'view': view, 'note': note, 'objects': objects})

    # 1. 식탁 단독 그릇·접시 (위치 3곳)
    spots = [(380.0, 100.0), (470.0, 180.0), (440.0, -20.0)]
    for cls in ('rice_bowl', 'soup_bowl'):
        for p in spots:
            add('table', f'{cls} 단독', [obj(cls, p, table + ITEM_H[cls])])
    for p in spots[:2]:
        add('table', 'plate 단독', [obj('plate', p, table + ITEM_H['plate'])])
    # 2. 식탁 수저 (손잡이 방향 4가지)
    for cls, p, yaw in (('spoon', (420.0, 120.0), 90.0), ('spoon', (450.0, 60.0), 0.0),
                        ('fork', (420.0, 120.0), 45.0), ('fork', (450.0, 60.0), -135.0)):
        add('table', f'{cls} 단독 yaw {yaw:.0f}', [obj(cls, p, table + ITEM_H[cls], yaw)])
    # 3. 식탁 포갬 2개 (실측 4조합) + 접시 위 그릇
    p = (450.0, 100.0)
    for top, below in (('rice_bowl', 'soup_bowl'), ('soup_bowl', 'rice_bowl'), ('rice_bowl', 'rice_bowl'),
                       ('soup_bowl', 'soup_bowl'), ('rice_bowl', 'plate'), ('soup_bowl', 'plate')):
        add('table', f'포갬 {top}/{below}',
            [obj(below, p, stack_top(layout, [below], table), stack_state=2, check_z=below == 'plate',
                 required=below == 'plate' or (below, top) == ('soup_bowl', 'rice_bowl')),   # 위에서 보이는 것만 필수
             obj(top, p, stack_top(layout, [below, top], table), stack_state=1)])
    # 4. 식탁 수저 걸침 (포크가 숟가락 위)
    add('table', '포크가 숟가락 위에 걸침',
        [obj('spoon', (440.0, 110.0), table + ITEM_H['spoon'], 90.0, stack_state=2),
         obj('fork', (445.0, 105.0), table + 2 * ITEM_H['fork'], 45.0, stack_state=1)])
    # 5. 그릇 안 수저 (높이는 판정하지 않음: 기울기에 따라 다름)
    add('table', '밥그릇 안 숟가락',
        [obj('rice_bowl', (450.0, 100.0), table + ITEM_H['rice_bowl']),
         obj('spoon', (450.0, 100.0), 0.0, 60.0, check_z=False)])
    # 6. 선반 수저 구역 (섞임·걸침)
    add('shelf_utensil', '선반 수저 섞임 (가지런하지 않음)',
        [obj('fork', (110.0, -555.0), shelf + 11.0, 80.0), obj('spoon', (180.0, -560.0), shelf + 11.0, 100.0),
         obj('fork', (250.0, -545.0), shelf + 11.0, 95.0), obj('spoon', (320.0, -560.0), shelf + 11.0, -85.0)])
    add('shelf_utensil', '선반: 포크가 숟가락 위에 걸침',
        [obj('spoon', (200.0, -555.0), shelf + 11.0, 90.0, stack_state=2),
         obj('fork', (205.0, -552.0), shelf + 22.0, 70.0, stack_state=1)])
    # 7. 선반 그릇 더미 (맨 위만 판정)
    stacks = layout['storage']['stacks']
    for name, stack, view in (('stack_A', ['soup_bowl'], 'shelf_ab'), ('stack_A', ['soup_bowl', 'soup_bowl', 'rice_bowl'], 'shelf_ab'),
                              ('stack_B', ['rice_bowl', 'rice_bowl'], 'shelf_ab'), ('stack_B', ['soup_bowl', 'rice_bowl', 'rice_bowl'], 'shelf_ab'),
                              ('stack_C', ['plate'], 'shelf_c')):
        add(view, f'선반 {name} {"/".join(stack[::-1])} (위→아래)',
            [obj(stack[-1], stacks[name]['pos'], stack_top(layout, stack, shelf), stack_state=1 if len(stack) > 1 else 0)])
    return S


def handle_end(o, length=UTENSIL_LEN):
    """수저 정답의 손잡이 끝 xy (가리키기용)."""
    r = math.radians(o['yaw'])
    return [o['xy'][0] + 0.5 * length * math.cos(r), o['xy'][1] + 0.5 * length * math.sin(r)]


def copy_scenes(scenes):
    return copy.deepcopy(scenes)
