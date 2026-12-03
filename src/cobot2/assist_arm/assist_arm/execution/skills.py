"""기능별 서브태스크. 각 함수는 (tm: TaskManager, args: dict) 를 받아 동작을 끝까지 수행한다.

원칙: 로봇은 사람과 접촉하지 않는다. 사람 쪽으로 가는 물건은 '사용자 앞 / 손 옆 테이블 위'에 내려놓고 후퇴.
      손/팔이 작업 지점 20cm 안이면 safety_monitor 가 일시정지 → 벗어나면 재개 (robot_io.wait_unpaused).
"""
import json
import os
import re
import time

import numpy as np
import yaml
from std_msgs.msg import Empty, String
from std_srvs.srv import Trigger

from assist_arm_msgs.srv import ScanSpillRegion
from assist_arm.execution.executor import Executor, load_seats, run_plan
from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed
from assist_arm.execution.table_planner import ACT, BLOCKED, DONE


def dish_classes(tm):
    return list(tm.layout.get('classes', {}).get('dishes', ['bowl', 'plate']))


def nearest(dets, xy, radius):
    if not dets:
        return None
    d = min(dets, key=lambda e: np.linalg.norm(np.array(e['xyz'][:2]) - xy))
    return d if np.linalg.norm(np.array(d['xyz'][:2]) - xy) <= radius else None


def clear_one(tm, det):
    tm.state_note('CLEAR', f"{det['cls']} @ {np.round(det['xyz'][:2], 0).tolist()}")
    tm.pick(det['cls'], det['xyz'])
    tm.place(det['cls'], tm.clear_slot())
    if det.get('id') is not None:
        tm.dry_removed.add(det['id'])


# ---------------------------------------------------------------------- 1. 콕 → 사용자 앞으로 / 음식 이름 → 사용자 앞으로
def bring_dish(tm, args):
    getattr(tm, 'observe_detect', tm.observe_table)()
    if 'point' in args:
        det = nearest(tm.detect_all(dish_classes(tm)), np.array(args['point'][:2]), tm.g('poke_radius_mm'))
        if det is None:
            raise TaskFailed('가리킨 곳 근처에 그릇이 없음')
        item, xyz = det['cls'], det['xyz']
    elif 'food' in args:
        f = tm.layout['foods'].get(args['food'])
        if f is None:
            raise TaskFailed(f"모르는 음식: {args['food']}")
        item = f.get('class', 'bowl')
        if f.get('source', 'fixed') == 'detect':
            xyz = tm.detect_one(f.get('detect_class', item))
        else:
            xyz = np.array(f['pos'][:3], float)
    else:
        raise TaskFailed('bring_dish: point 또는 food 필요')
    tm.say('가져다 드릴게요')
    tm.pick(item, xyz)
    tm.place(item, tm.user_front(), slow=True)


def _done_seats(args):
    """요청 args 의 seats 가 자리 번호 목록이면 그 자리만 '다 먹음', 없으면 전부"""
    s = args.get('seats')
    if isinstance(s, list) and s and all(isinstance(v, int) for v in s):
        return set(s)
    return None


# 1-2. 콕 → 두 손가락 콕 → move_dish 는 아래 현상 님 버전(planner 검사)을 씀 (router 가 point/to_point 로 보냄)


# ---------------------------------------------------------------------- 1-3. 손짓(이리 와) → 휴지 가져다주기
def bring_tissue(tm, args):
    tm.observe_table()
    xyz = tm.detect_one('tissue')
    tm.say('휴지 가져다 드릴게요')
    tm.pick('tissue', xyz)
    tm.place('tissue', tm.user_front(), slow=True)


# ---------------------------------------------------------------------- 2. 콕 + 치워 → 그 그릇 정리
def clear_dish(tm, args):
    if tm.g('use_planner'):                          # v2.2: table_planner 가 목적지(더미·임시 자리) 결정
        if 'point' not in args:
            raise TaskFailed('clear_dish: point 필요')
        run_plan(tm, 'clear', seats=load_seats(tm), target_xy=args['point'], max_actions=1)
        return
    getattr(tm, 'observe_detect', tm.observe_table)()
    det = nearest(tm.detect_all(dish_classes(tm) + ['cup']), np.array(args['point'][:2]),
                  tm.g('poke_radius_mm'))
    if det is None:
        raise TaskFailed('가리킨 곳 근처에 그릇이 없음')
    clear_one(tm, det)


MOVE_DISH_FAILURES = {
    'source_out_of_workspace': '그릇이 손이 닿지 않는 곳에 있어요',
    'destination_out_of_workspace': '목적지에 손이 닿지 않아요',
    'destination_keepout': '목적지가 임시 칸과 겹쳐요',
    'destination_occupied': '목적지 근처에 다른 물체가 있어요',
    'contains_utensil': '그릇 안 수저를 먼저 빼 주세요',
    'no_space': '선반에 놓을 자리가 없어요',
    'unknown_seat': '저장된 자리 번호가 아니에요',
    'no_seat_slot': '그 자리에 이 종류의 그릇을 놓을 위치가 없어요',
}


def _move_xy(args, key):
    """요청 좌표는 유한한 [x, y, z]이며, 식탁 위에 놓을 때는 XY만 사용한다."""
    point = args.get(key)
    if isinstance(point, list) and len(point) == 3 and all(type(v) in (int, float) for v in point):
        try:
            xyz = np.array(point, float)
            if np.all(np.isfinite(xyz)):
                return xyz[:2].tolist()
        except OverflowError:
            pass
    raise TaskFailed(f'{key}에 [x, y, z] 좌표가 필요해요')


def _placed_count(tm, ep):
    """이 작업에서 목적지에 놓은 횟수 (놓은 뒤 물러나다 끊긴 것 포함)"""
    rows = tm.db.query("SELECT COUNT(*) AS n FROM task_log WHERE episode_id=? AND skill LIKE 'place%' "
                       "AND success=1", (ep,))
    return int(rows[0]['n']) if rows else 0


def move_dish(tm, args):
    """지정한 그릇을 빈 식탁 위치·자리 또는 선반으로 옮긴다."""
    seats = load_seats(tm)
    ep = tm.db.start_episode('move_dish', 'rule', people=len(seats) or None)
    try:
        if not isinstance(args, dict):
            raise TaskFailed('move_dish 요청은 JSON 객체여야 해요')
        point = _move_xy(args, 'point')
        destination = args.get('to')
        if 'to_point' in args and 'to' not in args:
            to_xy = _move_xy(args, 'to_point')
        elif ('to_point' not in args and isinstance(destination, str)
              and (destination == 'shelf' or re.fullmatch(r'seat[1-9][0-9]*', destination))):
            to_xy = None
        else:
            raise TaskFailed('목적지 좌표, 자리 번호, 선반 중 하나를 지정해 주세요')
        tm.check()
        if tm.holding:
            tm.recover_holding()
        getattr(tm, 'observe_detect', tm.observe_table)()
        groups = tm.layout.get('classes', {})
        dishes = dish_classes(tm)
        classes = list(dict.fromkeys(dishes + groups.get('cups', []) + groups.get('utensils', [])
                                     + tm.planner.clear_classes))
        dets = tm.detect_all(classes)
        det = nearest([d for d in dets if d['cls'] in dishes], np.array(point), tm.g('poke_radius_mm'))
        if det is None:
            raise TaskFailed('가리킨 곳 근처에 그릇이 없어요')
        res = tm.planner.plan_move_dish(det, dets, seats, tm.db.inventory(), destination, to_xy)
        if res.status != ACT:
            raise TaskFailed(MOVE_DISH_FAILURES[res.reason])
        Executor(tm, 'move_dish', ep).execute(res.action)
    except TaskFailed as e:
        tm.db.finish_episode(ep, BLOCKED, reason=str(e), n_actions=_placed_count(tm, ep))
        raise
    except (SafetyAbort, TaskCancelled) as e:
        tm.db.finish_episode(ep, 'ABORTED', reason=type(e).__name__, n_actions=_placed_count(tm, ep))
        raise
    tm.db.finish_episode(ep, DONE, n_actions=1)
    tm.say('그릇을 옮겼어요')


# ---------------------------------------------------------------------- 3. 치워(손등 밀기) → 빈 그릇 스스로 찾아 정리
def clear_empty(tm, args):
    if tm.g('use_planner'):                          # v2.2: 사람이 '치워' 라고 한 자리(없으면 전부)를 정리
        run_plan(tm, 'clear', seats=load_seats(tm, _done_seats(args)))
        return
    getattr(tm, 'observe_detect', tm.observe_table)()
    th = tm.g('empty_fill_threshold')
    dets = [d for d in tm.detect_all(dish_classes(tm)) if 0 <= d['fill'] < th]
    if not dets:
        tm.say('빈 그릇이 없어요')
        return
    tm.say(f'빈 그릇 {len(dets)}개 치울게요')
    for d in sorted(dets, key=lambda e: np.linalg.norm(e['xyz'][:2])):   # 로봇에 가까운 것부터
        clear_one(tm, d)


# ---------------------------------------------------------------------- 4. 식사 끝 → 테이블 전체 정리 (그릇 → 컵 → 수저)
def clear_all(tm, args):
    if tm.g('use_planner'):
        run_plan(tm, 'clear', seats=load_seats(tm))
        return
    groups = tm.layout.get('classes', {})
    order = [dish_classes(tm), groups.get('cups', ['cup']), groups.get('utensils', ['spoon', 'fork', 'chopsticks'])]
    tm.say('정리할게요')
    n = 0
    for classes in order:
        for _ in range(int(tm.g('max_clear_items'))):
            getattr(tm, 'observe_detect', tm.observe_table)()
            dets = tm.detect_all(classes)
            if not dets:
                break
            clear_one(tm, min(dets, key=lambda e: np.linalg.norm(e['xyz'][:2])))
            n += 1
    tm.say(f'{n}개 정리했어요')


# ---------------------------------------------------------------------- 5. 물 따르기와 자리 전달
def water_delivery_spot(tm, target_seats):
    if (not isinstance(target_seats, list) or len(target_seats) != 1
            or type(target_seats[0]) is not int or target_seats[0] not in (1, 2, 3)):
        raise TaskFailed('물을 전달할 1번부터 3번 자리 중 하나를 지정해 주세요')
    seat_id = target_seats[0]
    saved = load_seats(tm).get(seat_id, {})
    layout = tm.layout.get('numbered_seating', {})
    if saved and 'slots' not in saved:
        xy = saved['xy']
    elif tm.g('dry_run') or layout.get('calibrated') is True:
        xy = layout.get('seats', {}).get(seat_id, {}).get('center')
    else:
        xy = None
    if xy is None:
        raise TaskFailed(f'{seat_id}번 자리 좌표를 먼저 지정해 주세요')
    workspace = tm.wp['workspace']
    if (len(xy) != 2 or not np.all(np.isfinite(xy))
            or not np.all((np.asarray(xy) >= workspace['min'][:2])
                          & (np.asarray(xy) <= workspace['max'][:2]))):
        raise TaskFailed(f'{seat_id}번 자리가 컵을 내려놓을 수 있는 범위를 벗어났어요')
    return xy


def pour_water(tm, args):
    wp = tm.wp['pour']
    targets = args.get('target_seats')
    spot = water_delivery_spot(tm, targets) if targets is not None else None
    getattr(tm, 'observe_detect', tm.observe_table)()
    cup = tm.detect_one(tm.g('cup_class'))
    bottle = np.array(wp['bottle_pos'][:3], float)  # 고정 자리 (bottle_detect=false 또는 못 찾을 때)
    if wp.get('bottle_detect', True):               # 관찰 자세에서 컵과 함께 물병도 비전으로 찾기
        try:
            bottle = np.asarray(tm.detect_one(tm.g('bottle_class')), float)
        except TaskFailed:
            tm.get_logger().warn('물병을 비전으로 못 찾음 → 고정 자리 bottle_pos 사용')
    tm.say('물 따라 드릴게요')
    tm.pick('cup', cup)
    tm.place('cup', wp['cup_spot'])                 # 그리퍼가 하나 → 컵을 고정 자리에 두고 물병으로
    tm.pick('bottle', bottle)
    for q in wp['pour_waypoints']:                  # 직접교시 궤적 (물병 기울이기, cup_spot 기준)
        tm.movel(q, float(wp.get('pour_vel_mms', 60.0)))
    tm.place('bottle', bottle[:2])                  # 집었던 자리에 다시
    tm.pick('cup', np.array(list(wp['cup_spot']) + [0.0], float))
    if spot is None:
        spot = tm.near_hand_spot(tm.g('cup_near_hand_mm'))
        tm.state_note('PLACE_NEAR_HAND', f'{np.round(spot, 0).tolist()}')
    else:
        tm.state_note('PLACE_AT_SEAT', f'{targets[0]}번 자리 {np.round(spot, 0).tolist()}')
    tm.place('cup', spot, slow=True)
    tm.say('여기 있어요')


# ---------------------------------------------------------------------- 6. "N명이야" + 자리 콕 N번 → 자리마다 세팅
def seat_frame(seat_xy, layout=None):
    """자리 좌표계 (table_planner.seat_frame 과 같음: 식탁 가장자리 안쪽 방향)"""
    from assist_arm.execution.table_planner import seat_frame as _frame
    return _frame(seat_xy, layout)


def seat_setting(tm, args):
    seats = args.get('seats', [])
    if not seats:
        count = args.get('people_count')
        ids = args.get('target_seats')
        if ids is None and type(count) is int and 1 <= count <= 3:
            ids = list(range(1, count + 1))
        if (not isinstance(ids, list) or not 1 <= len(ids) <= 3
                or any(type(i) is not int for i in ids)
                or ids != list(range(1, len(ids) + 1))
                or (count is not None and (type(count) is not int or count != len(ids)))):
            raise TaskFailed('상차림 자리 번호는 1번부터 인원수만큼 지정해 주세요')
        layout = tm.layout.get('numbered_seating', {})
        if not tm.g('dry_run') and layout.get('calibrated') is not True:
            raise TaskFailed('번호별 상차림 좌표를 먼저 보정해 주세요')
        if not tm.g('use_planner'):
            raise TaskFailed('번호별 상차림에는 테이블 플래너가 필요해요')
        numbered = {}
        for i in ids:
            seat = layout.get('seats', {}).get(i, {})
            center, slots = seat.get('center'), seat.get('slots', {})
            if not isinstance(slots, dict) or not {'rice_bowl', 'soup_bowl'} <= slots.keys() or any(
                not isinstance(xy, list) or len(xy) != 2
                or any(type(v) not in (int, float) or not np.isfinite(v) for v in xy)
                or not tm.planner.reachable(xy)
                for xy in [center, *slots.values()]
            ):
                raise TaskFailed(f'{i}번 상차림 좌표를 확인해 주세요')
            numbered[i] = {'xy': center, 'slots': slots, 'state': 'EMPTY'}
        save_seats(tm, [seat['xy'] for seat in numbered.values()], numbered=True)
        if run_plan(tm, 'set_table', seats=numbered) != DONE:
            raise TaskFailed('번호별 상차림을 완료하지 못했어요')
        return
    save_seats(tm, seats)
    tm.say(f'{len(seats)}명 자리 세팅할게요')
    if tm.g('use_planner'):                          # v2.2: 보관 자리(DB 재고)에서 먼 자리부터, 음식 그릇은 아래 예전 방식
        status = run_plan(tm, 'set_table', seats={i + 1: {'xy': [float(v) for v in s[:2]], 'state': 'EMPTY'}
                                                 for i, s in enumerate(seats)})
        if status != DONE:                           # 실행기가 이유를 이미 말함 → 음식 배치만 중단
            e = TaskFailed(f'식기 세팅 미완료 ({status})')
            e.spoken = True
            raise e
        for seat in seats:
            s, u, v = seat_frame(seat, tm.layout)
            for it in tm.layout['seat_layout']:
                if it.get('from', 'rack') == 'rack':
                    continue
                off = it.get('offset', [0, 0])
                f = tm.layout['foods'][it['food']]
                src = tm.detect_one(f.get('detect_class', f.get('class', 'bowl'))) \
                    if f.get('source') == 'detect' else np.array(f['pos'][:3], float)
                tm.pick(f.get('class', 'bowl'), src)
                tm.place(f.get('class', 'bowl'), s + off[0] * u + off[1] * v)
        return
    tm.rack_used = {}
    for i, seat in enumerate(seats):
        s, u, v = seat_frame(seat, tm.layout)
        for it in tm.layout['seat_layout']:
            off = it.get('offset', [0, 0])
            xy = s + off[0] * u + off[1] * v
            tm.state_note('SEAT', f"{i + 1}번 자리 {it['item']}")
            if it.get('from', 'rack') == 'rack':
                tm.pick_from_rack(it.get('rack', it['item']))
                tm.place(it.get('rack', it['item']), xy)
            else:                                    # 음식 그릇 (foods 정의)
                f = tm.layout['foods'][it['food']]
                src = tm.detect_one(f.get('detect_class', f.get('class', 'bowl'))) \
                    if f.get('source') == 'detect' else np.array(f['pos'][:3], float)
                tm.pick(f.get('class', 'bowl'), src)
                tm.place(f.get('class', 'bowl'), xy)


def save_seats(tm, seats, numbered=False):
    path = os.path.expanduser(tm.g('seats_file'))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {'seats': [list(map(float, s)) for s in seats],
            'saved': time.strftime('%Y-%m-%d %H:%M:%S')}
    if numbered:
        data['numbered'] = True
    with open(path, 'w') as f:
        yaml.safe_dump(data, f)
    tm.get_logger().info(f'자리 {len(seats)}곳 저장: {path}')


# ---------------------------------------------------------------------- 7. 음악 추천 + 율동
def music(tm, args):
    d = tm.wp['dance']
    tm.music_play_pub.publish(String(data=json.dumps({'mood': args.get('mood', 'any')}, ensure_ascii=False)))
    t_end = time.monotonic() + 5.0
    while tm.now_playing is None or not tm.now_playing.get('playing'):
        tm.check()
        if time.monotonic() > t_end:
            raise TaskFailed('music_node 응답 없음')
        time.sleep(0.1)
    bpm = float(tm.now_playing.get('bpm') or 100.0)
    beat = 60.0 / bpm
    tm.say(f"{tm.now_playing.get('title', '')} 틀어드릴게요")
    tm.set_safety_mode('dance')
    try:
        tm.movej(d['start_j'])
        prev = np.array(tm.posx()[:3])
        t_stop = time.monotonic() + float(d.get('max_duration_sec', 60.0))
        vmax = min(float(d.get('max_speed_mms', 120.0)), tm.speed('dance_max_speed_mms'))
        while tm.now_playing.get('playing') and time.monotonic() < t_stop:
            for q in d['waypoints']:
                tm.check()
                if not tm.now_playing.get('playing'):
                    break
                dist = float(np.linalg.norm(np.array(q[:3]) - prev))
                t = max(float(d.get('beats_per_move', 2)) * beat, dist / vmax)   # 박자에 맞추되 속도 상한
                tm.movel(q, vmax, t=t)
                prev = np.array(q[:3])
    finally:
        tm.music_stop_pub.publish(Empty())
        tm.set_safety_mode('normal')


def validate_dance(wp, logger):
    d = wp.get('dance', {})
    lo, hi = np.array(d['safe_box']['min']), np.array(d['safe_box']['max'])
    bad = [q for q in d.get('waypoints', []) if np.any(np.array(q[:3]) < lo) or np.any(np.array(q[:3]) > hi)]
    if bad:
        raise ValueError(f'율동 웨이포인트가 safe_box(사람에게서 먼 공간) 밖: {bad}')
    logger.info(f"율동 웨이포인트 {len(d.get('waypoints', []))}개 safe_box 안 확인")


# ---------------------------------------------------------------------- 8. 걸레로 테이블 얼룩 닦기
def wipe_table(tm, args):
    point = args.get('point')
    if point is not None:
        req = ScanSpillRegion.Request()
        req.center.x, req.center.y = map(float, point[:2])
        req.radius_mm = float(tm.g('poke_radius_mm'))
        client = tm.spill_region_cli
    else:
        req, client = Trigger.Request(), tm.spill_scan_cli
    tm.observe_table()
    try:
        res = tm.call(client, req, timeout=10.0)
        ok, msg = bool(res and res.success), getattr(res, 'message', '')
    except TaskFailed as e:
        ok, msg = False, str(e)
    s = json.loads(msg) if ok else {}
    if tm.dr is None and not s.get('detected') and tm.wp.get('dry_spill'):
        s = tm.wp['dry_spill']                      # dry_run 테스트용 가짜 얼룩
    elif not ok:
        raise TaskFailed(f'얼룩 스캔 실패: {msg}')
    if not s.get('detected') or not s.get('position_valid'):
        tm.say('닦을 얼룩이 안 보여요')
        return
    if point is not None and not (np.linalg.norm(np.asarray(s['position'][:2]) - point[:2]) <= req.radius_mm):
        tm.say('가리킨 곳에 닦을 얼룩이 안 보여요')
        return
    kind = s.get('label', 'liquid')
    tm.say('식탁 얼룩을 닦겠습니다.')
    rag = tm.wp['wipe']['rag_pos']
    tm.pick('rag', np.array(rag[:3], float))
    tm.wipe_at(np.array(s['position'][:2]), kind, max(s.get('size_mm', [0, 0]) or [0]))
    tm.place('rag', rag[:2])


# ---------------------------------------------------------------------- 9. 장면 관찰 (decision_node 가 한가할 때 요청)
def scan_scene(tm, args):
    """관찰 자세에서 식탁 스냅샷: 그릇·컵·수저(YOLO) + depth → 베이스 3D, 채움 정도·빈 그릇 여부, 얼룩.
    /table/snapshot (자세한 3D) 과 /assist/scene (decision_node 용 요약) 에 발행. 물건은 건드리지 않음."""
    groups = tm.layout.get('classes', {})
    classes = dish_classes(tm) + groups.get('cups', ['cup']) + groups.get('utensils', ['spoon', 'fork', 'chopsticks'])
    getattr(tm, 'observe_detect', tm.observe_table)()
    dets = tm.detect_all(classes)
    spill = {'detected': False}
    try:
        res = tm.call(tm.spill_scan_cli, Trigger.Request(), timeout=10.0)
        if res is not None and res.success:
            spill = json.loads(res.message)
    except TaskFailed as e:
        tm.get_logger().warn(f'얼룩 스캔 생략: {e}')
    if tm.dr is None and tm.wp.get('dry_scene_spill') is not None:
        spill = tm.wp['dry_scene_spill']
    th = float(tm.g('empty_fill_threshold'))
    scene = {'stamp': time.time(),
             'objects': [{'cls': d['cls'], 'xy': [round(float(v), 1) for v in d['xyz'][:2]],
                          'fill': round(float(d['fill']), 2)} for d in dets],
             'spill': spill}
    snapshot = {'stamp': scene['stamp'], 'frame': 'base', 'unit': 'mm', 'observe_pose': tm.posx(),
                'objects': [{'cls': d['cls'], 'xyz': [round(float(v), 1) for v in d['xyz'][:3]],
                             'score': round(float(d.get('score', 0)), 2), 'fill': round(float(d['fill']), 2),
                             'empty': bool(0 <= d['fill'] < th)} for d in dets],
                'spill': spill}
    tm.snapshot = snapshot
    tm.scene_pub.publish(String(data=json.dumps(scene, ensure_ascii=False)))
    tm.snapshot_pub.publish(String(data=json.dumps(snapshot, ensure_ascii=False)))
    tm.get_logger().info(f"scene: {len(dets)}개, spill={spill.get('detected')}")


# ---------------------------------------------------------------------- 10. 판단을 보여주는 짧은 모션 (사람에게서 먼 높이, 저속)
def express(tm, args):
    """motion: look (대상 위 높은 곳에서 내려다보기) / nod (제자리 끄덕) / retreat (뒤로 물러나기)"""
    e = tm.wp.get('express', {})
    v = float(e.get('speed_mms', 60.0))
    m = args.get('motion', 'nod')
    if m == 'look':
        xy = args.get('point') or tm.user_front()
        z = float(e.get('look_z_mm', 420.0))
        tgt = np.clip([xy[0], xy[1], z], tm.wp['workspace']['min'], tm.wp['workspace']['max'])
        tilt = list(e.get('look_orientation', [0.0, 160.0, 0.0]))
        # 대상 바로 위가 아니라 로봇 쪽으로 물러난 높은 위치에서 내려다봄 (사람 손과 멀게)
        back = np.array(tgt[:2]) * (1.0 - float(e.get('look_back_ratio', 0.25)))
        tm.movel([back[0], back[1], tgt[2]] + tilt, v)
    elif m == 'nod':
        amp = float(e.get('nod_mm', 20.0))
        for _ in range(int(e.get('nod_count', 2))):
            tm.movel([0, 0, -amp, 0, 0, 0], v, mod=tm.dr.DR_MV_MOD_REL if tm.dr else 'rel')
            tm.movel([0, 0, amp, 0, 0, 0], v, mod=tm.dr.DR_MV_MOD_REL if tm.dr else 'rel')
    elif m == 'retreat':
        cur = tm.posx()
        d = np.array(cur[:2])
        d = d / (np.linalg.norm(d) + 1e-6) * float(e.get('retreat_mm', 80.0))
        tm.movel([cur[0] - d[0], cur[1] - d[1], cur[2]] + cur[3:], v)
    tm.express_done = True


def observe_table(tm, args):
    """관찰 자세로 가서 식탁 스냅샷을 찍고, 그 자세를 유지한 채 사람 손동작을 기다림 (RealSense 주 인식)."""
    scan_scene(tm, args)
    tm.say('보고 있어요') if args.get('announce') else None


def resume(tm, args):
    """v2.2 6.2: 정지 해제 뒤 담당자 확인으로 다시 시작. 멈춘 궤적을 이어 가지 않는다:
    들고 있으면 임시 자리에 내려놓고(6.4), 끝나면 run 루프가 go_rest() 로 관찰 자세에서 다시 본다."""
    if not tm.recover_holding():
        tm.say('다시 볼게요')


TASKS = {
    'observe_table': observe_table,
    'bring_dish': bring_dish, 'move_dish': move_dish, 'bring_tissue': bring_tissue,
    'clear_dish': clear_dish, 'clear_empty': clear_empty, 'clear_all': clear_all,
    'pour_water': pour_water, 'seat_setting': seat_setting, 'music': music, 'wipe_table': wipe_table,
    'scan_scene': scan_scene, 'express': express, 'resume': resume,
}
# 끝나고 홈으로 돌아가지 않는 작업 (짧은 표현 모션은 제자리 유지)
NO_HOME = {'express', 'observe_table', 'scan_scene'}   # 끝나도 그 자리 유지
