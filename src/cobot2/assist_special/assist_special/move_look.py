"""콕 → 두 손가락 그릇 옮기기 (12-02 형님 설계). 넓게 보는 인식 자세 대신 두 점 바로 위에서 본다.

  1. point1(검지 콕) 바로 위 (카메라 식탁 위 380 mm, 수직)에서 인식 → point1 에 가장 가까운 그릇 하나
     (밥·국·접시·bowl. 테두리 원 맞춤·고정 반지름·재투영 생략이 그대로 적용). 종류가 잡는 방식을 정함
     (팀 robot_io.grasp_pose: 로봇 쪽 테두리 수직 집기, 종류별 높이·depth·벌림, 들기 높이).
  2. point2(두 손가락) 바로 위에서 인식 → 그 그릇 반지름 + 여유 안에 다른 물건이 있으면 멈춤.
  3. 둘 다 되면 집기 → point2 에 그릇 중심이 오게 놓기 (special_task_manager 살살 놓기) → world DB.
로봇은 task_manager 안에서만 움직인다 (tm 의 movel·pick·place). 못 찾거나 못 가면 잘못 잡지 않게 멈추고 안내.
"""
import time

import numpy as np

from assist_arm.execution.robot_io import TaskFailed

BOWLS = ('bowl', 'rice_bowl', 'soup_bowl')


def _stop(tm, say, why):
    tm.say(say)
    e = TaskFailed(why)
    e.spoken = True
    raise e


def refine_cfg(tm):
    return ((tm.sp.get('scan', {}) or {}).get('grasp_refine_view') or {})


def look_pose(tm, xy):
    """카메라가 xy 바로 위 (지지면 + camera_above_mm) 에서 수직으로 보는 TCP posx (현상 님 refine_view_pose 와 같은 계산)"""
    from assist_arm.common.geometry import get_robot_pose_matrix
    c = refine_cfg(tm)
    euler = [float(v) for v in c.get('euler', [7.26, -180.0, -173.3])]
    cam = (get_robot_pose_matrix(0.0, 0.0, 0.0, *euler) @ np.asarray(tm.T_g2c, float))[:3, 3]
    target = np.array([float(xy[0]), float(xy[1]), tm.support_z(xy) + float(c.get('camera_above_mm', 380.0))])
    return [*(target - cam).tolist(), *euler]


def look_above(tm, xy, classes, label):
    """xy 바로 위로 가서 classes 인식 → [{'cls', 'xyz', ...}] (베이스). 못 가면 멈추고 안내"""
    pose = look_pose(tm, xy)
    tm._act(f'{label} 바로 위에서 보기 ({np.round(xy, 0).tolist()}, 카메라 식탁 위 '
            f'{float(refine_cfg(tm).get("camera_above_mm", 380.0)):.0f} mm)')
    tm._no_yaw_guard = True                          # 손목을 돌리면 카메라 위치가 바뀜
    try:
        tm.move_approach(pose, pose, tm.speed('speed_free_mms'))
    except TaskFailed as e:
        _stop(tm, f'{label} 위로 갈 수 없어요', f'{label} 위 보기 자세로 못 감: {e}')
    finally:
        tm._no_yaw_guard = False
    tm.at_observe = False
    time.sleep(float(tm.g('settle_sec')))
    tm.view_name = 'refine'
    got = []
    for k in range(int(refine_cfg(tm).get('tries', 2))):
        got = list(tm._detect_here(list(classes)))
        if got:
            break
        time.sleep(1.0)
    tm.get_logger().info(f'[인식] {label} 위: ' + (', '.join(
        f"{d['cls']}{np.round(d['xyz'][:2], 0).tolist()}" for d in got) or '없음'))
    return got


def pick_dish_at(dets, xy, dishes, radius):
    """xy 에 가장 가까운 그릇 (radius 안) 또는 None"""
    c = [(float(np.hypot(*(np.asarray(d['xyz'][:2], float) - np.asarray(xy[:2], float)))), i)
         for i, d in enumerate(dets) if d['cls'] in dishes]
    c = [t for t in c if t[0] <= radius]
    return dets[min(c)[1]] if c else None


def blockers(dets, to_xy, mine_r, footprint, margin, exclude_xy=None, exclude_mm=40.0):
    """to_xy 에 반지름 mine_r 인 그릇을 놓을 때 margin 보다 가까운 다른 물건 목록 [(cls, 틈 mm)]"""
    out = []
    for d in dets:
        p = np.asarray(d['xyz'][:2], float)
        if exclude_xy is not None and np.hypot(*(p - np.asarray(exclude_xy[:2], float))) < exclude_mm:
            continue                                  # 옮길 그 그릇 자신 (point2 가 point1 가까울 때)
        gap = float(np.hypot(*(p - np.asarray(to_xy[:2], float)))) - mine_r - float(footprint(d['cls']))
        if gap < margin:
            out.append((d['cls'], round(gap, 1)))
    return out


def make_move_dish(orig):
    def move_dish(tm, args):
        if not isinstance(args, dict) or 'to_point' not in args or 'point' not in args \
                or not refine_cfg(tm).get('enable', True) or tm.dr is None or tm.use_fake_detections():
            return orig(tm, args)                    # 자리·선반 목적지, dry_run 은 팀 방식 그대로
        from assist_arm.execution.skills import _move_xy, dish_classes
        point, to_xy = _move_xy(args, 'point'), _move_xy(args, 'to_point')
        tm.check()
        if tm.holding:
            tm.recover_holding()
        dishes = list(dict.fromkeys(dish_classes(tm)))
        groups = tm.layout.get('classes', {}) or {}
        every = list(dict.fromkeys(dishes + list(groups.get('cups', ['cup'])) + list(groups.get('utensils', []))
                                   + list(tm.planner.clear_classes)))
        # 1) point1 위에서 그릇 하나
        det = pick_dish_at(look_above(tm, point, dishes, '고른 그릇'), point, dishes, float(tm.g('poke_radius_mm')))
        if det is None:
            _stop(tm, '가리킨 곳에서 그릇을 못 찾았어요', f'point1 {np.round(point, 0).tolist()} 근처 그릇 없음')
        item = tm.planner.classify(det, {})
        if item not in tm.layout.get('items', {}) or not (tm.item_cfg(item) or {}).get('rim'):
            item = det['cls'] if det['cls'] != 'bowl' else 'rice_bowl'
        src = np.asarray(det['xyz'], float)
        tm.get_logger().info(f'[옮기기] {item} {np.round(src[:2], 1).tolist()} → {np.round(to_xy, 1).tolist()}')
        if not tm.planner.reachable(src[:2], item):
            _stop(tm, '그릇이 손이 닿지 않는 곳에 있어요', 'source_out_of_workspace')
        if not tm.planner.reachable(to_xy, item):
            _stop(tm, '옮길 곳에 손이 닿지 않아요', 'destination_out_of_workspace')
        if tm.planner.intersects_table_keepout(item, to_xy):
            _stop(tm, '옮길 곳이 임시 칸과 겹쳐요', 'destination_keepout')
        # 2) point2 위에서 빈자리 확인
        seen = look_above(tm, to_xy, every, '옮길 자리')
        mine = float(tm.planner.footprint_radius(item))
        block = blockers(seen, to_xy, mine, tm.planner.footprint_radius,
                         float(tm.layout.get('move_clearance_mm', 20.0)), exclude_xy=src)
        if block:
            _stop(tm, '옮길 자리에 다른 물건이 있어요', f'destination_occupied: {block}')
        # 3) 집기 (이미 바로 위에서 봤으니 다시 보지 않음) → 놓기 (살살)
        tm.say('그릇 옮길게요')
        tm._skip_refine = True
        try:
            tm.pick(item, src)
        finally:
            tm._skip_refine = False
        tm.place(item, list(to_xy))
        tm.say('그릇을 옮겼어요')
    move_dish.__name__ = 'move_dish'
    return move_dish
