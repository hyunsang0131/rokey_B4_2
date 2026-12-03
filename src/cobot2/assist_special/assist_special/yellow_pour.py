"""노란 선반에서 물 따르기 (12-01 형님 시나리오). 컵·물통이 둘 다 노란 선반에 있을 때 pour_water 대신 쓴다.

흐름 (물이 들어 있다고 보고, 따를 때 말고는 절대 기울이지 않음)
  1. 노란 선반 자세에서 컵·물통 위치 확인 (비전, 못 보면 world DB 마지막 위치)
  2. 컵: 위에서 수직으로 내려가 몸통 바깥을 감싸 쥐기(실측 높이 91 의 절반) → 노란 선반 로봇 쪽 빈 자리로 옮겨 놓기
     (컵이 로봇에서 멀면 기울이기 자세가 안 닿음. 빈 자리 = 다른 물건과 반지름+여유만큼 떨어진 후보 중 첫째)
  3. 물통: 아래 몸통(바닥 위 50 mm)을 옆에서 거의 수평으로 잡기(손목 뒤집힌 해 3 = 형님 교시 p1 형태) → 세운 채 들기
  4. 내려놓지 않고 컵 옆으로 → pour_geom.round_poses 로 옆 방향(±90°) 고정 각도까지 천천히 기울여 hold → 다시 세움
     (수위 측정 없음: 고정 각도·시간으로 대략 60~70 %)
  5. 물통을 세운 채 제자리에 놓기 → 6. 컵을 위에서 감싸 잡아 사용자 손 옆(식탁)으로, 세운 채 (몸통 도는 건 1축만 회전)
가상 M0609 IK (12-01): 컵 후보 (−330,60) (−380,0) (−420,60) (−450,−40) (−480,40) 모두 ±90° 방향 110° 까지 해 공간 2·3 에서 닿음.
"""
import time

import numpy as np

from assist_arm.execution.robot_io import TaskFailed
from assist_special import pour_geom as G
from assist_special import scan_views as SV
from assist_special import special_skills as S


def in_yellow(tm, xy):
    return SV.shelf_dz(tm, xy) > 0.0


def free_spot(tm, cands, r_cup, avoid, margin):
    """노란 선반 후보 자리 중 다른 물건(world DB·이번 인식)과 반지름+여유만큼 떨어진 첫 자리"""
    objs = list(avoid)
    world = getattr(tm, 'world', None)
    if world is not None:
        try:
            for r in world.objects_of(None):
                if r['x_mm'] is not None and in_yellow(tm, (r['x_mm'], r['y_mm'])) and r['cls'] not in ('cup',):
                    objs.append((r['cls'], np.array([r['x_mm'], r['y_mm']], float)))
        except Exception:  # noqa: BLE001
            pass
    rad = {'tissue_box': 110.0, 'magic_block': 45.0, 'bottle': 32.0, 'cup': 38.0}
    ok = lambda xy: all(np.linalg.norm(xy - o) >= r_cup + rad.get(cls, 50.0) + margin for cls, o in objs)  # noqa: E731
    for xy in cands:
        xy = np.asarray(xy, float)
        if ok(xy):
            return xy
    # 12-01 실물 (x ≤ −335: 선반 앞 끝 −280 + 컵 반지름·여유): 후보 5곳이 휴지·매직블록에 다 막힘 → 후보들 근처(로봇 쪽 따르기 닿는 범위) 격자에서 첫째 후보에 가장 가까운 빈 곳
    c0 = np.asarray(cands[0], float)
    grid = [np.array([x, y], float) for x in range(-560, -419, 10) for y in range(-100, 141, 10)]   # 12-02: 로봇 몸 가까이(−340)는 물통 옮기는 직선이 안 닿음
    grid = [g for g in grid if ok(g)]
    return min(grid, key=lambda g: np.linalg.norm(g - c0)) if grid else None


SEAT_OBJ_RADIUS = {'rice_bowl': 55.0, 'soup_bowl': 70.0, 'plate': 114.0, 'bowl': 70.0, 'cup': 38.0,
                   'spoon': 40.0, 'fork': 40.0, 'bottle': 32.0, 'tissue': 60.0}


def rl_set_seats(py):
    """RL 이 세팅한 자리 번호들 (seats 파일 presets) → '1,2' 같은 키. 파일 없으면 'none'"""
    import os
    import yaml
    try:
        with open(os.path.expanduser(py.get('rl_seats_file', '~/data/assist_arm_rl/seats.yaml'))) as f:
            nums = sorted(int(n) for n in (yaml.safe_load(f) or {}).get('presets') or [])
        return ','.join(map(str, nums)) or 'none'
    except (OSError, ValueError, TypeError):
        return 'none'


def seat_serve_spot(tm, seat, py, r_cup, ori):
    """12-03 음성 "N번 자리에 물 놔줘": RL 이 세팅한 자리 조합에 맞춰 미리 계산한 컵 자리(serve_seat_table, RL 코드로
    식기·가운데 접시를 피함) 중 식탁 위 다른 식기(world DB)와 안 겹치고 팔이 닿는 첫 자리 | None"""
    key = rl_set_seats(py)
    table = (py.get('serve_seat_table', {}) or {}).get(key) or {}
    cands = table.get(seat, table.get(str(seat)))
    if cands is None:                                   # 표에 없는 조합이면 예전 후보
        spots = py.get('serve_seat_spots', {}) or {}
        cands = spots.get(seat, spots.get(str(seat))) or []
    tm.get_logger().info(f'[pour] 세팅된 자리 {key} → {seat}번 자리 컵 후보 {cands}')
    objs = []
    world = getattr(tm, 'world', None)
    if world is not None:
        try:
            for r in world.objects_of(None):
                if r['x_mm'] is not None and not in_yellow(tm, (r['x_mm'], r['y_mm'])):
                    objs.append((r['cls'], np.array([r['x_mm'], r['y_mm']], float)))
        except Exception:  # noqa: BLE001
            pass
    margin = float(py.get('serve_seat_margin_mm', 15.0))
    for xy in cands:
        xy = np.asarray(xy, float)
        hit = [cls for cls, o in objs if np.linalg.norm(xy - o) < r_cup + SEAT_OBJ_RADIUS.get(cls, 50.0) + margin]
        if hit:
            tm.get_logger().info(f'[pour] {seat}번 자리 컵 후보 {xy.round(0).tolist()}: {hit} 와 겹침')
            continue
        if SV.ik_ok(tm, [float(xy[0]), float(xy[1]), float(tm.table_z) + 150.0] + [float(v) for v in ori]) is False:
            tm.get_logger().info(f'[pour] {seat}번 자리 컵 후보 {xy.round(0).tolist()}: 팔이 안 닿음')
            continue
        return xy
    return None


def _wait_gripper(tm, sec=5.0):
    t0 = time.monotonic()
    while tm.gripper.get_status()[0] and time.monotonic() - t0 < sec:
        tm.check()
        time.sleep(0.1)


def rim_ori(xy):
    """현상 님 rim_pose 와 같은 방식: 로봇 쪽 테두리, 손가락이 반지름 방향으로 닫히는 yaw"""
    xy = np.asarray(xy, float)
    off = -xy / max(np.linalg.norm(xy), 1e-6)
    yaw = -np.rad2deg(np.arctan2(off[1], off[0])) % 180.0
    if yaw > 90.0:                        # 평행 그리퍼라 180° 같음 → 기본 자세(0°)에 가까운 쪽 (손목 덜 돌림)
        yaw -= 180.0
    return off, [0.0, 180.0, float(yaw)]


def cup_rim_pick(tm, xy, py, vel):
    """컵 테두리 집기 (12-01 형님): 그리퍼를 좁게(30 mm) 벌린 채 로봇 쪽 테두리 위로 → 수직으로 내려가 벽을 사이에 두고 닫기.
    → 든 높이(손끝) 를 돌려줌. 컵 실측: 높이 91, 바깥 Ø75~76, 벽 2 mm"""
    rim = float(py.get('cup_height_mm', 91.0))
    tip = rim - float(py.get('cup_rim_depth_mm', 12.0))
    off, ori = rim_ori(xy)
    gxy = np.asarray(xy, float) + off * float(py.get('cup_rim_radius_mm', 37.0))
    above = float(py.get('cup_in_above_mm', 60.0))
    tm._act(f'컵 테두리 집기: 그리퍼 {py.get("cup_rim_open_width", 300) / 10:.0f} mm 로 벌리고 테두리 {np.round(gxy, 0).tolist()} 위로')
    tm.grip(False, width=int(py.get('cup_rim_open_width', 300)))
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, rim + above), ori), vel)
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, tip), ori), float(py.get('cup_in_vel_mms', 30.0)))
    from assist_special import bottle_taught as BT
    tm._act(f'테두리 집기 (힘 {int(py.get("cup_rim_force", 150)) / 10:.0f} N, 순응 제어 켠 채로)')
    BT.soft_grip(tm, True, 0, force=int(py.get('cup_rim_force', 150)) if tm.gripper is not None else None)
    tm.holding = 'cup'
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, tip + float(py.get('cup_lift_mm', 80.0))), ori), vel * 0.6)
    return tip


def cup_rim_place(tm, xy, tip, py, vel, c):
    """테두리로 든 컵 내려놓기: 위에서 → 바닥 닿을 때까지 순응으로 살살 → 좁게(30 mm) 벌림 → 위로만 빠짐"""
    off, ori = rim_ori(xy)
    gxy = np.asarray(xy, float) + off * float(py.get('cup_rim_radius_mm', 37.0))
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, tip + float(py.get('cup_lift_mm', 80.0))), ori), vel)
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, tip + 25.0), ori), float(py.get('cup_place_vel_mms', 15.0)) * 2)
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, tip + 10.0), ori), float(py.get('cup_place_vel_mms', 15.0)))   # 천천히
    if not S.dry(tm):
        dr = tm.dr
        f0 = S.mean_force(tm, {'force_samples': 5})
        try:
            dr.task_compliance_ctrl(stx=[float(v) for v in c.get('place_stiffness', [3000, 3000, 500, 200, 200, 200])])
            dr.amovel([float(v) for v in S.pose(gxy, S.tcp_z(tm, tip - 3.0) + SV.shelf_dz(tm, gxy), ori)],
                      vel=[8.0, 20.0], acc=[20.0, 40.0])
            t0 = time.monotonic()
            while time.monotonic() - t0 < 6.0:
                tm.check()
                if np.linalg.norm(np.asarray(tm.tool_force(), float) - f0) > float(c.get('place_contact_n', 3.0)):
                    tm._act('컵 바닥 닿음 → 멈춤')
                    S.stop_motion(tm)
                    break
                if dr.check_motion() == dr.DR_STATE_IDLE:
                    break
                time.sleep(0.02)
            tm._act('순응 제어 켠 채로 좁게 벌려 놓기 (툭 떨어지지 않게)')
            from assist_special import bottle_taught as BT
            BT.release(tm, int(py.get('cup_rim_open_width', 300)), 100)   # 벌어졌는지 확인하며
            time.sleep(0.3)
        finally:
            dr.release_compliance_ctrl()
    else:
        tm.grip(False, width=int(py.get('cup_rim_open_width', 300)))     # 좁게만 벌림
    tm.holding = None
    S.mv(tm, S.pose(gxy, S.tcp_z(tm, float(py.get('cup_height_mm', 91.0)) + float(py.get('cup_in_above_mm', 60.0))), ori),
         float(py.get('cup_in_vel_mms', 30.0)))                     # 위로만 빠짐


def _same_sol_ok(tm, p, sol):
    from dsr_msgs2.srv import Fkin, Ikin
    import rclpy as _r
    node, ik, fk = tm._ik_cli

    def call(c, req):
        f = c.call_async(req)
        _r.spin_until_future_complete(node, f, timeout_sec=3.0)
        return f.result()
    r = call(ik, Ikin.Request(pos=[float(v) for v in p[:6]], sol_space=int(sol), ref=0))
    if r is None or not r.success:
        return False
    q = [float(v) for v in r.conv_posj]
    f = call(fk, Fkin.Request(pos=q, ref=0))
    return f is not None and np.linalg.norm(np.asarray(f.conv_posx[:3]) - np.asarray(p[:3], float)) < 1.0 \
        and abs(q[2]) <= 150.0 and 10.0 <= abs(q[4]) <= 135.0


def choose_bottle_grasp(tm, bottle_xy, c2, py):
    """물통 옆 잡기: 숙임 각·다가가는 거리를 바꿔 가며 (위 → 앞 → 잡기 → 들기 → 위) 모두 닿는 첫 조합.
    12-01 실물 IK: 물통 (−593, 88) 은 숙임 10° 면 잡는 자세부터 안 닿음, 30° 는 닿지만 앞 자세(100 mm 뒤)가 겨우 닿음"""
    dz = SV.shelf_dz(tm, bottle_xy)
    raise_mm = float(c2.get('carry_raise_mm', 80.0))
    for pitch in py.get('bottle_pitch_try', [10.0, 20.0, 30.0]):
        for appr in py.get('bottle_approach_try', [100.0, 70.0, 50.0]):
            c = dict(c2)
            c['grasp_pitch_deg'], c['side_approach_mm'] = float(pitch), float(appr)
            pre, grasp, lift = G.side_grasp_poses(np.asarray(bottle_xy, float), c, tm.table_z, S.tip_off(tm))
            poses = [np.r_[np.asarray(pre[:3]) + [0, 0, raise_mm], pre[3:]], pre, grasp, lift,
                     np.r_[np.asarray(lift[:3]) + [0, 0, raise_mm], lift[3:]]]
            poses = [list(np.r_[np.asarray(p[:3], float) + [0, 0, dz], p[3:]]) for p in poses]
            if SV.ik_ok(tm, poses[0]) is None:
                tm.get_logger().warn('물통 잡기 자세 확인 불가 (ikin 응답 없음) → 설정값 그대로')
                return c2
            q0, sol = SV.ik_joint(tm, poses[0], (3, 2, 1, 0))     # 옆 잡기로 바꾸는 관절해 (side_mode_switch 와 같게)
            if q0 is not None and all(_same_sol_ok(tm, p, sol) for p in poses[1:]):   # 직선 이동은 해 공간을 못 바꿈
                tm._act(f'물통 옆 잡기: 숙임 {pitch:.0f}°, 다가가는 거리 {appr:.0f} mm (닿는 자세)')
                return c
    raise TaskFailed('물통을 옆에서 잡는 자세가 팔이 안 닿아요 (물통을 조금 로봇 쪽 바깥으로)')


def recheck_cup(tm, spot):
    """컵을 놓은 뒤 노란 선반을 새로 보고(기억 버림) 놓은 자리 근처 컵의 테두리 원 중심으로 보정"""
    SV.shelf_forget(tm)
    tm._act('컵 놓은 자리 다시 보기 (흔들림 보정)')
    dets = []
    for k in range(2):                               # 12-01 실물: 한 번 보고 못 찾은 적 있음 → 한 번 더
        if k:
            SV.shelf_forget(tm)
            tm.get_logger().warn('[인식] 놓은 컵이 안 보임 → 한 번 더 봄')
        dets = [d for d in SV.shelf_look(tm) if d['cls'] == 'cup'
                and np.linalg.norm(np.asarray(d['xyz'][:2], float) - spot) < 80.0]
        try:
            SV.save_view_image(tm, f'cup_recheck{k}')
        except Exception:  # noqa: BLE001
            pass
        if dets:
            break
    if not dets:
        tm.get_logger().warn('[인식] 놓은 컵을 다시 못 봄 → 놓은 좌표 그대로')
        return np.asarray(spot, float)
    d = min(dets, key=lambda d: np.linalg.norm(np.asarray(d['xyz'][:2], float) - spot))
    new = np.asarray(d['xyz'][:2], float)
    tm.get_logger().info(f'[인식] 컵 실제 위치 {np.round(new, 0).tolist()} (놓은 목표와 {np.linalg.norm(new - spot):.0f} mm 차이) → 이 중심에 따름')
    return new


def cup_in_pick(tm, xy, py, ori, vel):
    """컵 안쪽 잡기 (12-01 형님): 그리퍼를 좁게 모은 채 컵 안으로 내려가 → 살짝 벌려 안쪽 벽을 밀어 잡기.
    컵 실측: 높이 91, 바깥 Ø75~76, 테두리 2 mm(안쪽 Ø≈71), 안쪽 깊이 87. 위에서 누르지 않음 (윗면에 닿기 전 멈춤)."""
    rim = float(py.get('cup_height_mm', 91.0))
    tip = rim - float(py.get('cup_in_depth_mm', 25.0))           # 손끝이 테두리 아래 이만큼 들어감
    pre = S.pose(xy, S.tcp_z(tm, rim + float(py.get('cup_in_above_mm', 60.0))), ori)
    down = S.pose(xy, S.tcp_z(tm, tip), ori)
    tm._act(f'컵 안쪽 잡기: 그리퍼 모으고 컵 위 {py.get("cup_in_above_mm", 60.0)} mm')
    tm.grip(True)                                                # 좁게 모음 (빈 손이라 끝까지 닫힘)
    S.mv(tm, pre, vel)
    S.mv(tm, down, float(py.get('cup_in_vel_mms', 30.0)))
    if tm.gripper is not None:
        w, f = int(py.get('cup_in_open_width', 800)), int(py.get('cup_in_force', 200))
        tm._act(f'안쪽에서 벌려 잡기 (목표 폭 {w / 10:.0f} mm, 힘 {f / 10:.0f} N → 안쪽 벽에 닿으면 멈춤)')
        tm.gripper.move_gripper(w, f)
        _wait_gripper(tm)
    tm.holding = 'cup'
    S.mv(tm, S.pose(xy, S.tcp_z(tm, tip + float(py.get('cup_lift_mm', 80.0))), ori), vel * 0.6)
    return tip


def cup_in_place(tm, xy, tip, py, ori, vel, c):
    """안쪽으로 잡은 컵 내려놓기: 바닥이 닿을 때까지 순응으로 천천히 → 그리퍼 모아서 놓기 → 위로 빠짐"""
    lift = float(py.get('cup_lift_mm', 80.0))
    pre = S.pose(xy, S.tcp_z(tm, tip + lift), ori)
    above = S.pose(xy, S.tcp_z(tm, tip + 10.0), ori)
    S.mv(tm, pre, vel)
    S.mv(tm, above, tm.speed('speed_final_approach_mms'))
    if not S.dry(tm):
        dr = tm.dr
        f0 = S.mean_force(tm, {'force_samples': 5})
        try:
            dr.task_compliance_ctrl(stx=[float(v) for v in c.get('place_stiffness', [3000, 3000, 500, 200, 200, 200])])
            dr.amovel([float(v) for v in S.pose(xy, S.tcp_z(tm, tip - 3.0) + SV.shelf_dz(tm, xy), ori)],   # 직접 amovel 은 선반 높이를 안 더해 줌
                      vel=[15.0, 20.0], acc=[30.0, 40.0])
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4.0:
                tm.check()
                if np.linalg.norm(np.asarray(tm.tool_force(), float) - f0) > float(c.get('place_contact_n', 3.0)):
                    tm._act('컵 바닥 닿음 → 멈춤')
                    S.stop_motion(tm)
                    break
                if dr.check_motion() == dr.DR_STATE_IDLE:
                    break
                time.sleep(0.02)
        finally:
            dr.release_compliance_ctrl()
    tm._act('그리퍼 모아서 컵 놓기')
    if tm.gripper is not None:
        tm.gripper.move_gripper(int(py.get('cup_in_release_width', 200)), 200)
        _wait_gripper(tm)
    tm.holding = None
    S.mv(tm, S.pose(xy, S.tcp_z(tm, float(py.get('cup_height_mm', 91.0)) + float(py.get('cup_in_above_mm', 60.0))), ori),
         float(py.get('cup_in_vel_mms', 30.0)))   # 컵 안에서 곧게 위로 빠짐


def pour_yellow(tm, args):
    c = S.cfg(tm, 'pour')
    py = c.get('yellow', {}) or {}
    ori = list(c['orientation'])
    vf = tm.speed('speed_free_mms')
    res = {'stage': 'detect', 'mode': 'yellow'}
    try:
        cup, _ = S.detect(tm, c['cup_class'])
        bottle, bsrc = S.detect(tm, c['bottle_class'], list(c['fallback_bottle_xy']) + [0.0])
        cup_xy, bottle_home = cup[:2].copy(), bottle[:2].copy()
        res.update(cup_xy=cup_xy.round(1).tolist(), bottle_xy=bottle_home.round(1).tolist())
        h_cup = float(c.get('cup_rim_tip_z', 91.0))
        # 2) 컵 → 로봇 쪽 빈 자리 (12-02 형님: 지금 자리에서 따를 수 있으면 옮기지 않음)
        res['stage'] = 'move_cup'
        taught_on = (py.get('taught_bottle', {}) or {}).get('enable', False)
        move_cup = True
        if taught_on and py.get('pour_in_place_first', True):
            from assist_special import bottle_taught as BT
            ok = BT.pour_ok(tm, bottle_home, cup_xy)
            if ok:
                move_cup = False
                tm._act(f'컵을 옮기지 않고 지금 자리 {np.round(cup_xy, 0).tolist()} 에서 따름 (팔이 닿음)')
                if py.get('cup_recheck', True):      # 12-02 형님: 컵 옆에 따름 → 따르기 직전 새로 보고 컵 테두리 중심으로
                    cup_xy = recheck_cup(tm, cup_xy)
                    res['cup_spot_measured'] = np.round(cup_xy, 1).tolist()
        spot = cup_xy.copy()
        if move_cup:
            cands = [np.asarray(x, float) for x in py.get('cup_spots', [[-380, 0], [-420, 60], [-330, 60], [-450, -40], [-480, 40]])]
            spot = None
            for _ in range(len(cands) + 1):     # 빈 자리 후보 중 따르기까지 팔이 닿는 첫 자리 (옮기기 전에 확인)
                sp = free_spot(tm, cands, float(c.get('cup_outer_radius_mm', 38.0)),
                               [('bottle', bottle_home)], float(py.get('clear_margin_mm', 25.0)))
                if sp is None:
                    break
                if not taught_on:
                    spot = sp
                    break
                from assist_special import bottle_taught as BT
                if BT.pour_ok(tm, bottle_home, sp) is not False:
                    spot = sp
                    break
                tm.get_logger().warn(f'[물] 빈 자리 {np.round(sp, 0).tolist()} 는 따르기 자세가 안 닿음 → 다음 후보')
                cands = [x for x in cands if np.linalg.norm(x - sp) > 1.0] or []
                if not cands:
                    break
            if spot is None:
                raise TaskFailed('컵을 놓고 따를 수 있는 빈 자리가 없어요')
        tm.say('물 따라 드릴게요')
        grip = round(0.5 * h_cup, 1)
        lift = float(py.get('cup_lift_mm', 150.0))
        inner = py.get('cup_inner_grip', False)
        rimg = py.get('cup_rim_grip', True)
        if not move_cup:
            pass
        elif rimg:
            tip = cup_rim_pick(tm, cup_xy, py, vf)
            tm._act(f'컵을 빈 자리 {np.round(spot, 0).tolist()} 로')
            cup_rim_place(tm, spot, tip, py, vf, c)
            if py.get('cup_recheck', True):          # 12-01 형님: 내려놓으면 흔들리니 다시 보고 컵 중심 보정
                spot = recheck_cup(tm, spot)
                res['cup_spot_measured'] = np.round(spot, 1).tolist()
        elif inner:
            tip = cup_in_pick(tm, cup_xy, py, ori, vf)
            tm._act(f'컵을 빈 자리 {np.round(spot, 0).tolist()} 로')
            cup_in_place(tm, spot, tip, py, ori, vf, c)
        else:
            S.top_pick(tm, cup_xy, grip, lift, int(py.get('cup_open_width', 1000)), ori, vf)
            tm.holding = 'cup'
            S.soft_place(tm, spot, grip, lift, ori, vf, c, slow=True)
            tm.holding = None
        if move_cup:
            S.world_move(tm, 'cup', cup_xy, np.r_[spot, tm.table_z], 'pour_spot_yellow')
        res['cup_spot'] = spot.round(1).tolist()
        # 3) 물통 옆 잡기 (로봇 쪽에서 곧장)
        res['stage'] = 'pick_bottle'
        c2 = dict(c)
        c2['pour_dir_deg'] = float(py.get('pour_dir_deg', 90.0))
        c2['grasp_pitch_deg'] = float(py.get('grasp_pitch_deg', c.get('grasp_pitch_deg', 30.0)))
        taught = (py.get('taught_bottle', {}) or {}).get('enable', False)
        if taught:                                    # 12-01 형님 교시 잡기 + 6축 돌려 따르기
            from assist_special import bottle_taught as BT
            top_z = float(bottle[2]) if bsrc in ('vision', 'db', 'scan') else None   # 12-02: 비전 윗면 z 로 잡는 높이 맞춤
            p1, up = BT.pick(tm, bottle_home, vf, top_z=top_z)
            tm._no_shelf_dz = True
            try:
                res['stage'] = 'pour'
                meas = BT.measure_grip(tm)          # 12-02: 든 직후 depth 로 실제 축·입구 → 따르기 계산에
                if meas:
                    res['grip_meas'] = {k: round(float(v), 1) for k, v in meas.items()}
                try:
                    res.update(BT.pour(tm, p1, up, bottle_home, spot, vf, meas=meas))
                except BT.PourNotReachable as e:
                    # 12-03 실물: 물통을 든 채 멈췄음 → 물통 기둥 위에 있으니 제자리에 내려놓고 실패로 끝냄
                    tm.get_logger().warn(f'[pour] {e} → 물통 제자리에 내려놓기')
                    tm.say('팔이 닿지 않아서 물통을 다시 놓을게요')
                    res['stage'] = 'return_bottle_unreachable'
                    BT.place_back(tm, p1, vf)
                    S.world_move(tm, 'bottle', bottle_home, np.r_[bottle_home, tm.table_z], 'bottle_home')
                    raise
                res['stage'] = 'return_bottle'
                BT.place_back(tm, p1, vf)
            finally:
                tm._no_shelf_dz = False
            S.world_move(tm, 'bottle', bottle_home, np.r_[bottle_home, tm.table_z], 'bottle_home')
        if not taught:
            c2 = choose_bottle_grasp(tm, bottle_home, c2, py)
            S.side_pick(tm, bottle_home, c2, vf)
            # 4) 내려놓지 않고 기울여 따르기
            res['stage'] = 'pour'
            rim = float(tm.table_z) + SV.shelf_dz(tm, spot) + h_cup
            ang = float(py.get('pour_angle_deg', 105.0))
            try:
                poses = G.round_poses(spot, rim, c2, ang, float(tm.table_z) + SV.shelf_dz(tm, spot), S.tip_off(tm))
            except ValueError as e:
                raise TaskFailed(f'따르는 자세 계산 실패: {e}')
            dz = SV.shelf_dz(tm, spot)                     # mv 가 선반 높이를 또 더하지 않게 (절대 z 로 계산했으므로)
            tm._no_shelf_dz = True
            try:
                half = len(poses) // 2
                for k, (th, p) in enumerate(poses):
                    v = float(c['tilt_vel_mms']) if k else vf * 0.5
                    S.mv(tm, p, v)
                    if k == half:
                        tm.get_logger().info(f'따르는 중: {th:.0f}° 에서 {py.get("pour_hold_sec", 2.0)} 초')
                        import time
                        time.sleep(float(py.get('pour_hold_sec', 2.0)))
            finally:
                tm._no_shelf_dz = False
            res.update(pour_angle=ang, pour_dir_deg=c2['pour_dir_deg'], shelf_dz=dz)
            # 5) 물통 제자리
            res['stage'] = 'return_bottle'
            S.side_place(tm, bottle_home, c2, vf)
            S.world_move(tm, 'bottle', bottle_home, np.r_[bottle_home, tm.table_z], 'bottle_home')
        # 6) 컵을 손 옆으로 (세운 채)
        res['stage'] = 'serve_cup'
        if py.get('serve_cup', True):
            seat = (args or {}).get('seat') if isinstance(args, dict) else None
            to = None
            if seat:                                  # 12-03 음성 "N번 자리에 물 놔줘"
                to = seat_serve_spot(tm, int(seat), py, float(c.get('cup_outer_radius_mm', 38.0)), ori)
                if to is None:
                    tm.say(f'{seat}번 자리에 컵 놓을 곳이 없어서 손 옆에 놓을게요')
                else:
                    tm._act(f'컵을 {seat}번 자리 {to.round(0).tolist()} 에 놓기')
                    res['seat'] = int(seat)
            if to is None:
                to = np.asarray(tm.near_hand_spot(float(c.get('cup_near_hand_mm', 200.0))), float)
            if rimg:
                tip = cup_rim_pick(tm, spot, py, vf)
                cup_rim_place(tm, to, tip, py, tm.speed('speed_near_human_mms'), c)
            elif inner:
                tip = cup_in_pick(tm, spot, py, ori, vf)
                cup_in_place(tm, to, tip, py, ori, tm.speed('speed_near_human_mms'), c)
            else:
                S.top_pick(tm, spot, grip, lift, int(py.get('cup_open_width', 1000)), ori, vf)
                tm.holding = 'cup'
                S.soft_place(tm, to, grip, lift, ori, tm.speed('speed_near_human_mms'), c, slow=True)
                tm.holding = None
            S.world_move(tm, 'cup', spot, np.r_[to, tm.table_z], 'near_hand')
            res['cup_to'] = to.round(1).tolist()
        tm.say('드세요')
        S.record(tm, 'pour_water', True, res)
        return res
    except Exception as e:
        res['error'] = f'{type(e).__name__}: {e}'
        S.record(tm, 'pour_water', False, res)
        raise


def wrap_pour(orig):
    """컵·물통이 노란 선반에 있으면 pour_yellow, 아니면 원래 pour_water"""
    def pour_water(tm, args):
        if (tm.sp.get('pour', {}) or {}).get('yellow', {}).get('enable', True):
            return pour_yellow(tm, args)
        return orig(tm, args)
    pour_water.__name__ = 'pour_water'
    return pour_water
