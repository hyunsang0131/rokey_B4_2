"""호연 특수 동작 3종: pour_water (돌멩이 따르기), bring_tissue (휴지), wipe_mirror (닦기 미러링, 5 초 지연).

팀 규칙: 로봇은 task_manager 한 곳에서만 움직인다. 이 함수들은 task_manager(tm) 안에서 돌고
tm 의 movel / grip / posx / tool_force / detect_one / observe_table / near_hand_spot / check 만 쓴다.
순응제어 구간만 tm.dr(DSR_ROBOT2) 을 직접 부른다 (robot_io.movel 은 도착 오차 검사로 실패하므로).
현상 님 파일(robot_io.py, skills.py, task_manager.py, *.yaml)은 고치지 않는다.

tm 에 special_task_manager 가 붙여 주는 것: tm.sp (special_skills.yaml), tm.hands (path_mirror.HandTrack),
tm.cup_sensor (컵 depth 측정 함수 또는 None), tm.world (assist_world.WorldStore 또는 None)
"""
import json
import os
import time
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from assist_special import pour_geom as G
from assist_special.cup_level import FakeCupLevel, PourPlan, measure_cup
from assist_special.path_mirror import area_zigzag, clip_reach, default_zigzag, hand_clear, in_box, process_path, wipe_segment

try:                                              # 팀 실행기 예외 (없으면 시험용 대체)
    from assist_arm.execution.robot_io import SafetyAbort, TaskCancelled, TaskFailed
except Exception:                                 # noqa: BLE001
    class SafetyAbort(Exception):
        pass

    class TaskCancelled(Exception):
        pass

    class TaskFailed(Exception):
        pass


# ====================================================================== 공통 도우미
def cfg(tm, sec):
    return {**tm.sp.get('common', {}), **tm.sp.get(sec, {}), 'table_z': float(tm.table_z)}


def log(tm):
    return tm.get_logger()


def tip_off(tm):
    return float(tm.layout.get('tip_below_tcp_mm', 0.0))


def tcp_z(tm, tip_z):
    """식탁 위 손끝 높이 → TCP z"""
    return float(tm.table_z) + tip_off(tm) + float(tip_z)


def pose(xy, z, ori):
    return [float(xy[0]), float(xy[1]), float(z)] + [float(v) for v in ori]


def yawed(ori, yaw_deg):
    o = list(ori)
    o[2] = float(o[2]) + float(yaw_deg)
    return o


def dry(tm):
    return tm.dr is None


def arrival_check_on(tm):
    """실제 위치를 읽을 수 있을 때만 (실물 dr 또는 rviz 시뮬 /sim/posx). dry_run 은 posx 가 고정값이라 안 함"""
    return tm.dr is not None or getattr(tm, '_sim_posx', None) is not None


def mv(tm, p, vel, pos_tol=3.0, ang_tol=1.0):
    """tm.movel + 도착 확인. 가상 컨트롤러는 닿지 않는 자세에도 성공을 돌려주고 robot_io 는 끝났는지만 보므로,
    여기서 실제 TCP 를 목표와 비교해 다르면 TaskFailed (다음 동작으로 넘어가지 않음). robot_io 는 안 고침."""
    tm.movel(p, vel)
    if not arrival_check_on(tm):
        return
    cur = None
    for _ in range(10):                            # 시뮬 자세 갱신 여유
        cur = np.asarray(tm.posx(), float)
        err = float(np.linalg.norm(cur[:3] - np.asarray(p[:3], float)))
        ang = float(np.rad2deg((Rotation.from_euler('ZYZ', p[3:6], degrees=True).inv()
                                * Rotation.from_euler('ZYZ', cur[3:6], degrees=True)).magnitude()))
        if err <= pos_tol and ang <= ang_tol:
            return
        time.sleep(0.05)
    raise TaskFailed(f'목표에 도착 못 함 (오차 {err:.1f} mm, {ang:.1f}°): 목표 {np.round(p, 1).tolist()} '
                     f'실제 {np.round(cur, 1).tolist()}')


def dsr_srv(tm):
    """컨트롤러 move_stop / move_pause / move_resume 서비스 (DSR_ROBOT2 에는 이 함수들이 없음)"""
    if getattr(tm, '_stop_srv', None) is None:
        from assist_arm.common.dsr_services import DsrServices
        tm._stop_srv = DsrServices(tm, robot_id='dsr01')
        t0 = time.monotonic()
        while not tm._stop_srv.stop_cli.service_is_ready() and time.monotonic() - t0 < 1.0:
            time.sleep(0.05)
    return tm._stop_srv


def stop_motion(tm, mode=2):
    """진행 중 이동 멈추기. DSR_ROBOT2 에는 stop/move_stop 함수가 없음 (12-01 실물: dr.stop → AttributeError 로 실행기 죽음)
    → 컨트롤러 motion/move_stop 서비스 (assist_arm DsrServices, mode 2 = 부드러운 정지)"""
    if dry(tm):
        return
    dsr_srv(tm).move_stop(mode)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 1.5:            # 실제로 멈출 때까지
        try:
            if tm.dr.check_motion() == tm.dr.DR_STATE_IDLE:
                break
        except Exception:  # noqa: BLE001
            break
        time.sleep(0.05)


def mean_force(tm, c):
    n, dt = int(c.get('force_samples', 20)), float(c.get('force_sample_dt', 0.05))
    fs = []
    for _ in range(n):
        tm.check()
        fs.append(np.asarray(tm.tool_force(), float))
        if not dry(tm):
            time.sleep(dt)
    return np.mean(fs, axis=0)


def record(tm, skill, ok, result):
    """결과 기록: world_state.db(skill_log) + jsonl. 실패해도 동작은 계속"""
    result = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in result.items()}
    if getattr(tm, 'world', None) is not None:
        try:
            tm.world.log_skill(skill, ok, result)
        except Exception as e:                    # noqa: BLE001
            log(tm).warn(f'world DB 기록 실패: {e}')
    path = os.path.expanduser(tm.sp.get('common', {}).get('log_jsonl', ''))
    if path:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'ts': time.time(), 'skill': skill, 'ok': ok, **result}, ensure_ascii=False) + '\n')
        except OSError as e:
            log(tm).warn(f'jsonl 기록 실패: {e}')


def world_move(tm, cls, from_xy, to_xyz, label):
    tm._shelf_cache = None                         # 물건을 옮겼으면 노란 선반 기억 버림
    tm._shelf_pinned = False
    if getattr(tm, 'world', None) is None:
        return
    try:
        tm.world.record_move(cls, list(from_xy[:2]), list(to_xyz[:3]), label=label, ref='special')
    except Exception as e:                        # noqa: BLE001
        log(tm).warn(f'world DB 이동 기록 실패: {e}')


def detect(tm, cls, fallback_xyz=None):
    """비전 → 베이스 mm. 실패하면 fallback (없으면 TaskFailed). 대체 값을 쓰면 알린다."""
    try:
        xyz = tm.detect_one(cls)
        return np.asarray(xyz, float), 'vision'
    except TaskFailed:
        if fallback_xyz is None:
            raise
    log(tm).warn(f"'{cls}' 인식 실패 → 설정 자리 {fallback_xyz}")
    return np.asarray(fallback_xyz, float), 'fallback'


def top_pick(tm, xy, grasp_tip_z, pre_lift, open_width, ori, vel, final_vel=None):
    """위에서 수직으로 집기 (손끝 높이 기준). 들어 올린 pre 자세에서 끝남"""
    grasp = pose(xy, tcp_z(tm, grasp_tip_z), ori)
    pre = pose(xy, tcp_z(tm, grasp_tip_z + pre_lift), ori)
    tm.grip(False, width=int(open_width))
    mv(tm, pre, vel)
    mv(tm, grasp, final_vel or vel * 0.4)
    tm.grip(True)
    mv(tm, pre, vel * 0.6)


def soft_place(tm, xy, place_tip_z, pre_lift, ori, vel, c, slow=True):
    """내려놓기: pre → 마지막 soft_last_mm 위까지 위치 제어 → (실물) z 순응으로 마지막 구간 + 닿으면 놓기"""
    z_place = tcp_z(tm, place_tip_z)
    soft = float(c.get('place_soft_last_mm', 10.0))
    pre = pose(xy, z_place + pre_lift, ori)
    above = pose(xy, z_place + soft, ori)
    v_final = tm.speed('speed_final_approach_mms') if slow else vel * 0.4
    mv(tm, pre, vel)
    mv(tm, above, v_final)
    if dry(tm):
        mv(tm, pose(xy, z_place, ori), v_final)
    else:
        dr = tm.dr
        f0 = mean_force(tm, {'force_samples': 5})
        try:
            dr.task_compliance_ctrl(stx=[float(v) for v in c.get('place_stiffness', [3000, 3000, 500, 200, 200, 200])])
            dr.amovel([float(v) for v in pose(xy, z_place - 2.0, ori)], vel=[min(v_final, 20.0), 20.0],
                      acc=[40.0, 40.0])
            t0 = time.monotonic()
            while time.monotonic() - t0 < 4.0:
                tm.check()
                if np.linalg.norm(np.asarray(tm.tool_force(), float) - f0) > float(c.get('place_contact_n', 3.0)):
                    stop_motion(tm)
                    break
                if dr.check_motion() == dr.DR_STATE_IDLE:
                    break
                time.sleep(0.02)
        finally:
            dr.release_compliance_ctrl()
    tm.grip(False)
    mv(tm, pre, vel)


# ====================================================================== 1. 물 따르기
# 자세 계산은 pour_geom (옆에서 잡기 + 옆으로 기울이기). 11-30 가상 컨트롤러 IK 로 확인한 방식.

def cam_view_pose(tm, cup_xy, rim_z, c, ori):
    """카메라가 컵 중심 바로 위 view_cam_above_rim_mm 에 오는 TCP 자세 (물통은 든 채)"""
    R0 = Rotation.from_euler('ZYZ', ori, degrees=True)
    cam_off = R0.apply(np.asarray(tm.T_g2c, float)[:3, 3])
    z = rim_z + float(c['view_cam_above_rim_mm']) - cam_off[2]
    return pose(np.asarray(cup_xy, float) - cam_off[:2], z, ori)


def make_level_sensor(tm, c):
    src = c.get('level_source', 'auto')
    if src == 'fake' or (src == 'auto' and dry(tm)):
        return FakeCupLevel(floor_z=float(tm.table_z) + 8.0, seed=int(time.time()) % 1000, **c.get('fake', {}))
    return None


def measure_level(tm, cup_xyz, c, fake):
    """멈춘 자세에서 컵 안쪽 측정 → dict(ok, inner_z, rim_z)"""
    time.sleep(0 if dry(tm) else float(c['settle_sec']))
    tm.check()
    if fake is not None:
        return fake.measure()
    if getattr(tm, 'cup_sensor', None) is None:
        return {'ok': False, 'reason': 'depth 측정기 없음'}
    frame = tm.cup_sensor()                        # (depth(mm), intr) 또는 (None, None)
    if frame is None or frame[0] is None:
        return {'ok': False, 'reason': 'depth 프레임 없음'}
    depth, intr = frame
    return measure_cup(depth, intr, tm.T_g2c, tm.posx(), cup_xyz, float(c['cup_inner_radius_mm']))



def ik_reachable(tm, poses, label):
    """실물(두산 dr 에 ikin 이 있을 때)만: 해 공간 0~7 중 하나에서 모든 자세가 닿고 fkin 이 맞는지. 아니면 True(검사 불가)"""
    dr = tm.dr
    if dr is None or not hasattr(dr, 'ikin') or not hasattr(dr, 'fkin'):
        return True
    common = set(range(8))
    for p in poses:
        ok = set()
        Rt = Rotation.from_euler('ZYZ', p[3:], degrees=True)
        for sol in range(8):
            try:
                q = np.asarray(dr.ikin([float(v) for v in p], sol, ref=dr.DR_BASE), float)
                x = np.asarray(dr.fkin(q.tolist(), ref=dr.DR_BASE), float)
            except Exception:                     # noqa: BLE001
                continue
            if q.shape != (6,) or abs(q[2]) > 150 or abs(q[4]) < 10:
                continue
            ang = np.rad2deg((Rt.inv() * Rotation.from_euler('ZYZ', x[3:6], degrees=True)).magnitude())
            if np.linalg.norm(x[:3] - np.asarray(p[:3])) < 1.0 and ang < 0.5:
                ok.add(sol)
        common &= ok
        if not common:
            log(tm).warn(f'[pour] {label}: 닿지 않는 자세 {np.round(p, 1).tolist()}')
            return False
    return True


def rest_ok(tm, xy, obstacles, c):
    """물통 내려둘 자리가 식탁 안·선반 밖이고 다른 물체에서 rest_clear_mm 떨어져 있나"""
    lo, hi = table_bounds(tm)
    if not (lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]):
        return False
    if any(in_box(xy, b) for b in exclude_boxes(tm)):
        return False
    return all(np.hypot(*(np.asarray(o, float)[:2] - xy)) >= float(c['rest_clear_mm']) for o in obstacles)


def plan_pour(tm, cup_xy, rim_z, c, bottle_home=None, obstacles=()):
    """따를 자리·방향 고르기: (컵 지금 자리 | pour_spot) × pour_dir_options 중 충돌 검사와 (실물이면) IK 를 통과하는 첫 조합.
    물통 내려둘 자리는 컵 옆(rest_offset)이 비어 있으면 거기, 아니면 물통 원래 자리.
    → (자리 xy, 그 조합의 설정 c2, 물통 내려둘 자리 xy)"""
    locs = [np.asarray(cup_xy, float)]
    if c.get('pour_spot_xy') is not None:
        locs.append(np.asarray(c['pour_spot_xy'], float))
    reasons = []
    for loc in locs:
        if np.linalg.norm(loc) > float(c['max_pour_radius_mm']):
            reasons.append(f'{loc.round(0).tolist()} 너무 멂 ({np.linalg.norm(loc):.0f} mm)')
            continue
        for dd in c['pour_dir_options']:
            c2 = {**c, 'pour_dir_deg': float(dd)}
            try:
                rp = G.round_poses(loc, rim_z, c2, float(c['max_angle_deg']), tm.table_z, tip_off(tm))
            except ValueError as e:
                reasons.append(f'{loc.round(0).tolist()} {dd}°: {e}')
                continue
            rest = G.rest_spot(loc, c2)
            if not rest_ok(tm, rest, obstacles, c):
                if bottle_home is None:
                    reasons.append(f'{dd}°: 물통 둘 자리가 막힘')
                    continue
                rest = np.asarray(bottle_home, float)
            grasps = list(G.side_grasp_poses(rest, c2, tm.table_z, tip_off(tm)))
            if not ik_reachable(tm, [p for _, p in rp[:len(rp) // 2 + 1]] + grasps, f'{loc.round(0).tolist()} {dd}°'):
                reasons.append(f'{loc.round(0).tolist()} {dd}°: IK')
                continue
            return loc, c2, rest
    raise TaskFailed('따를 자세가 없음: ' + '; '.join(reasons))


def side_pick(tm, xy, c, vel):
    """물통 옆에서(숙여) 잡기 → 살짝 들기. 들고 있는 자세 반환"""
    pre, grasp, lift = G.side_grasp_poses(np.asarray(xy, float), c, tm.table_z, tip_off(tm))
    above_pre = list(np.r_[np.asarray(pre[:3]) + [0, 0, float(c['carry_raise_mm'])], pre[3:]])
    tm.grip(False, width=int(c['bottle_open_width']))
    mv(tm, above_pre, vel)
    mv(tm, pre, vel * 0.5)
    mv(tm, grasp, float(c['tilt_vel_mms']))
    tm.grip(True)
    tm.holding = 'bottle'
    mv(tm, lift, float(c['tilt_vel_mms']))
    carry = list(np.r_[np.asarray(lift[:3]) + [0, 0, float(c['carry_raise_mm'])], lift[3:]])
    mv(tm, carry, float(c['carry_vel_mms']))
    return carry


def side_place(tm, xy, c, vel):
    """든 물통을 xy 에 세워 놓기: 위 → 놓는 자세(잡을 때와 같은 자세) → 열기 → 툴 -z 로 빠지기 → 위"""
    pre, grasp, lift = G.side_grasp_poses(np.asarray(xy, float), c, tm.table_z, tip_off(tm))
    above = list(np.r_[np.asarray(lift[:3]) + [0, 0, float(c['carry_raise_mm'])], lift[3:]])
    mv(tm, above, float(c['carry_vel_mms']))
    mv(tm, lift, float(c['tilt_vel_mms']))
    place = list(np.r_[np.asarray(grasp[:3]) + [0, 0, 2.0], grasp[3:]])      # 2 mm 위에서 놓기 (실물: 순응으로 대체 가능)
    mv(tm, place, float(c['tilt_vel_mms']) * 0.5)
    tm.grip(False, width=int(c['bottle_open_width']))
    tm.holding = None
    mv(tm, list(np.r_[np.asarray(pre[:3]) + [0, 0, 2.0], pre[3:]]), vel * 0.5)
    mv(tm, list(np.r_[np.asarray(pre[:3]) + [0, 0, float(c['carry_raise_mm'])], pre[3:]]), vel)


def tilt_round(tm, cup_xy, rim_z, c, max_angle, f_ref, fake):
    """한 회차: 시작 자세 위 → 세운 시작 자세 → 최대 각도(5°씩) → hold → 세우기 → 위로"""
    rp = G.round_poses(np.asarray(cup_xy, float), rim_z, c, max_angle, tm.table_z, tip_off(tm))
    start = rp[0][1]
    above = list(np.r_[np.asarray(start[:3]) + [0, 0, float(c['carry_raise_mm'])], start[3:]])
    mv(tm, above, float(c['carry_vel_mms']))
    mv(tm, start, float(c['tilt_vel_mms']))
    half = len(rp) // 2
    for i, (th, p) in enumerate(rp):
        mv(tm, p, float(c['tilt_vel_mms']))
        f = np.asarray(tm.tool_force(), float)
        if np.linalg.norm(f - f_ref) > float(c['collision_force_n']):
            mv(tm, above, float(c['tilt_vel_mms']))
            raise TaskFailed(f'따르기 중 힘 변화 {np.linalg.norm(f - f_ref):.1f} N — 충돌로 보고 멈춤')
        if i == half:
            if fake is not None:
                fake.pour(max_angle)
            time.sleep(0 if dry(tm) else float(c['hold_sec']))
    mv(tm, above, float(c['tilt_vel_mms']))


def pour_water(tm, args):
    c = cfg(tm, 'pour')
    ori = list(c['orientation'])
    vf = tm.speed('speed_free_mms')
    res = {'stage': 'detect'}
    fake = make_level_sensor(tm, c)
    try:
        # 1) 식탁 관찰 → 컵·물통 (비전 좌표 + z)
        tm.observe_table()
        cup, _ = detect(tm, c['cup_class'])
        bottle, bsrc = detect(tm, c['bottle_class'], list(c['fallback_bottle_xy']) + [0.0])
        cup_xy, bottle_home = cup[:2].copy(), bottle[:2].copy()
        res.update(cup_xy=cup_xy.round(1).tolist(), bottle_xy=bottle_home.round(1).tolist(), bottle_src=bsrc)
        rim_guess = tm.table_z + float(c['cup_rim_tip_z'])
        # 2) 따를 자리·방향 정하기 (닿는지 먼저 확인하고 움직임)
        res['stage'] = 'plan'
        try:
            others = [d['xyz'] for d in tm.detect_all(list(c['obstacle_classes']))]
        except TaskFailed:
            others = []
        others = [o for o in others if np.hypot(*(np.asarray(o)[:2] - cup_xy)) > 5 and
                  np.hypot(*(np.asarray(o)[:2] - bottle_home)) > 5]
        loc, c2, rest = plan_pour(tm, cup_xy, rim_guess, c, bottle_home, others)
        res.update(pour_xy=loc.round(1).tolist(), pour_dir_deg=c2['pour_dir_deg'], rest_xy=rest.round(1).tolist())
        tm.say('물 따라 드릴게요')
        if np.linalg.norm(loc - cup_xy) > 5.0:          # 컵이 너무 멀면 따르기 좋은 자리로 먼저 옮김
            res['stage'] = 'move_cup'
            top_pick(tm, cup_xy, c['cup_grasp_tip_z'], 120.0, c['cup_open_width'], ori, vf)
            tm.holding = 'cup'
            soft_place(tm, loc, c['cup_place_tip_z'], 120.0, ori, vf, c, slow=False)
            tm.holding = None
            world_move(tm, 'cup', cup_xy, np.r_[loc, tm.table_z], 'pour_spot')
            cup_xy = loc
        # 3) 컵 위 관찰 → 빈 컵 바닥·테두리
        res['stage'] = 'empty_measure'
        mv(tm, cam_view_pose(tm, cup_xy, rim_guess, c, ori), vf)
        m0 = measure_level(tm, np.r_[cup_xy, rim_guess], c, fake)
        if not m0.get('ok'):
            raise TaskFailed(f"빈 컵 측정 실패: {m0.get('reason')}")
        rim_z = m0['rim_z'] if m0.get('rim_z') is not None else rim_guess
        plan = PourPlan(c, m0['inner_z'], rim_z=m0.get('rim_z'))
        res.update(empty_inner_z=round(m0['inner_z'], 1), rim_z=round(rim_z, 1))
        if plan.depth < 20.0:
            raise TaskFailed(f'컵 안쪽 깊이가 이상함 ({plan.depth:.0f} mm) — 컵이 이미 찼거나 측정 오류')
        log(tm).info(f'[pour] 깊이 {plan.depth:.0f} mm, 목표 {plan.h_lo:.0f}~{plan.h_hi:.0f}, 상한 {plan.h_max:.0f}, '
                     f'방향 {c2["pour_dir_deg"]:.0f}°')
        # 4) 회차 반복: 물통 집기 → 따르기 → 옆 자리에 놓기 → 컵 위에서 재기
        res['stage'] = 'pour'
        where = bottle_home
        status, nxt = plan.decide()
        stuck = 0
        F0 = None
        while status == 'continue':
            h_before = plan.h
            side_pick(tm, where, c2, vf)
            f_hold = mean_force(tm, c)
            F0 = f_hold if F0 is None else F0
            tilt_round(tm, cup_xy, rim_z, c2, nxt, f_hold, fake)
            F1 = mean_force(tm, c)
            side_place(tm, rest, c2, vf)
            where = rest
            mv(tm, cam_view_pose(tm, cup_xy, rim_z, c, ori), vf)
            m = measure_level(tm, np.r_[cup_xy, rim_z], c, fake)
            if not m.get('ok'):
                raise TaskFailed(f"따르는 중 측정 실패: {m.get('reason')}")
            h = plan.level(m['inner_z'])
            plan.update(nxt, h)
            drop = float(np.linalg.norm(f_hold - F1))
            log(tm).info(f'[pour] {len(plan.hist)}회차 {nxt:.0f}° → h={h:.1f} mm (힘 변화 {drop:.2f} N)')
            if abs(h - h_before) < 2.0 and drop < float(c['weight_min_drop_n']):
                stuck += 1
                if stuck >= 2:
                    raise TaskFailed('두 번 연속 안 나옴 — 입구가 막혔거나 물통이 비었음')
            status, nxt = plan.decide()
        res.update(plan.summary(), end_reason=status, F0=(F0.round(2).tolist() if F0 is not None else None))
        # 5) 물통 원래 자리에
        res['stage'] = 'return_bottle'
        if np.linalg.norm(np.asarray(where) - bottle_home) > 1.0:
            side_pick(tm, where, c2, vf)
            side_place(tm, bottle_home, c2, vf)
        world_move(tm, 'bottle', bottle_home, np.r_[bottle_home, tm.table_z], 'bottle_home')
        res['h_final_mm'] = round(plan.h, 1)
        # 6) 컵을 사람 손 옆 식탁에 (손에 쥐여주지 않음)
        res['stage'] = 'bring_cup'
        top_pick(tm, cup_xy, c['cup_grasp_tip_z'], 120.0, c['cup_open_width'], ori, vf)
        tm.holding = 'cup'
        spot = np.asarray(tm.near_hand_spot(float(c['cup_near_hand_mm'])), float)
        tm.state_note('PLACE_NEAR_HAND', f'{np.round(spot, 0).tolist()}')
        soft_place(tm, spot, c['cup_place_tip_z'], 120.0, ori, tm.speed('speed_near_human_mms'), c, slow=True)
        tm.holding = None
        world_move(tm, 'cup', cup_xy, np.r_[spot, tm.table_z], 'near_hand')
        res.update(stage='done', cup_to=spot.round(1).tolist())
        ok = plan.h >= plan.h_lo * 0.8
        tm.say('여기 있어요' if ok else '조금 모자라지만 여기 있어요')
        record(tm, 'pour_water', ok, res)
        return res
    except (SafetyAbort, TaskCancelled, TaskFailed) as e:
        res['error'] = f'{type(e).__name__}: {e}'
        record(tm, 'pour_water', False, res)
        raise


# ====================================================================== 2. 휴지
def bring_tissue(tm, args):
    c = cfg(tm, 'tissue')
    ori0 = list(c['orientation'])
    vf = tm.speed('speed_free_mms')
    res = {}
    try:
        tm.observe_table()
        fb = c.get('dry_box') if dry(tm) else c.get('fallback_box')
        try:
            det = tm.detect_all([c['box_class']]) if hasattr(tm, 'detect_all') else []
        except TaskFailed:
            det = []
        if det:
            d = max(det, key=lambda e: e.get('score', 0))
            xyz, yaw, src = np.asarray(d['xyz'], float), float(d.get('yaw', 0.0) or 0.0), 'vision'
        elif fb:
            xyz, yaw, src = np.asarray(fb['xyz'], float), float(fb.get('yaw_deg', 0.0)), 'fallback'
        else:
            raise TaskFailed('각티슈 상자를 못 찾음')
        if src == 'vision' and hasattr(tm, 'detect_all'):   # 12-01 형님: 뽑힌 휴지(seg) 중심으로 → 상자 중심이 아니라
            try:
                tis = [e for e in tm.detect_all([c.get('tissue_class', 'tissue')])
                       if np.linalg.norm(np.asarray(e['xyz'][:2], float) - xyz[:2]) < float(c.get('tissue_near_mm', 120.0))]
            except TaskFailed:
                tis = []
            if tis:
                t = max(tis, key=lambda e: e.get('score', 0))
                v = np.asarray(t['xyz'][:2], float) - xyz[:2]       # 12-02: 늘어진 휴지 seg 는 상자에서 멀리 잡힘 →
                lim = c.get('tissue_max_shift_mm')                 #   (12-02 형님: 제한 없이 seg 중심 그대로 — 설정에 넣을 때만 제한)
                if lim is not None and np.linalg.norm(v) > float(lim):
                    t = dict(t, xyz=np.r_[xyz[:2] + v / np.linalg.norm(v) * float(lim), t['xyz'][2]])
                tm.get_logger().info(f"[인식] 휴지(seg) 중심 {np.round(t['xyz'][:2], 0).tolist()} 로 잡기 "
                                     f"(상자 중심 {np.round(xyz[:2], 0).tolist()})")
                xyz = np.r_[np.asarray(t['xyz'][:2], float), xyz[2]]
                res['tissue_xy'] = np.round(xyz[:2], 1).tolist()
            else:
                tm.get_logger().warn('[인식] 휴지(seg) 못 봄 → 상자 중심으로')
        top = xyz[2] if c['box_top_from'] == 'vision' else tm.table_z + float(c['box_height_mm'])
        top_tip = top - tm.table_z                     # 식탁 위 윗면 높이
        res.update(box_xyz=xyz.round(1).tolist(), yaw=yaw, src=src, top_tip_z=round(float(top_tip), 1))
        tm.say('휴지 드릴게요')
        ori = yawed(ori0, yaw + float(c['yaw_offset_deg']))
        grasp_tip = top_tip + float(c['grasp_above_top_mm']) - float(c['open_tip_rise_mm'])
        above = pose(xyz[:2], tcp_z(tm, grasp_tip + float(c['approach_above_mm'])), ori)
        grasp = pose(xyz[:2], tcp_z(tm, grasp_tip), ori)
        tm.grip(False, width=int(c['open_width']))          # 넓게 벌림 (누운 휴지도 들어오게)
        mv(tm, above, vf)
        mv(tm, grasp, float(c['final_vel_mms']))
        tm.grip(True)                                         # 약하게 (RG2 힘은 실물 설정)
        tm.holding = 'tissue'
        mv(tm, pose(xyz[:2], tcp_z(tm, grasp_tip + float(c['pull_up_mm'])), ori), float(c['pull_vel_mms']))
        spot = np.asarray(tm.near_hand_spot(float(c['near_hand_mm'])), float)
        vn = tm.speed('speed_near_human_mms')
        # 옮기기: 뽑은 높이 그대로 중간 경유점(로봇 가까운 쪽이라 높이 닿음) → 손 옆 위 carry_tip_z → 내려놓기.
        # 11-30 가상 컨트롤러: (650, 0) 에서 뽑은 높이(손끝 267)는 닿지 않아 팔이 비스듬히 낮게 가로질렀음.
        pull_tip = grasp_tip + float(c['pull_up_mm'])
        via = xyz[:2] + (spot - xyz[:2]) * float(c['carry_via_frac'])
        via_tip = min(pull_tip, float(c['carry_via_max_tip_z']))
        via_p = pose(via, tcp_z(tm, via_tip), ori)
        carry = max(float(c['carry_tip_z']), c['release_tip_z'] + 60.0)
        spot_p = pose(spot, tcp_z(tm, carry), ori0)
        while not ik_reachable(tm, [via_p, spot_p], 'tissue carry') and carry > c['release_tip_z'] + 60.0:
            carry -= 20.0                                     # 실물: 닿을 때까지 낮춤 (시뮬은 mv 도착 확인이 잡음)
            spot_p = pose(spot, tcp_z(tm, carry), ori0)
        res['carry_tip_z'] = carry
        mv(tm, via_p, vn)
        mv(tm, spot_p, vn)
        mv(tm, pose(spot, tcp_z(tm, float(c['release_tip_z'])), ori0), tm.speed('speed_final_approach_mms'))
        tm.grip(False)
        tm.holding = None
        mv(tm, pose(spot, tcp_z(tm, float(c['release_tip_z']) + 100.0), ori0), vn)
        res['to'] = spot.round(1).tolist()
        tm.say('여기 있어요')
        record(tm, 'bring_tissue', True, res)
        return res
    except (SafetyAbort, TaskCancelled, TaskFailed) as e:
        res['error'] = f'{type(e).__name__}: {e}'
        record(tm, 'bring_tissue', False, res)
        raise


# ====================================================================== 3. 닦기 미러링
def table_bounds(tm):
    ws = tm.wp.get('workspace', {'min': [250, -450, 0], 'max': [800, 450, 450]})
    return (tuple(ws['min'][:2]), tuple(ws['max'][:2]))


def exclude_boxes(tm):
    b = tm.layout.get('shelf_bounds_xy_mm')
    return [(tuple(b['min']), tuple(b['max']))] if b else []


def record_hand_path(tm, c, t_req):
    """동작 확정 시각 t_req 기준으로 prebuffer 부터 손이 끝날 때까지(최대 max_record_sec) 경로를 모은다.
    로봇은 관찰 자세에 멈춘 채 (손목 RealSense 가 손을 봄)."""
    src = (c.get('hand_sources') or ['rs'])[0]
    t0 = t_req - float(c['prebuffer_sec'])
    deadline = t_req + float(c['max_record_sec'])
    t_end = None
    while True:
        tm.check()
        now = time.monotonic()
        ts, ps = tm.hands.path(t0, now, source=src)
        done, t_end = wipe_segment(ts, ps, tm.table_z, c['hand_max_height_mm'], c['end_still_mm'],
                                   c['end_still_sec'])
        if done or now >= deadline:
            break
        time.sleep(0.05)
    ts, ps = tm.hands.path(t0, t_end if t_end is not None else time.monotonic(), source=src)
    return ts, ps


def block_pick(tm, xy, c, ori, vf):
    """매직블록 집기 (12-01 형님): 좁게(80) 벌려 위로 → 마지막 구간은 순응 제어로 천천히, 바닥에 닿으면 멈춤
    → 순응 켠 채 60 mm 까지만 약하게 좁힘 (세게 쥐어 찌그러지지 않게) → 들기"""
    from assist_special import bottle_taught as BT
    tip = float(c['block_grasp_tip_z'])
    tm.grip(False, width=int(c['block_open_width']))
    mv(tm, pose(xy, tcp_z(tm, tip + 120.0), ori), vf)
    mv(tm, pose(xy, tcp_z(tm, tip + 15.0), ori), vf * 0.3)
    (getattr(tm, '_act', None) or log(tm).info)('매직블록: 순응 제어로 천천히 내려가 잡기 (바닥 닿으면 멈춤)')
    from assist_special import scan_views as SV
    tgt = pose(xy, tcp_z(tm, tip) + SV.shelf_dz(tm, xy), ori)
    BT.soft_down(tm, tgt, float(c.get('block_down_vel', 8.0)), contact_n=float(c.get('block_contact_n', 2.5)),
                 over_mm=0.0, stx=[2000, 2000, 400, 200, 200, 200])
    try:                                                  # 블록 밑면(=닿은 면) 과 TCP 의 실제 거리 → 닦을 때 높이 기준
        if not dry(tm):
            surf = float(tm.table_z) + SV.shelf_dz(tm, xy)
            seen = (getattr(tm, '_det_seen', {}) or {}).get('magic_block')
            if seen is not None and np.isfinite(seen[2]):   # 12-02 형님: 깊이로 잰 블록 윗면 − 블록 높이 = 실제 밑면(선반 면)
                surf = float(seen[2]) - float(c.get('block_size_mm', [65, 101, 22])[2])
            tm._block_tcp_offset = float(tm.posx()[2]) - surf
            tm._block_surface, tm._block_home_xy, tm._block_pick_z = surf, np.asarray(xy, float)[:2], float(tm.posx()[2])
            log(tm).info(f'[wipe] 블록 밑면 ↔ TCP 거리 {tm._block_tcp_offset:.1f} mm (잡은 자리에서 잼)')
    except Exception:  # noqa: BLE001
        pass
    try:
        if getattr(tm, 'gripper', None) is not None:
            tm.gripper.move_gripper(int(c.get('block_grip_width', 600)), int(c.get('block_grip_force', 200)))
            t0 = time.monotonic()
            while tm.gripper.get_status()[0] and time.monotonic() - t0 < 5.0:
                time.sleep(0.1)
        else:
            tm.grip(True)
        time.sleep(0.3)
    finally:
        BT.comply(tm, False)
    tm.holding = 'magic_block'
    mv(tm, pose(xy, tcp_z(tm, tip + 120.0), ori), vf * 0.5)


def wait_hands_clear(tm, xy, c, label):
    """사람 손·팔이 경로에서 clear_margin 밖에 clear_hold_sec 동안 있어야 True. 감시가 죽었으면 False."""
    t_start = time.monotonic()
    ok_since = None
    announced = False
    while True:
        tm.check()
        now = time.monotonic()
        if c['require_monitor'] and not tm.hands.alive(now, float(c['monitor_alive_sec'])):
            log(tm).error('[wipe] 손 감시 토픽이 없음 → 사람 위치를 몰라서 하지 않음')
            return False
        pts = tm.hands.recent_points(now, float(c['hand_max_age_sec']))
        if hand_clear(pts, xy, float(c['clear_margin_mm'])):
            ok_since = ok_since or now
            if now - ok_since >= float(c['clear_hold_sec']):
                return True
        else:
            ok_since = None
            if not announced:
                tm.say('손을 조금 떼 주시면 따라 닦을게요')
                announced = True
        if now - t_start > float(c['wait_clear_timeout_sec']):
            log(tm).warn(f'[wipe] {label}: 손이 계속 작업 영역 안')
            return False
        time.sleep(0.05)


def replay(tm, path, z, ori, c):
    """경로 재생 (식탁 위 hover). 위치 제어가 주, 순응(z 부드럽게)은 안전망. 사람 손이 가까워지면 일시정지, 안 비키면 중단."""
    xy, dt = path['xy'], path['dt']
    poses = [pose(p, z, ori) for p in xy]
    if hasattr(tm, 'check_tip_height'):
        for p in poses:
            tm.check_tip_height(np.asarray(p[:3], float))
    margin, max_age = float(c['clear_margin_mm']), float(c['hand_max_age_sec'])

    def person_near(i):
        pts = tm.hands.recent_points(time.monotonic(), max_age)
        return not hand_clear(pts, xy[max(0, i - 1):], margin)

    if dry(tm):
        scale = float(c.get('dry_time_scale', 1.0))
        for i, (p, d) in enumerate(zip(poses, dt)):
            t_wait0 = time.monotonic()
            if person_near(i):
                log(tm).warn(f'(dry) wipe {i}번째 점: 사람 손 가까움 → 일시정지')
            while person_near(i):                         # 실물에서는 move_pause
                tm.check()
                if time.monotonic() - t_wait0 > float(c['wait_clear_timeout_sec']):
                    raise TaskFailed('닦는 중 사람 손이 계속 가까움 → 중단')
                time.sleep(0.05)
            tm.publish_work_point(p[:3])
            time.sleep(float(d) * scale)
        log(tm).info(f'(dry) wipe 재생 {len(poses)}점 {path["length_mm"]:.0f} mm {path["duration_sec"]:.1f} s')
        return
    dr = tm.dr
    vmax = float(c['max_speed_mms'])
    try:
        dr.task_compliance_ctrl(stx=[float(v) for v in c['stiffness']])
        time.sleep(0.5)                               # 12-02 실물: 순응을 켜는 순간 힘값이 튐 → 안정된 뒤 기준값
        f0 = mean_force(tm, {'force_samples': 10})
        segments = [poses] if c.get('use_spline', True) else [[p] for p in poses[1:]]
        for seg in segments:
            tm.publish_work_point(seg[-1][:3])
            if len(seg) > 1:
                rc = dr.amovesx([dr.posx(p) for p in seg], vel=[vmax, 30.0], acc=[2 * vmax, 60.0],
                                time=float(path['duration_sec']))
            else:
                rc = dr.amovel([float(v) for v in seg[0]], vel=[vmax, 30.0], acc=[2 * vmax, 60.0])
            if rc not in (0, None):
                raise TaskFailed('두산 경로 명령 실패')
            paused, t_pause = False, 0.0
            time.sleep(0.1)
            while True:
                tm.check()
                i = int(np.argmin(np.linalg.norm(xy - np.asarray(tm.posx()[:2]), axis=1)))
                if person_near(i):
                    if not paused:
                        dsr_srv(tm).move_pause()
                        paused, t_pause = True, time.monotonic()
                        tm.say('손이 가까워서 잠깐 멈출게요')
                    elif time.monotonic() - t_pause > float(c['wait_clear_timeout_sec']):
                        stop_motion(tm)
                        raise TaskFailed('닦는 중 사람 손이 계속 가까움 → 중단')
                elif paused and not tm.pause_flag:
                    dsr_srv(tm).move_resume()
                    paused = False
                df = np.asarray(tm.tool_force(), float) - f0
                # 12-02: 지그재그 꺾일 때 옆 방향 관성은 무시하고, 식탁에 눌리는 위아래(z) 힘만 봄
                if abs(float(df[2])) > float(c['contact_force_n']):
                    stop_motion(tm)
                    raise TaskFailed(f'닦는 중 위아래 힘 {df[2]:+.1f} N → 닿은 것으로 보고 멈춤')
                if not paused and not tm.pause_flag and dr.check_motion() == dr.DR_STATE_IDLE:
                    break
                time.sleep(0.05)
    finally:
        try:
            dr.release_compliance_ctrl()
            dr.set_ref_coord(dr.DR_BASE)
        except Exception as e:                    # noqa: BLE001
            log(tm).error(f'순응제어 해제 실패: {e}')


def wipe_mirror(tm, args):
    c = cfg(tm, 'wipe')
    if dry(tm) and not args.get('require_monitor', False):
        c['require_monitor'] = bool(c.get('require_monitor_dry', False))
    ori = list(c['orientation'])
    vf = tm.speed('speed_free_mms')
    t_req = float(args.get('t_req', getattr(tm, 'req_t', None) or time.monotonic()))
    res = {}
    lifted_tip = float(c['transit_tip_z'])
    try:
        # 1) 사람 닦는 경로 녹화 (관찰 자세에서 멈춘 채)
        tm.observe_table()
        tm.say('따라 닦을게요')
        ts, ps = record_hand_path(tm, c, t_req)
        mode = c.get('wipe_mode', 'area')
        if mode == 'area':                         # 손바닥 중심점들 → 영역 → 지그재그 (기본, 안정적)
            path = area_zigzag(ts, ps, c, tm.table_z, table_bounds(tm), exclude_boxes(tm))
        else:                                      # path: 손바닥 중심이 지나간 길 그대로 (미러링)
            path = process_path(ts, ps, c, tm.table_z, table_bounds(tm), exclude_boxes(tm))
        res.update(n_raw=int(len(ts)), length_mm=round(path['length_mm'], 1), clipped=path['clipped'],
                   dropped=path['dropped'], reason=path['reason'])
        for k in ('center', 'size_mm', 'angle_deg', 'corners'):
            if k in path:
                res['area_' + k] = path[k]
        if not path['ok']:
            if not c.get('fallback_zigzag', True):
                tm.say('닦는 동작이 잘 안 보였어요')
                record(tm, 'wipe_mirror', False, res)
                return res
            ctr = np.median(ps[:, :2], axis=0) if len(ps) else np.asarray(tm.user_front(), float)
            lo, hi = table_bounds(tm)
            ctr = np.clip(ctr, np.add(lo, 60), np.subtract(hi, 60))
            path = default_zigzag(ctr)
            res['mode'] = 'default_zigzag'
        else:
            res['mode'] = mode
        t_user0 = float(ts[0]) if len(ts) else t_req
        t_user1 = float(ts[-1]) if len(ts) else t_req
        # 팔이 닿는 범위로 자르기 (11-30 RViz TCP174: 식탁 높이 x≈740 닿지 않음 → 블록 든 채 낮게 멈춤).
        # 블록을 집기 전에 확인한다. 실물은 IK 로 다시 보고 안 닿으면 20 mm 씩 줄인다.
        z_hover = tcp_z(tm, float(c['hover_mm']) + float(c['block_protrude_mm']))
        if getattr(tm, '_block_tcp_offset', None) is not None:
            pass                                       # 블록 잡은 뒤 다시 계산 (아래)
        elif c.get('hover_tcp_z_abs') is not None:     # 예비값
            z_hover = float(c['hover_tcp_z_abs'])
        rmax = float(c['max_reach_radius_mm'])
        path, n_far = clip_reach(path, rmax, float(c['max_speed_mms']))
        while not ik_reachable(tm, [pose(p, z, ori) for p in path['xy'] for z in (z_hover, tcp_z(tm, lifted_tip))],
                               'wipe'):
            rmax -= 20.0
            if rmax < float(c['min_reach_radius_mm']):
                tm.say('닦을 자리가 팔이 닿지 않는 곳이에요')
                raise TaskFailed('닦기 영역이 팔이 닿는 범위 밖')
            path, k = clip_reach(path, rmax, float(c['max_speed_mms']))
            n_far += k
        if n_far:
            log(tm).warn(f'[wipe] 팔이 닿지 않는 {n_far}점을 반경 {rmax:.0f} mm 안으로 당김')
            res.update(reach_clipped=n_far, reach_radius_mm=rmax)
        if hasattr(tm, 'show_wipe_area'):                # 닦을 영역 표시 (RViz·UI)
            try:
                tm.show_wipe_area(path, res['mode'])
            except Exception as e:                       # noqa: BLE001  (표시는 동작을 막지 않음)
                log(tm).warn(f'[wipe] 영역 표시 실패: {e}')
        res['track_point'] = c.get('track_point', 'three_tips')
        res.update(points=len(path['xy']), duration_sec=round(path['duration_sec'], 2),
                   path_xy=np.round(path['xy'], 1).tolist())
        # 2) 매직블록 집기 (미리 쥐고 있지 않으면)
        if not c.get('block_preheld'):
            fb = list(c['fallback_block_xy']) + [0.0]
            tm._det_axis = {}
            if c.get('block_relook', True):          # 12-02 형님: 매직블록 집기 전에 노란 선반 한 번 더 보기
                from assist_special import scan_views as SV
                SV.shelf_forget(tm)
            blk, bsrc = detect(tm, c['block_class'], fb)
            block_home = blk[:2].copy()
            ax = (getattr(tm, '_det_axis', {}) or {}).get(c['block_class'])
            if ax is not None:       # 12-01 형님: 짧은 쪽(65 mm) 을 집음 → 손가락이 짧은 축(긴 축 + 90°) 방향으로 닫히게
                yaw = -(ax + 90.0) % 180.0
                yaw = yaw - 180.0 if yaw > 90.0 else yaw
                ori = [float(ori[0]), float(ori[1]), float(yaw)]
                log(tm).info(f'[wipe] 매직블록 긴 축 {ax:.0f}° → 손목 yaw {yaw:.0f}° (짧은 쪽 집기)')
                res['block_yaw'] = round(yaw, 1)
            else:
                log(tm).warn('[wipe] 매직블록 방향 못 잼 → 기본 손목 방향')
            tm._block_tcp_offset = None
            block_pick(tm, block_home, c, ori, vf)
            if getattr(tm, '_block_tcp_offset', None) is not None:   # 12-01 형님: 식탁 표면 기준 hover_mm 위
                z_hover = float(tm.table_z) + float(c['hover_mm']) + tm._block_tcp_offset
                log(tm).info(f"[wipe] 닦는 높이: 식탁면 {tm.table_z:.1f} + {c['hover_mm']} mm + 블록 거리 "
                             f"{tm._block_tcp_offset:.1f} → TCP z {z_hover:.1f}")
            elif c.get('hover_tcp_z_abs') is not None:
                z_hover = float(c['hover_tcp_z_abs'])
            tm.holding = 'magic_block'
            res.update(block_xy=block_home.round(1).tolist(), block_src=bsrc)
        else:
            block_home = None
        # 3) 경로 시작점 위 (안전 높이)에서 지연 + 사람 손 비키기 기다림
        start = path['xy'][0]
        mv(tm, pose(start, tcp_z(tm, lifted_tip), ori), vf)
        t_go = (t_user0 if c['delay_from'] == 'start' else t_user1) + float(c['delay_sec'])
        t_go = max(t_go, t_user1 + float(c['min_after_end_sec']))
        while time.monotonic() < t_go:
            tm.check()
            time.sleep(0.05)
        tm._watch_hands = True                      # 멈춰서 기다리는 동안 RealSense 손 감시 켬
        try:
            time.sleep(0.8)                            # 손 감시 노드가 첫 장면을 낼 때까지
            clear = wait_hands_clear(tm, path['xy'], c, '시작 전')
        finally:
            tm._watch_hands = False
        if not clear:
            tm.say('손이 닦을 자리에 있어서 안 할게요')
            res['aborted'] = 'hand_in_area'
            raise TaskFailed('사람 손이 작업 영역 안')
        res['actual_delay_sec'] = round(time.monotonic() - t_user0, 2)
        # 4) 내려가서 따라 하기 (식탁 위 3 mm)
        try:
            mv(tm, pose(start, z_hover + 30.0, ori), float(c['descend_vel_mms']))
            if c.get('touch_calib', True) and not dry(tm):
                # 12-02 형님: 땅을 찍고 멈춤 → 노란 선반 높이 가정이 틀려 블록 밑면 거리가 어긋남.
                #   순응 제어로 천천히 내려가 블록이 식탁에 살짝 닿는 높이를 직접 재고, 거기서 hover_mm 만큼 올려 닦음
                from assist_special import bottle_taught as BT
                (getattr(tm, '_act', None) or log(tm).info)('닦기 높이 재기: 순응 제어로 식탁에 살짝 닿을 때까지')
                BT.soft_down(tm, pose(start, z_hover - 25.0, ori), float(c.get('touch_vel', 6.0)),
                             contact_n=float(c.get('touch_contact_n', 3.0)), over_mm=0.0, stx=[3000, 3000, 500, 200, 200, 200],
                             arm_mm=40.0)
                zc = float(tm.posx()[2])
                BT.comply(tm, False)
                tm._block_tcp_offset = zc - float(tm.table_z)     # 실제 닿은 높이로 블록 거리 다시 (하한 검사도 이 값)
                z_hover = zc + float(c['hover_mm'])
                log(tm).info(f"[wipe] 식탁에 닿은 TCP z {zc:.1f} → 닦는 높이 {z_hover:.1f} (식탁 위 {c['hover_mm']} mm)")
                res['touch_z'] = round(zc, 1)
            mv(tm, pose(start, z_hover, ori), float(c['descend_vel_mms']) * 0.5)
            replay(tm, path, z_hover, ori, c)
        except TaskFailed:
            # 내려가거나 따라 하다 실패하면 블록을 든 채 낮게 멈춰 있지 않게 바로 위로 빠진다
            try:
                mv(tm, pose(tm.posx()[:2], tcp_z(tm, lifted_tip), ori), float(c['descend_vel_mms']))
            except TaskFailed as e2:
                log(tm).error(f'[wipe] 위로 빠지기 실패: {e2}')
            raise
        mv(tm, pose(path['xy'][-1], tcp_z(tm, lifted_tip), ori), float(c['descend_vel_mms']))
        # 5) 블록 제자리
        if block_home is not None:
            pz = getattr(tm, '_block_pick_z', None)
            if pz is not None and not dry(tm):
                # 12-02 실물: 선반 높이 가정(식탁+30)으로 놓다 '면에 닿음' 하한에 걸림 → 집었던 바로 그 높이 + 2 mm 에 놓기
                (getattr(tm, '_act', None) or log(tm).info)(f'매직블록 제자리에 놓기 (집은 높이 {pz:.1f} + 2 mm)')
                tm._no_shelf_dz = True                    # pz 는 실제 잰 절대 높이 → 선반 +30 을 또 더하지 않게
                try:
                    mv(tm, pose(block_home, pz + 120.0, ori), vf)
                    mv(tm, pose(block_home, pz + 15.0, ori), vf * 0.3)
                    mv(tm, pose(block_home, pz + 2.0, ori), float(c.get('block_down_vel', 8.0)) * 2)
                    tm.grip(False, width=int(c['block_open_width']))
                    tm.holding = None
                    mv(tm, pose(block_home, pz + 120.0, ori), vf * 0.5)
                finally:
                    tm._no_shelf_dz = False
            else:
                soft_place(tm, block_home, c['block_grasp_tip_z'] + 2.0, 120.0, ori, vf, cfg(tm, 'pour'), slow=False)
            tm.holding = None
        tm.say('다 닦았어요')
        record(tm, 'wipe_mirror', True, res)
        return res
    except (SafetyAbort, TaskCancelled, TaskFailed) as e:
        res['error'] = f'{type(e).__name__}: {e}'
        record(tm, 'wipe_mirror', False, res)
        raise


SPECIAL_TASKS = {'pour_water': pour_water, 'bring_tissue': bring_tissue, 'wipe_mirror': wipe_mirror}
