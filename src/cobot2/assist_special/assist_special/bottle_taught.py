"""물통 잡기·따르기 — 형님 교시 자세 (12-01 17:07)

교시 (TCP GripperDA_v1, 노란 선반 물통 (−593, 88) 기준):
  p5 posj [-131.39, -27.98, 109.90, -2.65, 95.56, 42.25]   수직 하향, 로봇 옆 (−127, −134, 253)
  p4 posj [-238.22, -13.73, 100.36, 3.09, 91.39, -64.02]   수직 하향, (−167, 225, 260)
  p3 posj [-238.61, -7.50, 107.38, 30.10, 68.31, -63.65]   손목 돌리는 중 (−319, 244, 225)
  p2 posx [-462.03, 176.11, 109.31, 33.76, -93.60, -88.62]  옆 잡기 앞 (툴 z 수평, 손가락 수평으로 닫힘)
  p1 posx [-585.11, 106.45, 89.93, 36.88, -91.66, -89.43]   잡기 (물통 몸통, 선반 위 약 63 mm)
  → 들어가기: p5 → p4 → p3 (관절) → p2 → p1 (직선), 빠지기는 반대.

잡은 자세에서 툴 y = 위(물통 축), 툴 x = 손가락 닫히는 방향(수평), 툴 z = 다가간 방향(수평).
따르기 = 툴 z 둘레로 손목(6축)만 돌림 → 물통이 툴 x 쪽으로 옆으로 기울어짐. 그 밖에는 자세를 바꾸지 않고
평행 이동만 (세운 채로).
"""
import time

import numpy as np
from scipy.spatial.transform import Rotation

from assist_arm.execution.robot_io import RobotIO, TaskFailed
from assist_special import scan_views as SV
from assist_special import special_skills as S

R_ = lambda p: Rotation.from_euler('ZYZ', p[3:6], degrees=True)  # noqa: E731


def _act(tm, msg):
    (getattr(tm, '_act', None) or tm.get_logger().info)(msg)


def _raw_mv(tm, p, vel, tol=3.0, ang_tol=1.5):
    """선반 높이 보정·옆 잡기 전환 등 래퍼 없이 직선 이동 (교시 좌표는 절대 좌표) + 도착 확인"""
    _act(tm, f'직선 이동 → xyz {np.round(p[:3], 0).tolist()} ({float(vel):.0f} mm/s)')
    RobotIO.movel(tm, [float(v) for v in p], vel)
    if S.dry(tm):
        return
    cur = np.asarray(tm.posx(), float)
    err = float(np.linalg.norm(cur[:3] - np.asarray(p[:3], float)))
    ang = float(np.rad2deg((R_(p).inv() * R_(cur)).magnitude()))
    if err > tol or ang > ang_tol:
        raise TaskFailed(f'목표 자세 미도달 {err:.1f} mm, {ang:.1f}° (목표 {np.round(p, 1).tolist()})')


def cfg(tm):
    return ((tm.sp.get('pour', {}) or {}).get('yellow', {}) or {}).get('taught_bottle', {}) or {}


def grasp_poses(tm, bottle_xy, top_z=None):
    """지금 물통 위치에 맞춰 옮긴 p2·p1 (교시 때 물통 위치와의 차이만큼 평행 이동).
    top_z: 이번에 비전으로 잰 물통 윗면 z → 교시 때(taught_top_z)와 차이만큼 잡는 높이도 옮김 (12-02, 늘 입구 아래 같은 곳)"""
    c = cfg(tm)
    b0 = np.asarray(c['bottle_xy'], float)
    b = np.asarray(bottle_xy[:2], float)
    d = b - b0
    p2 = vertical(np.asarray(c['p2'], float).copy())
    p1 = vertical(np.asarray(c['p1'], float).copy())
    if np.linalg.norm(d) <= float(c.get('max_shift_mm', 60.0)):
        p2[:2] += d                                  # 가까우면 평행 이동 (교시 각도 그대로)
        p1[:2] += d
    else:
        # 12-01 형님: 물통 위치가 고정 아님 → 교시 자세를 베이스 z 둘레로 물통 방향만큼 돌리고 반경 차이만큼 옮김
        dth = np.arctan2(b[1], b[0]) - np.arctan2(b0[1], b0[0])
        dth = (dth + np.pi) % (2 * np.pi) - np.pi
        if abs(np.degrees(dth)) > float(c.get('max_rotate_deg', 30.0)):
            raise TaskFailed(f'물통 방향이 교시 때와 {np.degrees(dth):.0f}° 달라요 (팔이 안 닿을 수 있음)')
        Rz = Rotation.from_euler('z', dth)
        for p in (p1, p2):
            p[:3] = Rz.apply(p[:3])
            p[3:] = (Rz * R_(p)).as_euler('ZYZ', degrees=True)
        rad = b / max(np.linalg.norm(b), 1e-9)
        dr = np.linalg.norm(b) - np.linalg.norm(b0)
        p1[:2] += rad * dr
        p2[:2] += rad * dr
        d = np.r_[np.degrees(dth), dr]
    if c.get('grasp_z_mm') is not None:          # 12-01 형님: 물통이 어디 있든 잡는 높이 고정
        dz = float(c['grasp_z_mm']) - p1[2]
        p1[2] += dz
        p2[2] += dz
    back = float(c.get('grasp_back_mm', 0.0) or 0.0)
    if back:                                      # 12-02 17:3x 형님 사진: 물통이 손가락 안쪽 링크까지 들어가 RG2 안전 회로 1 이 눌림
        tz = R_(p1).as_matrix()[:, 2]             #   → 다가가는 방향(툴 z) 반대로 덜 들어가 물통 축이 손끝 패드 가운데에
        tzh = np.r_[tz[:2], 0.0] / max(np.linalg.norm(tz[:2]), 1e-9)
        p1[:3] -= tzh * back
        p2[:3] -= tzh * back
    tz0 = c.get('taught_top_z')
    if top_z is not None and tz0 is not None and np.isfinite(float(top_z)):
        dt = float(top_z) - float(tz0)
        if abs(dt) <= float(c.get('top_shift_max_mm', 15.0)):
            p1[2] += dt
            p2[2] += dt
            _act(tm, f'물통 윗면 z {float(top_z):.0f} (교시 {float(tz0):.0f}) → 잡는 높이 {dt:+.0f} mm → TCP z {p1[2]:.1f}')
        else:
            tm.get_logger().warn(f'물통 윗면 z {float(top_z):.0f} 가 교시({float(tz0):.0f})와 {dt:+.0f} mm 달라 비전 오류로 봄 → 교시 높이 그대로')
    return p2, p1, d


def vertical(p):
    """교시 자세의 툴 방향을 물통 축이 정확히 수직(툴 y = 위)·툴 z 수평이 되게 바로잡음 (12-01 형님: 축을 더 수직으로).
    다가가는 수평 방향(툴 z 의 수평 성분)은 교시 그대로"""
    R = R_(p).as_matrix()
    z = np.r_[R[:2, 2], 0.0]
    z /= max(np.linalg.norm(z), 1e-9)
    y = np.array([0.0, 0.0, 1.0])
    x = np.cross(y, z)
    M = np.c_[x, y, z]
    return np.r_[p[:3], Rotation.from_matrix(M).as_euler('ZYZ', degrees=True)]


def comply(tm, on, stx=None):
    """순응 제어 켜기/끄기 (잡고 놓을 때 덜 흔들리게, 툭 떨어뜨리는 느낌 덜하게)"""
    if S.dry(tm):
        return
    try:
        if on:
            tm.dr.task_compliance_ctrl(stx=[float(v) for v in (stx or [1500, 1500, 1500, 200, 200, 200])])
        else:
            tm.dr.release_compliance_ctrl()
    except Exception as e:  # noqa: BLE001
        tm.get_logger().warn(f'순응 제어 {"켜기" if on else "끄기"} 실패: {e}')


RG_BITS = ('busy', 'grip', 'safety_sw1', 'safety_circ1', 'safety_sw2', 'safety_circ2', 'safety_any')


def rg_state(tm):
    """RG2 상태 (Modbus reg 268) + 너비(손끝 오프셋 포함, 0.1 mm) → (dict, width). 읽기 실패면 (None, None)"""
    g = tm.gripper
    try:
        bits = g.get_status()
        w = float(g.get_width_with_offset()) * 10.0
    except Exception as e:  # noqa: BLE001
        tm.get_logger().warn(f'그리퍼 상태 읽기 실패: {e}')
        return None, None
    return {k: int(b) for k, b in zip(RG_BITS, bits)}, w


def wait_rg_idle(tm, sec=3.0):
    """RG2 가 움직이는 중(busy)이면 새 명령을 무시함 → 끝날 때까지 기다림"""
    t0 = time.monotonic()
    while time.monotonic() - t0 < sec:
        st, _ = rg_state(tm)
        if st is None or not st['busy']:
            return st
        time.sleep(0.1)
    return rg_state(tm)[0]


def release(tm, width, force=150, tries=3, wide_width=None, on_safety=None):
    """그리퍼를 width(0.1 mm) 까지 벌리고 실제로 벌어졌는지 확인 (12-02 실물: 세게 쥔 뒤 여는 명령이 무시돼
    물통을 쥔 채 돌아감) → 안 벌어지면 힘 키워 다시.
    12-02 17:2x: 명령 전 busy 끝날 때까지 기다림, 매번 RG2 상태(busy·grip·안전 스위치)와 실제 너비를 로그로 남김
    (예전엔 드라이버 print 가 버퍼에 남아 로그에 없었음). wide_width 가 있으면 마지막에 그 폭으로 한 번 더."""
    if tm.gripper is None:
        tm.grip(False, width=int(width))
        return True
    plan = [(int(width), int(force) if k == 0 else 400) for k in range(tries)]
    if wide_width is not None and int(wide_width) > int(width):
        plan.append((int(wide_width), 400))
    for k, (w_cmd, f) in enumerate(plan):
        st0 = wait_rg_idle(tm)
        if k:
            _act(tm, f'그리퍼가 안 벌어짐 → 다시 ({k + 1}번째, 폭 {w_cmd / 10:.0f} mm, 힘 {f / 10:.0f} N)')
        tm.gripper.move_gripper(w_cmd, f)
        t0 = time.monotonic()
        st, w = st0, None
        while time.monotonic() - t0 < 3.0:
            time.sleep(0.15)
            st, w = rg_state(tm)
            if w is None:
                break
            if w >= w_cmd - 80:
                tm.get_logger().info(f'그리퍼 열림 확인: 너비 {w / 10:.1f} mm (명령 {w_cmd / 10:.0f})')
                return True
        tm.get_logger().warn(f'그리퍼 안 열림 ({k + 1}번째): 명령 {w_cmd / 10:.0f} mm·{f / 10:.0f} N, 실제 너비 '
                             f'{"?" if w is None else f"{w / 10:.1f}"} mm, 상태 {st}')
        if st and any(st[b] for b in ('safety_sw1', 'safety_circ1', 'safety_sw2', 'safety_circ2', 'safety_any')):
            tm.get_logger().error('RG2 안전 스위치/회로가 눌림 → 그리퍼가 안 움직임 (손가락·몸체가 어딘가에 눌렸는지 확인)')
            if on_safety is not None:                 # 12-02: 같은 너비로 다시 하기 전에 눌림부터 풂 (한 번만)
                try:
                    on_safety()
                except Exception as e:  # noqa: BLE001
                    tm.get_logger().warn(f'눌림 풀기 실패: {e}')
                on_safety = None
    tm.grip(False, width=int(width))
    st, w = rg_state(tm)
    return w is not None and w >= int(width) - 80


def soft_grip(tm, close, width, force=None, stx=None):
    """순응 제어 켠 채로 그리퍼 닫기/열기 → 물체가 밀리지 않고 팔이 따라감 → 끄기"""
    comply(tm, True, stx)
    try:
        if tm.gripper is not None and force is not None:
            tm.gripper.move_gripper(int(width), int(force))
            t0 = time.monotonic()
            while tm.gripper.get_status()[0] and time.monotonic() - t0 < 5.0:
                time.sleep(0.1)
        else:
            tm.grip(close, width=None if close else int(width))
        time.sleep(0.3)
    finally:
        comply(tm, False)


def soft_down(tm, p_to, vel, contact_n=3.0, over_mm=4.0, stx=None, arm_mm=8.0):
    """순응 제어로 p_to 보다 over_mm 아래까지 천천히 → 바닥 닿으면(힘 변화) 멈춤. 순응은 켠 채로 돌려줌"""
    if S.dry(tm):
        S.mv(tm, list(p_to), vel)
        return
    comply(tm, True, stx or [3000, 3000, 600, 200, 200, 200])
    time.sleep(0.4)                                   # 12-02 실물: 순응을 켜는 순간 힘값이 튀어 '닿음' 으로 오인 → 안정된 뒤 기준
    f0 = S.mean_force(tm, {'force_samples': 8})
    z0 = float(tm.posx()[2])
    tgt = np.asarray(p_to, float).copy()
    tgt[2] -= over_mm
    tm.dr.amovel([float(v) for v in tgt], vel=[float(vel), 20.0], acc=[2 * float(vel), 40.0])
    t0 = time.monotonic()
    near = float(p_to[2]) + float(arm_mm)              # 목표 arm_mm 위까지는 닿음 판단 안 함 (공중에서 멈추지 않게)
    while time.monotonic() - t0 < 8.0:
        tm.check()
        z = float(tm.posx()[2])
        if z <= near and z < z0 - 3.0 and np.linalg.norm(np.asarray(tm.tool_force(), float) - f0) > contact_n:
            _act(tm, '바닥 닿음 → 멈춤')
            S.stop_motion(tm)
            break
        if tm.dr.check_motion() == tm.dr.DR_STATE_IDLE:
            break
        time.sleep(0.02)


def pick(tm, bottle_xy, vel, top_z=None):
    c = cfg(tm)
    p2, p1, d = grasp_poses(tm, bottle_xy, top_z)
    _act(tm, f'물통 잡기 (형님 교시 p5→p4→p3→p2→p1, 위치 보정 {np.round(d, 0).tolist()} mm)')
    tm.grip(False, width=int(c.get('open_width', 750)))
    keys = ('p5_j', 'p4_j', 'p3_j')
    try:
        if not S.dry(tm) and float(tm.dr.get_current_posj()[0]) < -150.0:
            keys = ('p4_j', 'p3_j')                  # 이미 노란 선반 쪽(컵 옮긴 뒤)이면 로봇 옆 p5 로 되돌아가지 않음
    except Exception:  # noqa: BLE001
        pass
    dj1 = float(d[0]) if len(d) == 2 and abs(float(d[0])) <= 45 and np.linalg.norm(
        np.asarray(bottle_xy[:2], float) - np.asarray(c['bottle_xy'], float)) > float(c.get('max_shift_mm', 60.0)) else 0.0
    for k in keys:
        q = [float(v) for v in c[k]]
        q[0] += dj1                                  # 물통 방향만큼 1축도 같이 돌림
        tm.movej(q, float(c.get('joint_vel', 30.0)))
    tm._bottle_p2, tm._bottle_dj1 = p2.copy(), dj1        # 놓고 빠질 때 같은 길로
    # (12-02 실물: 여기서 IK 확인이 수십 초 멈춤 → 뺌. 안 닿으면 직선 이동이 거부되고 작업 실패로 멈춤)
    _raw_mv(tm, p2, vel)
    _raw_mv(tm, p1, float(c.get('final_vel', 30.0)))
    _act(tm, '물통 잡기 (순응 제어 켠 채로 천천히 닫기)')
    soft_grip(tm, True, 0, force=int(c.get('grip_force', 300)) if tm.gripper is not None else None,
              stx=[float(v) for v in c.get('grip_stiffness', [250, 250, 1500, 100, 100, 100])])   # 12-02: 수평은 아주 부드럽게 → 손가락이 닿으면 물통 대신 팔이 따라가 가운데로
    tm.holding = 'bottle'
    up = p1.copy()
    up[2] += float(c.get('lift_mm', 30.0))
    _raw_mv(tm, up, float(c.get('final_vel', 30.0)))
    return p1, up


def place_back(tm, p1, vel):
    """제자리에 세워 놓기: 위 → p1 → 좁게 열기 → p2 → p3 → p4 (관절)"""
    c = cfg(tm)
    up = p1.copy()
    up[2] += float(c.get('lift_mm', 30.0))
    _raw_mv(tm, up, vel)
    _raw_mv(tm, p1 + np.r_[0, 0, 10.0, 0, 0, 0], float(c.get('final_vel', 30.0)))
    _act(tm, '물통 내려놓기: 순응 제어로 천천히 바닥까지 → 누르던 힘 풀고 좁게 열기')
    soft_down(tm, p1, float(c.get('place_vel', 8.0)))
    comply(tm, False)
    if not S.dry(tm):
        # 12-02 17:01 실물: 순응으로 바닥을 누른 채 열면 RG2 가 '안전 회로 2' 로 멈춤(14:30 로그) → 안 벌어짐.
        #   순응을 끄고 누르던 만큼 살짝(relieve_mm) 들어 손가락에 걸린 힘을 푼 뒤 연다
        cur = np.asarray(tm.posx(), float)
        up = cur.copy()
        up[2] += float(c.get('relieve_mm', 2.0))
        _act(tm, f'누르던 힘 풀기: {float(c.get("relieve_mm", 2.0)):.0f} mm 위로')
        _raw_mv(tm, up, 5.0)
    def back_off():
        # 안전 회로가 걸리면: 다가간 방향(툴 z) 반대로 천천히 몇 mm 빼서 손가락 안쪽 눌림을 푼다 (물통은 선 채로)
        mm = float(c.get('safety_back_mm', 4.0))
        cur = np.asarray(tm.posx(), float)
        tz = R_(cur).as_matrix()[:, 2]
        tzh = np.r_[tz[:2], 0.0] / max(np.linalg.norm(tz[:2]), 1e-9)
        tgt = cur.copy()
        tgt[:3] -= tzh * mm
        _act(tm, f'RG2 안전 회로 → 툴 z 반대로 {mm:.0f} mm 천천히 빼서 눌림 풀기')
        _raw_mv(tm, tgt, 3.0)
    opened = release(tm, int(c.get('open_width', 750)), int(c.get('release_force', 150)),
                     wide_width=c.get('release_wide_width'), on_safety=None if S.dry(tm) else back_off)
    time.sleep(0.3)
    if not opened:
        raise TaskFailed('물통을 놓으려는데 그리퍼가 안 벌어져요 (물통을 쥔 채 멈춤)')
    tm.holding = None
    p2 = getattr(tm, '_bottle_p2', None)
    if p2 is None:
        p2 = vertical(np.asarray(c['p2'], float).copy())
        p2[:2] += p1[:2] - vertical(np.asarray(c['p1'], float))[:2]
    _raw_mv(tm, p2, float(c.get('final_vel', 30.0)) * 2)
    for k in ('p3_j', 'p4_j'):
        q = [float(v) for v in c[k]]
        q[0] += float(getattr(tm, '_bottle_dj1', 0.0) or 0.0)
        tm.movej(q, float(c.get('joint_vel', 30.0)))


def neck_from_depth(depth_mm, intr, T_base_cam, tcp, expect_ahead, expect_top, neck_r=20.0, step=2):
    """손목 depth 한 장 → 잡은 물통의 실제 축·입구 높이 (TCP 기준). 순수 계산 (시험 가능).
    depth_mm: (H, W) mm, intr: {fx, fy, ppx, ppy}, T_base_cam: 4x4 (베이스 ← 카메라, mm), tcp: 지금 posx.
    잡은 자세에서 툴 z = 다가간 방향(수평), 툴 x = 손가락 닫히는 방향(수평), 위 = 물통 축.
    → {'ahead', 'lat', 'top_rel', 'n'} 또는 (None, 이유)"""
    from assist_arm.common.rim_fit import fit_circle
    D = np.asarray(depth_mm, float)[::step, ::step]
    v, u = np.mgrid[0:D.shape[0], 0:D.shape[1]]
    u, v = u * step, v * step
    m = np.isfinite(D) & (D > 80.0) & (D < 400.0)
    if m.sum() < 200:
        return None, '깊이 점 부족'
    z = D[m]
    pc = np.c_[(u[m] - intr['ppx']) / intr['fx'] * z, (v[m] - intr['ppy']) / intr['fy'] * z, z, np.ones_like(z)]
    P = (pc @ np.asarray(T_base_cam, float).T)[:, :3]
    tcp = np.asarray(tcp, float)
    R = R_(tcp).as_matrix()
    tzh = np.r_[R[:2, 2], 0.0] / max(np.linalg.norm(R[:2, 2]), 1e-9)
    txh = np.r_[R[:2, 0], 0.0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
    rel = P - tcp[:3]
    a, lat, h = rel @ tzh, rel @ txh, rel[:, 2]
    sel = (a > 0.0) & (a < float(expect_ahead) + 60.0) & (np.abs(lat) < 45.0) \
        & (h > float(expect_top) - 45.0) & (h < float(expect_top) + 25.0)
    if sel.sum() < 150:
        return None, f'물통 목 점 부족 ({int(sel.sum())})'
    top = float(np.percentile(h[sel], 98))
    neck = sel & (h <= top - 3.0) & (h >= top - 25.0)
    f = fit_circle(P[neck, :2], neck_r) if neck.sum() >= 30 else None
    if f is None:
        return None, f'목 원 맞춤 실패 (점 {int(neck.sum())})'
    d = np.r_[f[0] - tcp[:2], 0.0]
    return {'ahead': float(d @ tzh), 'lat': float(d @ txh), 'top_rel': top, 'n': int(neck.sum())}, ''


def measure_grip(tm, settle=1.0):
    """12-02: 물통을 잡고 든 직후(세운 채, 이동 전) 손목 RealSense depth 로 목을 재서 실제 축·입구 높이.
    run_real 안에서 이미 나오는 카메라 토픽(tm.cup_sensor)을 씀. 실패·이상값이면 None (→ 설정값으로 따름)"""
    c = cfg(tm)
    exp_a = float(c.get('axis_ahead_mm', 17.0)) + float(c.get('grasp_back_mm', 0.0) or 0.0)
    exp_t = float(c.get('top_above_grasp_mm', 54.1))
    if S.dry(tm) or getattr(tm, 'cup_sensor', None) is None or not c.get('measure_grip', True):
        return None
    time.sleep(float(settle))
    got = tm.cup_sensor(max_age=0.5, wait=1.5)
    if got is None:
        tm.get_logger().warn('[물통 측정] depth 없음 → 설정값으로 따름')
        return None
    depth, intr = got
    tcp = np.asarray(tm.posx(), float)
    from assist_arm.common.geometry import get_robot_pose_matrix
    T = get_robot_pose_matrix(*tcp[:6]) @ np.asarray(tm.T_g2c, float)
    try:
        meas, why = neck_from_depth(depth, intr, T, tcp, exp_a, exp_t)
    except Exception as e:  # noqa: BLE001
        meas, why = None, str(e)
    if meas is None:
        tm.get_logger().warn(f'[물통 측정] 실패: {why} → 설정값 (앞 {exp_a:.1f}, 입구 {exp_t:.1f})로 따름')
        return None
    lim = float(c.get('measure_tol_mm', 25.0))
    if abs(meas['ahead'] - exp_a) > lim or abs(meas['top_rel'] - exp_t) > lim or abs(meas['lat']) > lim:
        tm.get_logger().warn(f"[물통 측정] 이상값 (앞 {meas['ahead']:.1f}, 옆 {meas['lat']:.1f}, 입구 {meas['top_rel']:.1f}) — "
                             f'설정 (앞 {exp_a:.1f}, 입구 {exp_t:.1f}) 과 {lim:.0f} mm 넘게 다름 → 설정값으로 따름')
        return None
    _act(tm, f"물통 측정(depth): 축 TCP 앞 {meas['ahead']:.1f} mm·옆 {meas['lat']:+.1f} mm, 입구 TCP 위 {meas['top_rel']:.1f} mm "
             f"(설정 앞 {exp_a:.1f}, 입구 {exp_t:.1f}, 점 {meas['n']}) → 이 값으로 따름")
    return meas


def tilt_pose(p_tcp, R1, th_deg):
    """TCP 위치 p_tcp, 잡은 자세 R1 에서 툴 z 둘레로 th 돌린 자세"""
    Rt = R1 * Rotation.from_euler('z', th_deg, degrees=True)
    return list(np.r_[p_tcp, Rt.as_euler('ZYZ', degrees=True)])


def pour_plan(tm, p1, bottle_xy, cup_xy, sign, meas=None):
    """따르기 자세 목록 [(각도, 자세)]. 물통 입구가 최대 각도에서 컵 중심 조금 앞·테두리 위에 오게 TCP 를 정함.
    물통 실측: 높이 140, 몸통 Ø60 / 컵: 높이 91, 바깥 Ø75~76. 입구는 뚜껑 연 채."""
    c = cfg(tm)
    py = ((tm.sp.get('pour', {}) or {}).get('yellow', {}) or {})
    shelf = float(tm.table_z) + float(c.get('shelf_mm', 30.0))
    R1 = R_(p1)
    # TCP → 물통 축 (수평). 12-02: 비전 좌표 대신 '쥔 손가락 가운데' 기준 — 잡으면 물통이 손가락 사이로 맞춰짐
    #   (교시: 물통 (−593, 88) − p1 (−585, 106) 의 다가간 방향 성분 ≈ 17 mm)
    tz = R_(p1).as_matrix()[:, 2]
    tz = np.r_[tz[:2], 0.0] / max(np.linalg.norm(tz[:2]), 1e-9)
    axis = tz * (float(c.get('axis_ahead_mm', 17.0)) + float(c.get('grasp_back_mm', 0.0) or 0.0))   # 덜 들어간 만큼 축이 더 앞
    top_rel = c.get('top_above_grasp_mm')         # 12-02: 손목 depth 로 잰 '입구 윗면 − 잡은 TCP' (잡는 높이를 윗면에 맞추므로 늘 같음)
    top_rel = float(top_rel) if top_rel is not None else shelf + float(c.get('bottle_h_mm', 140.0)) - p1[2]
    if meas:                                      # 12-02: 잡고 든 직후 손목 depth 로 잰 실제 축(앞·옆)·입구 높이 (measure_grip)
        tx = R_(p1).as_matrix()[:, 0]
        tx = np.r_[tx[:2], 0.0] / max(np.linalg.norm(tx[:2]), 1e-9)
        axis = tz * float(meas['ahead']) + tx * float(meas['lat'])
        top_rel = float(meas['top_rel'])
    mouth_w = axis + np.r_[0, 0, top_rel]
    bottom_w = axis + np.r_[0, 0, top_rel - float(c.get('bottle_h_mm', 140.0))]
    m_t, b_t = R1.inv().apply(mouth_w), R1.inv().apply(bottom_w)          # 툴 좌표 (잡은 채로 고정)
    ang = sign * float(py.get('pour_angle_deg', 105.0))
    Rmax = R1 * Rotation.from_euler('z', ang, degrees=True)
    off = Rmax.apply(m_t)                                                  # 최대 각도에서 TCP → 입구 중심
    # 12-01 형님: 가장 많이 꺾었을 때 '물이 나오는 점'을 컵 중심에. 물은 입구 테두리의 가장 낮은 점에서 떨어짐
    ax_w = Rmax.apply(R1.inv().apply([0.0, 0.0, 1.0]))                    # 물통 축(바닥→입구) 세계 방향
    down = np.array([0.0, 0.0, -1.0])
    u = down - (down @ ax_w) * ax_w
    u = u / max(np.linalg.norm(u), 1e-9)
    lip = off + float(c.get('mouth_radius_mm', 23.5)) * u                  # TCP → 물 나오는 점
    rim = shelf + float(py.get('cup_height_mm', 91.0))
    # 12-02 형님: xy 는 '뚜껑(입구) 중심' 을 컵 중심(수면 중심) 에 — 최대로 기울였을 때. 높이는 그대로 (물 나오는 점 기준)
    tgt = np.asarray(cup_xy, float).copy()
    adj = py.get('pour_target_offset_mm') or [0.0, 0.0]   # 12-02: [로봇 쪽 +, 물통 쪽 +] mm — 실물에서 물이 떨어진 자리 보고 조정
    if any(float(v) for v in adj):
        r = -tgt / max(np.linalg.norm(tgt), 1e-9)              # 컵 → 로봇 베이스 (수평)
        b = (np.asarray(bottle_xy[:2], float) - tgt) if bottle_xy is not None else np.r_[-r[1], r[0]]
        b = b - (b @ r) * r                                    # 컵 → 물통 방향 중 로봇 쪽과 수직인 성분
        b = b / max(np.linalg.norm(b), 1e-9)
        tgt = tgt + r * float(adj[0]) + b * float(adj[1])
    tcp_xy = tgt - off[:2]
    z_end = rim + float(c.get('mouth_above_rim_mm', 30.0)) - lip[2]
    z_start = max(z_end, rim + float(c.get('bottom_clear_mm', 20.0)) - (R1.apply(b_t))[2])   # 세운 채 바닥이 테두리 위
    steps = sorted({a for a in (0.0, 30.0, 60.0, 80.0, 95.0, 110.0) if a < abs(ang)} | {abs(ang)})
    out = []
    for a in steps:
        f = min(1.0, max(0.0, (a - 40.0) / (abs(ang) - 40.0)))           # 40° 까지는 높이 그대로, 그 뒤 내려감
        z = z_start + (z_end - z_start) * f
        p = np.r_[tcp_xy, z]
        th = np.sign(ang) * a
        Rt = R1 * Rotation.from_euler('z', th, degrees=True)
        btm = p + Rt.apply(b_t)                                            # 물통 바닥 모서리 근처 (축 위)
        if np.linalg.norm(btm[:2] - cup_xy) < 30.0 + 38.0 + 5.0 and btm[2] < rim + 5.0:
            raise ValueError(f'{a:.0f}° 에서 물통 바닥이 컵에 닿음')
        out.append((th, tilt_pose(p, R1, th)))
    return out, tcp_xy, z_start, lip


class PourNotReachable(TaskFailed):
    """물통을 든 채 물통 자리 위에서 컵 쪽으로 못 감 (아직 물통 기둥 위) → 호출한 쪽이 제자리에 내려놓을 수 있음"""


def pour_ok(tm, bottle_xy, cup_xy):
    """이 컵 자리에서 (물통 잡기 → 세운 채 옮기기 → 기울이기) 가 팔이 닿는지 미리 계산 (컵·물통 안 건드림).
    → True / False / None(IK 서비스 없음 = 모름)"""
    try:
        p2, p1, _ = grasp_poses(tm, np.asarray(bottle_xy, float))
    except TaskFailed:
        return False
    c = cfg(tm)
    up = p1.copy()
    up[2] += float(c.get('lift_mm', 30.0))
    unknown = False
    for sign in c.get('tilt_sign_try', [-1, 1]):
        try:
            pl, tcp_xy, z0, _ = pour_plan(tm, p1, bottle_xy, np.asarray(cup_xy, float), sign)
        except ValueError:
            continue
        cz = max(z0, float(up[2])) + float(c.get('carry_extra_mm', 20.0))
        poses = [list(np.r_[up[:2], cz, up[3:]]), list(np.r_[(up[:2] + tcp_xy) / 2, cz, up[3:]]),
                 list(np.r_[tcp_xy, cz, up[3:]])] + [p for _, p in pl]
        r = [SV.ik_ok(tm, p) for p in poses]
        if all(x is None for x in r):
            unknown = True
            continue
        if all(x is not False for x in r):
            return True
    return None if unknown else False


def pour(tm, p1, up, bottle_xy, cup_xy, vel, meas=None):
    """든 물통을 세운 채 평행 이동 → 컵 옆에서 6축만 돌려 따르기 → 다시 세움 → 위로. 들어 올린 자세(up)로 돌아옴"""
    c = cfg(tm)
    py = ((tm.sp.get('pour', {}) or {}).get('yellow', {}) or {})
    plan, err = None, []
    for sign in c.get('tilt_sign_try', [1, -1]):
        try:
            pl, tcp_xy, z0, _lip = pour_plan(tm, p1, bottle_xy, cup_xy, sign, meas)
        except ValueError as e:
            err.append(str(e))
            continue
        # 12-03: 실제로 잰 물통 축(meas)·다시 본 컵 자리로 세운 채 옮기는 자세도 검사 (pour_ok 는 잡기 전 설정값으로 봤음)
        cz = max(z0, float(up[2])) + float(c.get('carry_extra_mm', 20.0))
        carry = [np.r_[up[:2], cz, up[3:]], np.r_[(up[:2] + tcp_xy) / 2, cz, up[3:]], np.r_[tcp_xy, cz, up[3:]]]
        ok = [SV.ik_ok(tm, p) for p in carry] + [SV.ik_ok(tm, p) for _, p in pl]
        if all(o is not False for o in ok):
            plan = (pl, tcp_xy, z0, sign)
            break
        err.append(f'방향 {sign:+d}: 팔이 안 닿는 자세 있음')
    if plan is None:
        raise PourNotReachable('따르는 자세가 안 나옴: ' + '; '.join(err))
    pl, tcp_xy, z0, sign = plan
    carry_z = max(z0, float(up[2])) + float(c.get('carry_extra_mm', 20.0))
    _act(tm, f'물통 세운 채로 컵 옆 {np.round(tcp_xy, 0).tolist()} 로 (높이 {carry_z:.0f})')
    _raw_mv(tm, np.r_[up[:2], carry_z, up[3:]], vel * 0.5)
    try:
        _raw_mv(tm, np.r_[tcp_xy, carry_z, up[3:]], vel * 0.5)
    except TaskFailed as e:
        cur = np.asarray(tm.posx(), float)
        if np.linalg.norm(cur[:2] - np.asarray(up[:2], float)) < 15.0:   # 컨트롤러가 거부해 안 움직임 → 아직 물통 자리 위
            raise PourNotReachable(f'컵 옆으로 못 감: {e}') from e
        raise
    _raw_mv(tm, pl[0][1], vel * 0.4)
    tv = float(c.get('tilt_vel_mms', 30.0))
    for th, p in pl[1:]:
        _act(tm, f'따르기: 6축 {th:+.0f}°')
        _raw_mv(tm, p, tv)
    hold = float(py.get('pour_hold_sec', 2.0))
    _act(tm, f'{pl[-1][0]:+.0f}° 에서 {hold:.1f} 초 따름')
    time.sleep(hold)
    for th, p in reversed(pl[:-1]):
        _raw_mv(tm, p, tv)
    _act(tm, '물통 다시 세움 → 위로')
    _raw_mv(tm, np.r_[tcp_xy, carry_z, up[3:]], vel * 0.4)
    _raw_mv(tm, np.r_[up[:2], carry_z, up[3:]], vel * 0.5)
    return {'tilt_sign': sign, 'pour_tcp_xy': np.round(tcp_xy, 1).tolist(), 'pour_angle': pl[-1][0]}
