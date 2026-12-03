"""task_manager 가 쓰는 로봇 입출력 + 공통 동작(skill).

로봇 제어는 기존 robot_control/robot_control.py 방식 그대로:
  DR_init.__dsr__id/__dsr__model/__dsr__node 설정 후 DSR_ROBOT2 import, 그리퍼 robot_control.onrobot.RG,
  좌표 변환 T_gripper2camera + get_current_posx (robot_control.get_target_pos 와 같은 흐름).
차이: 정지/일시정지/취소에 반응하려고 movel/movej 대신 amovel/amovej + check_motion 폴링.
dry_run=True 면 DSR 을 import 하지 않고 로그만 남긴다.
"""
import json
import os
import time
import warnings

import numpy as np
from geometry_msgs.msg import PointStamped
from scipy.spatial.transform import Rotation

from assist_arm.common.geometry import get_robot_pose_matrix, rim_plane_xy, transform_to_base
from assist_arm.execution.perception_v2 import grip_yaw_for_handle, parse_v2
from assist_arm.execution import held_utensil as hu
from assist_arm.execution import utensil_grasp as ug
from od_msg.srv import SrvDepthPosition


# M0609 dsr_description2/urdf/m0609.urdf, rounded inward to whole degrees.
_JOINT_LIMITS_DEG = np.array([360, 95, 135, 360, 135, 360])   # 펜던트 Robot Limits 일반·감소 모드 (12-02 확인: J2 ±95, J3 ±135, J5 ±135)
_WRIST_MARGIN_DEG = 15.0
_IK_POSITION_TOL_MM = 0.1
_IK_ORIENTATION_TOL_DEG = 0.1


def ray_shift_z(origin, point, dz):
    """카메라 원점에서 point 로 가는 광선을 따라 z 가 dz 만큼 바뀌는 점."""
    origin, point = np.asarray(origin, float), np.asarray(point, float)
    span = point[2] - origin[2]
    if abs(span) < 1e-6 or dz == 0:
        return point + np.array([0.0, 0.0, dz])
    return origin + (point - origin) * ((span + dz) / span)


def held_tilt_shift(rim, offset, layout=None):
    """12-02 테두리 한쪽을 쥔 그릇·접시 놓기 보정 (베이스 xy, mm). 쥔 쪽 테두리를 축으로 식기가 θ 처지면
    (θ = asin(처짐 / 지름), 처짐 = rim.hold_sag_mm 실측) 먼 쪽 끝이 쥔 곳에서 수평 2r·cosθ 에 있다가 먼저 닿는다.
    닿은 끝이 미끄러지지 않으면 평평해질 때 가운데가 쥔 쪽으로 2r(1 − cosθ) 당겨진다 (마찰 없이 미끄러지면 0).
    → 그만큼(× place_tilt_slide_ratio, 0~1) 쥔 곳에서 가운데 쪽으로 더 가서 놓는다. offset = 쥔 점 − 가운데."""
    rim = rim or {}
    if float(rim.get('hold_tilt_deg', 0.0)) > 0.0 and (layout or {}).get('hold_tilt_compensation', True):
        return np.zeros(2)                             # 12-03: 손목으로 수평을 맞추면 처짐 xy 보정은 안 함
    sag = float(rim.get('hold_sag_mm', 0.0))
    off = np.asarray(offset, float)
    n = float(np.linalg.norm(off))
    if sag <= 0.0 or n < 1e-6:
        return np.zeros(2)
    r = float(rim['radius_mm'])
    theta = np.arcsin(min(1.0, sag / (2.0 * r)))
    ratio = float((layout or {}).get('place_tilt_slide_ratio', 0.5))
    return -off / n * ratio * 2.0 * r * (1.0 - np.cos(theta))


def held_tilt_normal(offset, tilt_deg):
    """12-03: 테두리 한쪽을 쥔 식기의 '아래쪽' 축 (베이스, 손목이 수직일 때). 벽이 벌어져 쥔 반대쪽(가운데 쪽)이
    tilt_deg 만큼 내려간다 → 아래 축은 수직에서 쥔 쪽으로 기운다. offset = 쥔 점 − 가운데 (xy)."""
    off = np.asarray(offset, float)[:2]
    u = off / max(float(np.linalg.norm(off)), 1e-9)   # 가운데 → 쥔 점
    t = np.radians(float(tilt_deg))
    return np.array([u[0] * np.sin(t), u[1] * np.sin(t), -np.cos(t)])


def level_place_pose(tip, orientation, normal_base, tip_below_tcp):
    """12-03: 손 안에서 기운 식기(아래 축 normal_base: 손목이 orientation 일 때 베이스 방향)가 수평이 되도록 손목을
    돌린 TCP 자세. 손끝(쥔 점) tip 은 그대로 (최소 회전 — 툴 z 둘레 비틀림 없음). → [x, y, z, a, b, c] (ZYZ °)."""
    r_nom = Rotation.from_euler('ZYZ', orientation, degrees=True)
    n = r_nom.inv().apply(np.asarray(normal_base, float))     # 툴 좌표
    n = n / max(float(np.linalg.norm(n)), 1e-9)
    axis = np.cross(n, [0.0, 0.0, 1.0])
    s_ = float(np.linalg.norm(axis))
    r_fix = Rotation.from_rotvec(axis / s_ * float(np.arctan2(s_, float(n[2])))) if s_ > 1e-9 else Rotation.identity()
    r = r_nom * r_fix
    tcp = np.asarray(tip, float) - r.apply([0.0, 0.0, float(tip_below_tcp)])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
        euler = r.as_euler('ZYZ', degrees=True)
    return [*tcp.tolist(), *[float(v) for v in euler]]


def neighbor_gap(p, n):
    """점 p(쥔 점) ↔ 이웃 식기 외곽 거리. n = {'xy', 'radius'} (원) 또는 {'seg': (p0, p1), 'radius'} (수저 중심선)."""
    p = np.asarray(p, float)[:2]
    if 'seg' in n:
        a, b = (np.asarray(v, float)[:2] for v in n['seg'])
        d = b - a
        t = 0.0 if float(d @ d) < 1e-9 else float(np.clip((p - a) @ d / (d @ d), 0.0, 1.0))
        return float(np.linalg.norm(p - (a + t * d))) - float(n.get('radius', 10.0))
    return float(np.linalg.norm(p - np.asarray(n['xy'], float)[:2])) - float(n.get('radius', 0.0))


def merge_views(dets, radius=35.0):
    """두 인식 자세에서 모두 보인 물체는 하나로: 같은 종류(그릇끼리는 종류가 달라도)이고 xy 가 radius 안이면,
    카메라 중심에 더 가까이 보인 쪽(가장자리 왜곡이 적음)을 남긴다. 포갬 판단에 쓰이는 같은 자세 안의 겹침은 그대로."""
    dishes = ('rice_bowl', 'soup_bowl', 'plate', 'bowl', 'cup')
    order = sorted(range(len(dets)), key=lambda i: dets[i].get('view_dist', 0.0))

    def sees(view, cls, xyz):                           # 그 자세에서 그 종류를 그 자리 근처에 봤나
        return any(e.get('view') == view and e['cls'] == cls
                   and np.hypot(*(np.asarray(e['xyz'][:2]) - np.asarray(xyz[:2]))) < radius for e in dets)
    keep = []
    for i in order:
        d = dets[i]
        dup = False
        for j in keep:
            o = dets[j]
            if o.get('view') == d.get('view'):
                continue
            near = np.hypot(*(np.asarray(o['xyz'][:2]) - np.asarray(d['xyz'][:2]))) < radius
            same = o['cls'] == d['cls']
            if not same and o['cls'] in dishes and d['cls'] in dishes and near:
                # 그릇 종류가 자세마다 바뀐 같은 물체만 합친다. 11-30 실물: 국그릇 안 밥그릇(중심 5 mm 차)이 두 자세
                # 모두에서 밥·국 둘 다 보였는데 서로 다른 종류끼리 합쳐져 밥그릇이 사라짐
                same = not (sees(d.get('view'), o['cls'], o['xyz']) or sees(o.get('view'), d['cls'], d['xyz']))
            if same and near:
                dup = True
                break
        if not dup:
            keep.append(i)
    return [dets[i] for i in sorted(keep)]


HELD_REF_PATH = os.path.expanduser('~/data/assist_arm/held_utensil_ref.yaml')   # 쥔 수저 기준 (실물마다 다름)


def ug_classes():
    return ('spoon', 'fork')


class SafetyAbort(Exception):
    """/safety/stop — 시나리오 즉시 중단, 로봇은 자동으로 다시 움직이지 않음"""


class TaskCancelled(Exception):
    """사용자 '그만/취소' — 현재 작업만 중단하고 홈으로"""


class TaskFailed(Exception):
    pass


class ServiceGripper:
    """동작 완료 뒤 응답하는 /onrobot/sendCommand 그리퍼."""

    def __init__(self, tm):
        from onrobot_rg_msgs.srv import SetCommand

        self.tm = tm
        self.request_type = SetCommand.Request
        self.client = tm.create_client(SetCommand, '/onrobot/sendCommand')

    def _command(self, command):
        result = self.tm.call(self.client, self.request_type(command=command), timeout=5.0)
        if result is None or not result.success:
            raise TaskFailed(f'그리퍼 명령 {command} 실패: {getattr(result, "message", "응답 없음")}')
        self.tm.get_logger().info(f'가상 그리퍼 명령 완료: {command}')

    def open_gripper(self):
        self._command('o')

    def close_gripper(self):
        self._command('c')

    def move_gripper(self, width):
        self._command(str(width))

    def get_status(self):
        return (False,)


class RobotIO:
    """TaskManager(Node) 가 상속. self.g(name) 파라미터, self.wp/self.layout 설정을 쓴다."""

    # ------------------------------------------------------------------ 연결
    def connect_robot(self):
        self.dr = None
        self.gripper = None
        self.work_pub = self.create_publisher(PointStamped, '/assist/work_point', 10)
        if self.g('dry_run'):
            self.get_logger().warn('dry_run=True: 로봇 명령과 목표 자세 도달 검증을 건너뜁니다')
            return
        backend = self.g('gripper_backend')
        import rclpy
        import DR_init
        robot_id = self.g('robot_id')
        self.dsr_node = rclpy.create_node(os.environ.get('ASSIST_DSR_NODE', 'assist_task_dsr'), namespace=robot_id)   # 12-03 통합: 두 실행기가 같이 뜰 때 이름 충돌 방지
        # 클래스 메서드에서 __dsr__* 속성에 직접 대입하면 파이썬이 이름을 바꾼다.
        setattr(DR_init, '__dsr__id', robot_id)
        setattr(DR_init, '__dsr__model', self.g('robot_model'))
        setattr(DR_init, '__dsr__node', self.dsr_node)
        import DSR_ROBOT2 as dr  # noqa: N813  (DR_init 설정 후에만 import 가능)
        expected = self.layout.get('tcp_name', 'GripperDA_v1')
        try:
            current = dr.get_tcp()
        except Exception as error:
            raise TaskFailed(f'TCP 확인 실패: {expected} 설정을 확인해 주세요') from error
        if current != expected:
            raise TaskFailed(f'TCP 불일치: 현재 {current!r}, 필요 {expected!r}. 펜던트 설정을 확인해 주세요')
        self.dr = dr
        if backend == 'service':
            self.gripper = ServiceGripper(self)
        elif backend == 'modbus':
            from robot_control.onrobot import RG
            self.gripper = RG(self.g('gripper_name'), self.g('toolcharger_ip'), self.g('toolcharger_port'))

    # ------------------------------------------------------------------ 상태 확인
    def check(self):
        if self.stop_flag:
            raise SafetyAbort()
        if self.cancel_flag:
            raise TaskCancelled()

    def wait_unpaused(self):
        announced = False
        while self.pause_flag:
            self.check()
            if not announced:
                self.state_note('PAUSED', '손/팔이 가까워 일시정지 — 벗어나면 재개')
                self.say('손을 조금만 떼 주세요')
                announced = True
            time.sleep(0.05)

    def wait_motion(self, verify):
        deadline = time.monotonic() + 0.6  # 짧은 명령 대기에도 시작 전 IDLE이 먼저 보일 수 있음
        time.sleep(0.1)
        while True:
            self.check()
            if not self.pause_flag:
                status = self.dr.check_motion()
                if status < 0:
                    raise TaskFailed('두산 모션 상태 조회 실패')
                if status == self.dr.DR_STATE_IDLE:
                    mismatch = verify()
                    self.check()
                    if not self.pause_flag:
                        if mismatch is None:
                            return
                        if time.monotonic() >= deadline:
                            message = f'목표 자세 미도달: {mismatch}'
                            self.get_logger().warn(message)
                            raise TaskFailed(message)
                else:
                    deadline = time.monotonic() + 0.5  # 종료 후 자세 피드백 갱신 여유
            else:
                deadline = time.monotonic() + 0.5
            time.sleep(0.05)

    def _read_motion_pose(self, read):
        try:
            pose = np.asarray(read(), dtype=float)
        except Exception as e:
            self.check()
            raise TaskFailed(f'목표 자세 미도달: 현재 자세 조회 실패 ({e})') from e
        if pose.shape != (6,) or not np.isfinite(pose).all():
            self.check()
            raise TaskFailed('목표 자세 미도달: 현재 자세 응답이 유효하지 않음')
        return pose

    def publish_work_point(self, xyz):
        m = PointStamped()
        m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), 'base'
        m.point.x, m.point.y, m.point.z = (float('nan'),) * 3 if xyz is None else map(float, xyz[:3])
        try:
            self.work_pub.publish(m)
        except Exception:  # noqa: BLE001  (종료 중 context 무효)
            pass

    # ------------------------------------------------------------------ 동작
    def tcp_z_for_tip(self, tip_z):
        """수직 하향에서 손끝의 베이스 z를 컨트롤러 TCP z로 변환한다."""
        return float(tip_z) + float(self.layout.get('tip_below_tcp_mm', 72.0))

    def check_tip_height(self, xyz):
        x, y, z = xyz
        surface = 'shelf' if self.on_shelf((x, y)) else 'table'
        contact = self.layout.get('surface_contact_tcp_z_mm', {'table': 64.2, 'shelf': 61.0})
        minimum = float(contact[surface]) + float(self.layout.get('min_tip_clearance_mm', 2.0))
        if not np.isfinite(xyz).all() or not z >= minimum:
            raise TaskFailed(f'손끝 높이 하한: {surface} TCP z={z:.3f} mm, 최소 {minimum:.3f} mm')

    def transit_tcp_z(self, xy):
        """그 xy 의 지지면(식탁·선반) 위로 손끝이 transit_tip_clearance_mm(기본 100) 떠 있는 TCP 높이.
        이보다 높이 있으면 관절 보간 이동 전에 제자리 상승을 하지 않는다."""
        surface = 'shelf' if self.on_shelf(xy) else 'table'
        contact = self.layout.get('surface_contact_tcp_z_mm', {'table': 64.2, 'shelf': 61.0})
        return float(contact[surface]) + float(self.layout.get('transit_tip_clearance_mm', 100.0))

    def on_shelf(self, xy):
        x, y = xy
        bounds = self.layout.get('shelf_bounds_xy_mm', {'min': [-78, -627], 'max': [925, -328]})
        lo, hi = bounds['min'], bounds['max']
        return lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]

    def _cartesian_error(self, actual, xyz, rotation, position_tol, orientation_tol):
        position_error = np.linalg.norm(actual[:3] - xyz)
        actual_rotation = Rotation.from_euler('ZYZ', actual[3:], degrees=True)
        angle_error = np.rad2deg((rotation.inv() * actual_rotation).magnitude())
        if position_error <= position_tol + 1e-9 and angle_error <= orientation_tol + 1e-9:
            return None
        return f'{position_error:.3f} mm, {angle_error:.3f}° (목표 {xyz.tolist()})'

    def _verify_cartesian(self, read, xyz, rotation):
        return self._cartesian_error(self._read_motion_pose(read), xyz, rotation,
                                     self.g('motion_position_tolerance_mm'),
                                     self.g('motion_orientation_tolerance_deg'))

    def movel(self, pos, vel, ref=None, mod=None, t=None):
        self.at_observe = False
        self.check()
        self.wait_unpaused()
        dry = self.dr is None
        base_ref, tool_ref, relative_mode = (0, 1, 'rel') if dry else (
            self.dr.DR_BASE, self.dr.DR_TOOL, self.dr.DR_MV_MOD_REL)
        ref = base_ref if ref is None else ref
        target = np.asarray(pos, dtype=float)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise TaskFailed('직선 이동 목표 좌표가 유효하지 않음')
        xyz = target[:3]
        rotation = Rotation.from_euler('ZYZ', target[3:], degrees=True)
        tool_frame = ref == tool_ref
        relative = mod == relative_mode
        feedback_ref = base_ref if tool_frame else ref

        def read_cartesian():
            return self.dr.get_current_posx(ref=feedback_ref)[0]

        if relative or tool_frame:
            if dry:
                start = getattr(self, '_dry_motion_pose', None)
                if start is None:
                    start = np.asarray(self.posx(), dtype=float)
            else:
                start = self._read_motion_pose(read_cartesian)
            start_rotation = Rotation.from_euler('ZYZ', start[3:], degrees=True)
            xyz = start[:3] + (start_rotation.apply(xyz) if tool_frame else xyz)
            rotation = start_rotation * rotation if tool_frame else rotation * start_rotation
            self.check()
            self.wait_unpaused()

        base_xyz = xyz
        if feedback_ref != base_ref:
            if dry:
                raise TaskFailed('dry_run에서 지지면 판정용 기준 좌표를 변환할 수 없음')
            position = xyz.tolist() + [0.0, 0.0, 0.0]
            transformed = self._read_motion_pose(
                lambda: self.dr.coord_transform(position, ref_in=feedback_ref, ref_out=base_ref))
            base_xyz = transformed[:3]
        self.check_tip_height(base_xyz)
        self.check()
        if mod is None:
            self.publish_work_point(base_xyz)
        if dry:
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='Gimbal lock detected.*', category=UserWarning)
                angles = rotation.as_euler('ZYZ', degrees=True) if relative or tool_frame else target[3:]
            self._dry_motion_pose = np.r_[base_xyz, angles]
            self.get_logger().info(f'(dry) movel {np.round(self._dry_motion_pose, 1).tolist()} v={vel:.0f}'
                                   + (f' t={t:.2f}' if t else ''))
            time.sleep(0.2 * (t or 0.0) + float(self.g('dry_move_sec')))
            return

        def verify():
            return self._verify_cartesian(read_cartesian, xyz, rotation)

        kw = {'ref': ref}
        if mod is not None:
            kw['mod'] = mod
        if t is not None:
            kw['time'] = float(t)
        if self.dr.amovel(target.tolist(), vel=[vel, 30.0], acc=[2 * vel, 60.0], **kw) != 0:
            raise TaskFailed('두산 직선 이동 명령 실패')
        self.wait_motion(verify)

    def _approach_ik(self, pose, solution, label):
        try:
            joints = np.asarray(self.dr.ikin(pose.tolist(), solution, ref=self.dr.DR_BASE), dtype=float)
        except Exception as e:
            self.check()
            raise TaskFailed(f'자세 불가: {label} IK 조회 실패 ({e})') from e
        if joints.shape != (6,) or not np.isfinite(joints).all():
            raise TaskFailed(f'자세 불가: {label} IK 응답이 유효하지 않음 (해 공간 {solution})')
        over = np.flatnonzero(np.abs(joints) > _JOINT_LIMITS_DEG)
        if over.size:
            axis = over[0]
            raise TaskFailed(f'자세 불가: {label} {axis + 1}축 {joints[axis]:.2f}° '
                             f'(한계 ±{_JOINT_LIMITS_DEG[axis]}°)')
        if abs(joints[4]) < _WRIST_MARGIN_DEG:
            raise TaskFailed(f'자세 불가: {label} 5축 {joints[4]:.2f}° '
                             f'(최소 절댓값 {_WRIST_MARGIN_DEG:g}°)')
        # 이 드라이버의 ikin은 작업 범위 밖에서도 가장자리 관절값을 반환할 수 있다.
        try:
            projected = self._read_motion_pose(lambda: self.dr.fkin(joints.tolist(), ref=self.dr.DR_BASE))
        except TaskFailed as e:
            raise TaskFailed(f'자세 불가: {label} 순기구학 검증 실패 ({e})') from e
        rotation = Rotation.from_euler('ZYZ', pose[3:], degrees=True)
        error = self._cartesian_error(projected, pose[:3], rotation, _IK_POSITION_TOL_MM,
                                      _IK_ORIENTATION_TOL_DEG)
        if error:
            raise TaskFailed(f'자세 불가: {label} IK 해가 목표와 불일치 ({error})')
        return joints

    def move_approach(self, pre, target, lift_vel):
        """조작점과 접근점을 검사한 뒤, 필요 시 수직 상승하고 관절 보간으로 접근한다."""
        pre, target = np.asarray(pre, dtype=float), np.asarray(target, dtype=float)
        if (pre.shape != (6,) or target.shape != (6,) or not np.isfinite([pre, target]).all()
                or not np.array_equal(pre[[0, 1, 3, 4, 5]], target[[0, 1, 3, 4, 5]])
                or pre[2] < target[2]):
            raise TaskFailed('자세 불가: 접근점과 조작점은 같은 xy와 자세의 수직 구간이어야 함')
        self.check_tip_height(target[:3])
        self.check_tip_height(pre[:3])
        self.check()
        self.wait_unpaused()
        vel = float(self.g('approach_joint_vel_dps'))
        if not np.isfinite(vel) or not 0 < vel <= 150:
            raise TaskFailed('자세 불가: 접근 관절 속도는 0 초과 150°/s 이하여야 함')

        dry = self.dr is None
        if dry:
            current = getattr(self, '_dry_motion_pose', None)
            if current is None:
                current = np.asarray(self.posx(), dtype=float)
        else:
            current = self._read_motion_pose(lambda: self.dr.get_current_posx(ref=self.dr.DR_BASE)[0])
        # 제자리 수직 상승은 '지금 위치가 이동하기에 너무 낮을 때'만, 그 위치의 이동 높이까지만 한다.
        # (3f 검증 D: 먼 자리 위에서 다음 식기의 접근 높이까지 올리다 그 높이에서 손이 닿지 않아 차단됨)
        transit = self.transit_tcp_z(current[:2])
        lift = None
        if current[2] < min(pre[2], transit) - 1e-6:
            lift = current.copy()
            lift[2] = min(pre[2], transit)
            self.check_tip_height(lift[:3])

        if dry:
            self.get_logger().info('(dry) 접근·조작점 IK 검사 생략')
        else:
            try:
                solution = self.dr.get_current_solution_space()
            except Exception as e:
                self.check()
                raise TaskFailed(f'자세 불가: 현재 해 공간 조회 실패 ({e})') from e
            if not isinstance(solution, int) or not 0 <= solution <= 7:
                raise TaskFailed('자세 불가: 현재 해 공간 조회 실패')
            pre_j = self._approach_ik(pre, solution, '접근점')
            target_j = self._approach_ik(target, solution, '조작점')
            if pre_j[4] * target_j[4] < 0:
                raise TaskFailed('자세 불가: 수직 조작 구간이 5축 특이점을 가로지름')
            if lift is not None:
                lift_j = self._approach_ik(lift, solution, '현재 위치 수직 상승점')
                current_j = self._read_motion_pose(self.dr.get_current_posj)
                if abs(current_j[4]) < _WRIST_MARGIN_DEG or current_j[4] * lift_j[4] < 0:
                    raise TaskFailed('자세 불가: 수직 상승 구간의 5축 특이점 여유 부족')

        if lift is not None:
            self.movel(lift.tolist(), lift_vel)
        self.at_observe = False
        self.check()
        self.wait_unpaused()
        self.publish_work_point(pre[:3])
        if dry:
            self._dry_motion_pose = pre
            self.get_logger().info(f'(dry) movejx {np.round(pre, 1).tolist()} v={vel:g}°/s')
            time.sleep(float(self.g('dry_move_sec')))
            return

        rotation = Rotation.from_euler('ZYZ', pre[3:], degrees=True)

        def verify():
            return self._verify_cartesian(lambda: self.dr.get_current_posx(ref=self.dr.DR_BASE)[0],
                                          pre[:3], rotation)

        if self.dr.amovejx(pre.tolist(), vel=vel, acc=vel, ref=self.dr.DR_BASE, sol=solution) != 0:
            raise TaskFailed('두산 관절 보간 접근 명령 실패')
        self.wait_motion(verify)

    def movej(self, q, vel=None):
        self.at_observe = False
        self.check()
        self.wait_unpaused()
        vel = vel or self.g('joint_vel_dps')
        if self.dr is None:
            self._dry_motion_pose = None
            self.get_logger().info(f'(dry) movej {q}')
            time.sleep(float(self.g('dry_move_sec')))
            return
        target = np.asarray(q, dtype=float)

        def verify():
            actual = self._read_motion_pose(self.dr.get_current_posj)
            error = np.max(np.abs(actual - target))
            if not error <= self.g('motion_joint_tolerance_deg') + 1e-9:
                return f'관절 이동 최대 오차 {error:.3f}° (목표 {target.tolist()})'
            return None

        if self.dr.amovej(target.tolist(), vel=vel, acc=vel) != 0:
            raise TaskFailed('두산 관절 이동 명령 실패')
        self.wait_motion(verify)

    def posx(self):
        if self.dr is None:
            return list(self.wp.get('dry_posx', [400, 0, 400, 0, 180, 0]))
        return list(self.dr.get_current_posx()[0])

    def tool_force(self):
        if self.dr is None:
            return np.zeros(3)
        f = self.dr.get_tool_force()
        return np.array(f[:3]) if isinstance(f, list) else np.zeros(3)

    def grip(self, close, width=None):
        self.check()
        if self.gripper is None:
            mode = 'dry' if self.dr is None else 'disabled'
            self.get_logger().info(f'({mode}) gripper {"close" if close else "open"}'
                                   + (f' width={width}' if width else ''))
        else:
            if width is not None and not close:
                self.gripper.move_gripper(int(width))
            else:
                (self.gripper.close_gripper if close else self.gripper.open_gripper)()
            if not close:
                self.holding = None               # 여는 명령이 나갔으면 기다리는 중 정지해도 이미 놓은 것
                self.held_rim = None
                self.held_utensil = None
            t0 = time.monotonic()
            while self.gripper.get_status()[0] and time.monotonic() - t0 < 5.0:
                self.check()
                time.sleep(0.2)
        if not close:
            self.holding = None
            self.held_rim = None
            self.held_utensil = None

    def home(self):
        self.publish_work_point(None)
        self.movej(self.wp['home_j'])

    # ------------------------------------------------------------------ skill
    def item_cfg(self, item):
        items = self.layout.get('items', {})
        return {**items.get('default', {}), **items.get(item, {})}

    def orient(self, item):
        return list(self.item_cfg(item).get('orientation', self.layout.get('place_orientation', [0, 180, 0])))

    def slot_orientation(self, item, xy):
        slots = (self.layout.get('storage', {}).get('holders') or {}).values()
        for cfg in slots:
            if cfg.get('type') == item and 'orientation' in cfg and np.allclose(xy, cfg['pos'][:2], atol=0.01):
                return list(cfg['orientation'])
        return self.orient(item)

    def rim_pose(self, xy, rim):
        radius = float(rim['radius_mm'])
        if self.on_shelf(xy):
            offset = np.array([0.0, float(rim.get('shelf_grip_radius_mm', radius))])
        else:
            r = np.linalg.norm(xy)
            if r == 0.0:
                raise TaskFailed('테두리 방향을 결정할 수 없음')
            offset = -radius * np.asarray(xy) / r
        yaw = -np.rad2deg(np.arctan2(offset[1], offset[0])) % 180.0
        return offset, [0.0, 180.0, float(yaw)]

    def nudge(self, item, xyz, vec, mm):
        """3g 밀기: 그리퍼를 닫고 식기 반대편 옆면(테두리 높이의 절반)에 내려가 vec 방향으로 mm 만큼 저속 직선 이동.
        nudge.calibrated 가 아니면 실물에서는 하지 않는다(가상·dry_run 은 허용). 힘 상한을 넘으면 멈춤."""
        cfg = self.layout.get('nudge') or {}
        if self.dr is not None and not cfg.get('calibrated', False) and not getattr(self, 'nudge_virtual_ok', False):
            raise TaskFailed('밀기 동작이 아직 실물 보정되지 않았어요. 그릇을 조금 벌려 주세요')
        c = self.item_cfg(item)
        rim = c.get('rim') or {}
        radius = float(rim['radius_mm']) if rim else 20.0          # 수저 등은 손잡이 중앙을 민다
        u = np.asarray(vec, dtype=float)
        u = u / (np.linalg.norm(u) + 1e-9)
        contact = np.asarray(xyz[:2], dtype=float) - (radius + float(cfg.get('contact_standoff_mm', 15.0))) * u
        tip = self.table_z + (float(rim['height_mm']) * float(cfg.get('push_height_ratio', 0.5)) if rim
                              else float(c.get('grasp_z', 6.0)))
        z = self.tcp_z_for_tip(tip)
        yaw = float(np.rad2deg(np.arctan2(u[1], u[0]))) % 180.0      # 닫힌 손가락 면이 밀 방향과 수직
        low = [*contact, z, 0.0, 180.0, yaw]
        pre = [*contact, z + float(c.get('pre_lift', 120.0)), 0.0, 180.0, yaw]
        end = [*(contact + float(mm) * u), z, 0.0, 180.0, yaw]
        self.grip(True)
        self.move_approach(pre, low, self.speed('speed_free_mms'))
        self.movel(low, self.speed('speed_final_approach_mms'))
        limit = float(cfg.get('force_limit_n', 15.0))
        if self.dr is not None and hasattr(self, 'tool_force'):
            before = float(np.linalg.norm(self.tool_force()))
            self.movel(end, float(cfg.get('push_speed_mms', 20.0)))
            if float(np.linalg.norm(self.tool_force())) - before > limit:
                self.movel(low, self.speed('speed_final_approach_mms'))
                raise TaskFailed('미는 중 힘이 너무 커서 멈췄어요')
        else:
            self.movel(end, float(cfg.get('push_speed_mms', 20.0)))
        self.movel([*end[:2], pre[2], 0.0, 180.0, yaw], self.speed('speed_free_mms'))

    def push_inside(self, start_xy, end_xy, tip_z, contact_from_mm=None):
        """닫은 손가락을 그릇 안 start 로 내려 end 까지 천천히 민다 (dish_nudge, 11-30). 손가락 면이 미는 방향과 수직이
        되게 yaw. 끝나면 위로 빠진다. → 힘 변화(N). self.last_push_mm = 실제로 민 거리(contact_from_mm 뒤부터).
        12-02 사용자 요청: contact_from_mm 가 있으면 그 지점(손가락이 안쪽 그릇 벽에 닿는 곳)까지 간 뒤 push_step_mm 씩
        멈추며 밀고, 멈출 때마다 힘을 읽어 contact_stop_n 이상 늘면(안쪽 그릇이 바깥 그릇 벽에 닿음) 거기서 멈춘다.
        더 밀면 바깥 그릇까지 끌려가 잡는 쪽 틈이 안 생긴다 (12-02 실물: 12 mm 계획에 7.6 mm 만 움직이고 틈 12 mm).
        힘은 0.1 s 마다 갱신, 움직이는 중엔 3~4 N 잡음이라 멈춘 뒤 읽는다 (M0609 실측)."""
        cfg = self.layout.get('nested_push') or {}
        start, end = np.asarray(start_xy, float), np.asarray(end_xy, float)
        u = end - start
        total = float(np.linalg.norm(u))
        yaw = float(np.rad2deg(np.arctan2(u[1], u[0]))) % 180.0
        u = u / max(total, 1e-9)
        z = self.tcp_z_for_tip(tip_z)
        low = [*start, z, 0.0, 180.0, yaw]
        pre = [*start, z + 120.0, 0.0, 180.0, yaw]
        speed = float(cfg.get('push_speed_mms', 10.0))
        self.grip(True)
        self.move_approach(pre, low, self.speed('speed_free_mms'))
        self.movel(low, self.speed('speed_final_approach_mms'))
        self.last_push_mm = None
        if contact_from_mm is None or self.dr is None:          # 예전 방식 (가상·dry_run: 힘 없음)
            before = float(np.linalg.norm(self.tool_force())) if self.dr is not None else 0.0
            self.movel([*end, z, 0.0, 180.0, yaw], speed)
            rise = (float(np.linalg.norm(self.tool_force())) - before) if self.dr is not None else 0.0
            self.last_push_mm = None if contact_from_mm is None else max(0.0, total - float(contact_from_mm))
        else:
            touch = start + float(contact_from_mm) * u
            self.movel([*touch, z, 0.0, 180.0, yaw], speed)
            before = self._static_force()
            step = float(cfg.get('push_step_mm', 2.0))
            stop_n = float(cfg.get('contact_stop_n', 2.5))
            pushed, rise, log = 0.0, 0.0, []
            limit = max(0.0, total - float(contact_from_mm))
            while pushed < limit - 1e-6:
                pushed = min(limit, pushed + step)
                p = touch + pushed * u
                self.movel([*p, z, 0.0, 180.0, yaw], speed)
                rise = self._static_force() - before
                log.append(f'{pushed:.0f}:{rise:+.1f}')
                if rise >= stop_n:
                    break
            back = float(cfg.get('contact_backoff_mm', 2.0)) if rise >= stop_n else 0.0
            if back > 0.0:                               # 12-02: 벽에 기대 기울어진 안쪽 그릇이 바로 앉게 살짝 물러남
                self.movel([*(touch + max(0.0, pushed - back) * u), z, 0.0, 180.0, yaw], speed)
            self.last_push_mm = pushed
            self.get_logger().info(f"안에서 밀기: 민 거리 {pushed:.1f}/{limit:.1f} mm, 힘(mm:N) {' '.join(log)}"
                                   + (' → 닿아서 멈춤' if rise >= stop_n else ''))
        self.movel([*(start + (total if self.last_push_mm is None else float(contact_from_mm) + self.last_push_mm) * u),
                    z + 120.0, 0.0, 180.0, yaw], self.speed('speed_free_mms'))
        if rise > float(cfg.get('force_limit_n', 15.0)):
            raise TaskFailed(f'미는 중 힘이 {rise:.0f} N 늘었어요 (그릇이 벽에 닿았거나 걸림)')
        return rise

    def _static_force(self, n=2, dt=0.12):
        """멈춘 뒤 힘 크기 (0.1 s 갱신이라 dt 간격으로 n 번 읽은 평균)."""
        vals = []
        for _ in range(int(n)):
            time.sleep(dt)
            vals.append(float(np.linalg.norm(self.tool_force())))
        return float(np.mean(vals))

    # ---------------------------------------------------------------- 포갠 그릇 자동 밀기 (12-02, utensil_check 'n' 과 같은 계산)
    def inside_push_plan(self, inner_cls, inner_xy, outer_cls, outer_xy):
        """안쪽 그릇(inner)이 바깥 그릇(outer) 안에 있을 때 잡는 쪽 틈과 밀기 계획 (dish_nudge.plan_inside_push)."""
        from assist_arm.execution import dish_nudge as dn
        items = self.layout['items']
        ri, ro = items[inner_cls]['rim'], items[outer_cls]['rim']
        np_cfg = self.layout.get('nested_push') or {}
        np_cfg = {**np_cfg, 'need_mm': float(np_cfg.get('need_mm', 18.0)) - float(np_cfg.get('grip_inward_mm', 0.0))}
        cfg = {**np_cfg, 'outer_wall_mm': float(ro['thickness_mm']), 'inner_wall_mm': float(ri['thickness_mm']),
               'inner_slope': float((self.layout.get('utensil_3d') or {}).get('wall_slope', 0.35)),
               'depth_below_rim_mm': float(ri['inner_depth_mm']) - float(np_cfg.get('tip_above_floor_mm', 15.0))}
        # 12-02: 안쪽 그릇을 잡을 때 손끝이 바깥 테두리보다 내려가는 깊이 = 잡는 깊이(rim.depth_mm) − 포갬 높이
        nest = ((self.layout.get('storage') or {}).get('stack_height_mm') or {}).get(inner_cls, {}).get(outer_cls)
        if nest is not None:
            below = max(0.0, float(ri.get('depth_mm', 0.0)) - float(nest))
            cfg['outer_wall_drop_mm'] = float(np_cfg.get('outer_wall_slope', 0.35)) * below
        return dn.plan_inside_push(inner_xy, outer_xy, float(ri['radius_mm']), float(ro['radius_mm']), cfg)

    def push_nested_if_needed(self, inner_cls, inner_xy, outer_cls, outer_xy, floor_z, where='식탁'):
        """잡는 쪽 틈이 모자라면 안쪽 그릇 안에서 닫은 손가락으로 먼 쪽으로 민다. floor_z: 안쪽 그릇 안 바닥 베이스 z.
        → 밀었으면 안쪽 그릇의 새 xy (계획값), 안 밀었으면 None. 밀어도 모자라면 TaskFailed (잡지 않음)."""
        pl = self.inside_push_plan(inner_cls, inner_xy, outer_cls, outer_xy)
        if not pl['push']:
            if pl.get('no_room'):
                raise TaskFailed(f"{where} 포갠 그릇: 잡을 틈 {pl['gap_before']:.0f} mm 인데 밀 자리가 없어요")
            return None
        if not pl.get('enough'):
            raise TaskFailed(f"{where} 포갠 그릇: 밀어도 잡을 틈이 {pl['gap_after']:.0f} mm 로 모자라요 "
                             f"(필요 {pl['need']:.0f} mm)")
        tip = float(floor_z) + float((self.layout.get('nested_push') or {}).get('tip_above_floor_mm', 15.0))
        self.state_note('NESTED_PUSH', f"{where} {inner_cls} in {outer_cls}: 틈 {pl['gap_before']:.0f} → "
                                       f"{pl['gap_after']:.0f} mm, {pl['mm']:.0f} mm 밀기, 손끝 z {tip:.1f}")
        np_cfg = self.layout.get('nested_push') or {}
        stop_on_contact = bool(np_cfg.get('stop_on_contact', True))
        end = pl['end']
        if stop_on_contact:                            # 12-02: 벽에 닿을 때까지(+여유) 밀되 닿으면 멈춤
            extra = float(np_cfg.get('contact_extra_mm', 4.0))
            mm = min(float(pl['room']) + extra, float(np_cfg.get('max_push_mm', 25.0)))
            end = np.asarray(pl['start'], float) + (float(pl['reach']) + mm) * np.asarray(pl['u'], float)
        self.last_push_mm = None
        rise = self.push_inside(pl['start'], end, tip, contact_from_mm=float(pl['reach']) if stop_on_contact else None)
        got = getattr(self, 'last_push_mm', None)
        mm = float(pl['mm']) if got is None else float(got)
        self.get_logger().info(f'포갠 그릇 밀기 끝 (민 거리 {mm:.1f} mm, 힘 변화 {rise:.1f} N)')
        return np.asarray(inner_xy, float) + min(mm, float(pl['room'])) * np.asarray(pl['u'], float)

    def grasp_pose(self, item, xyz, z_offset=0.0, handle_yaw=None):
        """pick 이 쓰는 집기 자세 계산 (tools/grasp_calib.py 도 같은 계산을 쓴다).
        → (grasp, pre, opening, held_rim). grasp·pre 는 TCP [x, y, z, a, b, c]"""
        c = self.item_cfg(item)
        rim = c.get('rim')
        xy = np.asarray(xyz[:2], dtype=float)
        opening = c.get('open_width')
        height = float(c.get('grasp_z', 40.0))
        held_rim = None
        if rim:
            height = float(rim['height_mm']) - float(rim['depth_mm'])
            held_rim = self.rim_pose(xy, rim)
            offset, orientation = held_rim
            inward = float(getattr(self, 'grip_inward_mm', 0.0) or 0.0)
            if inward > 0.0:                          # 12-02 포갠 안쪽 그릇: 벌림은 그대로, 잡는 점만 그릇 안쪽으로
                n = float(np.linalg.norm(offset))     #   → 바깥 손가락이 바깥 그릇 쪽으로 덜 나감 (안쪽 손가락은 그릇 안 빈 곳)
                offset = offset * max(0.0, n - inward) / max(n, 1e-9)
                held_rim = (offset, orientation)      #   놓을 때도 쥔 자리 그대로 (그릇 중심에 맞춰 놓임)
            xy = xy + offset
            margin = float((self.layout.get('grip_preopen') or {}).get('rim_margin_mm', 8.0))
            opening = round(ug.preopen_mm(float(rim['thickness_mm']), margin, self.layout) * 10)
        elif handle_yaw is not None:                 # 인식 v2: 수저 손잡이 방향을 알면 그 방향에 맞춰 집는다
            orientation = [0.0, 180.0, grip_yaw_for_handle(handle_yaw)]
        else:
            orientation = self.slot_orientation(item, xy)
        if item in ug_classes():                      # 수저: 손잡이 폭 + 여유로 미리 좁혀 내려감
            opening = round(ug.utensil_open_mm(item, self.layout) * 10)
        z = self.table_z + height if c.get('use_table_z', True) else xyz[2]
        z = self.tcp_z_for_tip(z + float(z_offset))
        grasp = [*xy, z] + orientation
        pre = grasp[:2] + [z + float(c.get('pre_lift', 120.0))] + grasp[3:]
        return grasp, pre, opening, held_rim

    def pick(self, item, xyz, z_offset=0.0, handle_yaw=None):
        """xyz: 베이스 좌표(물체 중심 또는 위 표면). 아이템별 grasp_z(테이블 기준) / pre_lift 사용.
        z_offset: 보관 더미 맨 위에서 꺼낼 때 (아래 개수 × 포갬 높이, mm) — v2.2 실행기"""
        grasp, pre, opening, held_rim = self.grasp_pose(item, xyz, z_offset, handle_yaw)
        rim = self.item_cfg(item).get('rim') or {}
        if rim and hasattr(self, 'get_logger'):         # 12-02: 테두리 위에서 몇 mm 아래를 잡는지 (포갬 높이 확인용)
            self.get_logger().info(f"{item} 집기: 손끝 z {grasp[2] - self.tcp_z_for_tip(0.0):.1f} "
                                   f"(테두리 높이 {rim.get('height_mm')} + 포갬 {float(z_offset):+.1f} − 잡는 깊이 "
                                   f"{rim.get('depth_mm')})")
        vf = self.speed('speed_free_mms')
        self.move_approach(pre, grasp, vf)
        if opening:
            self.grip(False, width=opening)
        self.movel(grasp, vf * 0.4)
        self.held_rim = held_rim
        self.release_width = opening                  # 12-02: 놓을 때는 이만큼만 벌리고 올라간 뒤 다 연다
        try:
            self.grip(True)
        except (SafetyAbort, TaskCancelled):
            self.holding = item                   # 닫는 명령이 나간 뒤 정지 → 쥔 것으로 보고 복구 대상으로
            raise
        self._raise_if_empty(item, pre, vf)
        self.holding = item
        self.movel(pre, vf * 0.6)

    def grasp_check(self):
        """12-02: 닫은 뒤 실제로 쥐었는지. → (True/False, 폭 mm) 또는 (None, None) = 모름 (가상·서비스 그리퍼·연결 안 됨).
        RG2 상태 비트 1 = 잡힘 감지(닫다가 물체에 막혀 멈춤). 빈손이면 끝까지 닫혀 이 비트가 0."""
        g = getattr(self, 'gripper', None)
        if g is None or not getattr(g, 'connected', False) or not hasattr(g, 'get_width'):
            return None, None
        try:
            status = g.get_status()
            width = float(g.get_width())
        except Exception as e:                        # noqa: BLE001 — 읽기 실패는 모름으로
            self.get_logger().warn(f'그리퍼 상태 읽기 실패 ({e}) → 쥐었는지 확인 못 함')
            return None, None
        if len(status) < 2:
            return None, width
        return bool(status[1]), width

    def _raise_if_empty(self, item, pre, vf):
        """12-02 실물: 국그릇을 허공(49 mm 위)에서 쥐고도 그대로 더미 A 에 '놓아' DB 에 국그릇이 하나 더 기록됨.
        쥐지 못했으면 열고 위로 빠진 뒤 실패로 (DB 는 그대로, 다음 단계에서 다시 봄)."""
        if not (self.layout.get('grip_check') or {}).get('enabled', True):
            return
        ok, width = self.grasp_check()
        if ok is None:
            return
        self.get_logger().info(f"{item} 쥐기 확인: {'잡힘' if ok else '빈손'} (손가락 폭 {width:.1f} mm)")
        if ok:
            return
        self.holding = None
        self.grip(False)
        self.movel(pre, vf * 0.6)
        raise TaskFailed(f'{item} 을 쥐지 못했어요 (빈손, 손가락 폭 {width:.1f} mm)')

    def place_pose(self, item, xy, z_offset=0.0):
        """place 가 쓰는 놓기 자세 계산 → (tgt, pre). 테두리로 쥐었으면 쥔 오프셋을 더한다."""
        c = self.item_cfg(item)
        rim = c.get('rim')
        height = float(c.get('place_z', c.get('grasp_z', 40.0)))
        if rim:
            height = float(rim['height_mm']) - float(rim['depth_mm'])
        tip_z = self.table_z + height + float(z_offset)
        z = self.tcp_z_for_tip(tip_z)
        held_rim = getattr(self, 'held_rim', None) if getattr(self, 'holding', None) == item else None
        if held_rim:
            offset, orientation = held_rim
            offset, orientation = self.place_hold_rotation(item, xy, np.asarray(offset, float), list(orientation),
                                                           rim, z, float(c.get('pre_lift', 120.0)))
            xy = np.asarray(xy, dtype=float) + offset + held_tilt_shift(rim, offset, self.layout)
        else:
            orientation = self.slot_orientation(item, xy)
        tgt = [*xy, z] + orientation
        if held_rim:
            tgt = self._tilted_place_tcp(xy, z, orientation, offset, rim)
        pre = tgt[:2] + [tgt[2] + float(c.get('pre_lift', 120.0))] + tgt[3:]
        return tgt, pre

    def _tilted_place_tcp(self, grip_xy, tcp_z, orientation, offset, rim):
        """쥔 점 grip_xy·수직 기준 TCP 높이 tcp_z 에 놓을 TCP 자세. 12-03 실물: 밥그릇·접시·국그릇은 벽이 벌어져
        수직 손가락으로 쥐면 쥔 반대쪽이 내려간 채 들려(실측 바닥 굽 끝 높이 차: 밥 11/60 mm → 10.6°, 접시
        56/215 mm → 15.1°, 국 8°) 기울어 놓였다 → 쥔 점(손끝)은 그대로 두고 손목을 그만큼 돌려 수평으로."""
        deg = float((rim or {}).get('hold_tilt_deg', 0.0))
        if deg <= 0.0 or not self.layout.get('hold_tilt_compensation', True):
            return [float(grip_xy[0]), float(grip_xy[1]), float(tcp_z), *orientation]
        tip_below = float(self.layout.get('tip_below_tcp_mm', 72.0))
        return level_place_pose([float(grip_xy[0]), float(grip_xy[1]), float(tcp_z) - tip_below], orientation,
                                held_tilt_normal(offset, deg), tip_below)

    def place_hold_rotation(self, item, xy, offset, orientation, rim, z, lift):
        """12-02 실물: (1) 선반에서 +y 테두리를 쥔 밥그릇을 자리 3(국그릇이 +y 바로 옆)에 그대로 놓아 그리퍼가 국그릇을 침.
        (2) 식탁에서 로봇 쪽 테두리를 쥔 국그릇을 임시 칸에 그대로 놓으면 손이 로봇 받침 가까이 가 J3 > 135° (1206).
        그릇은 둥글어서 쥔 모양을 그릇 가운데 기준으로 φ 돌려 놓아도 같다 → 그리퍼(쥔 점)가 이웃 식기
        (place_neighbors: 실행기가 넘김) 외곽에서 grip_clearance_mm 이상 떨어지고 팔이 닿는 φ 중 가장 작게 돌린 것.
        → (돌린 offset, 돌린 자세). 지금 그대로 괜찮으면 그대로. 선반은 실물 보정한 쥔 방향 그대로."""
        if self.on_shelf(xy):
            return offset, orientation
        neighbors = getattr(self, 'place_neighbors', None) or []
        need = float(self.layout.get('grip_clearance_mm', 20.0))
        # 바깥 손가락: 쥔 점에서 그릇 바깥쪽으로 테두리 반두께 + 벌림 여유 + 손가락 두께 (그 끝도 이웃에서 띄움)
        out_mm = 0.5 * float(rim.get('thickness_mm', 3.0)) + float(
            (self.layout.get('grip_preopen') or {}).get('rim_margin_mm', 8.0)) + float(
            (self.layout.get('utensil_3d') or {}).get('finger_thick_mm', 10.0))
        out_need = float(self.layout.get('grip_outer_clearance_mm', 10.0))
        xy = np.asarray(xy, float)
        planner = getattr(self, 'planner', None)

        def gap(off):
            """필요 간격을 뺀 여유 (≥ 0 이면 통과): 쥔 점 − grip_clearance, 바깥 손가락 끝 − grip_outer_clearance."""
            if not neighbors:
                return float('inf')
            g = xy + off + held_tilt_shift(rim, off, self.layout)
            u = off / max(float(np.linalg.norm(off)), 1e-9)
            return min(min(neighbor_gap(g, n) - need, neighbor_gap(g + out_mm * u, n) - out_need) for n in neighbors)

        def reach(off, ori):
            """'' 이면 닿음. 플래너 도달 모델(관절 한계, 로봇 없이도) + 로봇이 있으면 실제 IK.
            12-03: 손 안 기울기 보정(손목을 돌림)이 있으면 그 돌린 TCP 자세로 본다."""
            g = xy + off + held_tilt_shift(rim, off, self.layout)
            pose = self._tilted_place_tcp(g, z, ori, off, rim)
            if planner is not None and getattr(planner, 'reach_model', None) and hasattr(planner, '_ik_reach'):
                if not all(planner._ik_reach(pose[:2], zz) for zz in (pose[2], pose[2] + lift)):   # TCP 높이 기준
                    return '관절 한계 (도달 모델)'
            return self._pose_reach(pose, lift)
        tilted = (float((rim or {}).get('hold_tilt_deg', 0.0)) > 0.0 and self.layout.get('hold_tilt_compensation', True)
                  and float(np.linalg.norm(xy)) > 1e-6)
        if tilted:
            # 12-03 실물: 3인 세팅에서 선반에서 +y 테두리를 쥔 접시를 가운데에 수평 보정(손목 15°)해 놓으니 그리퍼 몸통이
            # 쥔 쪽(바깥)으로 기울어 자리 2 그릇에 닿음 (간격 검사는 손끝만 봄). 기울기 보정하는 식기는 쥔 쪽을 로봇
            # 받침 쪽(그 자리에서 받침 방향)으로 돌려 놓는다 → 몸통이 빈 받침 쪽으로 기움. 안 되면 아래 예전 방식
            # 12-03 (통합): 식기별 쥔 쪽 방향을 정할 수 있음 (place_grip_dir: {plate: [-1, 0]} = 베이스 −x 쪽).
            #   +y 로 쥔 채 놓으면 그리퍼가 자리 2 그릇에 닿음 → 그릇이 없는 −x(로봇 쪽)로. 안 되면 그 방향 ±15·30·45°
            fixed = (self.layout.get('place_grip_dir') or {}).get(item)
            d = (np.asarray(fixed, float) / float(np.linalg.norm(fixed))) if fixed else -xy / float(np.linalg.norm(xy))
            base = d * float(np.linalg.norm(offset))
            tries = [0, 15, -15, 30, -30, 45, -45] if fixed else [0]
            why_b = []
            for dphi in tries:
                rr = np.radians(dphi)
                want = np.array([[np.cos(rr), -np.sin(rr)], [np.sin(rr), np.cos(rr)]]) @ base
                phi = float(np.degrees(np.arctan2(offset[0] * want[1] - offset[1] * want[0], float(offset @ want))))
                ori_b = [orientation[0], orientation[1], float(orientation[2]) - phi]   # ZYZ [0,180,c]: 베이스 yaw = −c
                g_b, r_b = gap(want), reach(want, ori_b)
                if g_b >= 0.0 and not r_b:
                    if abs(phi) > 1.0 and hasattr(self, 'get_logger'):
                        side = f'{np.round(want / np.linalg.norm(want), 2).tolist()} 쪽' if fixed else '받침 쪽'
                        self.get_logger().info(f'{item} 놓기: 손목 기울기 보정 → 쥔 쪽을 {side}으로 {phi:+.0f}° 돌림')
                    return want, ori_b
                why_b.append(f'{dphi:+d}°: ' + (r_b or f'옆 식기 여유 {g_b:+.0f} mm'))
            if hasattr(self, 'get_logger'):
                self.get_logger().info(f'{item} 놓기: 쥔 쪽 {"정한 방향" if fixed else "받침 쪽"} 으로 못 돌림 ({"; ".join(why_b)}) → 예전 방식')
        if gap(offset) >= 0.0 and not reach(offset, orientation):
            return offset, orientation
        before_gap = gap(offset)
        steps = [s * d for d in range(15, 181, 15) for s in (1, -1)][:-1]
        why = ''
        extra = float(self.layout.get('place_rotate_extra_mm', 10.0)) if neighbors else 0.0
        for want, phi in [(extra, p) for p in steps] + [(0.0, p) for p in steps]:
            r = np.radians(phi)
            R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
            off = R @ offset
            if gap(off) < want:
                continue
            ori = [orientation[0], orientation[1], float(orientation[2]) - phi]   # ZYZ [0,180,c]: 베이스 yaw = −c
            why = reach(off, ori)
            if why:
                continue
            what = (f'그리퍼가 옆 식기에 닿음(여유 {before_gap:+.0f} mm)' if before_gap < 0 else '그대로는 팔이 안 닿음')
            self.get_logger().info(f'{item} 놓기: {what} → 쥔 쪽을 {phi:+d}° 돌림'
                                   + (f' (여유 {gap(off):+.0f} mm)' if neighbors else ''))
            return off, ori
        raise TaskFailed(f'{item} 을 놓을 수 있게 쥔 쪽을 돌려 봐도 안 돼요 '
                         f'({"옆 식기 간격" if before_gap < 0 else "팔 도달"}' + (f', {why}' if why else '') + ')')

    def _pose_reach(self, tgt, lift):
        """놓기 자세·그 위 접근점에 지금 해 공간으로 닿는가 → '' 또는 이유. 로봇이 없으면 ''."""
        dr = getattr(self, 'dr', None)
        if dr is None:
            return ''
        tgt = np.asarray(tgt, float)
        pre = tgt.copy()
        pre[2] += lift
        try:
            solution = dr.get_current_solution_space()
            a = self._approach_ik(pre, solution, '접근점')
            b = self._approach_ik(tgt, solution, '놓는 점')
        except TaskFailed as e:
            return str(e)
        except Exception:                              # noqa: BLE001 — 미리 보기 실패는 실행 단계 검사에 맡김
            return ''
        return '5축 특이점을 가로지름' if a[4] * b[4] < 0 else ''

    def place(self, item, xy, slow=False, z_offset=0.0):
        """z_offset: 더미 위에 포갤 때 (이미 있는 개수 × 포갬 높이, mm). 접촉 감지 하강은 실물 단계에서 추가"""
        if getattr(self, 'held_utensil', None) is not None and getattr(self, 'holding', None) == item:
            return self.place_utensil_level(item, xy)  # 3D 축으로 집은 수저: 수평으로 돌려 놓기
        tgt, pre = self.place_pose(item, xy, z_offset)
        v = self.speed('speed_near_human_mms') if slow else self.speed('speed_free_mms')
        down = self.speed('speed_final_approach_mms') if slow else v * 0.4
        if self.item_cfg(item).get('slow_place'):      # 예: 접시는 들면 기울어 반대쪽 끝이 먼저 닿는다
            down = min(down, self.speed('speed_final_approach_mms'))
        cp = self.layout.get('compliant_place') or {}
        if (cp.get('enabled', False) and getattr(self, 'dr', None) is not None
                and (self.item_cfg(item).get('rim') or {}).get('height_mm')):
            above = list(tgt)
            above[2] += float(cp.get('start_above_mm', 10.0))
            self.move_approach(pre, above, v)
            self.movel(above, down)
            self.compliant_touchdown(item, tgt)
        else:
            self.move_approach(pre, tgt, v)
            self.movel(tgt, down)
        self.release_then_lift(pre, v)

    def _force_z(self, n=2, dt=0.11):
        """베이스 z 방향 툴 힘 (N, 0.1 s 갱신이라 dt 간격 n 번 평균)."""
        vals = []
        for _ in range(int(n)):
            time.sleep(dt)
            f = self.dr.get_tool_force()
            vals.append(float(f[2]) if isinstance(f, (list, tuple)) and len(f) >= 3 else 0.0)
        return float(np.mean(vals))

    def compliant_touchdown(self, item, tgt):
        """12-03 사용자 요청: 놓을 높이 1 cm 위부터 순응제어(베이스 z 부드럽게) + 아래로 push_n 힘으로 내려,
        (1) 시작 때보다 힘이 landed_n 이상 바뀌거나(연속 landed_reads 번 — 한 번 튀는 잡음 제외) (2) 원래 놓던 높이
        (tgt z)까지 내려가면 멈춘다. 그 뒤 놓기는 release_then_lift. 시간이 넘어도 멈추고 경고.
        → (힘으로 닿음 여부, 멈춘 높이 − 목표 mm)."""
        cp = self.layout.get('compliant_place') or {}
        dr = self.dr
        push, landed_n = float(cp.get('push_n', 6.0)), float(cp.get('landed_n', 4.0))
        need = int(cp.get('landed_reads', 2))
        base = self._force_z()
        landed, why, z, hits = False, '', float(self.posx()[2]), 0
        try:
            dr.set_ref_coord(dr.DR_BASE)
            dr.task_compliance_ctrl(stx=[float(v) for v in cp.get('stiffness', [3000, 3000, 300, 200, 200, 200])])
            time.sleep(0.15)
            dr.set_desired_force(fd=[0.0, 0.0, -push, 0.0, 0.0, 0.0], dir=[0, 0, 1, 0, 0, 0], mod=dr.DR_FC_MOD_REL)
            t0 = time.monotonic()
            while True:
                self.check()
                z = float(self.posx()[2])
                fz = self._force_z(n=1)
                # 무게가 빠지는 것과 받치는 힘은 같은 방향으로 바뀐다 → 부호 규약과 상관없이 크기로 본다
                hits = hits + 1 if abs(fz - base) >= landed_n else 0
                if hits >= need:
                    landed, why = True, f'힘 변화 {fz - base:+.1f} N'
                    break
                if z <= float(tgt[2]):
                    why = '원래 놓던 높이 도달'
                    break
                if time.monotonic() - t0 > float(cp.get('timeout_sec', 8.0)):
                    why = f'{cp.get("timeout_sec", 8.0)} s 안에 닿음·높이 도달 안 됨 (힘 {fz - base:+.1f} N)'
                    break
        finally:
            try:
                dr.release_force()
                dr.release_compliance_ctrl()
            except Exception as e:                    # noqa: BLE001
                self.get_logger().error(f'순응제어 해제 실패: {e}')
        msg = f'{item} 순응 놓기: ' + ('닿음 ' if landed else '') + f'{why}, 목표 대비 {z - float(tgt[2]):+.1f} mm'
        # 12-03 실물: 한 줄에서 info/warn 을 골라 부르면 rclpy 가 'Logger severity cannot be changed between calls'
        # 로 예외 → 놓기 도중 정리가 멈춤. 심각도마다 따로 부른다
        if why.endswith(')'):
            self.get_logger().warn(msg)
        else:
            self.get_logger().info(msg)
        return landed, z - float(tgt[2])

    def release_then_lift(self, pre, v):
        """12-02 사용자 요청: 놓을 때 그리퍼를 다 벌리면 옆 식기·그릇 벽에 손가락이 닿을 수 있다 → 잡을 때 미리
        좁혔던 폭만큼만 벌려 놓고, 위(접근점)로 올라간 뒤에 다 연다. 폭을 모르면 예전처럼 다 열고 올라간다."""
        width = getattr(self, 'release_width', None)
        self.release_width = None
        if width:
            self.grip(False, width=int(width))
            self.movel(pre, v)
            self.grip(False)
        else:
            self.grip(False)
            self.movel(pre, v)

    def pick_from_rack(self, item):
        r = self.layout['racks'][item]
        k = self.rack_used.get(item, 0)
        if k >= int(r.get('count', 1)):
            raise TaskFailed(f'거치대에 {item} 없음 (count={r.get("count", 1)})')
        xyz = np.array(r['pos'][:3]) + k * np.array(r.get('step', [0, 0, 0]))
        self.rack_used[item] = k + 1
        self.pick(item, xyz)

    def recover_holding(self):
        """v2.2 6.4: 물체를 쥔 채 작업이 끊겼을 때 → 비어 있는 임시 자리에 내려놓기. 내려놓았으면 True"""
        item = getattr(self, 'holding', None)
        if not item:
            return False
        slots = (self.layout.get('storage', {}) or {}).get('temp_slots', {}) or {}
        free = [(name, cfg) for name, cfg in slots.items()
                if not self.db.inventory(name) and self.planner.reachable(cfg['pos'])]
        if not free:
            error = TaskFailed('들고 있는 식기를 복구할 빈 임시 자리가 없어요')
            self.say('빈 임시 자리가 없어요. 들고 있는 식기를 확인해 주세요')
            error.spoken = True
            raise error
        name, cfg = free[0]
        self.state_note('RECOVER', f'{item} → {name}')
        self.say('들고 있던 것을 먼저 내려놓을게요')
        try:
            self.place(item, list(cfg['pos'][:2]), slow=True, z_offset=float(cfg.get('z_mm', 0.0)))
        except TaskFailed as error:
            if self.holding:
                self.say('임시 자리에 내려놓지 못했어요. 들고 있는 식기를 확인해 주세요')
                error.spoken = True
            raise
        finally:
            if not self.holding:
                self.db.inventory_push(name, item)
        return True

    def clear_slot(self):
        st = self.layout['clear_station']
        slots = st['slots']
        k = self.clear_count % len(slots)
        self.clear_count += 1
        return slots[k]

    # ------------------------------------------------------------------ 인지
    def _call_detect(self, target):
        req = SrvDepthPosition.Request()
        req.target = target
        res = self.call(self.det_cli, req, timeout=20.0)
        return list(res.depth_position) if res else []

    def use_fake_detections(self):
        mode = self.g('fake_detections')
        return mode == 'always' or (mode == 'auto' and self.dr is None and self.g('dry_fake_detections'))

    def detect_one(self, target):
        if self.use_fake_detections():
            dets = self._fake_detections([target])
            if dets:
                return dets[0]['xyz']
            if self.g('fake_detections') == 'always':
                raise TaskFailed(f"'{target}' 가짜 검출에 없음")
        for i in range(int(self.g('detect_retries'))):
            cam = self._call_detect(target)
            if len(cam) >= 3 and sum(cam[:3]) != 0:
                b = transform_to_base(cam[:3], self.T_g2c, self.posx())
                self.get_logger().info(f"'{target}' 베이스 {np.round(b, 1).tolist()}")
                return b
            self.get_logger().warn(f"'{target}' 못 찾음 ({i + 1})")
            time.sleep(0.5)
        raise TaskFailed(f"'{target}' 탐지 실패")

    def detect_views(self):
        """물체 인식 자세 목록 [(이름, 관절)]. table_detect_views(여러 개) > table_detect_j(하나). detect_pose=observe 면 []."""
        wp = getattr(self, 'wp', None) or {}
        try:
            if str(self.g('detect_pose')) == 'observe':
                return []
        except Exception:  # noqa: BLE001
            pass
        ad = self.adaptive_cfg()
        if ad:
            return [(n, list(q)) for n, q, _ in ad]
        views = wp.get('table_detect_views')
        if views:
            return [(f'table_detect_{i}', list(q)) for i, q in enumerate(views)]
        if wp.get('table_detect_j') is not None:
            return [('table_detect_j', list(wp['table_detect_j']))]
        return []

    def adaptive_cfg(self):
        """waypoints.table_detect_adaptive → [(이름, 관절, 방향 xy 또는 None)]. 첫째가 먼저 보는 자세, 나머지는
        잘린 물체가 그 방향에 있을 때만 가는 자세 (12-01). 관절은 teach_views 에서. 없거나 틀리면 None."""
        wp = getattr(self, 'wp', None) or {}
        ad, tv = wp.get('table_detect_adaptive'), wp.get('teach_views') or {}
        if not ad or ad.get('first') not in tv:
            return None
        out = [(ad['first'], list(tv[ad['first']]), None)]
        for name, d in (ad.get('extra') or {}).items():
            if name in tv:
                v = np.asarray(d, float)
                out.append((name, list(tv[name]), v / np.linalg.norm(v)))
        return out

    def _view_at(self, name, q):
        """인식 자세로 가서 멈추고 → 카메라 중심 xy (베이스)."""
        self.movej(q)                                  # 이미 그 자세면 움직임 없이 바로 끝남
        self.at_observe = False
        time.sleep(float(self.g('settle_sec')))
        self.view_name = name
        return (get_robot_pose_matrix(*self.posx()[:6]) @ self.T_g2c)[:2, 3]

    def _detect_adaptive(self, classes, views):
        """12-01: 먼저 views[0](table_top) 에서 본다. 화면 끝에 걸린(잘린) 물체가 있으면 그 물체가 있는 쪽의
        다시 보기 자세(table_top_left/right) 로 가서 다시 보고, 그 자세 결과 중 잘렸던 물체에 해당하는 것만 가져와
        merge_views 로 합친다 (나머지는 table_top 결과가 기준). 잘린 검출은 버림
        (잘린 상자 중심은 안쪽으로 치우치고, 숟가락이 남은 부분을 갈라 그릇이 둘로 보이기도 함)."""
        min_cos = float((self.wp.get('table_detect_adaptive') or {}).get('min_cos', 0.5))
        name, q, _ = views[0]
        cam = self._view_at(name, q)
        found = []
        for d in self._detect_here(classes, edges=True):
            d['view'], d['view_dist'] = name, float(np.hypot(*(np.asarray(d['xyz'][:2]) - cam)))
            found.append(d)
        todo, missed = {}, []
        for e in self.last_edge_dets:
            vec = np.asarray(e['xyz'][:2], float) - cam
            n = float(np.linalg.norm(vec))
            best = max(((float(vec @ v) / max(n, 1e-6), k) for k, (_, _, v) in enumerate(views) if k), default=(-1.0, None))
            where = f"{e['cls']} ({e['xyz'][0]:.0f}, {e['xyz'][1]:.0f}) 가장자리 {e['edge']}"
            if best[1] is None or best[0] < min_cos:
                self.get_logger().warn(f'{name}: 잘린 {where} → 그쪽 다시 보기 자세가 없어 바로 위에서 다시 봄')
                missed.append(e)
                continue
            todo.setdefault(best[1], []).append(e)
            self.get_logger().info(f'{name}: 잘린 {where} → {views[best[1]][0]} 에서 다시 봄')
        for k in sorted(todo):
            vname, vq, _ = views[k]
            vcam = self._view_at(vname, vq)
            got = []
            for d in self._detect_here(classes, edges=True):
                d['view'], d['view_dist'] = vname, float(np.hypot(*(np.asarray(d['xyz'][:2]) - vcam)))
                got.append(d)
            # 12-01 실물: 이 자세의 결과는 잘렸던 물체를 채우는 데만 쓴다. table_top 에서 온전히 본 물체까지 다시
            # 넣으면 자세마다 위치가 치우쳐(국 안 밥그릇 40 mm) merge_views 반경을 넘고 중복이 생김
            used = set()
            for e in todo[k]:
                hit = [i for i, d in enumerate(got) if self._same_object(e, d)]
                if not hit:
                    self.get_logger().warn(f"{vname}: 잘렸던 {e['cls']} 를 안쪽에서 다시 못 찾음 → 바로 위에서 다시 봄")
                    missed.append(e)
                used.update(hit)
            # 12-01 실물: table_top 에서 깜빡여 아예 빠진 물체(화면 끝 포크 — 잘림으로도 안 나옴)는 이 자세에서 보이면
            # 넣는다. table_top 결과·잘린 검출 어느 것과도 같은 물체가 아닐 때만 (자세마다 위치 치우침 ≤ 40 mm 라
            # 반지름 + 30 mm 안이면 같은 물체 → 중복 안 생김). 다시 보기 자세로 이미 왔을 때만 (일부러 가지는 않음)
            known = found + [e for es in todo.values() for e in es]
            new = [i for i, d in enumerate(got) if i not in used and not any(self._same_object(o, d) for o in known)]
            for i in new:
                d = got[i]
                self.get_logger().info(f"{vname}: {name} 에서 빠졌던 {d['cls']} "
                                       f"({d['xyz'][0]:.0f}, {d['xyz'][1]:.0f}) 추가")
            skipped = len(got) - len(used) - len(new)
            if skipped:
                self.get_logger().info(f'{vname}: 잘렸던 물체 {len(used)}개만 씀 (나머지 {skipped}개는 {name} 결과 사용)')
            found += [got[i] for i in sorted(used | set(new))]
        found += self._look_above(missed, classes, found)
        found += self._unresolved(missed, found, name)
        return merge_views(found)

    def _unresolved(self, missed, found, view):
        """12-02 실물: 잘렸던 물체를 옆 자세·바로 위에서도 다시 못 찾으면 예전에는 버려서, 식탁에 포갠 그릇이 남았는데
        '다 치웠어요'로 끝났다. 버리지 않고 애매(uncertain)한 물체로 남긴다 → 플래너 쉴드가 집지 않고, 다른 것을 다
        치운 뒤에는 '잘 안 보여' 로 멈춘다 (위치는 잘린 상자라 치우침 — 장애물·알림에만 씀)."""
        out = []
        for m in missed:
            if any(self._same_object(m, d) for d in found):
                continue
            d = {'fill': -1.0, **m, 'uncertain': True, 'unresolved': True, 'view': view, 'view_dist': 1e9}   # 잘린 검출엔 fill 없음
            self.get_logger().warn(f"잘렸던 {m['cls']} ({m['xyz'][0]:.0f}, {m['xyz'][1]:.0f}) 를 끝내 다시 못 봄 "
                                   f"→ 확인 못 한 물체로 남김 (집지 않음)")
            out.append(d)
        return out

    def _look_above(self, missed, classes, found):
        """12-02 실물: 옆 자세에서도 잘린 물체(식탁 −y 끝 자리 수저 — 화면 세로 = 베이스 y 라 두 자세 모두 끝에 걸림)를
        그 물체 바로 위(집기 직전 다시 보기와 같은 자세)에서 다시 본다. 같은 물체가 이미 있으면 넣지 않는다."""
        c = self.wp.get('grasp_refine_view') or {}
        cfg = self.refine_cfg() or ({'camera_above_mm': float(c.get('camera_above_mm', 380.0)),
                                     'euler': [float(v) for v in c['euler']]} if 'euler' in c else None)
        ad = self.wp.get('table_detect_adaptive') or {}
        if not missed or cfg is None or not ad.get('look_above', True):
            return []
        min_x = float(ad.get('look_above_min_x_mm', 150.0))   # 로봇 받침 바로 옆은 가지 않음
        todo = [m for m in missed if float(m['xyz'][0]) >= min_x and not any(self._same_object(m, d) for d in found)]
        out, views = [], 0
        while todo and views < int(ad.get('look_above_max', 4)):
            e = todo.pop(0)
            xy = np.asarray(e['xyz'][:2], float)
            views += 1
            try:
                self.move_approach(*(2 * [self.refine_view_pose(xy, cfg)]), self.speed('speed_free_mms'))
            except TaskFailed as err:
                self.get_logger().warn(f"바로 위 다시 보기 자세로 못 감 ({err}) → {e['cls']} 뺌")
                continue
            self.at_observe = False
            time.sleep(float(self.g('settle_sec')))
            self.view_name = 'above'
            got = self._detect_here(classes, edges=True)
            used = set()
            for m in [e] + todo:                        # 한 화면에 옆 물체(포크 옆 숟가락)도 같이 보이면 같이 찾음
                hit = sorted((float(np.hypot(*(np.asarray(d['xyz'][:2]) - np.asarray(m['xyz'][:2])))), i)
                             for i, d in enumerate(got) if i not in used and self._same_object(m, d))
                if not hit:
                    if m is e:
                        self.get_logger().warn(f"바로 위: 잘렸던 {e['cls']} ({xy[0]:.0f}, {xy[1]:.0f}) 를 못 찾음")
                    continue
                d = got[hit[0][1]]
                used.add(hit[0][1])
                d['view'], d['view_dist'] = 'above', 0.0
                self.get_logger().info(f"바로 위: 잘렸던 {m['cls']} 찾음 ({d['xyz'][0]:.0f}, {d['xyz'][1]:.0f})")
                out.append(d)
                if m is not e:
                    todo.remove(m)
        return out

    def refine_cfg(self):
        """집기 직전 가까이 다시 보기 설정 (waypoints.grasp_refine_view). 스위치 refine_before_grasp 가 꺼져 있거나
        항목이 없으면 None."""
        c = self.wp.get('grasp_refine_view') if isinstance(getattr(self, 'wp', None), dict) else None
        if not c or not self.flag('refine_before_grasp'):
            return None
        return {'camera_above_mm': float(c.get('camera_above_mm', 380.0)),
                'euler': [float(v) for v in c['euler']],
                'update_radius_mm': float(c.get('update_radius_mm', 150.0)),
                'utensil_radius_mm': float(c.get('utensil_radius_mm', 60.0))}

    def refine_view_pose(self, xy, cfg):
        """카메라가 xy 바로 위 (지지면 + camera_above_mm) 에서 수직으로 보는 TCP posx. 손목 방향은 교시 table_top 과 같게
        (화면 가로 = 베이스 x, 손눈 보정 카메라 축이 수직 하향 ±1°)."""
        tcp = np.array([0.0, 0.0, 0.0, *cfg['euler']])
        P = get_robot_pose_matrix(*tcp)
        cam = (P @ self.T_g2c)[:3, 3]                  # TCP 가 원점일 때 카메라 위치 = TCP→카메라 오프셋 (베이스 방향)
        target = np.array([float(xy[0]), float(xy[1]), self.support_z(xy) + cfg['camera_above_mm']])
        return [*(target - cam).tolist(), *cfg['euler']]

    def refine_target(self, det, dets=()):
        """12-01: 집기 직전, 그 물체 바로 위에서 카메라를 수직으로 내려 다시 인식한다 (넓게 본 자세들은 화면 가장자리·
        비스듬한 시선 때문에 같은 그릇이 자세마다 14~40 mm 다르게 나옴. 같은 자세 반복은 3~5 mm).
        → (다시 잰 det, 갱신한 dets). 그 물체를 못 찾으면 경고하고 원래 값. 가까이 본 화면 가운데(update_radius 안)의
        다른 물체(담은 그릇 등)도 같은 물체가 다시 보이면 새 값으로 바꾼다 (수저 그릇 안 판정·포갬 판정에 씀)."""
        cfg = self.refine_cfg()
        if cfg is None or det is None or 'xyz' not in det or getattr(self, 'holding', None) \
                or self.use_fake_detections():
            return det, list(dets or [])
        xy = np.asarray(det['xyz'][:2], float)
        if self.on_shelf(xy):                          # 선반은 손목 방향·높이를 따로 안 정함 (선반 관찰 자세 결과 사용)
            return det, list(dets or [])
        pose = self.refine_view_pose(xy, cfg)
        try:
            self.move_approach(pose, pose, self.speed('speed_free_mms'))
        except TaskFailed as e:                        # 닿지 않는 자리 등 → 넓게 본 값으로 그대로 집는다
            self.get_logger().warn(f"가까이 다시 보기 자세로 못 감 ({e}) → 넓게 본 값 그대로")
            return det, list(dets or [])
        self.at_observe = False
        time.sleep(float(self.g('settle_sec')))
        self.view_name = 'refine'
        classes = sorted({det['cls'], *[d['cls'] for d in dets or [] if 'cls' in d]})
        got = self._detect_here(classes, edges=True)
        for d in got:
            d['view'] = 'refine'

        def match(old):
            r = cfg['utensil_radius_mm'] if old['cls'] in ug_classes() else self._refind_radius(old['cls'])
            near = [(float(np.hypot(*(np.asarray(d['xyz'][:2]) - np.asarray(old['xyz'][:2])))), i)
                    for i, d in enumerate(got) if old['cls'] == d['cls']]
            near = [t for t in near if t[0] < r]
            return got[min(near)[1]] if near else None
        new = match(det)
        if new is None:
            self.get_logger().warn(f"가까이 다시 보기: {det['cls']} 를 못 찾음 → 넓게 본 값 그대로")
            return det, list(dets or [])
        moved = float(np.hypot(*(np.asarray(new['xyz'][:2]) - xy)))
        self.get_logger().info(f"가까이 다시 보기: {det['cls']} {np.round(det['xyz'][:2], 1).tolist()} → "
                               f"{np.round(new['xyz'][:2], 1).tolist()} ({moved:.0f} mm), z {det['xyz'][2]:.1f} → "
                               f"{new['xyz'][2]:.1f}")
        out = []
        for old in dets or []:
            if old is det:
                out.append(new)
                continue
            if 'xyz' in old and np.hypot(*(np.asarray(old['xyz'][:2]) - xy)) < cfg['update_radius_mm']:
                m = match(old)
                if m is not None and m is not new:
                    if (self.item_cfg(old['cls']).get('rim') or {}).get('height_mm') and m['cls'] not in ug_classes():
                        # 12-02 실물: 가까이 보면 그릇 바닥에 깊이 구멍이 잦고(유효 19~41%), 밥그릇이 든 국그릇은 고리 깊이만
                        # 나온다 → 이웃 그릇은 xy 만 새로(테두리 높이 광선이라 깊이와 무관), z 는 넓게 본 값 (포갬 위아래 판정용)
                        m = dict(m, xyz=np.array([float(m['xyz'][0]), float(m['xyz'][1]), float(old['xyz'][2])]))
                    out.append(m)
                    continue
            out.append(old)
        if not any(o is new for o in out):
            out.append(new)
        # 넓게 볼 때 깜빡여 빠졌던 이웃(12-01 실물: −y 국·밥그릇이 3번 중 1번 빠져 그 안 숟가락이 '밖' 잡기로 계획됨)도
        # 가까이 본 화면 가운데에 있으면 넣는다 — 수저 그릇 안 판정·간섭 검사가 그릇을 알아야 함
        for d in got:
            if any(o is d for o in out) or np.hypot(*(np.asarray(d['xyz'][:2]) - xy)) >= cfg['update_radius_mm']:
                continue
            if not any(o.get('cls') == d['cls'] and 'xyz' in o and np.hypot(*(np.asarray(o['xyz'][:2]) -
                       np.asarray(d['xyz'][:2]))) < self._refind_radius(d['cls']) for o in out):
                self.get_logger().info(f"가까이 다시 보기: 넓게 볼 때 없던 {d['cls']} "
                                       f"{np.round(d['xyz'][:2], 1).tolist()} 추가")
                out.append(d)
        return new, out

    def _same_object(self, cut, d):
        """잘린 검출과 다시 본 온전한 검출이 같은 물체인가: 거리 (그 물체 반지름 + 30 mm) 안이고 같은 종류
        (그릇끼리는 자세마다 밥·국이 바뀌기도 해서 그릇이면 됨)."""
        dishes = ('rice_bowl', 'soup_bowl', 'plate', 'bowl', 'cup')
        same = cut['cls'] == d['cls'] or (cut['cls'] in dishes and d['cls'] in dishes)
        return same and float(np.hypot(*(np.asarray(d['xyz'][:2]) - np.asarray(cut['xyz'][:2])))) < \
            self._refind_radius(cut['cls'])

    def _refind_radius(self, cls):
        """잘린 검출 중심 ↔ 다시 본 온전한 검출 중심 허용 거리: 그 물체 반지름 + 30 mm (잘린 상자는 중심이 치우침)."""
        return float((self.item_cfg(cls).get('rim') or {}).get('radius_mm', 60.0)) + 30.0

    def detect_all(self, classes):
        """→ [{'cls', 'xyz'(base), 'score', 'fill'}]. 인식 자세가 여러 개면 차례로 보고 합친다 (11-30: 식탁 y ±325 를
        한 화면에 못 담아 두 자세). 하나면 지금 자세에서 그대로."""
        if self.use_fake_detections():
            return self._fake_detections(classes)
        if self.flag('perception_v2'):
            return self._detect_v2('all2:', classes)
        ad = self.adaptive_cfg()
        if ad and self.g('detect_pose') != 'observe':
            return self._detect_adaptive(classes, ad)
        views = self.detect_views()
        if len(views) <= 1:
            return self._detect_here(classes)
        merged = []
        for i, (name, q) in enumerate(views):
            self.movej(q)                              # 이미 그 자세면 움직임 없이 바로 끝남
            self.at_observe = False
            time.sleep(float(self.g('settle_sec')))
            self.view_name = name
            cam_xy = (get_robot_pose_matrix(*self.posx()[:6]) @ self.T_g2c)[:2, 3]
            for d in self._detect_here(classes):
                d['view'] = name
                d['view_dist'] = float(np.hypot(*(np.asarray(d['xyz'][:2]) - cam_xy)))
                merged.append(d)
        return merge_views(merged)

    def _detect_here(self, classes, edges=False):
        """→ 화면 안쪽 검출들. edges=True 면 화면 끝에 걸린 검출도 받아 self.last_edge_dets 에 따로 둔다
        ([{cls, xyz, score, edge}], 작업 범위 안만. edge: 1 왼 · 2 위 · 4 오른 · 8 아래)."""
        self.last_edge_dets = []
        stride = 6
        if edges:
            flat = self._call_detect('alle:' + ','.join(classes))
            if len(flat) % 7 == 0:
                stride = 7
            else:                                       # 예전 컨테이너(alle: 모름) → 가장자리 정보 없이
                self.get_logger().warn("인식 서비스가 'alle:' 를 몰라요 (컨테이너 재빌드 필요) → 'all:' 로")
                flat = self._call_detect('all:' + ','.join(classes))
        else:
            flat = self._call_detect('all:' + ','.join(classes))
        cur = self.posx()
        out = []
        raw = []
        edge_raw = []
        for i in range(0, len(flat) - stride + 1, stride):
            x, y, z, s, k, fill = flat[i:i + 6]
            cls = classes[int(k)]
            xyz = transform_to_base([x, y, z], self.T_g2c, cur)
            xyz[2] += self.vision_dz()
            if stride == 7 and int(flat[i + 6]):
                xyz = np.array([*self.correct_xy(xyz[:2]), xyz[2]])
                edge_raw.append({'cls': cls, 'xyz': xyz, 'score': s, 'edge': int(flat[i + 6])})
                continue
            raw.append((x, y, z, s, cls, fill, xyz))
        self.last_edge_dets = self.in_workspace(edge_raw)
        rims = [(j, r[6][:2], float((self.item_cfg(r[4]).get('rim') or {}).get('radius_mm', 0.0)))
                for j, r in enumerate(raw) if (self.item_cfg(r[4]).get('rim') or {}).get('height_mm')]
        for j, (x, y, z, s, cls, fill, xyz) in enumerate(raw):
            # 포갬은 같은 자리에 그릇이 둘 이상 보일 때만 (깊이 한 점이 테두리에 맞으면 단독 그릇도 높게 보임, 11-30)
            # 12-02 실물: 밥그릇이 든 국그릇(바깥, 더 큼)도 '포갬'으로 보아 측정 z(고리 깊이 — 바닥보다 높음)로 받침을 높게
            # 잡고 테두리 평면을 올려 xy 가 어긋났다. 위에 있을 수 있는 건 옆의 그릇보다 작거나 같은 쪽뿐
            own_r = float((self.item_cfg(cls).get('rim') or {}).get('radius_mm', 0.0))
            stacked = any(o != j and np.hypot(*(np.asarray(xyz[:2]) - np.asarray(oxy))) < 0.6 * max(rad, 1.0)
                          and rad >= own_r - 1e-6 for o, oxy, rad in rims)
            plane = self.rim_plane_z(cls, xyz[2], stacked)
            if plane is not None:                       # z(측정)는 그대로 두고 xy 만 테두리 높이 광선으로
                xyz = np.array([*rim_plane_xy([x, y, z], self.T_g2c, cur, plane), xyz[2]])
            xyz = np.array([*self.correct_xy(xyz[:2]), xyz[2]])
            out.append({'cls': cls, 'xyz': xyz, 'score': s, 'fill': fill, 'stacked': bool(stacked)})
        utensils = [c for c in classes if c in ug_classes()]
        if utensils and self.flag('utensil_3d'):
            try:
                lines = self.detect_utensil_lines(utensils, cur)
            except TaskFailed as e:
                self.get_logger().warn(f'수저 3D 인식 실패 → 상자 중심 결과 사용: {e}')
                lines = None
            if lines is not None and (lines or not any(d['cls'] in utensils for d in out)):
                out = [d for d in out if d['cls'] not in utensils] + lines
        return self.in_workspace(out)

    def in_workspace(self, dets):
        """식탁·선반 작업 범위 밖 검출은 버린다 (인식 자세가 높아 식탁 밖 바닥·옆자리까지 보임, 11-30).
        xy 는 planner_workspace + 여유, z 는 그 자리 지지면 −40 ~ +250 mm."""
        ws = self.layout.get('planner_workspace') or {}
        lo, hi = ws.get('min', [-1e9, -1e9]), ws.get('max', [1e9, 1e9])
        margin = float(self.layout.get('detect_workspace_margin_mm', 60.0))
        keep = []
        for d in dets:
            pts = [np.asarray(d['xyz'], float)]
            if d.get('line') is not None:
                pts += [np.asarray(d['line']['head'], float),
                        np.asarray(d['line']['head'], float) + d['line']['length'] * np.asarray(d['line']['axis'], float)]
            ok = True
            for pt in pts:
                if not (lo[0] - margin <= pt[0] <= hi[0] + margin and lo[1] - margin <= pt[1] <= hi[1] + margin):
                    ok = False
                elif not np.isfinite(pt[2]) or not -40.0 <= pt[2] - self.support_z(pt[:2]) <= 250.0:
                    ok = False
            if ok:
                keep.append(d)
            else:
                self.get_logger().warn(f"작업 범위 밖 검출 무시: {d['cls']} {np.round(d['xyz'], 0).tolist()}")
        return keep

    def detect_utensil_lines(self, classes, cur=None):
        """grasp:spoon,fork → 수저마다 3D 축(베이스). 위아래·애매는 인식 v2 와 같은 키로 넘긴다."""
        flat = list(self._call_detect('grasp:' + ','.join(classes)))
        cur = self.posx() if cur is None else cur
        base2cam = get_robot_pose_matrix(*cur[:6]) @ self.T_g2c
        out = []
        for i in range(0, len(flat) - 14, 15):
            hx, hy, hz, ax, ay, az, length, score, k, state, unc, width, hax, hay, haz = flat[i:i + 15]
            cam_head = np.array([hx, hy, hz])
            cam_tail = cam_head + float(length) * np.array([ax, ay, az])
            origin = base2cam[:3, 3]
            # 비전 z 치우침은 카메라 광선 방향 → 점을 광선을 따라 옮겨 z 를 보정 (수직으로만 옮기면 xy 가 틀어짐)
            frac = float(self.layout.get('vision_z_ray_fraction', 1.0))
            dz = self.vision_dz()
            head, tail = (ray_shift_z(origin, (base2cam @ np.r_[pt, 1.0])[:3], frac * dz) + [0.0, 0.0, (1.0 - frac) * dz]
                          for pt in (cam_head, cam_tail))
            head = np.array([*self.correct_xy(head[:2]), head[2]])
            tail = np.array([*self.correct_xy(tail[:2]), tail[2]])
            axis = tail - head
            length = float(np.linalg.norm(axis))
            axis = axis / length
            mid = head + 0.5 * length * axis
            hdir = base2cam[:3, :3] @ np.array([hax, hay, haz])      # 잡는 구간 손잡이 방향 (회전만)
            hdir = hdir / np.linalg.norm(hdir)
            out.append({'cls': classes[int(k)], 'xyz': mid, 'score': float(score), 'fill': -1.0,
                        'yaw': ug.handle_heading_deg(hdir), 'size': float(length),
                        'stack_state': int(round(state)), 'uncertain': bool(round(unc)),
                        'line': {'head': head, 'axis': axis, 'length': float(length),
                                 'handle_width': float(width) if width > 0 else None, 'handle_axis': hdir}})
            self.get_logger().info(f"수저 {classes[int(k)]}: 기울기 {ug.pitch_deg(axis):.0f}°, 길이 {length:.0f}, "
                                   f"위아래 {int(round(state))}, 애매 {bool(round(unc))}")
        return out

    def detect_xy_affine(self):
        """지금 인식 자세의 위치 보정식 2×3 [[a, b, tx], [c, d, ty]] (실제 = A·비전 + t). 없으면 None.
        인식은 늘 같은 자세에서 하므로, 그 자세에서 잰 점들로 맞추면 손눈 보정·깊이·내부 파라미터의
        남은 오차가 한 번에 없어진다 (tools/fit_detect_xy.py)."""
        views = self.detect_views()
        name = getattr(self, 'view_name', None) or (views[0][0] if views else 'table_view_j')
        m = ((self.layout.get('detect_xy_affine') or {}).get(name))
        return None if m is None else np.asarray(m, float)

    def correct_xy(self, xy):
        m = self.detect_xy_affine()
        xy = np.asarray(xy, float)
        return xy if m is None else m[:, :2] @ xy + m[:, 2]

    def vision_dz(self):
        """비전 z 보정 (베이스 z 에 더함). 11-30 실측: 비전 z 가 실제보다 약 +12 mm (그릇 바닥·평평한 포크)."""
        return float(self.layout.get('vision_z_offset_mm', 0.0))

    def support_z(self, xy):
        """그 xy 의 지지면(식탁·선반) 베이스 z (닫은 손끝 접촉 TCP − 손끝 오프셋)."""
        surface = 'shelf' if self.on_shelf(xy) else 'table'
        contact = self.layout.get('surface_contact_tcp_z_mm', {'table': 64.2, 'shelf': 61.0})
        return float(contact[surface]) - float(self.layout.get('tip_below_tcp_mm', 72.0))

    def dish_rims(self, dets):
        """수저 집기 간섭 검사용 그릇·접시 테두리 [{'xy','radius','rim_top_z'}].
        안에 다른 그릇이 포개진 바깥 그릇은 받침 = 그 자리 지지면 (12-01 실물: 국그릇 안을 밥그릇이 다 덮어 국그릇 바닥이
        안 보이고, 마스크도 테두리 고리뿐이라 비전 z 가 안쪽 밥그릇 바닥·숟가락을 재서 국그릇 테두리가 ~28 mm 높게
        → 손잡이 끝 쪽 잡기까지 '테두리에 닿음' 으로 거부됨)."""
        from assist_arm.execution.dish_nudge import nested_pairs
        items = (getattr(self, 'layout', None) or {}).get('items') or {}
        outers = {id(o) for _, o in nested_pairs([d for d in dets or [] if 'xyz' in d], items)}
        out = []
        for d in dets or []:
            rim = (self.item_cfg(d['cls']).get('rim') or {})
            if 'height_mm' not in rim:
                continue
            support = self.support_z(d['xyz'][:2])
            if id(d) in outers:
                pass                                   # 바깥 그릇: 지지면 위에 놓였다고 봄 (비전 z 는 안쪽 그릇 것)
            elif d.get('stacked', True) and 'inner_depth_mm' in rim and np.isfinite(d['xyz'][2]):
                measured = float(d['xyz'][2]) - (float(rim['height_mm']) - float(rim['inner_depth_mm']))
                support = max(support, measured)
            floor = support + float(rim['height_mm']) - float(rim.get('inner_depth_mm', rim['height_mm']))
            out.append({'xy': list(d['xyz'][:2]), 'radius': float(rim['radius_mm']),
                        'rim_top_z': support + float(rim['height_mm']), 'floor_z': floor})
        return out

    def plan_utensil_grasp(self, item, det, dets=()):
        shape = (self.layout.get('storage', {}) or {}).get('utensil_shape') or {}
        tip_below = float(self.layout.get('tip_below_tcp_mm', 72.0))
        guard = lambda xy: self.support_z(xy)   # noqa: E731
        others = [d['line'] for d in dets or () if d is not det and d.get('line') is not None]   # 아래 깔린 수저
        rims = self.dish_rims(dets)
        u3 = self.layout.get('utensil_3d') or {}
        tilt_max = float(u3.get('tilt_max_deg', ug.DEFAULTS['tilt_max_deg']))
        # 12-01 실물·에뮬레이터: (536, −173) 그릇 안 숟가락을 25° 숙여 잡으면 손이 바깥(+x)으로 누워 접근점(120 mm 위)이
        # 팔 닿는 범위 밖 (8개 해 공간 모두, 5축 141°). 15° 면 닿음 → 팔이 안 닿으면 숙임을 줄여 다시 계획
        tilts = [None] + [t for t in (20.0, 15.0, 10.0) if t < tilt_max]
        first_why, reach_why = None, None
        for t in tilts:
            lay = self.layout if t is None else {**self.layout, 'utensil_3d': {**u3, 'tilt_max_deg': t}}
            plan, why = ug.plan_grasp(det['line'], item, lay, guard, rims,
                                      grip_from_head=shape.get('grip_from_head_mm'),
                                      grip_yaw_for_handle=grip_yaw_for_handle, tip_below_tcp=tip_below, others=others)
            if plan is None:
                first_why = first_why or why
                continue
            reach_why = self._utensil_reach(item, plan)
            if not reach_why:
                if t is not None:
                    self.get_logger().info(f'수저 {item}: 숙임 {tilt_max:.0f}° 로는 팔이 안 닿아 {t:.0f}° 로 줄임')
                return plan
        if reach_why:
            raise TaskFailed(f'수저 잡는 자세에 팔이 닿지 않아요 ({reach_why})')
        raise TaskFailed(f'수저를 안전하게 잡을 곳이 없어요 ({first_why})')

    def _utensil_reach(self, item, plan):
        """집기 계획의 접근점·잡는 점에 지금 해 공간으로 팔이 닿는가 → '' 또는 이유. 로봇이 없으면(dry·시험) ''."""
        dr = getattr(self, 'dr', None)
        if dr is None:
            return ''
        lift = float(self.item_cfg(item).get('pre_lift', 120.0))
        grasp = np.array([*plan['tcp'], *plan['euler']], float)
        pre = grasp.copy()
        pre[2] += lift
        try:
            solution = dr.get_current_solution_space()
            pre_j = self._approach_ik(pre, solution, '접근점')
            tgt_j = self._approach_ik(grasp, solution, '조작점')
        except TaskFailed as e:
            return str(e)
        except Exception as e:                         # noqa: BLE001 — 해 공간 조회 실패 등은 실행 단계 검사에 맡김
            self.get_logger().warn(f'수저 잡기 도달 미리 보기 실패 ({e})')
            return ''
        if pre_j[4] * tgt_j[4] < 0:
            return '자세 불가: 수직 조작 구간이 5축 특이점을 가로지름'
        return ''

    def pick_utensil_line(self, item, det, dets=()):
        """기울어진 수저: 3D 축으로 잡는 점·손목 yaw·(25° 넘으면) 숙임을 정해 집는다."""
        plan = self.plan_utensil_grasp(item, det, dets)
        c = self.item_cfg(item)
        grasp = [*plan['tcp'], *plan['euler']]
        pre = [plan['tcp'][0], plan['tcp'][1], plan['tcp'][2] + float(c.get('pre_lift', 120.0)), *plan['euler']]
        self.get_logger().info(f"수저 집기 {item}: 기울기 {plan['pitch']:.0f}° 숙임 {plan['tilt']:.0f}° "
                               f"벌림 {plan['open_mm']:.0f} mm "
                               f"머리에서 {plan['t']:.0f} mm, 손끝 z {plan['tip'][2]:.1f}")
        vf = self.speed('speed_free_mms')
        self.move_approach(pre, grasp, vf)
        self.grip(False, width=round(plan['open_mm'] * 10))    # 손잡이 폭 + 여유로 미리 좁힌 뒤 내려감
        self.release_width = round(plan['open_mm'] * 10)
        self.movel(grasp, self.speed('speed_final_approach_mms'))
        try:
            self.grip(True)
        except (SafetyAbort, TaskCancelled):
            self.holding, self.held_utensil = item, plan
            raise
        try:
            self._raise_if_empty(item, pre, vf)
        except TaskFailed:
            self.held_utensil = None
            raise
        self.holding, self.held_utensil = item, plan
        self.movel(pre, vf * 0.6)
        self.update_held_from_camera(item, plan)

    # ---------------------------------------------------------------- 쥔 수저 높이 재기 (11-30)
    def held_refs(self):
        import yaml
        try:
            with open(HELD_REF_PATH) as f:
                return yaml.safe_load(f) or {}
        except FileNotFoundError:
            return {}

    def measure_held(self, item):
        """들어 올린 자세에서 손목 카메라로 쥔 수저 윗면을 본다 → {'profile', 'side', 'n_points'} 또는 None."""
        if self.use_fake_detections() or self.held_utensil is None:
            return None
        time.sleep(float(self.layout.get('held_settle_sec', 0.3)))
        flat = list(self._call_detect('held:' + item))
        if len(flat) < 90 or len(flat) % 3:
            self.get_logger().warn(f'쥔 수저가 안 보임 ({len(flat) // 3}점). 인식 서비스가 held: 를 지원하는지 확인')
            return None
        pts = np.asarray(flat, float).reshape(-1, 3)
        tool = (self.T_g2c @ np.c_[pts, np.ones(len(pts))].T)[:3].T
        hd = hu.head_dir_in_tool(self.held_utensil['handle_in_tool'])
        prof = hu.profile(tool, hd)
        side = hu.visible_side(prof)
        return {'profile': prof, 'side': side, 'n_points': len(pts),
                't_meas': hu.axial_grip(tool, hd, side, self.held_utensil.get('length'))}

    def update_held_from_camera(self, item, plan):
        """쥔 수저를 기준과 비교해 놓을 높이(bottom_above_tip)·손 안 기울기를 고친다. 기준이 없으면 계획값 그대로."""
        if not self.flag('held_measure'):
            return None
        try:
            m = self.measure_held(item)
        except TaskFailed as e:
            self.get_logger().warn(f'쥔 수저 재기 실패: {e}')
            return None
        if m is None:
            return None
        self._apply_axial_grip(item, plan, m)
        if m['side'] is None:                          # 12-01: 점은 있는데 손잡이·머리 어느 쪽 구간도 안 잡힘
            self.get_logger().info(f"쥔 수저 재기 {item}: 점 {m['n_points']}개, 수저 축 구간 {len(m['profile'])}개 → "
                                   f"보이는 쪽을 못 정해 계획 높이로 놓음")
            return m
        ref = self.held_refs().get(f"{item}:{m['side']}")
        if not ref:
            self.get_logger().info(f"쥔 수저 기준 없음 ({item}:{m['side']}) → 계획 높이로 놓음")
            return m
        fit = hu.compare(m['profile'], {float(k): float(v) for k, v in ref['profile'].items()})
        ok, note = hu.check_tilt(plan, fit, m['side'])
        if ok:
            ok, note = hu.apply(plan, fit, float(ref['bottom_above_tip']))
        m.update(fit=fit, applied=ok, note=note)
        self.get_logger().info(f"쥔 수저 재기 {item}:{m['side']}: {'반영 ' if ok else '안 씀 '}{note}")
        return m

    def _apply_axial_grip(self, item, plan, m):
        """12-03: 잰 '머리에서 잡은 거리'(t_meas)가 계획값과 axial_min_mm 넘게 다르면 놓을 때 쓰는 plan['t'] 를 바꾼다
        (axial_max_mm 넘게 다르면 잘못 잰 것으로 보고 안 씀). 설정 utensil_3d.held_axial."""
        cfg = ((self.layout.get('utensil_3d') or {}).get('held_axial') or {})
        t_meas, t_plan = m.get('t_meas'), plan.get('t')
        if not cfg.get('enabled', True) or t_meas is None or t_plan is None:
            return
        # 12-03 실물: 평평한 포크도 머리 끝(가는 갈래)이 마스크에서 깎여 3~10 mm 짧게 재져, 보정하니 포크 머리가 +y 로
        # 나가 숟가락과 줄이 어긋남. 평평한 수저는 계획값이 정확 → 손목을 숙여 잡은(그릇 안에 기운) 수저만 보정
        if float(plan.get('tilt', 0.0) or 0.0) < float(cfg.get('min_tilt_deg', 5.0)):
            return
        diff = float(t_meas) - float(t_plan)
        if abs(diff) > float(cfg.get('max_mm', 25.0)):
            self.get_logger().info(f"쥔 {item} 잡은 거리: 잰 값 {t_meas:.0f} mm 가 계획 {t_plan:.0f} mm 와 {diff:+.0f} mm "
                                   f"달라 안 씀 ({m['side']} 쪽)")
            return
        if abs(diff) < float(cfg.get('min_mm', 2.0)):
            return
        plan['t_plan'] = float(t_plan)
        plan['t'] = float(t_meas)
        self.get_logger().info(f"쥔 {item} 잡은 거리: 머리에서 {t_plan:.0f} → {t_meas:.0f} mm ({diff:+.0f}, {m['side']} 쪽 끝 기준)")

    def save_held_ref(self, item, m, bottom_above_tip):
        """바닥에 평평하게 누운 수저를 집은 직후의 측정을 기준으로 저장."""
        import datetime as dt
        import yaml
        refs = self.held_refs()
        refs[f"{item}:{m['side']}"] = {'profile': {float(k): round(float(v), 2) for k, v in m['profile'].items()},
                                       'bottom_above_tip': round(float(bottom_above_tip), 2),
                                       'made': f'{dt.datetime.now():%Y-%m-%d %H:%M}'}
        os.makedirs(os.path.dirname(HELD_REF_PATH), exist_ok=True)
        with open(HELD_REF_PATH, 'w') as f:
            yaml.safe_dump(refs, f, allow_unicode=True, sort_keys=True)
        return f"{item}:{m['side']}"

    def utensil_place_clearance(self):
        """수저를 수평으로 놓는 동안만 손끝 안전 하한을 utensil_3d.place_surface_clear_mm 로 (11-30 사용자 승인)."""
        from contextlib import contextmanager

        @contextmanager
        def ctx():
            old = self.layout.get('min_tip_clearance_mm', 2.0)
            self.layout['min_tip_clearance_mm'] = float(ug.cfg_of(self.layout)['place_surface_clear_mm'])
            try:
                yield
            finally:
                self.layout['min_tip_clearance_mm'] = old
        return ctx()

    def place_utensil_level(self, item, xy):
        """집은 수저를 수평으로 돌려 놓는다. 손잡이 방향은 place_handle_dir(식탁 자리: 사람 쪽, 실행기가 정함),
        없으면 −y (선반 수저 구역: 머리 +y, 머리 끝을 구역 변에 맞춤)."""
        held = self.held_utensil
        shape = (self.layout.get('storage', {}) or {}).get('utensil_shape') or {}
        on_shelf = self.on_shelf(xy)
        edge = shape.get('head_edge_y_mm') if on_shelf else None
        hd = getattr(self, 'place_handle_dir', None)
        handle = (float(hd[0]), float(hd[1]), 0.0) if hd is not None and not on_shelf else (0.0, -1.0, 0.0)
        plan = ug.plan_place(held, xy, self.support_z, self.layout,
                             tip_below_tcp=float(self.layout.get('tip_below_tcp_mm', 72.0)), handle_target=handle,
                             head_edge_y=edge, place_tip_z=float(self.item_cfg(item).get('place_z', 2.0)))
        c = self.item_cfg(item)
        tgt = [*plan['tcp'], *plan['euler']]
        pre = [plan['tcp'][0], plan['tcp'][1], plan['tcp'][2] + float(c.get('pre_lift', 120.0)), *plan['euler']]
        self.get_logger().info(f"수저 놓기 {item}: 수평 보정 {plan['level_angle']:.0f}°, 손끝 z {plan['tip'][2]:.1f}")
        v = self.speed('speed_free_mms')
        with self.utensil_place_clearance():
            self.move_approach(pre, tgt, v)
            self.movel(tgt, self.speed('speed_final_approach_mms'))
            self.release_then_lift(pre, v)

    def rim_plane_z(self, cls, floor_z, stacked=False):
        """v1 상자 중심 광선을 자를 테두리 꼭대기 높이(베이스 z). 테두리 식기만.
        식기별 rim.vision_plane_mm (없으면 바깥 높이). 같은 자리에 다른 그릇도 검출됐고(stacked) 측정 바닥에서
        바닥 두께를 뺀 지지면이 식탁보다 15 mm 넘게 높으면 포개진 위 식기로 보고 그 지지면 기준."""
        if not self.layout.get('detect_rim_plane_correction', True):
            return None
        rim = (self.item_cfg(cls).get('rim') or {})
        if 'height_mm' not in rim:
            return None
        plane = float(rim.get('vision_plane_mm', rim['height_mm']))   # 지지면 위, 식기별 실측
        alone = self.table_z + plane
        if stacked and 'inner_depth_mm' in rim and np.isfinite(floor_z):
            support = float(floor_z) - (float(rim['height_mm']) - float(rim['inner_depth_mm']))   # 측정 바닥 − 바닥 두께
            if support > self.table_z + 15.0:          # 포개진 위 식기: 실제 지지면 기준
                return support + plane
        return alone

    def flag(self, name):
        """선택 파라미터 (없으면 False). 인식 v2 기능은 모두 기본 꺼짐."""
        try:
            return bool(self.g(name))
        except Exception:      # noqa: BLE001 — 선언되지 않은 파라미터
            return False

    def _detect_v2(self, prefix, classes):
        """인식 v2 (all2:/shelf2:) → 베이스 좌표 dict 목록 (perception_v2.parse_v2)."""
        flat = self._call_detect(prefix + ','.join(classes))
        cur = self.posx()
        return parse_v2(flat, list(classes), lambda c: transform_to_base(c, self.T_g2c, cur))

    def detect_shelf(self, classes, view):
        """선반 관찰 자세(view: waypoints 이름)로 가서 본다. 가짜 검출이면 waypoints 의 dry_shelf_detections.
        수저만 볼 때 utensil_3d 가 켜져 있으면 식탁과 같은 grasp: (3D 축·위아래·손잡이 폭) — 11-30: 은상 서비스에는
        shelf2: 가 없다. 그 밖(선반 그릇 더미 대조)은 아직 shelf2: (서비스 미지원)."""
        q = self.wp[view] if view in self.wp else (self.wp.get('teach_views') or {})[view]   # 12-02: 교시 자세 이름도
        self.movej(q)
        self.at_observe = False
        self.view_name = view                     # 자세별 xy 보정식 (detect_xy_affine) 이름
        time.sleep(float(self.g('settle_sec')))
        self.shelf_cut = []
        if self.use_fake_detections():
            return self._fake_detections(classes, source='dry_shelf_detections')
        if self.flag('perception_v2'):
            return self._detect_v2('shelf2:', classes)
        # 12-02: 식탁과 같은 인식(alle: + 수저 3D 축). 화면 끝에 걸린 수저는 shelf_cut 에 (다른 자세로 다시 보게)
        out = self._detect_here(classes, edges=True)
        self.shelf_cut = [e for e in self.last_edge_dets if e['cls'] in ug_classes()]
        return out

    def look_down_at(self, xy, camera_above_mm, classes, name='stack'):
        """12-02 선반 더미 인식: 카메라가 xy 바로 위(지지면 + camera_above_mm)에서 수직으로 보고 그 화면 검출을 돌려준다.
        넓은 자세는 그릇 깊이(z)가 테두리·바닥 사이에서 흔들려(식탁 밥그릇 48 vs 위에서 3 mm) 개수를 못 센다."""
        c = self.wp.get('grasp_refine_view') or {}
        pose = self.refine_view_pose(xy, {'camera_above_mm': float(camera_above_mm),
                                          'euler': [float(v) for v in c.get('euler', [7.26, -180.0, -173.3])]})
        self.move_approach(pose, pose, self.speed('speed_free_mms'))
        self.at_observe = False
        time.sleep(float(self.g('settle_sec')))
        self.view_name = name
        return self._detect_here(classes, edges=True)

    def observe_table_alt(self):
        """다시 보기용 두 번째 식탁 관찰 자세 (waypoints.table_view_alt_j)."""
        self.movej(self.wp['table_view_alt_j'])
        self.at_observe = False
        time.sleep(float(self.g('settle_sec')))

    def detect_all_alt(self, classes):
        if self.use_fake_detections():
            return self._fake_detections(classes, source='dry_detections_alt')
        return self._detect_v2('all2:', classes)

    def _fake_detections(self, classes, source='dry_detections'):
        """dry_run 테스트용: 옮긴 위치를 반영하고 치운 물체는 제외한다. 인식 v2 항목(yaw_deg·size·stack_state·
        uncertain)이 있으면 그대로 넘긴다 (yaw_deg 는 베이스 기준 손잡이 방향)."""
        out = []
        extra = list(self.dry_placed.values()) if source == 'dry_detections' else []
        for d in list(self.wp.get(source, []) or []) + extra:
            if d['cls'] in classes and d.get('id') not in self.dry_removed:
                xyz = self.dry_relocations.get(d.get('id'), d['xyz'])
                det = {'cls': d['cls'], 'xyz': np.array(xyz, float), 'score': d.get('score', 0.9),
                       'fill': d.get('fill', -1), 'id': d.get('id')}
                for key in ('size', 'stack_state', 'uncertain'):
                    if key in d:
                        det[key] = d[key]
                if 'yaw_deg' in d:
                    det['yaw'] = d['yaw_deg']
                out.append(det)
        return out

    def observe_detect(self, view=None):
        """물체 인식 자세 (waypoints.table_detect_j: 카메라 수직 하향, 식탁 위 약 650 mm, 화면 긴 쪽 = 식탁 y).
        손 인식용 관찰 자세(table_view_j)와 따로 둔다. 파라미터 detect_pose 가 'observe' 거나 자세가 없으면 예전 자세."""
        views = self.detect_views()
        if not views:
            return self.observe_table()
        k = min(max(int(view), 0), len(views) - 1) if view is not None else 0
        self.view_name, q = views[k]
        self.movej(q)
        self.at_observe = False                  # 손 인식(/assist/observing)은 관찰 자세에서만
        time.sleep(float(self.g('settle_sec')))

    def observe_table(self):
        """관찰 자세 (테이블 위 약 50~70cm, 손목 RealSense 가 식탁·손을 내려다봄). 이미 그 자세면 이동 생략."""
        if not self.at_observe:
            self.movej(self.wp['table_view_j'])
            time.sleep(float(self.g('settle_sec')))
        self.at_observe = True

    def user_front(self):
        """사용자 앞 위치: 최근 손바닥(웹캠 테이블 좌표)이 있으면 그 앞, 없으면 table_layout.user_front"""
        return list(self.layout.get('user_front', [550, 0]))

    def near_hand_spot(self, offset_mm):
        """손 옆 offset_mm (테이블 위). 손 → 로봇 베이스 방향으로 offset 만큼 (손에 닿지 않게)."""
        if self.palm is None or time.monotonic() - self.palm[0] > 2.0:
            self.get_logger().warn('최근 손 위치 없음 → user_front 사용')
            return self.user_front()
        h = np.array(self.palm[1][:2])
        d = -h / (np.linalg.norm(h) + 1e-6)
        spot = h + d * offset_mm
        lo, hi = np.array(self.wp['workspace']['min'][:2]), np.array(self.wp['workspace']['max'][:2])
        return list(np.clip(spot, lo, hi))

    @staticmethod
    def args_of(req):
        try:
            return json.loads(req.args or '{}')
        except ValueError:
            return {}
