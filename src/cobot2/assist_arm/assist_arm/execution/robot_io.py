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
_JOINT_LIMITS_DEG = np.array([360, 360, 150, 360, 135, 360])   # 5축: 컨트롤러 안전 설정 ±135° (11-30 알람 1207)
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
        self.dsr_node = rclpy.create_node('assist_task_dsr', namespace=robot_id)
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

    def push_inside(self, start_xy, end_xy, tip_z):
        """닫은 손가락을 그릇 안 start 로 내려 end 까지 천천히 민다 (dish_nudge, 11-30). 힘이 force_limit 넘게 늘면 멈춤.
        손가락 면이 미는 방향과 수직이 되게 yaw. 끝나면 위로 빠진다."""
        cfg = self.layout.get('nested_push') or {}
        start, end = np.asarray(start_xy, float), np.asarray(end_xy, float)
        u = end - start
        yaw = float(np.rad2deg(np.arctan2(u[1], u[0]))) % 180.0
        z = self.tcp_z_for_tip(tip_z)
        low = [*start, z, 0.0, 180.0, yaw]
        pre = [*start, z + 120.0, 0.0, 180.0, yaw]
        fin = [*end, z, 0.0, 180.0, yaw]
        self.grip(True)
        self.move_approach(pre, low, self.speed('speed_free_mms'))
        self.movel(low, self.speed('speed_final_approach_mms'))
        before = float(np.linalg.norm(self.tool_force())) if self.dr is not None else 0.0
        self.movel(fin, float(cfg.get('push_speed_mms', 10.0)))
        rise = (float(np.linalg.norm(self.tool_force())) - before) if self.dr is not None else 0.0
        self.movel([*end, z + 120.0, 0.0, 180.0, yaw], self.speed('speed_free_mms'))
        if rise > float(cfg.get('force_limit_n', 15.0)):
            raise TaskFailed(f'미는 중 힘이 {rise:.0f} N 늘었어요 (그릇이 벽에 닿았거나 걸림)')
        return rise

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
        vf = self.speed('speed_free_mms')
        self.move_approach(pre, grasp, vf)
        if opening:
            self.grip(False, width=opening)
        self.movel(grasp, vf * 0.4)
        self.held_rim = held_rim
        try:
            self.grip(True)
        except (SafetyAbort, TaskCancelled):
            self.holding = item                   # 닫는 명령이 나간 뒤 정지 → 쥔 것으로 보고 복구 대상으로
            raise
        self.holding = item
        self.movel(pre, vf * 0.6)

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
            xy = np.asarray(xy, dtype=float) + offset
        else:
            orientation = self.slot_orientation(item, xy)
        tgt = [*xy, z] + orientation
        pre = tgt[:2] + [z + float(c.get('pre_lift', 120.0))] + tgt[3:]
        return tgt, pre

    def place(self, item, xy, slow=False, z_offset=0.0):
        """z_offset: 더미 위에 포갤 때 (이미 있는 개수 × 포갬 높이, mm). 접촉 감지 하강은 실물 단계에서 추가"""
        if getattr(self, 'held_utensil', None) is not None and getattr(self, 'holding', None) == item:
            return self.place_utensil_level(item, xy)  # 3D 축으로 집은 수저: 수평으로 돌려 놓기
        tgt, pre = self.place_pose(item, xy, z_offset)
        v = self.speed('speed_near_human_mms') if slow else self.speed('speed_free_mms')
        self.move_approach(pre, tgt, v)
        down = self.speed('speed_final_approach_mms') if slow else v * 0.4
        if self.item_cfg(item).get('slow_place'):      # 예: 접시는 들면 기울어 반대쪽 끝이 먼저 닿는다
            down = min(down, self.speed('speed_final_approach_mms'))
        self.movel(tgt, down)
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
        views = wp.get('table_detect_views')
        if views:
            return [(f'table_detect_{i}', list(q)) for i, q in enumerate(views)]
        if wp.get('table_detect_j') is not None:
            return [('table_detect_j', list(wp['table_detect_j']))]
        return []

    def detect_all(self, classes):
        """→ [{'cls', 'xyz'(base), 'score', 'fill'}]. 인식 자세가 여러 개면 차례로 보고 합친다 (11-30: 식탁 y ±325 를
        한 화면에 못 담아 두 자세). 하나면 지금 자세에서 그대로."""
        if self.use_fake_detections():
            return self._fake_detections(classes)
        if self.flag('perception_v2'):
            return self._detect_v2('all2:', classes)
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

    def _detect_here(self, classes):
        flat = self._call_detect('all:' + ','.join(classes))
        cur = self.posx()
        out = []
        raw = []
        for i in range(0, len(flat) - 5, 6):
            x, y, z, s, k, fill = flat[i:i + 6]
            cls = classes[int(k)]
            xyz = transform_to_base([x, y, z], self.T_g2c, cur)
            xyz[2] += self.vision_dz()
            raw.append((x, y, z, s, cls, fill, xyz))
        rims = [(j, r[6][:2], float((self.item_cfg(r[4]).get('rim') or {}).get('radius_mm', 0.0)))
                for j, r in enumerate(raw) if (self.item_cfg(r[4]).get('rim') or {}).get('height_mm')]
        for j, (x, y, z, s, cls, fill, xyz) in enumerate(raw):
            # 포갬은 같은 자리에 그릇이 둘 이상 보일 때만 (깊이 한 점이 테두리에 맞으면 단독 그릇도 높게 보임, 11-30)
            stacked = any(o != j and np.hypot(*(np.asarray(xyz[:2]) - np.asarray(oxy))) < 0.6 * max(rad, 1.0)
                          for o, oxy, rad in rims)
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
        """수저 집기 간섭 검사용 그릇·접시 테두리 [{'xy','radius','rim_top_z'}]."""
        out = []
        for d in dets or []:
            rim = (self.item_cfg(d['cls']).get('rim') or {})
            if 'height_mm' not in rim:
                continue
            support = self.support_z(d['xyz'][:2])
            if d.get('stacked', True) and 'inner_depth_mm' in rim and np.isfinite(d['xyz'][2]):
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
        plan, why = ug.plan_grasp(det['line'], item, self.layout, guard, self.dish_rims(dets),
                                  grip_from_head=shape.get('grip_from_head_mm'),
                                  grip_yaw_for_handle=grip_yaw_for_handle, tip_below_tcp=tip_below, others=others)
        if plan is None:
            raise TaskFailed(f'수저를 안전하게 잡을 곳이 없어요 ({why})')
        return plan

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
        self.movel(grasp, self.speed('speed_final_approach_mms'))
        try:
            self.grip(True)
        except (SafetyAbort, TaskCancelled):
            self.holding, self.held_utensil = item, plan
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
        prof = hu.profile(tool, hu.head_dir_in_tool(self.held_utensil['handle_in_tool']))
        return {'profile': prof, 'side': hu.visible_side(prof), 'n_points': len(pts)}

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
        ref = self.held_refs().get(f"{item}:{m['side']}")
        if not ref:
            self.get_logger().info(f"쥔 수저 기준 없음 ({item}:{m['side']}) → 계획 높이로 놓음")
            return m
        fit = hu.compare(m['profile'], {float(k): float(v) for k, v in ref['profile'].items()})
        ok, note = hu.apply(plan, fit, float(ref['bottom_above_tip']))
        m.update(fit=fit, applied=ok, note=note)
        self.get_logger().info(f"쥔 수저 재기 {item}:{m['side']}: {'반영 ' if ok else '안 씀 '}{note}")
        return m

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
        """집은 수저를 수평으로 돌려(손잡이 −y, 머리 +y) 놓는다. 선반 수저 구역이면 머리 끝을 구역 변에 맞춘다."""
        held = self.held_utensil
        shape = (self.layout.get('storage', {}) or {}).get('utensil_shape') or {}
        edge = shape.get('head_edge_y_mm') if self.on_shelf(xy) else None
        plan = ug.plan_place(held, xy, self.support_z, self.layout,
                             tip_below_tcp=float(self.layout.get('tip_below_tcp_mm', 72.0)),
                             head_edge_y=edge, place_tip_z=float(self.item_cfg(item).get('place_z', 2.0)))
        c = self.item_cfg(item)
        tgt = [*plan['tcp'], *plan['euler']]
        pre = [plan['tcp'][0], plan['tcp'][1], plan['tcp'][2] + float(c.get('pre_lift', 120.0)), *plan['euler']]
        self.get_logger().info(f"수저 놓기 {item}: 수평 보정 {plan['level_angle']:.0f}°, 손끝 z {plan['tip'][2]:.1f}")
        v = self.speed('speed_free_mms')
        with self.utensil_place_clearance():
            self.move_approach(pre, tgt, v)
            self.movel(tgt, self.speed('speed_final_approach_mms'))
            self.grip(False)
            self.movel(pre, v)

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
        self.movej(self.wp[view])
        self.at_observe = False
        self.view_name = view                     # 자세별 xy 보정식 (detect_xy_affine) 이름
        time.sleep(float(self.g('settle_sec')))
        if self.use_fake_detections():
            return self._fake_detections(classes, source='dry_shelf_detections')
        utensils = [c for c in classes if c in ug_classes()]
        if utensils and len(utensils) == len(classes) and self.flag('utensil_3d'):
            return self.in_workspace(self.detect_utensil_lines(utensils))
        return self._detect_v2('shelf2:', classes)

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
