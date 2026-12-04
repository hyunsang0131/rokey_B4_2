"""special_task_manager: 현상 님 task_manager 를 그대로 띄우되 호연 특수 동작 3종을 작업 목록에 더한다.

현상 님 파일은 바꾸지 않는다. skills.TASKS (task_manager 가 쓰는 같은 dict) 에 작업을 추가한 뒤
TaskManager 를 상속한 노드를 띄운다. 로봇을 움직이는 곳은 여전히 이 노드 한 곳이다 (팀 규칙).

추가되는 작업 (/assist/request TaskRequest.task)
  pour_water    : 돌멩이 따르기 — 컵 안쪽 depth 로 수위, 상한, 물통 원위치, 컵을 손 옆으로   (현상 님 pour_water 대체)
  bring_tissue  : 튀어나온 휴지를 넓게 벌려 집어 손 옆 식탁에
  wipe_mirror   : 사람 손 닦는 경로를 녹화 → 5 초 지연 뒤 매직블록으로 식탁 위 3 mm 에서 따라 하기
  (override_wipe_table:=true 면 손등 흔들기 제스처가 보내는 wipe_table 도 wipe_mirror 로)

추가 구독
  /rs/hand_table   HandTable  손목 RealSense 손 3D (베이스 mm) — 경로 녹화 + 안전
  /user/hand_table HandTable  웹캠 손·팔 (베이스 mm) — 안전 (상시)
  depth_topic / info_topic    컵 안쪽 depth (실물, level_source=depth)
"""
import os
import threading
import time

import numpy as np
import rclpy
from assist_arm.execution.robot_io import TaskFailed
import yaml
from ament_index_python.packages import get_package_share_directory
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor

from assist_arm.execution import skills as team_skills
from assist_special.path_mirror import HandTrack, three_tip_center
from assist_special import scan_views, special_skills as _ss
from assist_special.special_skills import SPECIAL_TASKS

_ss.detect = scan_views.wrap_detect(_ss.detect)      # 특수 선반 물건은 그 자세에서 먼저 찾기 (scan_views)
_ss.mv = scan_views.wrap_mv(_ss.mv)                   # 노란 선반 위 높이 +30 을 도착 확인까지 같이
_ss.top_pick = scan_views.wrap_top_pick(_ss.top_pick)   # 물 따르기 컵: 위가 아니라 옆에서 절반 높이 잡기 (12-01)
_ss.soft_place = scan_views.wrap_soft_place(_ss.soft_place)   # 든 컵은 세운 채로 옆 놓기
_G_side_orig = _ss.G.side_grasp_poses


def _side_grasp_radial(xy, c, table_z, tip_off, approach_dir=None):
    """노란 선반 위 물통·컵: 로봇 쪽에서 곧장(반경 방향) 다가가 옆으로 잡기 (12-01: 옆에서 비스듬히는 팔이 안 닿음)"""
    if approach_dir is None and xy[0] < -150.0:
        v = np.asarray(xy[:2], float)
        approach_dir = v / (np.linalg.norm(v) + 1e-9)
    return _G_side_orig(xy, c, table_z, tip_off, approach_dir=approach_dir)


_ss.G.side_grasp_poses = _side_grasp_radial
from assist_special.world_recorder import WorldRecorder, install_executor_hooks  # noqa: E402
install_executor_hooks()                              # 실행기 집기·놓기마다 그 식기 인스턴스 좌표를 world DB 에

_ORIGINAL = dict(team_skills.TASKS)

from assist_arm.execution import robot_io as _rio  # noqa: E402
_merge_views_orig = _rio.merge_views
_BOWLS = {'bowl', 'rice_bowl', 'soup_bowl'}


def _merge_views_warn(dets, radius=35.0):
    """12-02: 식탁 인식 자세 두 곳에서 같은 그릇 좌표가 20 mm 넘게 다르면 경고 (18:22 실물: 한 자세 값이 27 mm 틀림)"""
    try:
        log = rclpy.logging.get_logger('task_manager')
        for i, a in enumerate(dets):
            for b in dets[i + 1:]:
                same = a['cls'] == b['cls'] or (a['cls'] in _BOWLS and b['cls'] in _BOWLS)
                if not same or a.get('view') == b.get('view'):
                    continue
                d = float(np.hypot(*(np.asarray(a['xyz'][:2], float) - np.asarray(b['xyz'][:2], float))))
                if 20.0 < d <= max(float(radius), 60.0):
                    log.warn(f"[인식] {a['cls']}: 자세마다 좌표 {d:.0f} mm 다름 ({a.get('view')} "
                             f"{np.round(a['xyz'][:2], 0).tolist()} / {b.get('view')} {np.round(b['xyz'][:2], 0).tolist()}) "
                             '→ 집기 직전 바로 위에서 다시 봄')
    except Exception:  # noqa: BLE001
        pass
    return _merge_views_orig(dets, radius)


_rio.merge_views = _merge_views_warn


def _no_guard(fn, abs_z=False):
    """특수 동작은 자기 자세(옆 잡기·amovel 구간)를 직접 쓰므로 yaw_guard 를 끈 채로 실행.
    abs_z: 높이를 비전 측정 z(절대)로 정하는 작업(휴지) → 노란 선반 +30 보정을 끔"""
    def run(tm, args):
        tm._no_yaw_guard = True
        tm._no_shelf_dz = abs_z
        try:
            return fn(tm, args)
        finally:
            tm._no_yaw_guard = False
            tm._no_shelf_dz = False
    run.__name__ = getattr(fn, '__name__', 'special')
    return run


from assist_special.yellow_pour import wrap_pour  # noqa: E402
SPECIAL_TASKS['pour_water'] = wrap_pour(SPECIAL_TASKS['pour_water'])   # 12-01: 노란 선반에서 컵 옮기고 물통 옆 잡아 바로 따르기
_WRAPPED = {k: _no_guard(v, abs_z=(k == 'bring_tissue')) for k, v in SPECIAL_TASKS.items()}


def install_tasks(override_pour=True, override_wipe_table=False):
    """TaskManager 를 만들기 전에 불러야 enable_<task> 파라미터가 생긴다."""
    t = team_skills.TASKS
    t['bring_tissue'] = _WRAPPED['bring_tissue']
    t['wipe_mirror'] = _WRAPPED['wipe_mirror']
    t['pour_water'] = _WRAPPED['pour_water'] if override_pour else _ORIGINAL['pour_water']
    t['wipe_table'] = _WRAPPED['wipe_mirror'] if override_wipe_table else _ORIGINAL['wipe_table']
    t['scan_all'] = scan_views.scan_all                 # 다자세 스캔 → world DB, 특수 선반 배치 확인
    from assist_special.move_look import make_move_dish
    t['move_dish'] = make_move_dish(_ORIGINAL['move_dish'])   # 12-02 형님: point1·point2 바로 위에서 보고 옮기기
    t['clear_all'] = _final_clear(_ORIGINAL['clear_all'])   # V 전체 정리 = 마지막 마무리 (12-01 형님)
    t['resume'] = resume_after_stop                     # 12-04: 정지 해제 → 홈 거쳐 손 관찰 자세로 대기 (임시 자리 놓기 없음)
    if _env_flag('SPECIAL_SEAT_CONFIRM_ONLY', True):    # 12-01: 세팅 RL 결과 전 → 세 손가락은 자리 확인만 (안 움직임)
        t['seat_setting'] = seat_confirm_only
        team_skills.NO_HOME.add('seat_setting')         # 확인만 하므로 끝나도 그 자리(손 관찰 자세) 유지
    return t


def resume_after_stop(tm, args):
    """12-04 사용자 요청: 비상 정지 해제("자비스" → "네?" → "계속해줘", 또는 resume.sh) 뒤 복귀.
    팀 resume 은 들고 있는 물건을 임시 자리에 내려놓지만(recover_holding), 시연에서는 매직블록을 다 쓰고 내려놓은 뒤
    정지하므로 그 동작은 뺀다. 끝나면 run 루프의 go_rest() 가 홈 → 손 관찰 자세로 (식탁 다시 보기 없이) → OBSERVING 대기"""
    if not getattr(tm, '_resume_from_stop', False):
        return _ORIGINAL['resume'](tm, args)       # RL 작업 뒤 conductor resume 등은 예전 그대로 (식탁 다시 보기 포함)
    tm._resume_from_stop = False
    if getattr(tm, 'holding', None):
        tm.get_logger().warn(f'정지 해제 복귀: {tm.holding} 를 든 채로 관찰 자세로 감 (임시 자리 놓기 안 함)')
    tm._resume_light = True


def _final_clear(fn):
    """V 전체 정리(현상 님 clear_all, 나중에 RL 정책)를 '마무리'로: 끝나면 홈으로 가서 오늘 작업 종료 상태.
    그 뒤로는 손동작 요청을 받지 않음 (다시 하려면 실행을 새로 켬)"""
    def run(tm, args):
        r = fn(tm, args)
        tm._session_done = True
        tm.say('정리 끝났어요. 오늘은 여기까지 할게요')
        tm.get_logger().info('V 전체 정리 완료 → 마무리 (이후 요청은 받지 않음, 다시 하려면 run_real.sh 새로 실행)')
        return r
    run.__name__ = 'clear_all'
    return run


def seat_confirm_only(tm, args):
    """세 손가락 자리 콕 → 자리 수·좌표 확인만 (로봇 안 움직임). 자리는 world DB seats 에 저장.
    세팅(RL)이 준비되면 SPECIAL_SEAT_CONFIRM_ONLY=false 로 원래 seat_setting.
    예외 — 음성 번호 상차림(seats 없이 people_count/target_seats, voice 브랜치 e1d1162a)은 원래 seat_setting 으로 보낸다.
    좌표는 table_layout.yaml numbered_seating, 실물은 calibrated: true 일 때만 움직인다(아니면 실행기가 거부).
    seat_setting 은 NO_HOME(확인 모드)이라 끝나면 여기서 쉬는 자세로 돌아간다."""
    if not args.get('seats') and (args.get('people_count') is not None or args.get('target_seats')):
        _ORIGINAL['seat_setting'](tm, args)
        tm.go_rest()
        return
    seats = [list(map(float, s[:2])) for s in (args.get('seats') or [])]
    tm.get_logger().info(f'세 손가락 자리 확인: {len(seats)}개 ' + ', '.join(f'({x:.0f}, {y:.0f})' for x, y in seats))
    if getattr(tm, 'world', None) is not None and seats:
        try:
            tm.world.set_seats(seats, saved_at='gesture')
        except Exception as e:  # noqa: BLE001
            tm.get_logger().warn(f'world DB 자리 저장 실패: {e}')
    tm.say(f'자리 {len(seats)}개 확인했어요' if seats else '자리를 못 받았어요')


def _env_flag(name, default):
    v = os.environ.get(name)
    return default if v is None else v.lower() in ('1', 'true', 'yes')


class DepthGrabber:
    """컵 수위용 depth 한 장 (mm) + 카메라 내부값"""

    def __init__(self, node, depth_topic, info_topic, cbg):
        from cv_bridge import CvBridge
        from sensor_msgs.msg import CameraInfo, Image
        self.bridge, self.lock = CvBridge(), threading.Lock()
        self.depth = self.intr = None
        self.t = 0.0
        node.create_subscription(Image, depth_topic, self._on_depth, 5, callback_group=cbg)
        node.create_subscription(CameraInfo, info_topic, self._on_info, 5, callback_group=cbg)

    def _on_info(self, m):
        self.intr = {'fx': m.k[0], 'fy': m.k[4], 'ppx': m.k[2], 'ppy': m.k[5]}

    def _on_depth(self, m):
        d = self.bridge.imgmsg_to_cv2(m, desired_encoding='passthrough')
        with self.lock:
            self.depth, self.t = np.asarray(d), time.monotonic()

    def __call__(self, max_age=0.5, wait=1.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:      # 멈춘 뒤 새로 온 프레임
            with self.lock:
                if self.depth is not None and self.intr is not None and self.t >= t0 - 0.05:
                    return self.depth.copy(), dict(self.intr)
            time.sleep(0.03)
        with self.lock:
            if self.depth is not None and self.intr is not None and time.monotonic() - self.t < max_age:
                return self.depth.copy(), dict(self.intr)
        return None


def build_node():
    from assist_arm.execution.task_manager import TaskManager
    from assist_arm_msgs.msg import HandTable

    class SpecialTaskManager(TaskManager):
        def __init__(self):
            super().__init__()
            p = self.declare_parameter
            p('special_config', '')
            p('depth_topic', '/camera/aligned_depth_to_color/image_raw')
            p('info_topic', '/camera/color/camera_info')
            p('world_db', '')                   # 비우면 assist_world 기본 (~/data/assist_arm/world_state.db)
            path = self.g('special_config') or os.path.join(
                get_package_share_directory('assist_special'), 'config', 'special_skills.yaml')
            with open(os.path.expanduser(path), encoding='utf-8') as f:
                self.sp = yaml.safe_load(f) or {}
            self.hands = HandTrack(keep_sec=30.0)
            self.req_t = None
            self.world = None
            if self.sp.get('common', {}).get('use_world_db', True):
                try:
                    from assist_world.world_store import WorldStore
                    self.world = WorldStore(self.g('world_db')) if self.g('world_db') else WorldStore()
                except Exception as e:          # noqa: BLE001  (assist_world 없으면 jsonl 만)
                    self.get_logger().warn(f'world DB 없음 → jsonl 만 기록 ({e})')
            hv = (self.sp.get('scan', {}) or {}).get('hand_view_j')
            if hv:                                   # 손 관찰 자세 바꾸기 (현상 님 waypoints 파일은 그대로, 메모리에서만)
                self.get_logger().info(f"손 관찰 자세: {self.wp.get('table_view_j')} → {hv} (special_skills.yaml scan.hand_view_j)")
                self.wp['table_view_j'] = [float(v) for v in hv]
            self.world_rec = WorldRecorder(self)
            self._in_exec = False
            self._cur_task = ''
            p('scan_on_start', True)            # 켜지면 한 번 스스로 둘러보기(scan_all) → 좌표를 world DB 에 → 관찰 자세 대기
            if self.g('scan_on_start'):
                self._start_scan_timer = self.create_timer(3.0, self._request_start_scan)
            elif os.environ.get('SPECIAL_REUSE_SCAN', '0') == '1':
                scan_views.load_scan(self)               # 12-01 형님: 스캔 안 하고 지난 결과로 동작만 반복 시험
            cbg = ReentrantCallbackGroup()
            track = self.sp.get('wipe', {}).get('track_point', 'three_tips')
            self.create_subscription(HandTable, '/rs/hand_table', lambda m: self._on_hand(m, 'rs', track), 10,
                                     callback_group=cbg)
            self.create_subscription(HandTable, '/user/hand_table', lambda m: self._on_hand(m, 'webcam', track),
                                     10, callback_group=cbg)
            from std_msgs.msg import String
            from visualization_msgs.msg import Marker
            self.wipe_area_pub = self.create_publisher(String, '/assist/wipe_area', 10)
            self.wipe_marker_pub = self.create_publisher(Marker, '/assist/wipe_area_marker', 10)
            self.cup_sensor = None
            if not self.g('dry_run') and self.sp.get('pour', {}).get('level_source', 'auto') != 'fake':
                try:
                    self.cup_sensor = DepthGrabber(self, self.g('depth_topic'), self.g('info_topic'), cbg)
                except Exception as e:          # noqa: BLE001
                    self.get_logger().error(f'depth 구독 실패 → 물 따르기 수위 측정 불가: {e}')
            t = team_skills.TASKS
            self.get_logger().info('특수 동작: ' + ', '.join(sorted(SPECIAL_TASKS)) +
                                   f" (pour_water 대체={t['pour_water'] is _WRAPPED['pour_water']}, "
                                   f"wipe_table→mirror={t['wipe_table'] is _WRAPPED['wipe_mirror']})")

        def _on_hand(self, m, source, track):
            t = time.monotonic()
            if not m.valid:
                self.hands.add(t, None, None, source)
                return
            raw = [[p.x, p.y, p.z] for p in m.points]
            if track == 'three_tips':                  # 검지·중지·약지 끝 중심 (없으면 손바닥)
                c = three_tip_center(raw)
                ref = c.tolist() if c is not None else [m.palm.x, m.palm.y, m.palm.z]
            else:
                q = m.palm if track == 'palm' else m.fingertip
                ref = [q.x, q.y, q.z]
            pts = raw + [[m.palm.x, m.palm.y, m.palm.z], [m.fingertip.x, m.fingertip.y, m.fingertip.z]]
            self.hands.add(t, ref, pts, source)
            if m.palm is not None and np.isfinite([m.palm.x, m.palm.y]).all():
                self._last_palm = (t, [float(m.palm.x), float(m.palm.y), float(m.palm.z)])

        def near_hand_spot(self, offset_mm):
            """12-02 형님: 휴지·컵을 손동작 한 자리 옆에. 작업 중에는 손 감시가 꺼져 '최근 손 위치 없음 → 사용자 앞(650, 0)'
            으로 멀리 놓았음 → 요청 받을 때 본 손 위치를 기억했다가 그 옆(로봇 쪽으로 offset)에 놓음"""
            if self.palm is not None and time.monotonic() - self.palm[0] <= 2.0:
                return super().near_hand_spot(offset_mm)
            rh = getattr(self, '_req_palm', None)
            if rh is None:
                return super().near_hand_spot(offset_mm)
            h = np.asarray(rh[:2], float)
            d = -h / (np.linalg.norm(h) + 1e-6)
            spot = h + d * float(offset_mm)
            lo, hi = np.array(self.wp['workspace']['min'][:2]), np.array(self.wp['workspace']['max'][:2])
            spot = np.clip(spot, lo, hi)
            self.get_logger().info(f'[손 옆] 요청할 때 본 손 {np.round(h, 0).tolist()} 옆 {offset_mm:.0f} mm → {np.round(spot, 0).tolist()}')
            return list(spot)

        def show_wipe_area(self, path, mode):
            """닦을 영역 표시: /assist/wipe_area (JSON, mm) + /assist/wipe_area_marker (RViz, m, base_link)"""
            import json
            from geometry_msgs.msg import Point
            from std_msgs.msg import String
            from visualization_msgs.msg import Marker
            xy = np.asarray(path['xy'], float)
            corners = path.get('corners')
            self.wipe_area_pub.publish(String(data=json.dumps(
                {'mode': mode, 'center': path.get('center'), 'size_mm': path.get('size_mm'),
                 'angle_deg': path.get('angle_deg'), 'corners': corners, 'path': xy.round(1).tolist()},
                ensure_ascii=False)))
            z = (float(self.table_z) + 2.0) / 1000.0
            outline = corners if corners else xy.tolist()
            mk = Marker()
            mk.header.frame_id, mk.header.stamp = 'base_link', self.get_clock().now().to_msg()
            mk.ns, mk.id, mk.type, mk.action = 'wipe_area', 0, Marker.LINE_STRIP, Marker.ADD
            mk.scale.x = 0.004
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = 0.1, 0.8, 1.0, 1.0
            mk.points = [Point(x=p[0] / 1000.0, y=p[1] / 1000.0, z=z) for p in list(outline) + [outline[0]]]
            self.wipe_marker_pub.publish(mk)

        # ---------------------------------------------------- 6축 감김 방지 (임시, yaw_guard.py 설명)
        def _yaw_guard_on(self):
            if getattr(self, '_no_yaw_guard', False) or getattr(self, '_in_guard', False):
                return False
            return bool(self.sp.get('common', {}).get('yaw_guard', True))

        def _guard(self, pose):
            from assist_special import yaw_guard
            try:
                cur = self.posx()
            except Exception:  # noqa: BLE001
                cur = None
            new, self._yaw_flip = yaw_guard.choose(pose, cur, bool(self.holding), getattr(self, '_yaw_flip', False))
            if not np.allclose(new, np.asarray(pose, float)):
                self.get_logger().info(f'yaw_guard: 그리퍼 180° 돌려 잡기/놓기 (yaw {yaw_guard.tool_yaw(pose):.0f}° → '
                                       f'{yaw_guard.tool_yaw(new):.0f}°)')
            return new

        def home(self):
            """12-01 형님: 어떤 자세에서 시작·복귀하든 ① 제자리에서 z 를 끝까지 올리고 ② 그 1축 그대로 팔을 높이 접고
            ③ 1축만 돌려 홈 쪽으로 → ④ 홈. (노란 선반 자세에서 바로 홈 관절 이동하다 선반에 부딪힘)"""
            if self.dr is None or self.g('dry_run'):
                return super().home()
            c = scan_views.cfg(self)
            home = [float(v) for v in self.wp['home_j']]
            try:
                qj = [float(v) for v in self.dr.get_current_posj()]
                cur = list(self.posx())
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn(f'홈: 현재 자세 못 읽음 → 바로 홈 ({e})')
                return super().home()
            if max(abs(a - b) for a, b in zip(qj, home)) < 3.0:
                return super().home()
            safe_z = float(c.get('safe_home_z_mm', 450.0))
            if cur[2] < safe_z - 5.0:
                # 식탁 앞쪽 멀리(x 600 대)는 450 까지 못 올라감 → 닿는 가장 높은 곳까지 (IK 로 먼저 확인)
                for z in (safe_z, 400.0, 350.0, 300.0):
                    if z <= cur[2] + 5.0:
                        break
                    up = [cur[0], cur[1], z, *cur[3:6]]
                    if scan_views.ik_ok(self, up) is False:
                        continue
                    self._act(f'홈 가기 전 제자리에서 위로 z {cur[2]:.0f} → {z:.0f}')
                    try:
                        super().movel(up, float(c.get('safe_home_lift_vel', 80.0)))
                        break
                    except Exception as e:  # noqa: BLE001
                        self.get_logger().warn(f'제자리 위로 {z:.0f} 못 감 ({e})')
            if abs(qj[0] - home[0]) > float(c.get('safe_home_j1_deg', 30.0)):
                hi = [float(v) for v in ((c.get('cross_high_j', {}) or {}).get('table') or [0, 10.5, 45.5, 0, 124, 0])]
                qj = [float(v) for v in self.dr.get_current_posj()]
                fold = [qj[0], hi[1], hi[2], 0.0, hi[4], qj[5]]
                self._act('그 방향 그대로 팔을 높이 접기')
                self.movej(fold, float(c.get('safe_home_j_vel', 30.0)))
                self._act(f'1축만 돌려 홈 쪽으로 ({qj[0]:.0f}° → {home[0]:.0f}°)')
                self.movej([home[0], hi[1], hi[2], 0.0, hi[4], qj[5]], float(c.get('safe_home_j_vel', 30.0)))
            return super().home()

        def observe_table(self):
            """12-04: 다른 실행기(RL 치우기)가 로봇을 옮기면 at_observe=True 가 그대로 남아, 닦기(wipe)가 손 관찰
            자세(hand_view_j)로 안 가고 그 자리(홈)에서 MediaPipe 로 손을 봄 → 실제 관절이 table_view_j 와 다르면
            홈을 거쳐(go_rest 와 같은 길) 다시 손 관찰 자세로 간다."""
            if self.at_observe and self.dr is not None and not self.g('dry_run'):
                try:
                    qj = [float(v) for v in self.dr.get_current_posj()]
                    off = max(abs(a - float(b)) for a, b in zip(qj, self.wp['table_view_j']))
                except Exception as e:  # noqa: BLE001
                    off = None
                    self.get_logger().warn(f'관찰 자세 확인: 현재 관절 못 읽음 → 다시 감 ({e})')
                if off is None or off > 2.0:
                    if off is not None:
                        self.get_logger().info(f'관찰 자세 아님 (관절 차 {off:.1f}°, 다른 실행기가 옮김) → 홈 거쳐 손 관찰 자세로')
                    self.at_observe = False
                    self.home()
            return super().observe_table()

        def _pub_observing(self):
            """12-01: 닦기 시작 전 손 비키기 기다릴 때는(로봇 정지) RealSense 손 감시를 켬 (/assist/observing)
            — 안 켜면 /rs/hand_table 이 안 나와 '손 감시 토픽 없음' 으로 닦기를 못 함"""
            if getattr(self, '_watch_hands', False) and not self.stop_flag:
                from std_msgs.msg import Bool
                self.observing_pub.publish(Bool(data=True))
                return
            return super()._pub_observing()

        def check_tip_height(self, xyz):
            """현상 님 하한(닫힌 손끝이 면 위 2 mm)은 손가락을 벌리면 손끝이 올라가는 걸 모름 →
            매직블록을 든 동안은 잡을 때 잰 '블록 밑면 ↔ TCP' 거리로: 블록 밑면이 면 위 1 mm 아래로는 안 감"""
            off = getattr(self, '_block_tcp_offset', None)
            if getattr(self, 'holding', None) == 'magic_block' and off is not None:
                surf = float(self.table_z) + scan_views.shelf_dz(self, xyz[:2])
                home = getattr(self, '_block_home_xy', None)
                if home is not None and np.linalg.norm(np.asarray(xyz[:2], float) - home) < 80.0:
                    surf = float(self._block_surface)    # 블록 집은 자리: 깊이로 잰 실제 선반 면
                if not float(xyz[2]) >= surf + off + 1.0:
                    from assist_arm.execution.robot_io import TaskFailed
                    raise TaskFailed(f'블록 밑면이 면에 닿음: TCP z={xyz[2]:.1f}, 최소 {surf + off + 1.0:.1f}')
                return
            return super().check_tip_height(xyz)

        def call(self, cli, req, timeout=5.0, *a, **kw):
            """12-02 형님: 얼룩 찾기 아예 안 함 → /spill/scan 은 부르지 않음 (서비스 기다림 10 초도 없앰)"""
            if cli is getattr(self, 'spill_scan_cli', None):
                from assist_arm.execution.robot_io import TaskFailed
                raise TaskFailed('얼룩 찾기 꺼짐')
            return super().call(cli, req, timeout, *a, **kw)

        def _act(self, msg):
            """터미널에 보이는 동작 한 줄 (12-01 형님: 중간중간 무엇을 했는지·찾았는지 보이게)"""
            self.get_logger().info(f'[동작] {msg}')

        def grip(self, close, width=None):
            """12-01 형님: 휴지 가져올 때만 활짝. 그 밖에는 언제나 좁게 열고 잡고 놓는다
            (활짝 열기 요청 → 좁게, 놓을 때도 든 물건 폭 + 여유만큼만)"""
            if not close and getattr(self, '_cur_task', '') != 'bring_tissue':
                g = (scan_views.cfg(self).get('gripper', {}) or {})
                narrow = int(g.get('narrow_open_width', 300))
                if width is None:
                    width = int((g.get('release_width', {}) or {}).get(getattr(self, 'holding', None) or '', narrow))
                elif int(width) >= int(g.get('wide_threshold', 950)):
                    width = narrow
            self._act('그리퍼 닫기 (잡기)' if close else f'그리퍼 열기' + (f' (폭 {int(width) / 10:.0f} mm)' if width is not None else ''))
            return super().grip(close, width)

        def movel(self, pos, vel, ref=None, mod=None, t=None):
            if ref is None and mod is None:
                self._act(f'직선 이동 → xyz {np.round(np.asarray(pos, float)[:3], 0).tolist()} ({float(vel if np.isscalar(vel) else vel[0]):.0f} mm/s)')
            if ref is None and mod is None and self._yaw_guard_on():
                pos = self._guard(pos)
            if ref is None and mod is None and getattr(self, '_at_scan_view', False):
                self._at_scan_view = False
                ready = (scan_views.cfg(self).get('special_shelf', {}) or {}).get('ready_j')
                if ready and scan_views.shelf_dz(self, pos):   # 인식 자세(손목 꺾임)에서 바로 직선 이동하면 안 닿음
                    self.get_logger().info('노란 선반: 인식 자세 → 준비 자세(관절 이동) 뒤 직선 이동')
                    self.movej([float(v) for v in ready])
            if ref is None and mod is None and not getattr(self, '_in_guard', False) \
                    and not getattr(self, '_skip_dz', False):
                dz = scan_views.shelf_dz(self, pos)        # 특수 선반 위면 선반 높이만큼 올림
                if dz:
                    pos = list(pos)
                    pos[2] = float(pos[2]) + dz
            if ref is None and mod is None:              # 로봇 몸 바로 옆(반경 min_radius_mm 안) 은 지나가지 않게 바깥으로 밀어냄
                rmin = float(scan_views.cfg(self).get('min_radius_mm', 300.0))
                r = float(np.hypot(pos[0], pos[1]))
                if 1e-6 < r < rmin:
                    pos = list(pos)
                    pos[0], pos[1] = pos[0] * rmin / r, pos[1] * rmin / r
                    self.get_logger().warn(f'목표가 로봇 몸에 너무 가까움 (반경 {r:.0f} mm) → {rmin:.0f} mm 로 밀어냄')
            if ref is None and mod is None and not getattr(self, '_in_via', False):
                try:
                    vias = scan_views.via_points(self.posx(), list(pos), scan_views.cfg(self))
                except Exception:  # noqa: BLE001
                    vias = []
                try:
                    cx = float(self.posx()[0])
                except Exception:  # noqa: BLE001
                    cx = 0.0
                if not vias and ((cx < -150.0 and pos[0] > 0.0) or (cx > 0.0 and pos[0] < -150.0)):
                    vias = True                          # 12-02: 노란 선반 ↔ 식탁은 방향 차이가 작아도 늘 높은 관절 자세로 (로봇 몸 옆 낮게 끌고 가지 않게)
                if vias:
                    self._cross_by_joints(pos, vel)
            self._still(False)
            try:
                return super().movel(pos, vel, ref, mod, t)
            except TaskFailed as e:
                if ref is not None or mod is not None or '미도달' not in str(e) or getattr(self, '_no_auto_fix', False):
                    raise
                return self._auto_fix_move(list(pos), vel, e)
            finally:
                self._still(True)

        def _auto_fix_move(self, pos, vel, err):
            """12-02 형님: 직선 이동이 '미도달' 이면 그냥 멈추지 말고 스스로 다른 길을 찾음
            ① 같은 목표를 관절 이동으로 (직선 경로만 막힌 경우)  ② 위로 가는 이동이면 닿는 높이까지만
            ③ 지나가는 높이(TCP 180 이상)면 로봇 쪽으로 4 cm 씩 당겨 봄. 다 안 되면 원래 에러"""
            cur = [float(v) for v in self.posx()]
            self._act(f'[자동 보정] 직선 이동 안 됨 → 다른 길 찾기 (목표 {np.round(pos[:3], 0).tolist()})')
            cands = [('같은 목표, 관절 이동', pos)]
            if pos[2] > cur[2] + 30.0:
                for z in np.arange(pos[2] - 40.0, cur[2] + 29.0, -40.0):
                    cands.append((f'높이 {z:.0f} 까지만', [pos[0], pos[1], float(z), *pos[3:6]]))
            if pos[2] >= 180.0:
                r = float(np.hypot(pos[0], pos[1]))
                for k in (1, 2):
                    rr = r - 40.0 * k
                    if rr > 300.0:
                        cands.append((f'로봇 쪽 {40 * k} mm', [pos[0] * rr / r, pos[1] * rr / r, *pos[2:6]]))
            for name, p in cands:
                q, sol = scan_views.ik_joint(self, p)
                if q is None:
                    continue
                try:
                    self._act(f'[자동 보정] {name} → 관절 이동 (해 공간 {sol})')
                    self.movej(q)
                    got = np.asarray(self.posx()[:3], float)
                    if np.linalg.norm(got - np.asarray(p[:3], float)) < 5.0:
                        self.get_logger().info(f'[자동 보정] 성공: {name} {np.round(got, 0).tolist()}')
                        return None
                except TaskFailed as e2:  # noqa: PERF203
                    self.get_logger().warn(f'[자동 보정] {name} 실패: {e2}')
            raise err

        def _cross_by_joints(self, pos, vel):
            """몸통을 크게 도는 이동 (노란 선반 ↔ 식탁·옆 선반): 직선 경유점 대신
            ① 제자리 위로 들기 → ② 관절 이동으로 노란 선반 준비 자세 ↔ 홈 (1축 마이너스 쪽, −y 로 돎) → ③ 목적지 직선.
            12-01 실물: 숙여 잡은 컵을 직선 경유점으로 옮기다 '미도달 176 mm' 로 거부됨 → 관절 이동은 거부될 일이 거의 없음"""
            c = scan_views.cfg(self)
            cur = list(self.posx())
            hi = c.get('cross_high_j', {}) or {}
            ready = hi.get('yellow') or (c.get('special_shelf', {}) or {}).get('ready_j')
            mid = hi.get('mid')
            home = hi.get('table') or self.wp.get('home_j', [0, 0, 90, 0, 90, 0])
            yellow_x = float(c.get('cross_yellow_x', -150.0))
            lift = max(float(cur[2]), float(c.get('cross_lift_z_mm', 300.0)))
            if getattr(self, 'holding', None) in ('cup', 'bottle', 'cup_full') and self.dr is not None:
                return self._carry_upright(cur, pos, vel, c)
            self._in_via = True
            try:
                if cur[2] < lift - 1.0:
                    try:
                        super().movel([cur[0], cur[1], lift, *cur[3:6]], vel)
                    except Exception as e:  # noqa: BLE001  (멀리서 숙인 자세는 위로 못 갈 수 있음 → 관절 이동으로 바로)
                        self.get_logger().warn(f'제자리 들기 실패 → 관절 이동으로 바로: {e}')
                seq = []
                if cur[0] < yellow_x and ready:
                    seq = [ready] + ([mid] if mid else []) + [home]
                elif ready and pos[0] < yellow_x:
                    seq = [home] + ([mid] if mid else []) + [ready]
                else:
                    seq = [home]
                self.get_logger().info(f'몸통 가로지름 → 위로 {lift:.0f} → 관절 이동 {len(seq)}번 (−y 쪽) → 목적지')
                for q in seq:
                    self.movej([float(v) for v in q])
            finally:
                self._in_via = False

        def _carry_upright(self, cur, pos, vel, c):
            """물이 든 컵·물통을 든 채 몸통을 크게 돌 때: ① 같은 자세로 곧장 위로 → ② 1축만 돌리기 (다른 관절 그대로라
            물건이 기울지 않음, −y 쪽으로) → 이어서 목적지 직선. 12-01 형님: 기울이며 옮기면 쏟음"""
            import math
            self._in_via = True
            try:
                hi0 = c.get('cross_high_j', {}) or {}
                if getattr(self, 'holding', None) in ('cup', 'cup_full') and hi0.get('yellow') and hi0.get('mid') \
                        and hi0.get('table'):
                    # 12-02 형님: 제자리 z 470 이 안 닿아 '미도달' → 컵은 높이 올리기를 고집하지 않음.
                    #   닿는 만큼(300~)만 곧장 올린 뒤, 노란 선반 위 높은 관절 자세(TCP 450)로 옮겨 거기서 돎
                    for z in (420.0, 360.0, 300.0):
                        if z <= cur[2] + 1.0:
                            break
                        try:
                            self._act(f'컵 든 채로 제자리 위로 z {cur[2]:.0f} → {z:.0f}')
                            super().movel([cur[0], cur[1], z, *cur[3:6]], vel)
                            break
                        except Exception as e:  # noqa: BLE001
                            self.get_logger().warn(f'위로 {z:.0f} 안 닿음 ({e}) → 더 낮게')
                    seq = ([hi0['yellow'], hi0['mid'], hi0['table']] if cur[0] < -150.0
                           else [hi0['table'], hi0['mid'], hi0['yellow']])
                    self._act('세운 채로 옮기기: 높은 관절 자세 3번 (노란 선반 위 → 옆 선반 위 → 식탁 위, 철 프레임 위)')
                    for qq in seq:
                        self.movej([float(v) for v in qq], float(c.get('carry_joint_vel', 20.0)))
                    return
                lifted = cur[2] >= float(c.get('carry_min_z_mm', 460.0)) - 1.0
                for z in (float(c.get('carry_z_mm', 480.0)), 470.0, float(c.get('carry_min_z_mm', 460.0))):
                    if z <= cur[2] + 1.0:
                        lifted = True
                        break
                    up = [cur[0], cur[1], z, *cur[3:6]]
                    if scan_views.ik_ok(self, up) is not False:
                        self._act(f'든 채로 제자리 위로 z {cur[2]:.0f} → {z:.0f} (철 프레임 위)')
                        super().movel(up, vel)
                        lifted = True
                        break
                if not lifted:   # 12-01 형님: 옆 선반 양 끝 흰 철 프레임 높이 250 → 테두리로 든 컵 바닥(TCP−151)이 310 위가 되게 TCP 460 이상
                    from assist_arm.execution.robot_io import TaskFailed
                    raise TaskFailed('든 물건을 철 프레임(250) 위로 충분히 못 올려서 돌지 않음')
                q = [float(v) for v in self.dr.get_current_posj()]
                hi = c.get('cross_high_j', {}) or {}
                if getattr(self, 'holding', None) in ('cup', 'cup_full') and hi.get('yellow') and hi.get('mid') and hi.get('table'):
                    # 12-01 실물: 컵(위에서 테두리 집기)을 든 채 1축 177° 한 번에 돌리기를 컨트롤러가 거부 →
                    # 수직 하향 높은 관절 자세들(노란 선반 위 → 옆 선반 위 → 식탁 위)을 차례로. 툴이 거의 수직이라 컵이 서 있음
                    seq = ([hi['yellow'], hi['mid'], hi['table']] if cur[0] < -150.0
                           else [hi['table'], hi['mid'], hi['yellow']])
                    self.get_logger().info('세운 채로 옮기기: 위로 → 높은 관절 자세 3번 (노란 선반 ↔ 식탁, −y 쪽)')
                    for qq in seq:
                        self.movej([float(v) for v in qq], float(c.get('carry_joint_vel', 20.0)))
                    return
                a0, a1 = math.atan2(cur[1], cur[0]), math.atan2(pos[1], pos[0])
                da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
                if c.get('arc_avoid', '+y') == '+y':     # +y(사람 쪽)를 안 지나게
                    rel = (math.pi / 2 - a0) % (2 * math.pi) if da > 0 else (a0 - math.pi / 2) % (2 * math.pi)
                    if rel < abs(da):
                        da -= math.copysign(2 * math.pi, da)
                q[0] += math.degrees(da)
                self.get_logger().info(f'세운 채로 옮기기: 위로 → 1축만 {math.degrees(da):+.0f}° 회전')
                self.movej(q)
            finally:
                self._in_via = False

        def move_approach(self, pre, target, lift_vel):
            dz = scan_views.shelf_dz(self, target)
            if dz:
                pre, target = np.asarray(pre, float).copy(), np.asarray(target, float).copy()
                pre[2] += dz
                target[2] += dz
            if self._yaw_guard_on() or dz:
                if self._yaw_guard_on():
                    target = self._guard(target)
                    pre = np.asarray(pre, float).copy()
                    pre[3:] = target[3:]
                self._in_guard = True          # 안에서 부르는 movel 에 두 번 적용하지 않게
                try:
                    return super().move_approach(pre, target, lift_vel)
                finally:
                    self._in_guard = False
            return super().move_approach(pre, target, lift_vel)

        def detect_all(self, classes):
            """비전 결과로 world DB 좌표를 보정(부분 보기)하고 돌려준다"""
            dets = self._detect_all(classes)
            if dets and not self.use_fake_detections():
                self.world_rec.observed([d for d in dets if d.get('cls') != 'tissue'])   # 뽑힌 휴지는 DB 물체 아님
            return dets

        # ---------------------------------------------------- 실행기 밖에서 직접 집고 놓는 작업도 world DB 에
        def _refine_dish(self, item, xyz, z_offset=0.0):
            """12-02 (현상 님 9b47bcc robot_io.refine_target 을 그릇만 가져옴): 집기 직전 그 그릇 바로 위
            (카메라가 지지면 + camera_above_mm, 수직)로 가서 다시 인식 → 그 중심으로 잡기. 넓게 본 자세들은 같은 그릇이
            자세마다 14~40 mm 다르게 나옴. 다시 본 값에도 테두리 원 맞춤(scene_bridge)·재투영 생략이 그대로 적용됨.
            못 찾으면 잘못된 자리로 잡지 않도록 멈추고 안내 (TaskFailed)"""
            c = (self.sp.get('scan', {}) or {}).get('grasp_refine_view') or {}
            if not c.get('enable', True) or self.dr is None or self.g('dry_run') or self.use_fake_detections() \
                    or getattr(self, '_skip_refine', False):
                return xyz
            if not (self.item_cfg(item) or {}).get('rim') or getattr(self, 'holding', None):
                return xyz
            xy = np.asarray(xyz[:2], float)
            if self.on_shelf(xy) or abs(float(z_offset)) > 1e-6 or scan_views.shelf_dz(self, xy):
                return xyz                                 # 선반·더미·노란 선반은 그대로 (현상 님과 같음: 식탁만)
            euler = [float(v) for v in c.get('euler', [7.26, -180.0, -173.3])]
            from assist_arm.common.geometry import get_robot_pose_matrix
            cam = (get_robot_pose_matrix(0.0, 0.0, 0.0, *euler) @ np.asarray(self.T_g2c, float))[:3, 3]   # TCP → 카메라 (베이스 방향)
            target = np.array([xy[0], xy[1], self.support_z(xy) + float(c.get('camera_above_mm', 380.0))])
            pose = [*(target - cam).tolist(), *euler]
            self._act(f'{item} 집기 전 바로 위에서 다시 보기 (카메라 식탁 위 {float(c.get("camera_above_mm", 380.0)):.0f} mm)')
            self._no_yaw_guard = True                      # 손목을 돌리면 카메라 위치가 바뀜 → 교시 방향 그대로
            try:
                self.move_approach(pose, pose, self.speed('speed_free_mms'))
            except TaskFailed as e:
                self.say('그릇 바로 위로 갈 수 없어서 멈출게요')
                e2 = TaskFailed(f'가까이 다시 보기 자세로 못 감: {e}')
                e2.spoken = True
                raise e2
            finally:
                self._no_yaw_guard = False
            self.at_observe = False
            time.sleep(float(self.g('settle_sec')))
            self.view_name = 'refine'
            groups = self.layout.get('classes', {}) or {}
            classes = list(dict.fromkeys(list(groups.get('dishes', ['bowl', 'plate'])) + [item]))
            got = []
            for k in range(int(c.get('tries', 2))):
                got = [d for d in self._detect_here(classes)
                       if d['cls'] == item or (d['cls'] in _BOWLS and item in _BOWLS)]
                if got:
                    break
                time.sleep(1.0)
            r = float(c.get('match_radius_mm', 60.0))
            near = sorted((float(np.hypot(*(np.asarray(d['xyz'][:2], float) - xy))), i) for i, d in enumerate(got))
            near = [t for t in near if t[0] < r]
            if not near:
                self.say('그릇을 가까이에서 다시 못 찾아서 멈출게요')
                e = TaskFailed(f'가까이 다시 보기: {item} 를 {r:.0f} mm 안에서 못 찾음 (보인 것 {len(got)}개)')
                e.spoken = True
                raise e
            new = got[near[0][1]]
            self.get_logger().info(f"[인식] 가까이 다시 보기: {item} {np.round(xy, 1).tolist()} → "
                                   f"{np.round(new['xyz'][:2], 1).tolist()} ({near[0][0]:.0f} mm)")
            return np.array([float(new['xyz'][0]), float(new['xyz'][1]), float(xyz[2]) if len(xyz) > 2 else float(new['xyz'][2])])

        def pick(self, item, xyz, *a, **kw):
            xyz = self._refine_dish(item, xyz, kw.get('z_offset', a[0] if a else 0.0))
            r = super().pick(item, xyz, *a, **kw)
            if not self._in_exec:
                self.world_rec.picked(item, xyz, 'table')
            return r

        def _soft_place_dish(self, item, xy, slow=False, z_offset=0.0):
            """12-02 형님 규칙: 그릇(테두리로 잡은 식기) 내려놓기 — 마지막 15 mm 는 순응 제어로 천천히 내려가 닿으면(힘 변화)
            멈추고, 순응을 끈 뒤 좁게만 벌리고 위로 빠짐 (위에서 누르지 않음). 해당 없으면 False (→ 팀 place)"""
            sc = self.sp.get('scan', {}) or {}
            if self.dr is None or self.g('dry_run') or not sc.get('soft_place_dishes', True):
                return False
            if not (self.item_cfg(item) or {}).get('rim') or getattr(self, 'held_utensil', None) is not None:
                return False
            from assist_special import bottle_taught as BT
            tgt, pre = self.place_pose(item, xy, z_offset)
            v = self.speed('speed_near_human_mms') if slow else self.speed('speed_free_mms')
            soft_mm = float(sc.get('soft_place_mm', 15.0))
            above = list(tgt)
            above[2] = float(tgt[2]) + soft_mm
            self.move_approach(pre, above, v)
            cur = [float(q) for q in self.posx()]
            dz = scan_views.shelf_dz(self, tgt)             # move_approach 가 더한 선반 높이를 직접 이동에도
            floor = float((self.layout.get('surface_contact_tcp_z_mm') or {}).get(
                'shelf' if self.on_shelf(tgt[:2]) else 'table', 69.2)) + float(self.layout.get('min_tip_clearance_mm', 2.0)) + dz
            goal = [cur[0], cur[1], float(tgt[2]) + dz, *cur[3:6]]   # 자세는 지금 그대로 (yaw_guard 로 돌았을 수 있음)
            over = max(0.0, min(4.0, goal[2] - floor))
            self._act(f'{item} 내려놓기: 마지막 {soft_mm:.0f} mm 순응 제어로 천천히 (닿으면 멈춤)')
            try:
                BT.soft_down(self, goal, float(sc.get('soft_place_vel', 10.0)), contact_n=float(sc.get('soft_place_contact_n', 4.0)),
                             over_mm=over, stx=[3000, 3000, 500, 200, 200, 200])
            finally:
                BT.comply(self, False)
            g = (sc.get('gripper', {}) or {})
            BT.release(self, int(g.get('narrow_open_width', 300)), 150)    # 좁게만 벌림 (벌어졌는지 확인)
            self.holding = None
            self.held_rim = None
            self.held_utensil = None
            self.movel(pre, v)
            return True

        def place(self, item, xy, *a, **kw):
            slow = kw.get('slow', a[0] if a else False)
            z_off = kw.get('z_offset', a[1] if len(a) > 1 else 0.0)
            if self._soft_place_dish(item, xy, slow=slow, z_offset=z_off):
                r = None
            else:
                r = super().place(item, xy, *a, **kw)
            if not self._in_exec:
                st = (self.layout.get('storage') or {})
                names = set((st.get('stacks') or {})) | set((st.get('holders') or {})) | set((st.get('temp_slots') or {}))
                name = next((n for n in names if list(xy[:2]) == list(self._loc_xy(n) or [])[:2]), None)
                if name:
                    self.world_rec.placed(item, name, storage=True)
                else:
                    self.world_rec.placed(item, None, xy=xy)
            return r

        def _loc_xy(self, name):
            st = self.layout.get('storage') or {}
            for key in ('stacks', 'holders', 'temp_slots'):
                if name in (st.get(key) or {}):
                    return (st[key][name] or {}).get('pos')
            return None

        def pick_from_rack(self, item, *a, **kw):
            r = super().pick_from_rack(item, *a, **kw)
            if not self._in_exec:
                self.world_rec.picked(item, None, 'rack')
            return r

        def _call_detect(self, target):
            """12-02: 'all:' 응답의 fill 자리 -2 = scene_bridge 가 테두리 원 중심으로 바꾼 물체 → 순서대로 기억"""
            flat = super()._call_detect(target)
            if isinstance(target, str) and target.startswith('all:'):
                vals = list(flat)
                self._rim_fitted = [abs(float(vals[i + 5]) + 2.0) < 1e-6 for i in range(0, len(vals) - 5, 6)]
                self._rim_i = 0
            return flat

        def rim_plane_z(self, cls, floor_z, stacked=False):
            """12-02 형님 콕 옮기기: 비전이 이미 테두리 원 중심(3D)을 줬는데 실행기가 '테두리 높이 평면'으로 한 번 더 투영해
            밥그릇 중심이 ~9 mm 바깥으로 밀려 테두리를 놓침 → 원 맞춤이 된 물체는 재투영 생략 (_detect_here 가 물체 순서대로 부름)"""
            flags = getattr(self, '_rim_fitted', None) or []
            i = getattr(self, '_rim_i', 0)
            self._rim_i = i + 1
            if i < len(flags) and flags[i] and (self.sp.get('scan', {}) or {}).get('skip_rim_replane', True):
                return None
            return super().rim_plane_z(cls, floor_z, stacked)

        def _detect_all(self, classes):
            """특수 선반 물건만 찾을 때(예: 휴지 상자)는 특수 선반 자세에서 (scan_views)"""
            sh = scan_views.cfg(self).get('special_shelf', {}) or {}
            items = set(sh.get('items', {}) or {}) | set(sh.get('extra_classes', []) or [])
            if classes and set(classes) <= items and not self.use_fake_detections():
                dets = [d for d in scan_views.shelf_look(self) if d['cls'] in classes]
                if dets:
                    self.get_logger().info(f'[인식] 찾음: ' + ', '.join(
                        f"{d['cls']}{np.round(d['xyz'], 0).tolist()}" for d in dets))
                    return dets
                self.get_logger().warn(f'[인식] {list(classes)} 노란 선반에서 못 찾음 → DB 좌표 확인')
                if set(classes) <= set(sh.get('extra_classes', []) or []):
                    # 뽑힌 휴지: 기억에 없으면 노란 선반을 새로 한 번 보고 (12-01 형님: 휴지 seg 중심으로 꼭)
                    scan_views.shelf_forget(self)
                    dets = [d for d in scan_views.shelf_look(self) if d['cls'] in classes]
                    if dets:
                        self.get_logger().info('[인식] 다시 보고 찾음: ' + ', '.join(
                            f"{d['cls']}{np.round(d['xyz'], 0).tolist()}" for d in dets))
                    return dets
                db = self._db_dets(classes)          # 12-01: 비전이 느려 작업 중 다시 보기에 못 찾으면 스캔 때 DB 좌표
                if db:
                    return db
            return super().detect_all(classes)

        def _db_dets(self, classes):
            world = getattr(self, 'world', None)
            if world is None:
                return []
            out = []
            fb = (scan_views.cfg(self).get('tissue', {}) or {}).get('fallback_box') or {}
            for cls in classes:
                try:
                    rows = [r for r in world.objects_of(cls) if r['x_mm'] is not None]
                except Exception:  # noqa: BLE001
                    rows = []
                if rows:
                    r = max(rows, key=lambda r: r['updated_at'] or '')
                    self.get_logger().warn(f"[인식] '{cls}' world DB 마지막 위치 id={r['id']} "
                                           f"({r['x_mm']:.0f}, {r['y_mm']:.0f}, {r['z_mm'] or 0:.0f})")
                    out.append({'cls': cls, 'xyz': [r['x_mm'], r['y_mm'], r['z_mm'] if r['z_mm'] is not None else self.table_z],
                                'score': 0.5, 'yaw': float(fb.get('yaw_deg', 0.0)) if cls == 'tissue_box' else 0.0,
                                'src': 'db'})
            return out

        def _still(self, v):
            if not hasattr(self, '_still_pub'):
                from std_msgs.msg import Bool
                self._still_pub = self.create_publisher(Bool, '/assist/robot_still', 10)
            from std_msgs.msg import Bool
            self._still_pub.publish(Bool(data=bool(v)))

        def movej(self, q, vel=None):
            self._act(f'관절 이동 → {np.round(np.asarray(q, float), 1).tolist()}')
            self._still(False)
            try:
                return super().movej(q, vel)
            finally:
                self._still(True)

        def connect_robot(self):
            """12-01 실물: bringup 을 새로 켜면 컨트롤러의 '현재 TCP' 가 비어 있음('') → 현상 님 확인에서 TCP 불일치로 멈춤.
            펜던트 TCP 는 항상 GripperDA_v1 (형님) 이므로, 비어 있으면 그 이름으로 선택해 둔다 (없는 이름이면 그대로 실패)."""
            if not self.g('dry_run'):
                self._ensure_tcp(self.layout.get('tcp_name', 'GripperDA_v1'))
            return super().connect_robot()

        def _ensure_tcp(self, name):
            from dsr_msgs2.srv import GetCurrentTcp, SetCurrentTcp
            pre = f"/{self.g('robot_id')}/dsr_controller2/tcp/"
            node = rclpy.create_node('assist_tcp_check')
            try:
                gc = node.create_client(GetCurrentTcp, pre + 'get_current_tcp')
                sc = node.create_client(SetCurrentTcp, pre + 'set_current_tcp')
                if not gc.wait_for_service(timeout_sec=10.0):
                    self.get_logger().warn('TCP 조회 서비스 없음 (bringup 확인)')
                    return

                def call(cli, req, t=10.0):
                    f = cli.call_async(req)
                    rclpy.spin_until_future_complete(node, f, timeout_sec=t)
                    return f.result()
                r = call(gc, GetCurrentTcp.Request())
                cur = getattr(r, 'info', '') if r is not None else ''
                if cur == name:
                    return
                self.get_logger().warn(f"현재 TCP '{cur}' → '{name}' 로 선택")
                r = call(sc, SetCurrentTcp.Request(name=name))
                ok = bool(r is not None and r.success)
                if not ok:                            # 직접교시 뒤 수동 모드면 TCP 선택이 거부됨 → 자동 모드로 바꾸고 다시 (움직이지는 않음)
                    from dsr_msgs2.srv import SetRobotMode
                    mc = node.create_client(SetRobotMode, f"/{self.g('robot_id')}/dsr_controller2/system/set_robot_mode")
                    if mc.wait_for_service(timeout_sec=5.0):
                        rm = call(mc, SetRobotMode.Request(robot_mode=1))
                        self.get_logger().warn(f"로봇 모드 → 자동(1): {'성공' if rm is not None and rm.success else '실패'}")
                        time.sleep(0.5)
                        r = call(sc, SetCurrentTcp.Request(name=name))
                        ok = bool(r is not None and r.success)
                self.get_logger().info(f"TCP '{name}' 선택 {'성공' if ok else '실패 (펜던트에 그 이름의 TCP 가 있는지 확인)'}")
            finally:
                node.destroy_node()

        def go_rest(self):
            if getattr(self, '_session_done', False):     # 마무리: 홈에서 멈춤 (관찰 자세로 안 감)
                self.home()
                self.state_note('DONE', '오늘 작업 마무리 (V 전체 정리 완료)')
                return
            """작업 뒤 쉬는 자세. 현상 님 observe_table 은 물체 인식 자세(table_detect_views)에서 끝나서
            at_observe=false → /assist/observing 이 안 켜져 RealSense 손동작이 꺼진 채로 대기함 (12-01 실물에서 발견).
            스냅샷 뒤 손 관찰 자세(table_view_j)로 옮겨 at_observe=true 로 대기한다."""
            sc = self.sp.get('scan', {}) or {}
            if sc.get('unwind_on_rest', True):
                self.home()                          # 홈(관절 기본 각도)으로 한 번 → 손목·케이블 꼬임 풀기 (12-01 실물)
            # 12-01 형님: 식탁을 같은 자세로 계속 다시 봄 → 시작 스캔 직전(스캔이 곧 식탁을 봄)이나
            #   방금 식탁을 본 경우(rest_rescan_sec 안)는 식탁 다시 보기를 건너뛰고 바로 손 관찰 자세로
            recent = time.monotonic() - getattr(self, '_last_table_look', -1e9) < float(sc.get('rest_rescan_sec', 60.0))
            starting = self.g('scan_on_start') and not getattr(self, '_start_scan_done', False)
            light = getattr(self, '_resume_light', False)
            self._resume_light = False
            if light:
                self.get_logger().info('정지 해제 복귀: 식탁 다시 보기 없이 손 관찰 자세로')
            elif not sc.get('rest_rescan', False):
                pass                                 # 12-01 형님: 작업 뒤 식탁 다시 보기(얼룩 찾기 포함) 아예 안 함
            elif recent or starting:
                self.get_logger().info('식탁 다시 보기 생략 (' + ('시작 스캔 전' if starting else '방금 봄') + ')')
            else:
                super().go_rest()
                self._last_table_look = time.monotonic()
            if self.g('return_to_observe') and not self.at_observe:
                self.observe_table()                 # robot_io: movej(table_view_j) + at_observe=True
                self.state_note('OBSERVING', '— 손동작 기다리는 중 (RealSense, 손 관찰 자세)')

        def _request_start_scan(self):
            self._start_scan_timer.cancel()
            from assist_arm_msgs.msg import TaskRequest
            self.get_logger().info('시작 스캔 요청 (scan_on_start): 식탁·오른쪽 선반·노란 선반 좌표 따기')
            if not hasattr(self, '_req_pub'):          # 토픽으로 보내야 world_bridge 의 action_log 에도 남음
                self._req_pub = self.create_publisher(TaskRequest, '/assist/request', 10)
            self._req_pub.publish(TaskRequest(task='scan_all', source='startup', args='{}'))

        def state_note(self, s, extra=''):
            self._state_head = s
            if s == 'SAFETY_STOP':
                self._was_stopped = True             # 비상 정지 뒤 첫 resume 은 정지 해제 복귀 (resume.sh 처럼 IDLE 뒤에 와도)
            return super().state_note(s, extra)

        def on_request(self, m):
            if m.task == 'resume' and getattr(self, '_was_stopped', False):
                self._resume_from_stop = True       # 비상 정지 해제 복귀 (resume_after_stop: 임시 자리 놓기·식탁 다시 보기 없음)
                self._was_stopped = False
            elif m.task != 'cancel':
                self._was_stopped = False
            if (m.task == 'resume' and getattr(self, '_state_head', '') == 'SAFETY_STOP'
                    and (self.busy or self.stop_flag) and self.request is None):
                # 12-04 실물: "계속" → safety_monitor 가 정지 해제와 resume 을 동시에 보냄 → 실행기는 아직 정지 처리
                #   루프 안(busy)이라 '지금 다른 일을 하고 있어요' 로 버려서 아무것도 안 함 → 받아 두고 정지 처리 끝나면 실행
                self.get_logger().info('정지 중 resume 받음 → 정지 해제되면 관찰 자세로 복귀')
                self.request = m
                return
            if getattr(self, '_session_done', False) and m.task not in ('cancel',):
                self.get_logger().info(f'마무리 뒤 요청 무시: {m.task}')
                self.say('오늘 작업은 마무리했어요. 다시 하려면 새로 시작해 주세요')
                return
            self._cur_task = m.task
            lp = getattr(self, '_last_palm', None)          # 손동작 한 순간의 손 위치 기억 (휴지·컵을 그 옆에)
            if lp is not None and time.monotonic() - lp[0] < 5.0:
                self._req_palm = lp[1]
            elif m.task not in ('resume', 'cancel'):
                self._req_palm = None
            if m.task == 'scan_all':
                self._start_scan_done = True
                self._last_table_look = time.monotonic() + 120.0   # 스캔이 식탁을 보므로 끝난 뒤 곧바로 다시 안 봄
            if m.task in ('wipe_mirror', 'wipe_table'):
                self.req_t = time.monotonic()
            super().on_request(m)

    return SpecialTaskManager


def main(args=None):
    rclpy.init(args=args)
    # 파라미터를 읽기 전에 작업 목록을 정해야 해서 환경변수로도 받는다 (launch 가 맞춰 줌)
    install_tasks(override_pour=_env_flag('SPECIAL_OVERRIDE_POUR', True),
                  override_wipe_table=_env_flag('SPECIAL_OVERRIDE_WIPE_TABLE', True))
    node = build_node()()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)

    def spin():
        try:
            ex.spin()
        except Exception:  # noqa: BLE001  (종료 중)
            if rclpy.ok():
                raise
    threading.Thread(target=spin, daemon=True).start()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
