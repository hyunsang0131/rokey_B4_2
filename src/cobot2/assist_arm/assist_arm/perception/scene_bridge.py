"""scene_bridge: 비전 장면 JSON → (1) 실행기용 3D 위치 서비스, (2) 손끝 콕으로 고른 물체 알림.

비전(은상 v23)은 서비스 대신 장면 JSON 을 토픽으로 낸다. 실행기(robot_io.detect_all/detect_one)는
od_msg/SrvDepthPosition (/assist/get_3d_position, 카메라 mm) 를 부른다. 이 노드가 그 사이를 잇는다.
실행기·비전 코드는 바꾸지 않는다. (assist_yolo 컨테이너 서비스를 쓸 때는 enable_service:=false)

입력
  /assist/perception/stable_scene_json  std_msgs/String  비전 장면 (scene_topic)
  /assist/observing                     std_msgs/Bool    실행기: 관찰 자세에서 정지 중
  /user/poke, /user/poke2, /user/poke_seat  PointStamped  finger_pointer 의 손끝 (베이스 mm)
출력
  /assist/get_3d_position   od_msg/SrvDepthPosition  "all:a,b" → [x,y,z,score,k,fill]*n, "a" → [x,y,z] (카메라 mm)
  /assist/perception/robot_stationary  std_msgs/Bool   /assist/observing 또는 로봇 자세가 멈춤 (비전 안정 장면 조건)
      2026-11-30: 작업 중 인식 자세(table_detect_views)에서는 /assist/observing 이 false(작업 중) 라서 비전이 안정 장면을
      안 냈다 → posx 가 stationary_hold_sec 동안 안 변하면 멈춘 것으로 봄 (stationary_from_posx)
  /assist/point_select      std_msgs/String (JSON)   콕=select{object}, 두 손가락=move_to{object,to}, 세 손가락=seat{xy}
  /assist/announce          std_msgs/String          "밥그릇 골랐어요" 같은 안내

흐름 (요청 자체는 request_router 가 낸다. 이 노드는 고른 결과를 미리 보여주고 실행기에 위치를 준다)
  검지 콕 → 손끝 xy 에서 가장 가까운 물체(select_radius_mm 안) = 선택
  두 손가락 콕 → 선택한 물체를 그 손끝 xy 로 (router: move_dish{from, to} → skills.move_dish → 이 서비스)
  세 손가락 콕 → 자리 xy (router: seat_setting)

카메라 → 베이스 (cam_to_base): handeye(기본, T_gripper2camera.npy + 현재 posx) | scene_tf | fixed
  손눈 보정을 새로 하면 gripper2cam_path 만 바꾼다. 실행기·rs_hand 도 같은 파일을 써야 손끝과 물체가 맞는다.
  물체 고르기는 손끝·물체가 같은 카메라·같은 변환이라 보정 오차가 대부분 상쇄된다. 옮길 위치(절대 좌표)는 보정에 의존한다.
"""
import json
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

from od_msg.srv import SrvDepthPosition
from assist_arm.common.geometry import get_robot_pose_matrix, load_gripper2cam
from assist_arm.common.rim_fit import refine_cam_mm
from assist_arm.common.heartbeat import attach_heartbeat
from assist_arm.common.scene_select import (CamToBase, all_response, nearest_object, one_response, parse_aliases,
                                            scene_objects)

KOR = {'rice_bowl': '밥그릇', 'soup_bowl': '국그릇', 'plate': '접시', 'cup': '컵', 'spoon': '숟가락', 'fork': '포크',
       'bottle': '물병', 'water_bottle': '물병', 'bowl': '그릇'}


class SceneBridge(Node):
    def __init__(self):
        super().__init__('scene_bridge')
        p = self.declare_parameter
        p('scene_topic', '/assist/perception/stable_scene_json')
        p('service_name', '/assist/get_3d_position')
        p('enable_service', True)
        p('publish_stationary', True)
        p('stationary_topic', '/assist/perception/robot_stationary')
        p('max_scene_age_sec', 1.5)       # 이보다 오래된 장면은 안 씀
        p('wait_scene_sec', 3.0)          # 서비스 요청 때 새 장면을 기다리는 시간
        p('require_stationary', True)     # 장면의 camera_stationary 가 false 면 안 씀 (키가 없으면 통과)
        p('min_confidence', 0.4)
        p('aliases', ['water_bottle:bottle', 'bowl:rice_bowl|soup_bowl'])
        p('select_radius_mm', 120.0)      # task_manager poke_radius_mm 와 같게
        p('select_classes', ['rice_bowl', 'soup_bowl', 'plate', 'cup', 'bowl', 'side_dish', 'side_dish_bowl'])
        p('followup_sec', 10.0)           # 콕 뒤 두 손가락까지 (router poke_followup_sec 와 같게. router 가 취소하면 같이 취소)
        p('occupied_mm', 100.0)           # 옮길 곳 근처에 다른 물체가 있으면 경고
        p('cam_to_base', 'handeye')       # handeye | scene_tf | fixed
        p('gripper2cam_path', '')         # 비우면 assist_arm/config/T_gripper2camera_tcp174.npy (11-30 현상 님 손눈 보정, TCP 174 기준)
        p('fixed_T_base_cam', [0.0])      # cam_to_base=fixed 일 때 16개 (행 우선)
        p('robot_id', 'dsr01')
        p('dry_posx', [0.0])              # 로봇 없이 테스트: 고정 자세 6개
        p('stationary_from_posx', True)   # 관찰 자세가 아니어도 posx 가 멈춰 있으면 robot_stationary=true (인식 자세용)
        p('stationary_tol_mm', 0.5)
        p('stationary_tol_deg', 0.3)
        p('stationary_hold_sec', 0.4)
        p('announce', False)            # 음성 안내는 router·task_manager 가 함 (겹치지 않게). 켜면 '밥그릇 골랐어요' 도 말함
        g = self.g
        self.aliases = parse_aliases(g('aliases'))
        T_g2c = None
        if g('cam_to_base') == 'handeye':
            try:
                T_g2c = load_gripper2cam(g('gripper2cam_path'))
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f'손눈 보정 파일 없음 → 베이스 변환 불가 (선택 안내 꺼짐): {e}')
        fixed = g('fixed_T_base_cam')
        self.to_base = CamToBase(g('cam_to_base'), T_g2c,
                                 np.array(fixed, float).reshape(4, 4) if len(fixed) == 16 else None)
        self.dsr = None
        self.posx = None
        if len(g('dry_posx')) == 6:
            self.posx = [float(v) for v in g('dry_posx')]
        elif g('cam_to_base') == 'handeye':
            from assist_arm.common.dsr_services import DsrServices
            self.dsr = DsrServices(self, g('robot_id'))
        self.lock = threading.Lock()
        self.scene, self.scene_t = None, -1e9
        self.scene_cv = threading.Condition(self.lock)
        self.observing = False
        self.still_since = None          # posx 가 멈춘 시각 (monotonic)
        self.last_px = None
        self.selected = None             # (t, obj dict)
        cbg = ReentrantCallbackGroup()
        self.sel_pub = self.create_publisher(String, '/assist/point_select', 10)
        self.say_pub = self.create_publisher(String, '/assist/announce', 10)
        self.rim_pub = self.create_publisher(String, '/assist/perception/rim_fit', 10)
        self.stat_pub = self.create_publisher(Bool, g('stationary_topic'), 10)
        self.create_subscription(String, g('scene_topic'), self.on_scene, 10, callback_group=cbg)
        self.create_subscription(Bool, '/assist/observing', self.on_observing, 10, callback_group=cbg)
        self.robot_still, self.robot_still_t = False, 0.0
        self.create_subscription(Bool, '/assist/robot_still', self.on_still, 10, callback_group=cbg)
        self.create_subscription(PointStamped, '/user/poke', self.on_poke, 10, callback_group=cbg)
        self.create_subscription(PointStamped, '/user/poke2', self.on_poke2, 10, callback_group=cbg)
        self.create_subscription(PointStamped, '/user/poke_seat', self.on_seat, 10, callback_group=cbg)
        self.create_subscription(String, '/assist/select_state', self.on_select_state, 10, callback_group=cbg)
        if g('enable_service'):
            self.create_service(SrvDepthPosition, g('service_name'), self.on_srv, callback_group=cbg)
        self.create_timer(0.2, self.tick, callback_group=cbg)
        self.create_timer(1.0, self.refresh_posx, callback_group=cbg)
        attach_heartbeat(self)
        self.get_logger().info(f"장면 {g('scene_topic')} → 서비스 {g('service_name') if g('enable_service') else '(끔)'}"
                               f", 변환 {g('cam_to_base')}" + (f', 고정 자세 {self.posx}' if self.dsr is None else ''))

    def g(self, n):
        return self.get_parameter(n).value

    # ------------------------------------------------------------------ 입력
    def on_scene(self, m):
        try:
            sc = json.loads(m.data)
        except ValueError:
            self.get_logger().warn('장면 JSON 파싱 실패', throttle_duration_sec=5.0)
            return
        with self.scene_cv:
            self.scene, self.scene_t = sc, time.monotonic()
            self.scene_cv.notify_all()
        try:                                             # 12-01: 테두리 맞춤 결과를 화면용으로 (gesture_viewer 가 그림)
            fits = [{'cls': o['cls'], 'track_id': o.get('track_id'), **o['rim']} for o in self.objects(sc) if o.get('rim')]
            self.rim_pub.publish(String(data=json.dumps({'fits': fits})))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn(f'테두리 표시 실패: {e}', throttle_duration_sec=10.0)

    def on_still(self, m):
        v = bool(m.data)
        if v and not self.robot_still:
            self.robot_still_t = time.monotonic()
        self.robot_still = v

    def on_observing(self, m):
        self.observing = bool(m.data)
        if self.observing:
            self.refresh_posx()

    def stationary(self):
        if self.observing:
            return True
        if self.robot_still and time.monotonic() - self.robot_still_t >= float(self.g('stationary_hold_sec')):
            return True                              # 실행기가 직접 '멈춤' 이라고 알림 (12-01: 실물 posx 서비스가 느려 posx 방식이 안 켜짐)
        if not self.g('stationary_from_posx') or self.still_since is None:
            return False
        return time.monotonic() - self.still_since >= float(self.g('stationary_hold_sec'))

    def tick(self):
        if self.dsr is not None and self.g('stationary_from_posx'):
            self.dsr.request_posx(self.on_posx)
        if self.g('publish_stationary'):
            self.stat_pub.publish(Bool(data=self.stationary()))

    def on_posx(self, px):
        if px is None:
            self.still_since = None
            return
        prev, self.last_px = self.last_px, list(px)
        if prev is not None:
            d = np.abs(np.asarray(px[:6], float) - np.asarray(prev[:6], float))
            d[3:] = np.minimum(d[3:], 360.0 - d[3:])
            if d[:3].max() <= float(self.g('stationary_tol_mm')) and d[3:].max() <= float(self.g('stationary_tol_deg')):
                if self.still_since is None:
                    self.still_since = time.monotonic()
                self.posx = list(px)
                return
        self.still_since = None

    def refresh_posx(self):
        if self.dsr is not None and self.observing:
            self.dsr.request_posx(lambda px: px is not None and setattr(self, 'posx', px))

    def fresh_scene(self, since=None):
        """쓸 수 있는 최신 장면 (없으면 None). since 이후에 받은 것만 (서비스 요청용)."""
        sc, t = self.scene, self.scene_t
        if sc is None or time.monotonic() - t > float(self.g('max_scene_age_sec')):
            return None
        if since is not None and t < since:
            return None
        if self.g('require_stationary') and sc.get('camera_stationary') is False:
            return None
        return sc

    def objects(self, sc):
        """장면 물체들. 둥근 식기(컵·밥그릇·국그릇·접시)는 마스크 3D 점으로 윗면 테두리 원 중심을 맞춰 좌표를 바꿈
        (12-01 형님: segmentation 테두리를 따서 정확도. 비전 좌표는 가까운 깊이 중앙값이라 카메라 쪽으로 쏠림)"""
        objs = scene_objects(sc, float(self.g('min_confidence')))
        T_g2c, px = getattr(self.to_base, 'T_g2c', None), self.posx
        if T_g2c is None or px is None or self.g('cam_to_base') != 'handeye':
            return objs
        T = get_robot_pose_matrix(*px[:6]) @ T_g2c
        for o in objs:
            new, info = refine_cam_mm(o['cls'], o['cam_mm'], o.get('pts'), T)
            if info is not None:
                o['rim'] = info
                d = float(np.linalg.norm(new - o['cam_mm']))
                if d > 3.0:
                    self.get_logger().info(f"테두리 맞춤 {o['cls']}: {d:.0f} mm 옮김 → 중심 {info['center_base']} "
                                           f"(r {info['radius']}, {info['method']})", throttle_duration_sec=2.0)
                o['cam_mm'] = new
        return objs

    def objects_base(self, sc):
        out = []
        for o in self.objects(sc):
            o['base'] = self.to_base(o, self.posx)
            out.append(o)
        return out

    # ------------------------------------------------------------------ 서비스 (실행기 → 카메라 mm)
    def on_srv(self, req, res):
        target = req.target.strip()
        t0 = time.monotonic()
        # 관찰 자세에 막 멈췄으면 그 뒤의 장면을 기다림 (움직이던 때 장면 금지). 이미 오래 서 있었으면 바로 씀
        since = t0 - 0.05 if not self.stationary() else None
        with self.scene_cv:
            sc = self.fresh_scene(since)
            # 안정화 비전(stable_scene_json)은 멈춘 뒤 몇 프레임(temporal_min_hits) 동안 objects 가 비고 candidates 만 있음
            #   → 후보가 있는데 확정 물체가 없으면 wait_scene_sec 까지 더 기다림 (2026-11-30)
            while (sc is None or (not sc.get('objects') and sc.get('candidates'))) \
                    and time.monotonic() - t0 < float(self.g('wait_scene_sec')):
                self.scene_cv.wait(timeout=0.1)
                sc = self.fresh_scene(since) or sc
        if sc is None:
            self.get_logger().warn(f"'{target}': 쓸 수 있는 장면 없음 (비전 꺼짐 / 로봇 이동 중 / 오래됨)")
            res.depth_position = [] if target.startswith('all') else [0.0, 0.0, 0.0]
            return res
        objs = self.objects(sc)
        if target.startswith('all2:'):
            self.get_logger().warn('all2:(인식 v2) 는 아직 지원 안 함 → 빈 응답')
            res.depth_position = []
        elif target.startswith('all:'):
            classes = [c.strip() for c in target[4:].split(',') if c.strip()]
            res.depth_position = all_response(objs, classes, self.aliases)
            self.get_logger().info(f"'{target}' → {len(res.depth_position) // 6}개")
        else:
            res.depth_position = one_response(objs, target, self.aliases)
            self.get_logger().info(f"'{target}' → cam {np.round(res.depth_position, 1).tolist()}")
        return res

    # ------------------------------------------------------------------ 손끝 콕 → 고르기 (안내)
    def emit(self, event, **kw):
        self.sel_pub.publish(String(data=json.dumps({'event': event, **kw}, ensure_ascii=False)))

    def say(self, text):
        self.get_logger().info(f'[안내] {text}')
        if self.g('announce'):
            self.say_pub.publish(String(data=text))

    @staticmethod
    def obj_json(o):
        return {'class': o['cls'], 'track_id': o['track_id'], 'score': round(o['score'], 3),
                'camera_xyz_mm': np.round(o['cam_mm'], 1).tolist(),
                'base_xyz_mm': None if o.get('base') is None else np.round(o['base'], 1).tolist(),
                'bbox_xyxy': o.get('bbox')}

    def on_poke(self, m):
        tip = [m.point.x, m.point.y, m.point.z]
        sc = self.fresh_scene()
        if sc is None:
            self.emit('select', ok=False, reason='no_scene', tip=tip)
            self.get_logger().warn('콕: 장면 없음 (비전 확인)')
            return
        objs = self.objects_base(sc)
        if objs and all(o['base'] is None for o in objs):
            self.emit('select', ok=False, reason='no_cam_to_base', tip=tip)
            self.get_logger().warn('콕: 카메라→베이스 변환 불가 (로봇 자세/손눈 보정 없음)')
            return
        o, d = nearest_object(objs, tip, float(self.g('select_radius_mm')), set(self.g('select_classes')))
        if o is None:
            self.selected = None
            self.emit('select', ok=False, reason='nothing_near', tip=tip, nearest_mm=d)
            self.say('가리킨 곳에 그릇이 없어요')
            return
        self.selected = (time.monotonic(), o)
        self.emit('select', ok=True, tip=tip, dist_mm=round(d, 1), object=self.obj_json(o))
        self.say(f"{KOR.get(o['cls'], o['cls'])} 골랐어요")

    def on_select_state(self, m):
        """router 가 선택을 끝냈으면(시간 초과·엄지 척·취소) 여기 선택도 지움"""
        try:
            st = json.loads(m.data)
        except ValueError:
            return
        if st.get('state') == 'idle' and self.selected is not None and time.monotonic() - self.selected[0] > 0.5:
            self.selected = None
            self.emit('select', ok=False, reason='cancelled')

    def on_poke2(self, m):
        to = [m.point.x, m.point.y, m.point.z]
        if self.selected is None or time.monotonic() - self.selected[0] > float(self.g('followup_sec')):
            self.emit('move_to', ok=False, reason='no_selection', to=to)
            self.get_logger().info('두 손가락: 먼저 검지로 콕 해서 고르세요')
            return
        o = self.selected[1]
        warn = None
        sc = self.fresh_scene()
        if sc is not None:
            others = [q for q in self.objects_base(sc) if q['base'] is not None and q['track_id'] != o['track_id']]
            near, d = nearest_object(others, to, float(self.g('occupied_mm')))
            if near is not None:
                warn = f"옮길 곳 {d:.0f} mm 옆에 {near['cls']}"
        self.emit('move_to', ok=True, object=self.obj_json(o), to=to, warning=warn)
        self.say(f"{KOR.get(o['cls'], o['cls'])} 여기로 옮길게요" + (' (옆에 물건 있음)' if warn else ''))
        self.selected = None

    def on_seat(self, m):
        xy = [m.point.x, m.point.y]
        self.emit('seat', ok=True, xy=xy)
        self.get_logger().info(f'자리 콕 ({xy[0]:.0f}, {xy[1]:.0f})')


def main(args=None):
    rclpy.init(args=args)
    node = SceneBridge()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
