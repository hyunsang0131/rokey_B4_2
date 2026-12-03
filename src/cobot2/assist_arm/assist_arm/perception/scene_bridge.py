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
  /assist/perception/robot_stationary  std_msgs/Bool   /assist/observing 를 그대로 (비전 안정 장면 조건)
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
from assist_arm.common.geometry import load_gripper2cam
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
        p('gripper2cam_path', '')         # 비우면 robot_control/resource/T_gripper2camera.npy
        p('fixed_T_base_cam', [0.0])      # cam_to_base=fixed 일 때 16개 (행 우선)
        p('robot_id', 'dsr01')
        p('dry_posx', [0.0])              # 로봇 없이 테스트: 고정 자세 6개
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
        self.selected = None             # (t, obj dict)
        cbg = ReentrantCallbackGroup()
        self.sel_pub = self.create_publisher(String, '/assist/point_select', 10)
        self.say_pub = self.create_publisher(String, '/assist/announce', 10)
        self.stat_pub = self.create_publisher(Bool, g('stationary_topic'), 10)
        self.create_subscription(String, g('scene_topic'), self.on_scene, 10, callback_group=cbg)
        self.create_subscription(Bool, '/assist/observing', self.on_observing, 10, callback_group=cbg)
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

    def on_observing(self, m):
        self.observing = bool(m.data)
        if self.observing:
            self.refresh_posx()

    def tick(self):
        if self.g('publish_stationary'):
            self.stat_pub.publish(Bool(data=self.observing))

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
        return scene_objects(sc, float(self.g('min_confidence')))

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
        since = t0 - 0.05 if not self.observing else None
        with self.scene_cv:
            sc = self.fresh_scene(since)
            while sc is None and time.monotonic() - t0 < float(self.g('wait_scene_sec')):
                self.scene_cv.wait(timeout=0.1)
                sc = self.fresh_scene(since)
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
