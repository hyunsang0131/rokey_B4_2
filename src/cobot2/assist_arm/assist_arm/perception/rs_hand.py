"""rs_hand_node: 손목 RealSense 컬러 영상에 MediaPipe Hands → 손 21관절 (주 인식, 관찰 자세에서).

관찰 자세(/assist/observing=True, 로봇 정지)일 때만 돈다 (require_observing). 손목 카메라라 로봇이 움직이면 좌표가 틀어짐.
출력
  /rs/landmarks  assist_arm_msgs/UserLandmarks  웹캠 pose_node 와 같은 형식 (21점 정규화 + world landmarks, 양손)
                                                → gesture_node 가 같은 학습 모델로 제스처 인식
                 + hand_cam / hand2_cam: 관절별 깊이 3D (카메라 좌표 mm, 깊이 없으면 NaN) → 특징 v3 (v2.3 G1)
  /rs/hand_table assist_arm_msgs/HandTable      손 점들의 로봇 베이스 3D (mm): fingertip(검지 끝), palm, points(양손 21점씩)
                                                → finger_pointer 콕 판정, safety_monitor 근접 감시
3D 변환: aligned depth (중앙값 5px → 15px) → 카메라 좌표 → T_gripper2camera + 현재 posx → 베이스.
         깊이가 없으면 (너무 가까움·구멍) 카메라 광선과 테이블 평면(table_z_mm) 교점으로 대체.
재사용: object_detection 과 같은 RealSense 토픽/수식, robot_control 의 T_gripper2camera, dsr get_current_posx.
"""
import sys

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool

from assist_arm_msgs.msg import Gesture, HandTable, UserLandmarks
from assist_arm.common.features import INDEX_TIP, MCP, PALM_IDS, WRIST, PointHint
from assist_arm.common.heartbeat import attach_heartbeat
from assist_arm.common.geometry import median_depth
from assist_arm.common.mp_loader import HandTracker, MediaPipeMissing
from assist_arm.common.rs_camera import WristCamera


class RsHandNode(Node):
    def __init__(self):
        super().__init__('rs_hand_node')
        p = self.declare_parameter
        p('require_observing', True)
        p('rate_hz', 15.0)
        p('robot_id', 'dsr01')
        p('gripper2cam_path', '')
        p('table_z_mm', 0.0)
        p('min_depth_mm', 100.0)     # D435i 최소 깊이 ~10~20cm
        p('max_depth_mm', 1500.0)
        p('num_hands', 2)
        p('min_hand_score', 0.7)      # 이보다 확신 낮은 손은 버림 (포크 갈래를 손가락으로 오인 방지)
        p('palm_len_mm', [55.0, 120.0])   # 깊이로 잰 손목~중지 뿌리 길이가 이 범위 밖이면 손이 아님 (포크·그릇 가장자리)
        p('cam_min_valid', 12)        # 깊이 있는 관절이 이보다 적으면 hand_cam_valid=False (G5)
        p('min_hand_detection_confidence', 0.5)
        p('min_hand_presence_confidence', 0.5)
        p('min_hand_tracking_confidence', 0.5)
        p('hand_task_model', '~/data/assist_arm/models/hand_landmarker.task')
        p('dry_posx', [0.0])          # dry_run 테스트용 고정 자세 (원소 6개일 때만 사용)
        p('show_debug', False)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        cbg = ReentrantCallbackGroup()
        self.cam = WristCamera(self, cbg, g('robot_id'), g('gripper2cam_path'),
                               min_depth=g('min_depth_mm'), max_depth=g('max_depth_mm'))
        if len(g('dry_posx')) == 6:
            fixed = [float(v) for v in g('dry_posx')]
            self.cam.dsr.request_posx = lambda cb, ref=0: cb(fixed)
        self.hands = HandTracker(max_hands=int(g('num_hands')), min_det=float(g('min_hand_detection_confidence')),
                                 min_presence=float(g('min_hand_presence_confidence')),
                                 min_track=float(g('min_hand_tracking_confidence')),
                                 task_model_path=g('hand_task_model'))
        self.observing = False
        self.lm_pub = self.create_publisher(UserLandmarks, '/rs/landmarks', 10)
        self.table_pub = self.create_publisher(HandTable, '/rs/hand_table', 10)
        self.hint = PointHint('realsense')            # 손가락 수: 학습 모델 결과 우선, 없으면 규칙
        self.create_subscription(Gesture, '/user/gesture', self.hint.on_gesture, 10, callback_group=cbg)
        self.create_subscription(Bool, '/assist/observing', lambda m: setattr(self, 'observing', m.data), 10,
                                 callback_group=cbg)
        self.create_timer(1.0 / float(g('rate_hz')), self.tick, callback_group=cbg)
        attach_heartbeat(self)

    def joints_cam(self, pts, depth, w, h):
        """손 21점 → 카메라 좌표 3D (mm, 깊이 없는 관절 NaN), 유효 관절 수. 손가락은 작아서 창을 좁게(3px)"""
        out = np.full((21, 3), np.nan, np.float32)
        for j, (x, y, _) in enumerate(pts):
            c = self.cam.pixel_to_cam(x * w, y * h, depth, win=3)
            if c is not None:
                out[j] = c
        return out, int(np.isfinite(out).all(axis=1).sum())

    def plausible_hand(self, hd, depth, w, h):
        """진짜 손인지: MediaPipe 확신도 + RealSense 깊이로 잰 실제 손 크기 (포크 갈래·물체 오인 거르기)"""
        if float(hd.get('score', 1.0)) < float(self.get_parameter('min_hand_score').value):
            return False
        lo, hi = self.get_parameter('palm_len_mm').value
        a = self.cam.pixel_to_cam(hd['pts'][WRIST][0] * w, hd['pts'][WRIST][1] * h, depth, win=3)
        b = self.cam.pixel_to_cam(hd['pts'][MCP['middle']][0] * w, hd['pts'][MCP['middle']][1] * h, depth, win=3)
        if a is None or b is None:
            return True                      # 깊이가 없으면 크기 검사는 건너뜀 (확신도만)
        return lo <= float(np.linalg.norm(np.subtract(a, b))) <= hi

    @staticmethod
    def grip_gap(pts, depth, cam, w, h):
        """엄지 끝(4) ↔ 검지 끝(8)·중지 끝(12) 선분 위 25/50/75% 지점의 가장 가까운 깊이 − 세 손가락 끝 깊이 중앙값 (mm).
        컵을 쥐면 손가락 사이에 컵 벽이 있어 작고(<수 cm), 빈손 C자면 사이로 테이블·바닥이 보여 큼. → (gap 또는 None)"""
        tips = cam[[4, 8, 12], 2]
        tips = tips[np.isfinite(tips)]
        if depth is None or tips.size < 2:
            return None
        hand_z = float(np.median(tips))
        uv = pts[:, :2] * [w, h]
        zs = []
        for j in (8, 12):
            for t in (0.25, 0.5, 0.75):
                x, y = uv[4] + t * (uv[j] - uv[4])
                z = median_depth(depth, int(x), int(y), 2)
                if z is not None:
                    zs.append(z)
        return (min(zs) - hand_z) if zs else None

    def tick(self):
        if self.get_parameter('require_observing').value and not self.observing:
            return
        bgr, depth = self.cam.snapshot()
        if bgr is None:
            return
        h, w = bgr.shape[:2]
        hands = self.hands.process_all(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        hands = [hd for hd in hands if self.plausible_hand(hd, depth, w, h)]
        if self.get_parameter('show_debug').value:      # 손이 없어도 화면은 항상 보여줌
            vis = bgr.copy()
            for hd in hands:
                for x, y, _ in hd['pts']:
                    cv2.circle(vis, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
            cv2.putText(vis, f'hands {len(hands)}', (10, 30), 0, 0.8, (0, 255, 255), 2)
            cv2.imshow('rs_hand_node', vis)
            cv2.waitKey(1)
        stamp = self.get_clock().now().to_msg()
        lm = UserLandmarks()
        lm.header.stamp, lm.header.frame_id = stamp, 'realsense'
        lm.image_width, lm.image_height = w, h
        if hands:
            h0 = hands[0]
            lm.hand_valid, lm.handedness, lm.hand_score = True, h0['handedness'], h0['score']
            lm.hand = h0['pts'].reshape(-1).tolist()
            if h0['world'] is not None:
                lm.hand_world_valid, lm.hand_world = True, h0['world'].reshape(-1).tolist()
        if len(hands) > 1:
            h1 = hands[1]
            lm.hand2_valid, lm.handedness2, lm.hand2_score = True, h1['handedness'], h1['score']
            lm.hand2 = h1['pts'].reshape(-1).tolist()
            if h1['world'] is not None:
                lm.hand2_world = h1['world'].reshape(-1).tolist()
        for i, hd in enumerate(hands[:2]):
            cam, n_ok = self.joints_cam(hd['pts'], depth, w, h)
            ok = n_ok >= int(self.get_parameter('cam_min_valid').value)
            if i == 0:
                lm.hand_cam_valid, lm.hand_cam = ok, cam.reshape(-1).tolist()
                gap = self.grip_gap(hd['pts'], depth, cam, w, h)
                if gap is not None:
                    lm.grip_gap_valid, lm.grip_gap_mm = True, float(gap)
            else:
                lm.hand2_cam_valid, lm.hand2_cam = ok, cam.reshape(-1).tolist()
        self.lm_pub.publish(lm)
        if not hands:
            self.table_pub.publish(HandTable(valid=False))
            return
        uvs = [tuple(q) for hd in hands[:2] for q in hd['pts'][:, :2] * [w, h]]
        n_point = self.hint.n_point(hands[0]['pts'])      # 1 콕(선택), 2 옮길 곳, 3 자리 (2026-11-27 새 구성)
        tip_id = INDEX_TIP
        n0 = 21

        def done(res):
            if res is None:
                self.get_logger().warn('로봇 자세 없음 → 3D 변환 생략', throttle_duration_sec=3.0)
                return
            pts = [r[0] for r in res]
            ok = [p is not None for p in pts]
            if not ok[tip_id]:
                return
            m = HandTable()
            m.header.stamp, m.header.frame_id = stamp, 'base'
            m.valid = True
            m.fingertip = Point(**dict(zip('xyz', map(float, pts[tip_id]))))   # 자리면 새끼손가락 끝
            palm = [pts[i] for i in PALM_IDS if pts[i] is not None]
            if palm:
                m.palm = Point(**dict(zip('xyz', map(float, np.mean(palm, axis=0)))))
            m.points = [Point(**dict(zip('xyz', map(float, p)))) for p in pts if p is not None]
            srcs = {r[1] for r in res[:n0]}
            hint = {1: 'pointing', 2: 'pointing2', 3: 'pointing3'}.get(n_point, 'other')
            m.gesture_hint = hint + ('|plane' if 'plane' in srcs else '')
            self.table_pub.publish(m)
        self.cam.pixels_to_base_async(uvs, depth, done, plane_z=float(self.get_parameter('table_z_mm').value))



def main(args=None):
    rclpy.init(args=args)
    try:
        node = RsHandNode()
    except MediaPipeMissing as e:
        print(f'[rs_hand_node] {e}', file=sys.stderr)
        rclpy.try_shutdown()
        sys.exit(1)
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:  # noqa: BLE001
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
