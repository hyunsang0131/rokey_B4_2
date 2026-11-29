"""watch_node (webcam_watch 안): 웹캠 랜드마크 → /assist/watch (WatchState) — 안전 감시 전용.

입력  /user/landmarks (같은 프로세스의 pose_node, MediaPipe 손 21점 x2 + 상체)
캘리브 calibrate_pointer 로 만든 호모그래피 yaml (finger_pointer 와 같은 파일)
출력  /assist/watch  (base_link, m)
  stop_palm      규칙 판정 'stop'(손바닥 내밀기)이 confirm_frames 연속 → True (safety_monitor 가 STOP)
  points         손 21점(양손) + 팔(팔꿈치·손목, visibility 충분) 을 테이블 평면에 옮긴 점 → safety 근접 PAUSE
  palm / person  손바닥 중심, 어깨 중심 (테이블 평면)
주의: 호모그래피는 테이블 평면 위 점에만 정확 — 팔꿈치처럼 떠 있는 점은 대략값 (safety 의 여유로 보완).
"""
import os
import time

import numpy as np
from rclpy.node import Node

from assist_arm_msgs.msg import UserLandmarks, WatchState
from assist_arm.common.features import PALM_IDS, rule_gesture
from assist_arm.common.heartbeat import attach_heartbeat
from assist_arm.common.interfaces import FRAME, WATCH, mm_to_point
from assist_arm.common.table_map import apply_h, load_calibration

ARM_IDS = (13, 14, 15, 16)        # 팔꿈치·손목 (MediaPipe Pose)
SHOULDERS = (11, 12)


class WatchNode(Node):
    def __init__(self):
        super().__init__('watch_node')
        p = self.declare_parameter
        p('landmarks_topic', '/user/landmarks')
        p('calibration_file', '~/data/assist_arm/pointer_calibration.yaml')
        p('confirm_frames', 8)            # 15fps 기준 약 0.5초
        p('stop_min_confidence', 0.6)
        p('palm_sign', 1.0)               # gesture_node 와 같게 (손바닥/손등이 반대로 나오면 -1)
        p('min_arm_visibility', 0.5)
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.H, self.table_z = None, 0.0
        path = os.path.expanduser(g('calibration_file'))
        if os.path.exists(path):
            self.H, self.table_z, _ = load_calibration(path)
        else:
            self.get_logger().error(f'웹캠 캘리브레이션 없음: {path} → 근접 감시 점 없이 멈춤 손바닥만 판단 '
                                    '(tools/calibrate_pointer.py)')
        self.stop_run = 0
        self.pub = self.create_publisher(WatchState, WATCH, 10)
        self.create_subscription(UserLandmarks, g('landmarks_topic'), self.on_lm, 10)
        self.last_t = 0.0
        self.create_timer(0.5, self.idle_tick)
        attach_heartbeat(self)

    def idle_tick(self):
        """영상이 끊겨도 '모름' 상태를 계속 알림 (safety 는 오래된 점을 쓰지 않음)"""
        if time.monotonic() - self.last_t > 1.0:
            m = WatchState()
            m.header.stamp, m.header.frame_id = self.get_clock().now().to_msg(), FRAME
            self.pub.publish(m)

    def on_lm(self, m):
        self.last_t = time.monotonic()
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        out = WatchState()
        out.header.stamp, out.header.frame_id = self.get_clock().now().to_msg(), FRAME
        out.valid = True
        W, Hh = m.image_width, m.image_height
        hand = np.asarray(m.hand, np.float32).reshape(21, 3) if m.hand_valid else None
        hand2 = np.asarray(m.hand2, np.float32).reshape(21, 3) if m.hand2_valid else None
        pose = np.asarray(m.pose, np.float32).reshape(33, 4) if m.pose_valid else None
        out.person_present = bool(hand is not None or hand2 is not None or pose is not None)

        # 멈춤 손바닥 (두 손 중 하나라도)
        best = 0.0
        for h, hd in ((hand, m.handedness), (hand2, m.handedness2)):
            if h is not None:
                lab, c = rule_gesture(h, hd or 'Right', float(g('palm_sign')))
                if lab == 'stop':
                    best = max(best, float(c))
        self.stop_run = self.stop_run + 1 if best >= g('stop_min_confidence') else 0
        out.stop_confidence = best
        out.stop_palm = self.stop_run >= int(g('confirm_frames'))

        # 손·팔 점 → 테이블 평면 (mm) → m
        if self.H is not None:
            uv = []
            for h in (hand, hand2):
                if h is not None:
                    uv += (h[:, :2] * [W, Hh]).tolist()
            if pose is not None:
                uv += [(pose[i, :2] * [W, Hh]).tolist() for i in ARM_IDS if pose[i, 3] >= g('min_arm_visibility')]
            if uv:
                xy = apply_h(self.H, uv)
                out.points = [mm_to_point([q[0], q[1], self.table_z]) for q in xy]
            if hand is not None:
                c = apply_h(self.H, (hand[PALM_IDS, :2] * [W, Hh]))[:, :2].mean(axis=0)
                out.palm = mm_to_point([c[0], c[1], self.table_z])
            if pose is not None and all(pose[i, 3] >= g('min_arm_visibility') for i in SHOULDERS):
                c = apply_h(self.H, [(pose[i, :2] * [W, Hh]).tolist() for i in SHOULDERS]).mean(axis=0)
                out.person = mm_to_point([c[0], c[1], self.table_z])
        self.pub.publish(out)
