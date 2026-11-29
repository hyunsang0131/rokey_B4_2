"""손동작 실시간 확인 화면 (perception.launch 와 같이 실행).

  source ~/cobot2_ws/install/setup.bash
  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/gesture_viewer.py [--observe]

  - RealSense 화면 + 손 관절 점 + 지금 인식된 동작 이름(큰 글씨, 확정이면 초록) + 확신도
  - 웹캠 화면도 옆 창에 (손·상체 점)
  - 작업 요청(/assist/request)이 나오면 아래에 8초 동안 표시 (dry_run 에서 콕→두 손가락 → move_dish 등 확인)
  - --observe : /assist/observing=true 를 같이 보내줌 (로봇 없이 RealSense 손 인식 켜기, 따로 topic pub 안 해도 됨)
노드 안의 디버그 창(show_debug)은 여러 스레드에서 그려서 Wayland 등에서 안 뜰 수 있어 이 화면을 따로 만듦.
키: q / Esc 종료
"""
import argparse
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool

from assist_arm_msgs.msg import Gesture, TaskRequest, UserLandmarks

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


class Viewer(Node):
    def __init__(self, observe):
        super().__init__('gesture_viewer')
        self.br = CvBridge()
        self.img = {'realsense': None, 'webcam': None}
        self.lm = {'realsense': None, 'webcam': None}
        self.ges = {'realsense': None, 'webcam': None}
        self.create_subscription(Image, '/camera/color/image_raw', lambda m: self.on_img(m, 'realsense'),
                                 qos_profile_sensor_data)
        self.create_subscription(Image, '/webcam/image_raw', lambda m: self.on_img(m, 'webcam'), qos_profile_sensor_data)
        self.create_subscription(UserLandmarks, '/rs/landmarks', lambda m: self.lm.__setitem__('realsense', m), 10)
        self.create_subscription(UserLandmarks, '/user/landmarks', lambda m: self.lm.__setitem__('webcam', m), 10)
        self.create_subscription(Gesture, '/user/gesture', self.on_ges, 10)
        self.req = None      # 마지막 작업 요청 (/assist/request) — 콕→두 손가락 같은 연결 동작 확인용
        self.create_subscription(TaskRequest, '/assist/request',
                                 lambda m: setattr(self, 'req', (time.monotonic(), f'{m.task} {m.args}')), 10)
        self.obs_pub = self.create_publisher(Bool, '/assist/observing', 10) if observe else None
        if observe:
            self.create_timer(0.5, lambda: self.obs_pub.publish(Bool(data=True)))

    def on_img(self, m, src):
        try:
            self.img[src] = self.br.imgmsg_to_cv2(m, 'bgr8')
        except Exception:  # noqa: BLE001
            pass

    def on_ges(self, m):
        src = 'realsense' if m.source.endswith('@realsense') else 'webcam'
        self.ges[src] = (time.monotonic(), m.label, m.confidence, m.confirmed, m.source)

    def frame(self, src):
        img = self.img[src]
        if img is None:
            return None
        v = img.copy()
        h, w = v.shape[:2]
        lm = self.lm[src]
        if lm is not None:
            for valid, pts in ((lm.hand_valid, lm.hand), (lm.hand2_valid, lm.hand2)):
                if valid and len(pts) == 63:
                    p = (np.asarray(pts).reshape(21, 3)[:, :2] * [w, h]).astype(int)
                    for a, b in HAND_LINKS:
                        cv2.line(v, tuple(p[a]), tuple(p[b]), (255, 200, 0), 2)
                    for q in p:
                        cv2.circle(v, tuple(q), 4, (0, 255, 0), -1)
        g = self.ges[src]
        cv2.rectangle(v, (0, 0), (w, 70), (0, 0, 0), -1)
        if src == 'realsense' and self.req is not None and time.monotonic() - self.req[0] < 8.0:
            cv2.rectangle(v, (0, h - 95), (w, h - 50), (60, 0, 60), -1)
            cv2.putText(v, f'REQUEST: {self.req[1]}'[:90], (12, h - 62), 0, 0.7, (255, 255, 255), 2)
        if lm is not None and getattr(lm, 'grip_gap_valid', False):   # 컵 쥠 판별 값 (작으면 실제 컵)
            cv2.putText(v, f'grip gap {lm.grip_gap_mm:.0f} mm', (12, h - 15), 0, 0.8, (255, 255, 0), 2)
        if g is not None and time.monotonic() - g[0] < 1.0:
            _, lab, conf, ok, s = g
            col = (0, 255, 0) if ok else (0, 255, 255)
            cv2.putText(v, f"{lab}{'  [CONFIRMED]' if ok else ''}", (12, 48), 0, 1.5, col, 3)
            cv2.putText(v, f'{conf:.2f}  {s}', (w - 330, 48), 0, 0.7, (220, 220, 220), 2)
        else:
            cv2.putText(v, f'{src}: no gesture', (12, 48), 0, 1.2, (0, 0, 255), 2)
        return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--observe', action='store_true', help='/assist/observing=true 같이 보내기')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    n = Viewer(a.observe)
    for name in ('RealSense (gesture)', 'Webcam'):
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow('RealSense (gesture)', 960, 540)
    cv2.resizeWindow('Webcam', 640, 360)
    blank = np.zeros((360, 640, 3), np.uint8)
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.02)
            for name, src in (('RealSense (gesture)', 'realsense'), ('Webcam', 'webcam')):
                f = n.frame(src)
                if f is None:
                    f = blank.copy()
                    cv2.putText(f, f'waiting {src} image...', (20, 180), 0, 0.9, (0, 0, 255), 2)
                cv2.imshow(name, f)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    n.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
