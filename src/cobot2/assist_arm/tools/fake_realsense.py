"""카메라 없이 rs_hand 시험용: 녹화 클립(mp4)을 RealSense 토픽처럼 발행 (깊이는 고정 거리 평면).

  source ~/cobot2_ws/install/setup.bash
  python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/fake_realsense.py [--fps 30] [--res 848x480] [--depth_mm 450]
발행: /camera/color/image_raw, /camera/aligned_depth_to_color/image_raw, /camera/color/camera_info (stamp = 지금)
깊이가 가짜라 손 크기 검사(palm_len_mm)는 통과하도록 depth_mm 를 손 거리쯤으로.
"""
import argparse
import glob
import os

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image


class FakeRS(Node):
    def __init__(self, a):
        super().__init__('fake_realsense')
        self.w, self.h = map(int, a.res.split('x'))
        clips = []
        for lab in a.labels.split(','):
            clips += sorted(glob.glob(os.path.expanduser(f'~/data/assist_arm/clips/{lab}/*.mp4')))[:a.per_label]
        self.frames = []
        for c in clips:
            cap = cv2.VideoCapture(c)
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                self.frames.append(cv2.resize(f, (self.w, self.h), interpolation=cv2.INTER_AREA))
            cap.release()
        if not self.frames:
            raise SystemExit('클립이 없어요')
        self.depth = np.full((self.h, self.w), a.depth_mm, np.uint16)
        self.i = 0
        self.br = CvBridge()
        self.pc = self.create_publisher(Image, '/camera/color/image_raw', 5)
        self.pd = self.create_publisher(Image, '/camera/aligned_depth_to_color/image_raw', 5)
        self.pi = self.create_publisher(CameraInfo, '/camera/color/camera_info', 5)
        f = 910.0 * self.w / 1280.0          # D435 컬러 16:9 대략값
        self.info = CameraInfo(width=self.w, height=self.h)
        self.info.k = [f, 0.0, self.w / 2, 0.0, f, self.h / 2, 0.0, 0.0, 1.0]
        self.create_timer(1.0 / a.fps, self.tick)
        self.get_logger().info(f'{len(clips)}개 클립 {len(self.frames)} 프레임, {self.w}x{self.h} @ {a.fps}fps')

    def tick(self):
        # 녹화는 약 15fps → 30fps 로 낼 때는 같은 프레임을 두 번 (실제 카메라처럼 매번 새 stamp)
        f = self.frames[(self.i // 2) % len(self.frames)]
        self.i += 1
        st = self.get_clock().now().to_msg()
        c = self.br.cv2_to_imgmsg(f, 'bgr8')
        d = self.br.cv2_to_imgmsg(self.depth, '16UC1')
        c.header.stamp = d.header.stamp = self.info.header.stamp = st
        c.header.frame_id = d.header.frame_id = self.info.header.frame_id = 'camera_color_optical_frame'
        self.pc.publish(c)
        self.pd.publish(d)
        self.pi.publish(self.info)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fps', type=float, default=30.0)
    ap.add_argument('--res', default='1280x720')
    ap.add_argument('--depth_mm', type=int, default=600)
    ap.add_argument('--labels', default='poke,point2,stop,clear,meal_done')
    ap.add_argument('--per_label', type=int, default=3)
    a = ap.parse_args()
    rclpy.init()
    n = FakeRS(a)
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
