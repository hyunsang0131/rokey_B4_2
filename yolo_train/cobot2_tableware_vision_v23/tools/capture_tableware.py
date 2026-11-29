#!/usr/bin/env python3
"""Capture individual RGB frames from an existing ROS 2 RealSense image topic.

Host example:
 python3 capture_tableware.py --topic /camera/color/image_raw \
   --out ~/corecode/yolo_train/cobot2_tableware_vision_v23/dataset/raw/session_01
Press ENTER to save a photo; type q to quit.
"""
import argparse
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class TablewareCapture(Node):
    def __init__(self, topic: str, output: Path):
        super().__init__('tableware_image_capture')
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.bridge = CvBridge()
        self.lock = Lock()
        self.frame = None
        self.counter = 0
        self.sub = self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f'Listening on {topic}; saving to {self.output}')

    def on_image(self, msg: Image):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:
            self.get_logger().error(f'Cannot decode image: {exc}')
            return
        with self.lock:
            self.frame = image.copy()

    def save(self):
        with self.lock:
            if self.frame is None:
                print('아직 RGB 프레임이 수신되지 않았습니다. 토픽을 확인하세요.')
                return
            image = self.frame.copy()
        self.counter += 1
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        dest = self.output / f'tableware_{stamp}_{self.counter:04d}.jpg'
        if not cv2.imwrite(str(dest), image):
            raise OSError(f'Failed to write {dest}')
        print(f'[{self.counter}] 저장: {dest}')


def main():
    parser = argparse.ArgumentParser(description='Capture RealSense RGB frames for YOLO labeling')
    parser.add_argument('--topic', default='/camera/color/image_raw')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parents[1] / 'dataset' / 'raw' / 'session_01')
    args = parser.parse_args()

    rclpy.init()
    node = TablewareCapture(args.topic, args.out.expanduser().resolve())
    spinner = Thread(target=rclpy.spin, args=(node,), daemon=True)
    spinner.start()
    print('원본 RGB 화면을 rqt_image_view로 보면서 물체 배치를 바꾸세요.')
    print('ENTER: 사진 한 장 저장 | q 입력 + ENTER: 종료')
    try:
        while True:
            command = input('촬영> ').strip().lower()
            if command in ('q', 'quit', 'exit'):
                break
            node.save()
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        spinner.join(timeout=3)
        node.destroy_node()


if __name__ == '__main__':
    main()
