#!/usr/bin/env python3
"""Detect COCO fork (42) and spoon (44) in a ROS 2 RealSense RGB stream.

Example (inside the yolo-detection container):
    python3 /yolo_train/detect_spoon_fork.py --ros-args \
        -p image_topic:=/camera/color/image_raw \
        -p device:=cpu -p conf:=0.10 -p imgsz:=960

View on host:
    ros2 run rqt_image_view rqt_image_view /cutlery/detections/image
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

FORK_ID = 42
SPOON_ID = 44


class SpoonForkDetector(Node):
    def __init__(self):
        super().__init__('spoon_fork_detector')

        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('output_topic', '/cutlery/detections/image')
        self.declare_parameter('model', 'yolo11n.pt')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('conf', 0.10)
        self.declare_parameter('imgsz', 960)
        self.declare_parameter('all_classes', False)  # Diagnostic: show all COCO classes

        image_topic = self.get_parameter('image_topic').value
        output_topic = self.get_parameter('output_topic').value
        model_name = self.get_parameter('model').value
        self.device = self.get_parameter('device').value
        self.conf = float(self.get_parameter('conf').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.all_classes = bool(self.get_parameter('all_classes').value)

        self.bridge = CvBridge()
        self.model = YOLO(model_name)  # COCO-pretrained weights (downloaded on first use if needed)
        self.pub = self.create_publisher(Image, output_topic, 10)
        self.sub = self.create_subscription(
            Image, image_topic, self.on_image, qos_profile_sensor_data
        )
        self.last_log = 0.0

        self.get_logger().info(f'Input image: {image_topic}')
        self.get_logger().info(f'Output annotated image: {output_topic}')
        self.get_logger().info(
            f'Model={model_name}, device={self.device}, conf={self.conf}, '
            f'imgsz={self.imgsz}, all_classes={self.all_classes}'
        )

    def on_image(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            prediction = self.model.predict(
                source=frame,
                classes=None if self.all_classes else [FORK_ID, SPOON_ID],
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )[0]

            annotated = prediction.plot()
            output_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            output_msg.header = msg.header  # Preserve source image timestamp / frame ID
            self.pub.publish(output_msg)

            now = time.monotonic()
            if now - self.last_log >= 3.0:
                ids = prediction.obb.cls.int().tolist()
                counts = {
                    'fork': ids.count(FORK_ID),
                    'spoon': ids.count(SPOON_ID),
                }
                self.get_logger().info(
                    f"Detected: fork={counts['fork']}, spoon={counts['spoon']}"
                )
                self.last_log = now

        except Exception as exc:
            self.get_logger().error(f'Image processing failed: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SpoonForkDetector()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
