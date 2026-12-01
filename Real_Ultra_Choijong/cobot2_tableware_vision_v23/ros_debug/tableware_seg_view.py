#!/usr/bin/env python3
"""RealSense ROS2 RGB → Segmentation debug 영상. 로봇 제어/공식 GetSnapshot 불포함."""
import time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO

class TablewareSegDebug(Node):
    def __init__(self):
        super().__init__('tableware_seg_debug')
        self.declare_parameter('model', '')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('output_topic', '/assist/perception/debug_image')
        self.declare_parameter('device', 'cpu')
        self.declare_parameter('conf', 0.25)
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('max_fps', 5.0)
        model_path = self.get_parameter('model').value
        if not model_path:
            raise ValueError('ROS 파라미터 -p model:=/absolute/path/to/best.pt 가 필요합니다.')
        self.model = YOLO(model_path)
        if self.model.task != 'segment':
            raise ValueError(f'Instance Segmentation 가중치가 필요합니다: {model_path}')
        self.bridge = CvBridge()
        self.device = self.get_parameter('device').value
        self.conf = float(self.get_parameter('conf').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
        self.max_fps = max(0.1, float(self.get_parameter('max_fps').value))
        self._last = 0.0
        topic = self.get_parameter('image_topic').value
        output = self.get_parameter('output_topic').value
        self.pub = self.create_publisher(Image, output, 10)
        self.sub = self.create_subscription(Image, topic, self.callback, qos_profile_sensor_data)
        self.get_logger().info(f'Model: {model_path}; classes={self.model.names}; {topic} -> {output}')

    def callback(self, msg):
        now = time.monotonic()
        if now - self._last < 1.0 / self.max_fps:
            return
        self._last = now
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            result = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                        device=self.device, verbose=False)[0]
            annotated = result.plot(boxes=True, masks=True, labels=True, conf=True)
            output = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            output.header = msg.header
            self.pub.publish(output)
        except Exception as exc:
            self.get_logger().error(f'프레임 처리 실패: {exc}')

def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TablewareSegDebug()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__': main()
