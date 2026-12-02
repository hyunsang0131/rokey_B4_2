"""카메라 화면만 (직접교시로 자세 찍을 때): 비전 디버그 화면(물체 상자) 또는 RealSense 원본을 창에 띄움. q 종료"""
import sys
import cv2, rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
topic = sys.argv[1] if len(sys.argv) > 1 else '/assist/perception/debug_image'
class V(Node):
    def __init__(self):
        super().__init__('camera_view'); self.b = CvBridge(); self.img = None
        self.create_subscription(Image, topic, lambda m: setattr(self, 'img', m), 2)
rclpy.init(); n = V()
cv2.namedWindow('camera', cv2.WINDOW_NORMAL); cv2.resizeWindow('camera', 1280, 720)
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.03)
    if n.img is not None:
        cv2.imshow('camera', n.b.imgmsg_to_cv2(n.img, desired_encoding='bgr8'))
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break
