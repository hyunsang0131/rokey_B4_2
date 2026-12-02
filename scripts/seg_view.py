#!/usr/bin/env python3
"""비전(Real_Ultra_Choijong rim_v3)이 직접 그린 segmentation + label 화면 보기.
  ./seg_view.sh            → 전체 형상 복원 화면 (/assist/perception/amodal_debug_image)
  ./seg_view.sh stable     → 측정용 안정화 화면 (/assist/perception/stable_debug_image)
  ./seg_view.sh rim        → 통합 클릭 화면 (/assist/perception/rim_click_image)"""
import sys
import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

TOPIC = {'amodal': '/assist/perception/amodal_debug_image', 'stable': '/assist/perception/stable_debug_image',
         'rim': '/assist/perception/rim_click_image', 'raw': '/assist/perception/debug_image'}
key = sys.argv[1] if len(sys.argv) > 1 else 'amodal'
rclpy.init()
n = Node('seg_view')
br, last = CvBridge(), {'img': None}
n.create_subscription(Image, TOPIC[key], lambda m: last.__setitem__('img', m), 2)
cv2.namedWindow(f'seg ({key})', cv2.WINDOW_NORMAL)
cv2.resizeWindow(f'seg ({key})', 960, 720)
while rclpy.ok():
    rclpy.spin_once(n, timeout_sec=0.05)
    if last['img'] is not None:
        cv2.imshow(f'seg ({key})', br.imgmsg_to_cv2(last['img'], 'bgr8'))
        last['img'] = None
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break
