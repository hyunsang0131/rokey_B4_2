#!/usr/bin/env python3
"""Visualize a fine-tuned Ultralytics OBB model on a ROS 2 RealSense RGB stream.

This is a DEBUG visualizer, NOT the /assist/get_snapshot service implementation.
It does not control the robot or gripper. It only publishes annotated RGB frames.

Example inside the yolo-detection Docker container:
  python3 /yolo_train/detect_spoon_fork_obb.py --ros-args \
    -p model:=/yolo_train/cutlery_yolo_starter/runs/cutlery_obb_corrected/weights/best.pt \
    -p image_topic:=/camera/color/image_raw \
    -p output_topic:=/assist/perception/debug_image \
    -p device:=cpu -p conf:=0.25 -p imgsz:=640

View on Ubuntu host:
  ros2 run rqt_image_view rqt_image_view
  # Select /assist/perception/debug_image
"""

import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from ultralytics import YOLO


class CutleryOBBViewer(Node):
    def __init__(self):
        super().__init__("cutlery_obb_viewer")
        self.declare_parameter("image_topic", "/camera/color/image_raw")
        self.declare_parameter("output_topic", "/assist/perception/debug_image")
        self.declare_parameter("model", "")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("all_classes", False)

        model_path = str(self.get_parameter("model").value).strip()
        if not model_path:
            raise ValueError("Missing -p model:=/absolute/path/to/best.pt")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"OBB model file not found: {model_path}")

        self.model = YOLO(model_path)
        if self.model.task != "obb":
            raise ValueError(f"Expected an OBB model; got model.task={self.model.task!r}")

        self.device = str(self.get_parameter("device").value)
        self.conf = float(self.get_parameter("conf").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        self.all_classes = bool(self.get_parameter("all_classes").value)
        self.image_topic = str(self.get_parameter("image_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)

        names = self.model.names  # e.g. {0: 'spoon', 1: 'fork'}
        if isinstance(names, dict):
            pairs = names.items()
        else:
            pairs = enumerate(names)
        self.target_ids = [int(index) for index, name in pairs
                           if str(name).strip().lower() in {"spoon", "fork"}]
        if not self.target_ids and not self.all_classes:
            raise ValueError(f"Neither spoon nor fork found in model names: {names}")

        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, self.output_topic, 10)
        self.sub = self.create_subscription(
            Image, self.image_topic, self.on_image, qos_profile_sensor_data
        )
        self.last_log_time = 0.0
        self.last_error_time = 0.0

        self.get_logger().info(f"Loaded OBB weights: {model_path}")
        self.get_logger().info(f"Classes: {self.model.names}")
        self.get_logger().info(f"Input: {self.image_topic}")
        self.get_logger().info(f"Annotated video: {self.output_topic}")
        self.get_logger().info(
            f"device={self.device}, conf={self.conf}, imgsz={self.imgsz}, "
            f"all_classes={self.all_classes}"
        )

    def on_image(self, msg: Image):
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            result = self.model.predict(
                source=bgr,
                classes=None if self.all_classes else self.target_ids,
                conf=self.conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )[0]
            # result.plot() automatically renders rotated bounding boxes for OBB models.
            annotated_bgr = result.plot(labels=True, conf=True)
            out = self.bridge.cv2_to_imgmsg(annotated_bgr, encoding="bgr8")
            out.header = msg.header  # Preserve camera time/frame metadata.
            self.pub.publish(out)

            now = time.monotonic()
            if now - self.last_log_time >= 3.0:
                if result.obb is not None and len(result.obb) > 0:
                    class_ids = result.obb.cls.int().tolist()
                    scores = result.obb.conf.tolist()
                    detections = [
                        f"{self.model.names[int(c)]}={float(score):.2f}"
                        for c, score in zip(class_ids, scores)
                    ]
                    self.get_logger().info("OBB detected: " + ", ".join(detections))
                else:
                    self.get_logger().info("OBB detected: none")
                self.last_log_time = now
        except Exception as exc:
            now = time.monotonic()
            if now - self.last_error_time >= 3.0:
                self.get_logger().error(f"Frame processing failed: {exc}")
                self.last_error_time = now


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = CutleryOBBViewer()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
