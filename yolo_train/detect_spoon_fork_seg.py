#!/usr/bin/env python3
"""Live ROS 2 RealSense RGB -> YOLO11 instance-segmentation debug viewer.

This is a visualization-only tool for testing cutlery segmentation weights.
It is NOT the /assist/get_snapshot service, does not compute base_link poses,
and never sends commands to the robot or gripper.

Usage in yolo-detection Docker (with ROS 2 environment sourced):
  python3 /yolo_train/detect_spoon_fork_seg.py --ros-args \
    -p model:=/yolo_train/cutlery_seg/runs/seg_v1/weights/best.pt \
    -p image_topic:=/camera/color/image_raw \
    -p device:=cpu -p conf:=0.25 -p imgsz:=640

Publishes:
  /assist/perception/debug_image  : masks + boxes + class + confidence
  /assist/perception/debug_mask   : masks overlaid, without boxes/labels
"""

from __future__ import annotations

import time
from pathlib import Path

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO


class CutlerySegViewer(Node):
    def __init__(self) -> None:
        super().__init__("cutlery_seg_viewer")
        self.declare_parameter("model", "")
        self.declare_parameter("image_topic", "/camera/color/image_raw")
        self.declare_parameter("output_topic", "/assist/perception/debug_image")
        self.declare_parameter("mask_topic", "/assist/perception/debug_mask")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("imgsz", 640)
        self.declare_parameter("max_fps", 5.0)
        self.declare_parameter("all_classes", False)
        self.declare_parameter("retina_masks", False)

        model_path = str(self.get_parameter("model").value).strip()
        if not model_path:
            raise ValueError("Missing required ROS parameter: -p model:=/absolute/path/to/best.pt")
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Segmentation model not found: {model_path}")

        self.model = YOLO(model_path)
        if self.model.task != "segment":
            raise ValueError(
                f"Expected a segmentation checkpoint, got task={self.model.task!r}. "
                "Use the model trained with 'yolo segment train'."
            )

        self.device = str(self.get_parameter("device").value)
        self.conf = float(self.get_parameter("conf").value)
        self.imgsz = int(self.get_parameter("imgsz").value)
        self.max_fps = float(self.get_parameter("max_fps").value)
        self.all_classes = bool(self.get_parameter("all_classes").value)
        self.retina_masks = bool(self.get_parameter("retina_masks").value)
        self.input_topic = str(self.get_parameter("image_topic").value)
        self.output_topic = str(self.get_parameter("output_topic").value)
        self.mask_topic = str(self.get_parameter("mask_topic").value)
        if not 0.0 < self.conf <= 1.0:
            raise ValueError("conf must be > 0 and <= 1")
        if self.imgsz < 32:
            raise ValueError("imgsz must be >= 32")

        names = self.model.names  # dict or list, e.g. {0:'spoon',1:'fork'}
        name_items = names.items() if isinstance(names, dict) else enumerate(names)
        self.target_ids = [int(i) for i, name in name_items
                           if str(name).lower().strip() in {"spoon", "fork"}]
        if not self.target_ids and not self.all_classes:
            raise ValueError(f"Model classes do not contain spoon/fork: {names}")

        self.bridge = CvBridge()
        self.image_pub = self.create_publisher(Image, self.output_topic, 10)
        self.mask_pub = self.create_publisher(Image, self.mask_topic, 10)
        self.image_sub = self.create_subscription(
            Image, self.input_topic, self.on_image, qos_profile_sensor_data
        )
        self.last_processed = float("-inf")
        self.last_log = 0.0
        self.last_error_log = 0.0

        self.get_logger().info(f"Loaded segmentation model: {model_path}")
        self.get_logger().info(f"Classes: {self.model.names}; selected IDs: {self.target_ids}")
        self.get_logger().info(f"RealSense RGB input: {self.input_topic}")
        self.get_logger().info(f"Masks + boxes + labels: {self.output_topic}")
        self.get_logger().info(f"Masks only: {self.mask_topic}")
        self.get_logger().info(
            f"conf={self.conf}, imgsz={self.imgsz}, device={self.device}, "
            f"max_fps={self.max_fps}, retina_masks={self.retina_masks}"
        )

    def _publish_image(self, bgr_image, original_header, publisher) -> None:
        outgoing = self.bridge.cv2_to_imgmsg(bgr_image, encoding="bgr8")
        outgoing.header = original_header  # preserve original camera time/frame
        publisher.publish(outgoing)

    def on_image(self, msg: Image) -> None:
        now = time.monotonic()
        if self.max_fps > 0 and now - self.last_processed < 1.0 / self.max_fps:
            return
        self.last_processed = now

        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            result = self.model.predict(
                source=bgr,
                classes=None if self.all_classes else self.target_ids,
                device=self.device,
                conf=self.conf,
                imgsz=self.imgsz,
                retina_masks=self.retina_masks,
                verbose=False,
            )[0]

            annotated = result.plot(boxes=True, masks=True, labels=True, conf=True)
            masks_only = result.plot(boxes=False, masks=True, labels=False, conf=False)
            self._publish_image(annotated, msg.header, self.image_pub)
            self._publish_image(masks_only, msg.header, self.mask_pub)

            if now - self.last_log >= 3.0:
                if result.boxes is not None and len(result.boxes) > 0:
                    labels = [
                        f"{self.model.names[int(cls)]}={float(score):.2f}"
                        for cls, score in zip(result.boxes.cls.tolist(),
                                              result.boxes.conf.tolist())
                    ]
                    mask_count = len(result.masks) if result.masks is not None else 0
                    self.get_logger().info(
                        f"Detected ({len(labels)} boxes, {mask_count} masks): "
                        + ", ".join(labels)
                    )
                else:
                    self.get_logger().info("Detected: none")
                self.last_log = now
        except Exception as exc:
            if now - self.last_error_log >= 3.0:
                self.get_logger().error(f"Frame processing failed: {exc}")
                self.last_error_log = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = CutlerySegViewer()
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
