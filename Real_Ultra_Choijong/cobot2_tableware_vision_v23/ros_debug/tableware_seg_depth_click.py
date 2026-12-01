#!/usr/bin/env python3
"""ROS 2 Jazzy: tableware YOLO11-seg + aligned RealSense depth + TF + click viewer.

One file, TWO modes:
  infer (Docker): YOLO inference, mask/depth fusion, optional stamped TF -> base_link.
  click (Ubuntu): display matched image/instance map/scene; click to inspect an object.

NO robot, gripper, motion or task_manager commands are sent.  The click topic is
for VISUAL DEBUGGING ONLY. A 3D object position is NOT a validated grasp pose.

Inputs (infer mode):
    /camera/color/image_raw                    sensor_msgs/Image
    /camera/aligned_depth_to_color/image_raw   sensor_msgs/Image, depth aligned to RGB
    /camera/color/camera_info                  sensor_msgs/CameraInfo
    /tf, /tf_static                            optional calibrated TF tree

Outputs:
    /assist/perception/debug_image             sensor_msgs/Image (BGR8)
    /assist/perception/instance_ids            sensor_msgs/Image (MONO16, zero=background)
    /assist/perception/scene_json              std_msgs/String (JSON, per-frame results)
    /assist/perception/selected_object         std_msgs/String (JSON, click mode only)

Run infer (Docker):
  python3 /yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_click.py \\
    --mode infer --ros-args \\
    -p model:=/yolo_train/cobot2_tableware_vision_v23/runs/tableware_v1_100ep/weights/best.pt \\
    -p depth_topic:=/camera/aligned_depth_to_color/image_raw

Run click (Ubuntu host, with DISPLAY and cv2/cv_bridge installed):
  python3 ~/corecode/yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_click.py --mode click

GUI: left-click a masked object to FREEZE that exact snapshot and inspect it.
     SPACE resumes live view; Q or ESC quits. No robot moves.

Requires: rclpy, sensor_msgs, std_msgs, cv_bridge, message_filters, tf2_ros,
          numpy, opencv-python (or ROS system cv2), ultralytics (infer only).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String


def stamp_key(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def quaternion_transform(point_m: np.ndarray, transform) -> list[float]:
    """Transform camera XYZ meters by a tf2 TransformStamped; no scipy required."""
    q = transform.rotation
    quat = np.asarray([q.x, q.y, q.z, q.w], dtype=np.float64)
    n = np.linalg.norm(quat)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError('Invalid TF quaternion')
    x, y, z, w = quat / n
    v = np.asarray(point_m, dtype=np.float64)
    qvec = np.asarray([x, y, z])
    rotated = v + 2.0 * np.cross(qvec, np.cross(qvec, v) + w * v)
    t = transform.translation
    return (rotated + np.asarray([t.x, t.y, t.z])).tolist()


def depth_to_meters(depth_msg: Image, bridge: CvBridge, scale_16u: float) -> np.ndarray:
    """Decode aligned depth in meters; 16UC1 normally mm and 32FC1 normally m."""
    if depth_msg.encoding in ('16UC1', 'mono16'):
        depth = bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        return np.asarray(depth, dtype=np.float32) * float(scale_16u)
    if depth_msg.encoding == '32FC1':
        return np.asarray(
            bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough'),
            dtype=np.float32,
        )
    raise ValueError(f'Unsupported depth encoding={depth_msg.encoding!r}; expected 16UC1/32FC1')


def mask_xyz_m(
    mask: np.ndarray,
    depth_m: np.ndarray,
    camera_info: CameraInfo,
    min_depth_m: float,
    max_depth_m: float,
    min_valid_pixels: int,
    min_valid_ratio: float,
) -> dict:
    """Return a robust approximate visible-surface XYZ, not the grasp position.

    For thin objects, depth may contain table pixels: a near-surface depth cluster
    is preferred, with robust 3D medians. Such estimates MUST be checked in 3D.
    """
    if mask.shape != depth_m.shape:
        raise ValueError(f'Mask/depth shape mismatch: {mask.shape} / {depth_m.shape}')
    binary = (mask > 0).astype(np.uint8)
    # Erosion reduces boundary mixing, but do not erase thin forks/spoons.
    inner = cv2.erode(binary, np.ones((3, 3), np.uint8), iterations=1)
    if int(inner.sum()) >= max(20, min_valid_pixels):
        binary = inner
    area = int(binary.sum())
    if area == 0:
        return {'valid': False, 'reason': 'empty_mask', 'valid_pixels': 0, 'valid_ratio': 0.0}

    ys, xs = np.nonzero(binary)
    z = depth_m[ys, xs]
    good = np.isfinite(z) & (z >= min_depth_m) & (z <= max_depth_m)
    count = int(good.sum())
    ratio = count / area
    result = {'valid': False, 'valid_pixels': count, 'mask_pixels': area,
              'valid_ratio': round(ratio, 3)}
    if count < min_valid_pixels or ratio < min_valid_ratio:
        result['reason'] = 'insufficient_valid_depth'
        return result
    ys = ys[good]
    xs = xs[good]
    z = z[good].astype(np.float64)

    # Bias toward the visible foreground when the mask includes table background.
    q20 = float(np.quantile(z, 0.20))
    near = (z >= q20 - 0.012) & (z <= q20 + 0.030)
    if np.count_nonzero(near) >= min_valid_pixels:
        xs, ys, z = xs[near], ys[near], z[near]

    fx, fy = float(camera_info.k[0]), float(camera_info.k[4])
    cx, cy = float(camera_info.k[2]), float(camera_info.k[5])
    if fx <= 0 or fy <= 0:
        result['reason'] = 'invalid_camera_intrinsics'
        return result
    points_x = ((xs.astype(np.float64) - cx) / fx) * z
    points_y = ((ys.astype(np.float64) - cy) / fy) * z
    point = [float(np.median(points_x)), float(np.median(points_y)), float(np.median(z))]
    result.update({
        'valid': True,
        'camera_xyz_m': [round(v, 5) for v in point],
        'median_pixel_uv': [int(np.median(xs)), int(np.median(ys))],
        'depth_spread_m': round(float(np.quantile(z, 0.90) - np.quantile(z, 0.10)), 4),
        'used_depth_pixels': int(len(z)),
    })
    return result


class SegDepthNode(Node):
    """Docker side: synchronized RGB/depth, mask depth fusion and optional TF."""

    def __init__(self):
        super().__init__('tableware_seg_depth')
        defaults = {
            'model': '',
            'rgb_topic': '/camera/color/image_raw',
            'depth_topic': '/camera/aligned_depth_to_color/image_raw',
            'camera_info_topic': '/camera/color/camera_info',
            'output_topic': '/assist/perception/debug_image',
            'id_topic': '/assist/perception/instance_ids',
            'scene_topic': '/assist/perception/scene_json',
            'base_frame': 'base_link',
            'device': 'cpu',
            'conf': 0.25,
            'imgsz': 640,
            'max_fps': 4.0,
            'sync_slop': 0.10,
            'depth_scale_16u': 0.001,
            'min_depth_m': 0.12,
            'max_depth_m': 2.0,
            'min_valid_pixels': 15,
            'min_valid_ratio': 0.03,
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        cfg = {key: self.get_parameter(key).value for key in defaults}
        model_file = str(cfg['model'])
        if not model_file or not Path(model_file).is_file():
            raise FileNotFoundError(f'Provide a valid best.pt with -p model:=..., got {model_file!r}')

        # Import YOLO ONLY in infer mode, so the Ubuntu click viewer needs no torch.
        from ultralytics import YOLO
        from message_filters import Subscriber, ApproximateTimeSynchronizer
        from tf2_ros import Buffer, TransformListener, TransformException

        self.model = YOLO(model_file)
        if self.model.task != 'segment':
            raise ValueError(f'Expected a YOLO segmentation checkpoint, got {self.model.task!r}')
        self.cfg = cfg
        self.tf_exception = TransformException
        self.bridge = CvBridge()
        self.camera_info = None
        self.camera_info_sub = self.create_subscription(
            CameraInfo, str(cfg['camera_info_topic']), self.on_camera_info, qos_profile_sensor_data,
        )
        self.rgb_sub = Subscriber(
            self, Image, str(cfg['rgb_topic']), qos_profile=qos_profile_sensor_data,
        )
        self.depth_sub = Subscriber(
            self, Image, str(cfg['depth_topic']), qos_profile=qos_profile_sensor_data,
        )
        self.sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=15, slop=float(cfg['sync_slop']),
        )
        self.sync.registerCallback(self.on_frame)

        self.tf_buffer = Buffer(cache_time=Duration(seconds=12.0))
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.image_pub = self.create_publisher(Image, str(cfg['output_topic']), 10)
        self.ids_pub = self.create_publisher(Image, str(cfg['id_topic']), 10)
        self.scene_pub = self.create_publisher(String, str(cfg['scene_topic']), 10)
        self.last_run = -1e10
        self.last_notice = {}
        self.last_image_time = 0.0
        self.create_timer(5.0, self.on_status)
        self.get_logger().info(f'Model: {model_file}; classes={self.model.names}')
        self.get_logger().info(f"RGB={cfg['rgb_topic']} ALIGNED_DEPTH={cfg['depth_topic']}")
        self.get_logger().info(f"CameraInfo={cfg['camera_info_topic']} TF target={cfg['base_frame']}")
        self.get_logger().info('No motion/control commands. Use --mode click on Ubuntu for GUI.')

    def warn_throttled(self, key: str, msg: str, period: float = 5.0):
        now = time.monotonic()
        if now - self.last_notice.get(key, -1e10) >= period:
            self.get_logger().warn(msg)
            self.last_notice[key] = now

    def on_status(self):
        if time.monotonic() - self.last_image_time > 7.0:
            self.warn_throttled(
                'no_frames',
                'No synchronized RGB+aligned depth frames. Check topics, align_depth.enable, '
                'sensor-data QoS, ROS_DOMAIN_ID, RMW and timestamps.', period=7.0,
            )

    def on_camera_info(self, msg: CameraInfo):
        self.camera_info = msg

    def get_base_transform(self, rgb_msg: Image, source_frame: str):
        try:
            return self.tf_buffer.lookup_transform(
                str(self.cfg['base_frame']), source_frame,
                Time.from_msg(rgb_msg.header.stamp), timeout=Duration(seconds=0.05),
            )
        except self.tf_exception as exc:
            self.warn_throttled('tf_missing',
                f'BASE XYZ unavailable: no calibrated TF '
                f'{self.cfg["base_frame"]} <- {source_frame} at image timestamp: {exc}')
            return None

    def on_frame(self, rgb_msg: Image, depth_msg: Image):
        self.last_image_time = time.monotonic()
        fps = float(self.cfg['max_fps'])
        if fps > 0 and self.last_image_time - self.last_run < 1.0 / fps:
            return
        self.last_run = self.last_image_time
        try:
            self.process_frame(rgb_msg, depth_msg)
        except Exception as exc:
            self.warn_throttled('frame_error', f'Processing error: {exc}', period=2.0)

    def process_frame(self, rgb_msg: Image, depth_msg: Image):
        info = self.camera_info
        if info is None:
            self.warn_throttled('no_info', 'Waiting for /camera/color/camera_info')
            return
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        aligned_depth = depth_to_meters(depth_msg, self.bridge, float(self.cfg['depth_scale_16u']))
        height, width = rgb.shape[:2]
        if aligned_depth.shape != (height, width):
            self.warn_throttled('not_aligned',
                f'RGB={rgb.shape}, depth={aligned_depth.shape}. This must be ALIGNED depth in RGB resolution.')
            return
        if (int(info.width), int(info.height)) != (width, height):
            self.warn_throttled('info_mismatch',
                f'CameraInfo={info.width}x{info.height}, RGB={width}x{height}: wrong intrinsics/topic.')
            return
        source_frame = str(rgb_msg.header.frame_id).lstrip('/')
        info_frame = str(info.header.frame_id).lstrip('/')
        depth_frame = str(depth_msg.header.frame_id).lstrip('/')
        if not source_frame or not info_frame or source_frame != info_frame:
            self.warn_throttled('optical_mismatch',
                f'RGB frame={source_frame!r}, CameraInfo frame={info_frame!r}; cannot deproject safely.')
            return
        if depth_frame and depth_frame != source_frame:
            self.warn_throttled('depth_frame',
                f'Depth frame={depth_frame!r}, RGB frame={source_frame!r}. '
                'Confirm depth is really aligned to COLOR before using XYZ.')
            # Aligned topics can carry driver-specific frame IDs; warn but do not assume alignment.
        time_delta = abs(stamp_key(rgb_msg.header.stamp) - stamp_key(depth_msg.header.stamp)) / 1e9
        tf_transform = self.get_base_transform(rgb_msg, source_frame)

        result = self.model.predict(
            source=rgb, conf=float(self.cfg['conf']), imgsz=int(self.cfg['imgsz']),
            device=str(self.cfg['device']), retina_masks=True, verbose=False,
        )[0]
        annotated = result.plot(boxes=True, masks=True, labels=True, conf=True)
        ids = np.zeros((height, width), dtype=np.uint16)
        objects = []
        boxes = result.boxes
        masks = result.masks
        if boxes is not None and masks is not None:
            raw_masks = masks.data.cpu().numpy()
            for idx, (box, mask_tensor) in enumerate(zip(boxes, raw_masks)):
                if idx >= 65534:
                    break
                mask = (mask_tensor > 0.5).astype(np.uint8)
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                # First predicted instance wins on overlapping mask pixels.
                # Occluded/overlapping selections are approximate and require verification.
                ys, xs = np.nonzero(mask)
                if len(xs):
                    not_assigned = ids[ys, xs] == 0
                    ids[ys[not_assigned], xs[not_assigned]] = idx + 1
                cls_id = int(box.cls.item())
                label = str(self.model.names[cls_id])
                measure = mask_xyz_m(
                    mask, aligned_depth, info,
                    float(self.cfg['min_depth_m']), float(self.cfg['max_depth_m']),
                    int(self.cfg['min_valid_pixels']), float(self.cfg['min_valid_ratio']),
                )
                base_xyz = None
                if measure['valid'] and tf_transform is not None:
                    base_xyz = quaternion_transform(
                        np.asarray(measure['camera_xyz_m'], dtype=float),
                        tf_transform.transform,
                    )
                    base_xyz = [round(v, 5) for v in base_xyz]
                obj = {
                    'id': idx,
                    'class': label,
                    'confidence': round(float(box.conf.item()), 4),
                    'bbox_xyxy': [round(float(v), 1) for v in box.xyxy[0].tolist()],
                    **measure,
                    'base_xyz_m': base_xyz,
                    'base_xyz_mm': [round(v * 1000, 1) for v in base_xyz] if base_xyz else None,
                }
                objects.append(obj)
                x, y = (int(v) for v in box.xyxy[0][:2].tolist())
                y = max(20, y - 12)
                brief = f'#{idx} {label} depth:'
                if measure['valid']:
                    brief += f'{measure["camera_xyz_m"][2]:.3f}m'
                else:
                    brief += 'INVALID'
                if base_xyz is not None:
                    brief += f' BASE({base_xyz[0]:.3f},{base_xyz[1]:.3f},{base_xyz[2]:.3f})'
                cv2.putText(annotated, brief, (max(0, x), y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)

        scene = {
            'stamp_ns': stamp_key(rgb_msg.header.stamp),
            'camera_frame': source_frame,
            'base_frame': str(self.cfg['base_frame']),
            'tf_available': tf_transform is not None,
            'rgb_depth_delta_sec': round(time_delta, 5),
            'image_size': [width, height],
            'depth_encoding': depth_msg.encoding,
            'depth_scale_16u': float(self.cfg['depth_scale_16u']),
            'objects': objects,
            'warning': 'Debug estimates only. NOT grasp points. No robot motion.',
        }
        # All three outputs belong to the same RGB timestamp. The click viewer
        # explicitly matches them before it permits selecting any object.
        scene_msg = String()
        scene_msg.data = json.dumps(scene, ensure_ascii=False)
        self.scene_pub.publish(scene_msg)
        annotated_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        annotated_msg.header = rgb_msg.header
        self.image_pub.publish(annotated_msg)
        ids_msg = self.bridge.cv2_to_imgmsg(ids, encoding='mono16')
        ids_msg.header = rgb_msg.header
        self.ids_pub.publish(ids_msg)


class ClickViewer(Node):
    """Host side: consume matching 3 debug topics and display click-select GUI."""

    def __init__(self):
        super().__init__('tableware_seg_click_viewer')
        self.declare_parameter('image_topic', '/assist/perception/debug_image')
        self.declare_parameter('ids_topic', '/assist/perception/instance_ids')
        self.declare_parameter('scene_topic', '/assist/perception/scene_json')
        self.declare_parameter('selected_topic', '/assist/perception/selected_object')
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.pending: OrderedDict[int, dict] = OrderedDict()
        self.latest = None
        self.frozen = None
        self.selected = None
        self.window = 'TABLEWARE: CLICK=select/freeze  SPACE=resume  Q=quit'
        self.create_subscription(
            Image, str(self.get_parameter('image_topic').value), self.on_image,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            Image, str(self.get_parameter('ids_topic').value), self.on_ids,
            qos_profile_sensor_data,
        )
        self.create_subscription(
            String, str(self.get_parameter('scene_topic').value), self.on_scene, 10,
        )
        self.selected_pub = self.create_publisher(
            String, str(self.get_parameter('selected_topic').value), 10,
        )
        self.get_logger().info('Waiting for infer node outputs. No robot commands are sent.')

    def add_piece(self, key: int, name: str, value):
        with self.lock:
            record = self.pending.setdefault(key, {})
            record[name] = value
            if all(name in record for name in ('image', 'ids', 'scene')):
                img, ids = record['image'], record['ids']
                if img.shape[:2] == ids.shape[:2]:
                    self.latest = (key, img, ids, record['scene'])
                self.pending.pop(key, None)
            while len(self.pending) > 25:
                self.pending.popitem(last=False)

    def on_image(self, msg: Image):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self.add_piece(stamp_key(msg.header.stamp), 'image', img)
        except Exception as exc:
            self.get_logger().error(f'Image decode failed: {exc}')

    def on_ids(self, msg: Image):
        try:
            labels = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self.add_piece(stamp_key(msg.header.stamp), 'ids', labels)
        except Exception as exc:
            self.get_logger().error(f'Instance map decode failed: {exc}')

    def on_scene(self, msg: String):
        try:
            scene = json.loads(msg.data)
            self.add_piece(int(scene['stamp_ns']), 'scene', scene)
        except Exception as exc:
            self.get_logger().error(f'Scene JSON decode failed: {exc}')

    def on_click(self, event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        with self.lock:
            if self.frozen is None:
                self.frozen = self.latest
            snap = self.frozen
            if snap is None:
                return
            key, img, ids, scene = snap
            if not (0 <= y < ids.shape[0] and 0 <= x < ids.shape[1]):
                return
            obj_id = int(ids[y, x]) - 1
            if obj_id < 0:
                self.selected = None
                print(f'[CLICK] ({x},{y}): background; SPACE resumes live', flush=True)
                return
            obj = next((v for v in scene['objects'] if int(v['id']) == obj_id), None)
            if obj is None:
                return
            self.selected = (x, y, obj)
            selection = {
                'stamp_ns': key, 'pixel_uv': [x, y], 'id': obj_id,
                'class': obj['class'], 'confidence': obj['confidence'],
                'camera_frame': scene['camera_frame'],
                'camera_xyz_m': obj.get('camera_xyz_m'),
                'base_frame': scene['base_frame'],
                'base_xyz_m': obj.get('base_xyz_m'),
                'base_xyz_mm': obj.get('base_xyz_mm'),
                'depth_valid': obj['valid'],
                'valid_ratio': obj['valid_ratio'],
                'debug_only': True,
            }
        print('\n[CLICK SELECTED] ' + json.dumps(selection, ensure_ascii=False, indent=2), flush=True)
        out = String()
        out.data = json.dumps(selection, ensure_ascii=False)
        self.selected_pub.publish(out)

    def display(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.on_click)
        last_wait_print = 0.0
        while rclpy.ok():
            with self.lock:
                snap = self.frozen if self.frozen is not None else self.latest
                frozen = self.frozen is not None
                selected = self.selected
            if snap is None:
                frame = np.zeros((240, 800, 3), dtype=np.uint8)
                cv2.putText(frame, 'Waiting for synced debug topics ...', (30, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if time.monotonic() - last_wait_print > 8:
                    self.get_logger().warn('Waiting for /assist/perception/debug_image, instance_ids, scene_json')
                    last_wait_print = time.monotonic()
            else:
                _, annotated, _, scene = snap
                frame = annotated.copy()
                text = 'FROZEN: SPACE to resume' if frozen else 'LIVE: click an object to freeze & inspect'
                cv2.rectangle(frame, (0, 0), (min(frame.shape[1], 560), 32), (30, 30, 30), -1)
                cv2.putText(frame, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 255, 255), 1, cv2.LINE_AA)
                if selected and frozen:
                    x, y, obj = selected
                    cv2.circle(frame, (x, y), 8, (0, 255, 255), 2)
                    caption = f"#{obj['id']} {obj['class']} | Camera {obj.get('camera_xyz_m')}"
                    cv2.putText(frame, caption[:100], (10, max(50, frame.shape[0] - 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(self.window, frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord(' '):
                with self.lock:
                    self.frozen = None
                    self.selected = None
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('infer', 'click'), default='infer')
    args, ros_args = parser.parse_known_args()
    rclpy.init(args=ros_args)
    node = None
    try:
        if args.mode == 'infer':
            node = SegDepthNode()
            rclpy.spin(node)
        else:
            node = ClickViewer()
            t = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
            t.start()
            node.display()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
