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

Outputs (filtered debug, original YOLO on /assist/perception/containment_raw_image):
    /assist/perception/debug_image             sensor_msgs/Image (BGR8)
    /assist/perception/instance_ids            sensor_msgs/Image (MONO16, zero=background)
    /assist/perception/scene_json              std_msgs/String (JSON, per-frame results)
    /assist/perception/selected_object         std_msgs/String (JSON, click mode only)
Stable outputs (in addition to raw):
    /assist/perception/stable_debug_image       sensor_msgs/Image
    /assist/perception/stable_instance_ids      sensor_msgs/Image (MONO16)
    /assist/perception/stable_scene_json        std_msgs/String (JSON)

Run infer (Docker):
  python3 /yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_rim_v3.py \\
    --mode infer --ros-args \\
    -p model:=/yolo_train/cobot2_tableware_vision_v23/runs/merged_v2/weights/best.pt \\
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
from std_msgs.msg import String, Bool
from temporal_occlusion import (OcclusionTemporalFilter, DisplayHold, separate_overlaps,
                                class_color, draw_preview)
from occlusion_merge import merge_fragments, draw_hidden
from amodal_preview import AmodalPreview, render as render_amodal
from containment_filter_v2 import ContainmentConfig, filter_contained_duplicates
from amodal_clean_v2 import clean_preview
from rim_reconstruction import components, reconstruct_items, render_and_guard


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
    # 12-01 (assist): segmentation 마스크 전체의 3D 점 일부를 같이 보냄 → 로봇 쪽에서 베이스 좌표로 바꿔
    # 윗면 테두리 원을 맞춰 중심을 구함 (가까운 깊이 중앙값은 비스듬히 볼 때 카메라 쪽으로 쏠림)
    _fx, _fy = float(camera_info.k[0]), float(camera_info.k[4])
    _cx, _cy = float(camera_info.k[2]), float(camera_info.k[5])
    _step = max(1, len(z) // 240)
    _xs, _ys, _zs = xs[::_step].astype(np.float64), ys[::_step].astype(np.float64), z[::_step]
    pts_cam = np.stack([(_xs - _cx) / _fx * _zs, (_ys - _cy) / _fy * _zs, _zs], axis=1) if _fx > 0 and _fy > 0 else None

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
    if pts_cam is not None:
        result['pts_cam_m'] = np.round(pts_cam, 4).tolist()
    return result


class SegDepthNode(Node):
    """Docker side: synchronized RGB/depth, mask depth fusion and optional TF."""

    def __init__(self):
        super().__init__('tableware_seg_depth_rim_v3')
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
            # Stable outputs are published separately; original debug/scene remain intact.
            'stable_scene_topic': '/assist/perception/stable_scene_json',
            'stable_output_topic': '/assist/perception/stable_debug_image',
            'stable_id_topic': '/assist/perception/stable_instance_ids',
            'stable_depth_topic': '/assist/perception/stable_depth_image',
            'temporal_window': 5,
            'temporal_min_hits': 3,
            'display_hold_sec': 0.45,
            'amodal_image_topic': '/assist/perception/amodal_debug_image',
            'rim_click_image_topic': '/assist/perception/rim_click_image',
            'rim_click_ids_topic': '/assist/perception/rim_click_ids',
            'amodal_template_sec': 30.0,
            'amodal_missing_sec': 0.7,
            'show_unconfirmed': True,
            'temporal_ema_alpha': 0.3,
            'temporal_max_center_spread_px': 35.0,
            'temporal_max_xyz_spread_m': 0.025,
            'temporal_min_depth_ratio': 0.20,
            'temporal_max_depth_spread_m': 0.080,
            'smooth_masks': True,
            'mask_vote_ratio': 0.60,
            # 'assume' is for a camera physically fixed on a bench, NOT moving robot.
            # In robot integration use 'require_topic' and publish an authoritative Bool.
            'stationary_mode': 'require_topic',
            'stationary_topic': '/assist/perception/robot_stationary',
            'stationary_ttl_sec': 1.0,
            # Ultralytics ByteTrack; 'none' uses geometry-only matching.
            'tracker_backend': 'none',
            'containment_enable': True,
            'containment_bbox_ios': 0.95,
            'containment_mask_ios': 0.90,
            'containment_max_area_ratio': 0.50,
            'containment_min_parent_conf': 0.45,
            'containment_min_parent_ellipse_iou': 0.82,
            'containment_child_ellipse_iou': 0.88,
            'containment_min_utensil_contact': 0.12,
            'containment_depth_step_m': 0.008,
            'containment_raw_image_topic': '/assist/perception/containment_raw_image',
            'occlusion_merge_enable': False,
            'occlusion_max_gap_px': 60.0,
            'occlusion_depth_tol_m': 0.025,
            'occlusion_front_margin_m': 0.002,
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
        if (cfg['containment_enable'] or cfg['occlusion_merge_enable']) and str(cfg['tracker_backend']).lower() != 'none':
            raise ValueError('Containment/occlusion filtering requires tracker_backend:=none')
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
        self.stable_scene_pub = self.create_publisher(String, str(cfg['stable_scene_topic']), 10)
        self.stable_image_pub = self.create_publisher(Image, str(cfg['stable_output_topic']), 10)
        self.stable_ids_pub = self.create_publisher(Image, str(cfg['stable_id_topic']), 10)
        # Publish exactly the aligned depth frame used for each processed YOLO RGB frame.
        # Preserve its REAL timestamp, and pair using stable_scene.depth_stamp_ns.
        self.stable_depth_pub = self.create_publisher(Image, str(cfg['stable_depth_topic']), 10)
        self.temporal = OcclusionTemporalFilter(
            window=int(cfg['temporal_window']),
            min_hits=int(cfg['temporal_min_hits']),
            ema_alpha=float(cfg['temporal_ema_alpha']),
            max_center_spread_px=float(cfg['temporal_max_center_spread_px']),
            max_xyz_spread_m=float(cfg['temporal_max_xyz_spread_m']),
            min_depth_ratio=float(cfg['temporal_min_depth_ratio']),
            max_depth_spread_m=float(cfg['temporal_max_depth_spread_m']),
        )
        self.display_hold = DisplayHold(cfg['display_hold_sec'])
        self.amodal = AmodalPreview(cfg['amodal_template_sec'], cfg['amodal_missing_sec'])
        self.amodal_pub = self.create_publisher(Image, str(cfg['amodal_image_topic']), 10)
        self.rim_click_image_pub = self.create_publisher(Image, str(cfg['rim_click_image_topic']), 10)
        self.rim_click_ids_pub = self.create_publisher(Image, str(cfg['rim_click_ids_topic']), 10)
        self.containment_cfg = ContainmentConfig(**{
            k: float(cfg['containment_'+k]) for k in (
                'bbox_ios','mask_ios','max_area_ratio','min_parent_conf',
                'min_parent_ellipse_iou','child_ellipse_iou','min_utensil_contact','depth_step_m')},
            min_depth=float(cfg['min_depth_m']), max_depth=float(cfg['max_depth_m']))
        self.containment_raw_pub = self.create_publisher(Image, str(cfg['containment_raw_image_topic']), 10)
        self.robot_stationary = False
        self.stationary_seen_at = -1e10
        self.stationary_mode = str(cfg['stationary_mode']).strip().lower()
        if self.stationary_mode not in ('assume', 'require_topic'):
            raise ValueError('stationary_mode must be assume or require_topic')
        self.stationary_sub = self.create_subscription(
            Bool, str(cfg['stationary_topic']), self.on_stationary, 10,
        ) if self.stationary_mode == 'require_topic' else None
        self.last_run = -1e10
        self.last_notice = {}
        self.last_image_time = 0.0
        self.create_timer(5.0, self.on_status)
        self.get_logger().info(f'Model: {model_file}; classes={self.model.names}')
        self.get_logger().info(f"RGB={cfg['rgb_topic']} ALIGNED_DEPTH={cfg['depth_topic']}")
        self.get_logger().info(f"CameraInfo={cfg['camera_info_topic']} TF target={cfg['base_frame']}")
        self.get_logger().info('No motion/control commands. Use --mode click on Ubuntu for GUI.')
        self.get_logger().info(
            f'Stable output={cfg["stable_scene_topic"]}; tracking={cfg["tracker_backend"]}; '
            f'stationary_mode={self.stationary_mode}. Stable XYZ is BENCH DEBUG only unless '
            'authoritative stationary signal and calibrated TF are available.')

    def on_stationary(self, msg: Bool):
        self.robot_stationary = bool(msg.data)
        self.stationary_seen_at = time.monotonic()

    def is_stationary(self):
        if self.stationary_mode == 'assume':
            return True
        return (self.robot_stationary and
                time.monotonic() - self.stationary_seen_at < float(self.cfg['stationary_ttl_sec']))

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

        backend = str(self.cfg['tracker_backend']).strip().lower()
        inference_kwargs = dict(
            source=rgb, conf=float(self.cfg['conf']), imgsz=int(self.cfg['imgsz']),
            device=str(self.cfg['device']), retina_masks=True, verbose=False,
        )
        if backend in ('bytetrack', 'botsort'):
            result = self.model.track(
                **inference_kwargs, tracker=('bytetrack.yaml' if backend == 'bytetrack' else 'botsort.yaml'),
                persist=True,
            )[0]
        elif backend == 'none':
            result = self.model.predict(**inference_kwargs)[0]
        else:
            raise ValueError(f'Unknown tracker_backend: {backend!r}')
        annotated = result.plot(boxes=True, masks=True, labels=True, conf=True)
        ids = np.zeros((height, width), dtype=np.uint16)
        objects = []
        detection_masks = []
        boxes = result.boxes
        masks = result.masks
        records = []
        if boxes is not None and masks is not None:
            raw_masks = masks.data.cpu().numpy()
            external_ids = None if boxes.id is None else boxes.id.int().cpu().tolist()
            for idx, (box, mask_tensor) in enumerate(zip(boxes, raw_masks)):
                if idx >= 65534:
                    break
                mask = (mask_tensor > 0.5).astype(np.uint8)
                if mask.shape != (height, width):
                    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                _x1, _y1, _x2, _y2 = [float(v) for v in box.xyxy[0].tolist()]
                if _y1 >= 0.85 * height and _y2 >= 0.97 * height:
                    continue   # 12-02 (assist): 화면 맨 아래 늘 보이는 RG2 손가락 (fork 로 잘못 잡힘) → 버림
                records.append(dict(label=str(self.model.names[int(box.cls.item())]),
                                    confidence=float(box.conf.item()),
                                    bbox=[float(v) for v in box.xyxy[0].tolist()],
                                    mask=mask, source_index=idx,
                                    external_id=None if external_ids is None else int(external_ids[idx])))
        # Keep original YOLO view for A/B comparison; filter before BOTH branches.
        raw_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
        raw_msg.header = rgb_msg.header
        self.containment_raw_pub.publish(raw_msg)
        raw_count = len(records)
        raw_components = [dict(source_index=r['source_index'], label=r['label'], **components(r['mask'])) for r in records]
        containment_active = bool(self.cfg['containment_enable']) and self.is_stationary()
        containment_audit = []
        rejected_pixels = np.zeros((height,width),bool)
        if containment_active:
            raw_records = records
            records, containment_audit = filter_contained_duplicates(records, aligned_depth, self.containment_cfg)
            kept = {id(r) for r in records}
            for rec in raw_records:
                if id(rec) not in kept:
                    rejected_pixels |= rec['mask'].astype(bool)
        duplicate_count = raw_count-len(records)
        affected_sources = {a['parent_source_index'] for a in containment_audit if a['removed']}
        affected_sources |= {a['parent_source_index'] for a in containment_audit if not a['removed'] and not a['reason'].endswith('_gate')}
        affected_sources |= {a['child_source_index'] for a in containment_audit if not a['removed'] and not a['reason'].endswith('_gate')}
        # Never leave a discarded detection painted on the filtered debug view.
        annotated = rgb.copy()
        # Keep the existing preview association; complete shapes independently
        # of measurement masks and stable tracks. Publish after stable IDs exist.
        preview_audit = []
        rim_audit = []
        preview_items = []
        preview_ok = False
        try:
            amodal_stationary = self.is_stationary()
            preview_items = self.amodal.update(records, aligned_depth,
                stamp_key(rgb_msg.header.stamp), amodal_stationary)
            if amodal_stationary:
                preview_items, preview_audit = clean_preview(preview_items, aligned_depth, self.containment_cfg)
            preview_items, rim_audit = reconstruct_items(preview_items, aligned_depth, amodal_stationary)
            preview_ok = True
        except Exception as exc:
            self.warn_throttled('amodal_preview', f'Rim preview failed: {exc}')
        merge_active = bool(self.cfg['occlusion_merge_enable']) and self.is_stationary()
        merged_pairs = 0
        if merge_active:
            records, merged_pairs = merge_fragments(
                records, aligned_depth, float(self.cfg['occlusion_max_gap_px']),
                float(self.cfg['occlusion_depth_tol_m']), float(self.cfg['occlusion_front_margin_m']))
            annotated = rgb.copy()
        # Unresolved shared pixels cannot be trusted as a particular object's surface.
        exclusive, overlap_ambiguous, overlap_supported, shared = separate_overlaps(records, aligned_depth)
        hidden_masks = {}
        for idx, rec in enumerate(records):
            mask = exclusive[idx]
            label = rec['label']
            if rec.get('merged'):
                hidden_masks[idx] = rec['hidden'].astype(bool)
            ids[(mask > 0) & (ids == 0)] = idx + 1
            measure = mask_xyz_m(
                mask, aligned_depth, info,
                float(self.cfg['min_depth_m']), float(self.cfg['max_depth_m']),
                int(self.cfg['min_valid_pixels']), float(self.cfg['min_valid_ratio']),
            )
            base_xyz = None
            if measure['valid'] and tf_transform is not None:
                base_xyz = quaternion_transform(np.asarray(measure['camera_xyz_m'], dtype=float),
                                                tf_transform.transform)
                base_xyz = [round(v, 5) for v in base_xyz]
            obj = {
                'id': idx, 'class': label, 'confidence': round(rec['confidence'], 4),
                'measured_components': components(mask),
                'bbox_xyxy': [round(float(v), 1) for v in rec['bbox']],
                **measure, 'base_xyz_m': base_xyz,
                'base_xyz_mm': [round(v*1000,1) for v in base_xyz] if base_xyz else None,
            }
            sources = rec.get('source_indices', [rec.get('source_index', -1)])
            if affected_sources.intersection(sources):
                obj.update(containment_candidate=True, uncertain=True, debug_only=True)
            if idx in overlap_ambiguous:
                obj.update(overlap_ambiguous=True, uncertain=True)
            elif idx in overlap_supported:
                obj.update(overlap_depth_supported=True, uncertain=True)
            if rec['external_id'] is not None:
                obj['external_track_id'] = rec['external_id']
            if rec.get('merged'):
                obj.update(occlusion_merged=True, uncertain=True, debug_only=True,
                           source_fragment_ids=rec['source_indices'],
                           inferred_hidden_pixels=int(rec['hidden'].sum()))
            objects.append(obj)
            detection_masks.append(mask)
            x, y, x2, y2 = map(int, rec['bbox'])
            color = class_color(label)
            visible = mask.astype(bool)
            annotated[visible] = (0.64*annotated[visible]+0.36*np.asarray(color)).astype(np.uint8)
            cv2.rectangle(annotated,(x,y),(x2,y2),color,2)
            brief = f'#{idx} {label} {rec["confidence"]:.2f} depth:'
            brief += f'{measure["camera_xyz_m"][2]:.3f}m' if measure['valid'] else 'INVALID'
            if rec.get('merged'):
                brief += ' OCC-MERGED?'
            if base_xyz is not None:
                brief += f' BASE({base_xyz[0]:.3f},{base_xyz[1]:.3f},{base_xyz[2]:.3f})'
            cv2.putText(annotated, brief, (max(0,x), max(20,y-12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 2, cv2.LINE_AA)
        for hidden in hidden_masks.values():
            draw_hidden(annotated, hidden)
            # Reserved non-object code blocks interpreting unassigned hidden pixels as table.
            ids[hidden & (ids == 0)] = 65535

        ids[(shared | rejected_pixels) & (ids == 0)] = 65535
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
            'containment_active': containment_active,
            'containment_raw_count': raw_count,
            'containment_removed_count': duplicate_count,
            'containment_audit': containment_audit,
            'preview_only_audit': preview_audit,
            'raw_mask_components': raw_components,
            'rim_reconstruction': rim_audit,
            'rim_preview_ok': preview_ok,
            'occlusion_merge_active': merge_active,
            'occlusion_merged_pairs': merged_pairs,
            'reserved_hidden_id': 65535,
            'warning': 'Debug estimates only. NOT grasp points. No robot motion.',
        }
        # Temporal tracking, class voting, confidence EMA and robust 3D median.
        # When stationary is unknown/false, invalidate the entire history; NEVER
        # treat previously observed objects as current/stable robot targets.
        stationary = self.is_stationary()
        stable_objects, candidate_info = self.temporal.update(
            objects, detection_masks, stamp_key(rgb_msg.header.stamp), stationary=stationary,
        )
        holds = self.display_hold.update(stable_objects, candidate_info, objects, detection_masks,
                                         aligned_depth, stamp_key(rgb_msg.header.stamp), stationary)
        # Stable Camera XYZ is computed from stationary image frames. Transform
        # that stabilized point at the current RGB timestamp; never average old
        # BASE positions with current camera coordinates.
        for obj in stable_objects:
            _si = int(obj.get('source_detection_id', -1))
            if 0 <= _si < len(objects) and objects[_si].get('pts_cam_m') is not None:
                obj['pts_cam_m'] = objects[_si]['pts_cam_m']     # 이번 프레임 마스크 점 (테두리 맞춤용)
            if tf_transform is not None:
                base = quaternion_transform(
                    np.asarray(obj['camera_xyz_m'], dtype=float), tf_transform.transform,
                )
                obj['base_xyz_m'] = [round(v, 5) for v in base]
                obj['base_xyz_mm'] = [round(v * 1000, 1) for v in base]
        stable_scene = {
            'stamp_ns': stamp_key(rgb_msg.header.stamp),
            'depth_stamp_ns': stamp_key(depth_msg.header.stamp),
            'camera_frame': source_frame,
            'depth_frame': depth_frame,
            'base_frame': str(self.cfg['base_frame']),
            'tf_available': tf_transform is not None,
            'camera_stationary': stationary,
            'stationarity_source': self.stationary_mode,
            'stationarity_reported_by_topic': stationary and self.stationary_mode == 'require_topic',
            'rgb_depth_delta_sec': round(time_delta, 5),
            'window_size': int(self.cfg['temporal_window']),
            'mask_temporal_voting_enabled': bool(self.cfg['smooth_masks']),
            'minimum_detection_hits': int(self.cfg['temporal_min_hits']),
            'objects': stable_objects,
            'containment_active': containment_active,
            'containment_raw_count': raw_count,
            'containment_removed_count': duplicate_count,
            'containment_audit': containment_audit,
            'preview_only_audit': preview_audit,
            'raw_mask_components': raw_components,
            'rim_reconstruction': rim_audit,
            'rim_preview_ok': preview_ok,
            'occlusion_merge_active': merge_active,
            'occlusion_merged_pairs': merged_pairs,
            'reserved_hidden_id': 65535,
            'candidates': candidate_info,
            'display_hold_ids': [tid for tid, _, _ in holds],
            'overlap_ambiguous_count': len(overlap_ambiguous),
            'overlap_depth_supported_count': len(overlap_supported),
            'debug_only': True,
            'warning': 'Stable XYZ is NOT a grasp pose or a movement authorization. '
                       'No robot commands. Check real stationary state and calibration.',
        }
        # Stable instance map lets the original click viewer select stable IDs:
        # stored pixel code = stable object id + 1, 0 means background.
        stable_ids = np.zeros((height, width), dtype=np.uint16)
        stable_view = rgb.copy()
        for obj in stable_objects:
            idx = int(obj['source_detection_id'])
            tid = int(obj['track_id'])
            if idx >= len(detection_masks) or tid >= 65534:
                continue
            if bool(self.cfg['smooth_masks']):
                mask = self.temporal.smoothed_mask(
                    tid, detection_masks[idx], float(self.cfg['mask_vote_ratio']),
                ).astype(bool)
            else:
                mask = detection_masks[idx].astype(bool)
            # Never allow temporal voting to insert old/occluded pixels.
            mask &= detection_masks[idx].astype(bool)
            if idx in hidden_masks or not mask.any():
                mask = detection_masks[idx].astype(bool)
            code = tid + 1
            stable_ids[mask & (stable_ids == 0)] = code
            # Consistent per-track color; stable-only overlay avoids label pileups.
            color = class_color(obj['class'])
            stable_view[mask] = np.clip(
                0.64 * stable_view[mask].astype(np.float32) +
                0.36 * np.asarray(color, dtype=np.float32), 0, 255,
            ).astype(np.uint8)
            x1, y1, x2, y2 = [int(v) for v in obj['bbox_xyxy']]
            cv2.rectangle(stable_view, (max(0, x1), max(0, y1)),
                          (min(width-1, x2), min(height-1, y2)), color, 2)
        for hidden in hidden_masks.values():
            draw_hidden(stable_view, hidden)
            stable_ids[hidden & (stable_ids == 0)] = 65535
        stable_ids[(shared | rejected_pixels) & (stable_ids == 0)] = 65535
        # Reserve rejected/held pixels so the existing viewer cannot interpret
        # them as empty table or use an old coordinate. Current masks win.
        for tid, label, mask in holds:
            draw_preview(stable_view, stable_ids, mask, f'ID{tid} {label} HOLD - NO XYZ')
        confirmed = {int(o['source_detection_id']) for o in stable_objects}
        for idx, mask in enumerate(detection_masks):
            if idx not in confirmed:
                if bool(self.cfg['show_unconfirmed']) and stationary:
                    draw_preview(stable_view, stable_ids, mask, f'{objects[idx]["class"]} UNCONFIRMED')
            # Even confirmed masks can have pixels removed by temporal voting.
            stable_ids[(mask > 0) & (stable_ids == 0)] = 65535
        # Arrange labels in vertical slots to reduce collisions when boxes touch.
        occupied_labels = []
        for obj in sorted(stable_objects, key=lambda v: v['bbox_xyxy'][1]):
            tid = int(obj['track_id'])
            color = class_color(obj['class'])
            x1, y1 = (int(v) for v in obj['bbox_xyxy'][:2])
            label = (f'ID{tid} {obj["class"]} '
                     f'pEMA:{obj["confidence"]:.2f} '
                     f'Z:{obj["camera_xyz_m"][2]:.3f}m')
            if obj.get('occlusion_merged'):
                label += ' OCC-MERGED?'
            elif obj.get('overlap_depth_supported'):
                label += ' OVERLAP?'
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.51
            (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
            x = max(2, min(width - tw - 5, x1))
            y = max(th+7, min(height-6, y1-7))
            for _ in range(20):
                rect = (x, y-th-5, x+tw+5, y+baseline+3)
                clash = any(not (rect[2] <= other[0] or other[2] <= rect[0] or
                                 rect[3] <= other[1] or other[3] <= rect[1])
                            for other in occupied_labels)
                if not clash:
                    occupied_labels.append(rect)
                    break
                y = min(height-6, y+th+12)
            cv2.rectangle(stable_view, (x, y-th-5), (min(width-1,x+tw+5), y+baseline+3),
                          (30, 30, 30), -1)
            cv2.putText(stable_view, label, (x+2, y), font, scale,
                        color, 1, cv2.LINE_AA)
        status = (f'STABLE: {len(stable_objects)} | candidates: {len(candidate_info)} | '
                  f'cam_stationary: {stationary} ({self.stationary_mode}) | merged: {merged_pairs} | dup: {duplicate_count} | hold: {len(holds)}')
        cv2.rectangle(stable_view, (0, 0), (width-1, 32), (25, 25, 25), -1)
        cv2.putText(stable_view, status, (9, 23), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (200, 255, 200) if stationary else (0, 100, 255), 1, cv2.LINE_AA)
        stable_view_msg = self.bridge.cv2_to_imgmsg(stable_view, encoding='bgr8')
        stable_view_msg.header = rgb_msg.header
        self.stable_image_pub.publish(stable_view_msg)
        stable_ids_msg = self.bridge.cv2_to_imgmsg(stable_ids, encoding='mono16')
        stable_ids_msg.header = rgb_msg.header
        self.stable_ids_pub.publish(stable_ids_msg)
        self.stable_depth_pub.publish(depth_msg)
        stable_scene['stable_mask_components'] = [
            dict(track_id=int(o['track_id']), label=o['class'],
                 **components(stable_ids == (int(o['track_id'])+1)))
            for o in stable_objects if 0 <= int(o['track_id']) < 65534]
        # On preview failure use the original measured screen, not stale shapes.
        rim_view, rim_ids = stable_view, stable_ids
        if preview_ok:
            try:
                rim_view, rim_ids = render_and_guard(rgb, preview_items, stable_ids,
                    stable_objects, detection_masks, stationary)
            except Exception as exc:
                preview_ok = False
                self.warn_throttled('rim_render', f'Rim rendering failed: {exc}')
        for payload in (scene, stable_scene):
            payload['rim_preview_ok'] = preview_ok
            payload['rim_clickable_pixels'] = int(((rim_ids != 0) & (rim_ids != 65535)).sum())
        rim_msg = self.bridge.cv2_to_imgmsg(rim_view, encoding='bgr8')
        rim_msg.header = rgb_msg.header
        self.amodal_pub.publish(rim_msg)
        self.rim_click_image_pub.publish(rim_msg)
        rim_id_msg = self.bridge.cv2_to_imgmsg(rim_ids, encoding='mono16')
        rim_id_msg.header = rgb_msg.header
        self.rim_click_ids_pub.publish(rim_id_msg)
        stable_msg = String()
        stable_msg.data = json.dumps(stable_scene, ensure_ascii=False)
        self.stable_scene_pub.publish(stable_msg)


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
