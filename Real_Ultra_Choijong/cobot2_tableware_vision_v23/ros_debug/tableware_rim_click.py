#!/usr/bin/env python3
"""ROS 2 Jazzy host-side surface click/depth/tilt viewer (NO robot control).

Requires tableware_seg_depth_rim_v3.py running in Docker. It publishes an
EXACT input aligned-depth frame for each YOLO processed frame, preserving the
original depth timestamp. This viewer matches stable image+IDs+scene by RGB
stamp and the corresponding depth by depth_stamp_ns (never random live depth).

Keys:
  LEFT on stable instance: freeze and sample one exact depth pixel; subsequent
      LEFT clicks on the SAME object measure A->B Z difference/slope.
  Hover over a bare flat TABLE background and press t: fit a table plane, then
      display each clicked point's height above that plane and local-vs-table tilt.
  c: clear clicked A/B points; SPACE: new live frame (clears reference), q: exit.
All coordinates are camera_color_optical_frame in METERS. Not grasp points.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import String

from surface_geometry import (
    pixel_to_xyz, get_clicked_depth, local_plane_from_depth,
    signed_height_above_plane, relative_plane_angle_deg,
    two_point_optical_slope, elongated_mask_axis_image_deg,
)


def stamp_ns(stamp):
    return int(stamp.sec)*1_000_000_000 + int(stamp.nanosec)


def safe_float(value, digits=3):
    return 'n/a' if value is None else f'{value:.{digits}f}'


class SurfaceClickViewer(Node):
    def __init__(self):
        super().__init__('tableware_rim_click')
        defaults = {
            'stable_image_topic': '/assist/perception/rim_click_image',
            'stable_ids_topic': '/assist/perception/rim_click_ids',
            'stable_scene_topic': '/assist/perception/stable_scene_json',
            'processed_depth_topic': '/assist/perception/stable_depth_image',
            'camera_info_topic': '/camera/camera/color/camera_info',
            'surface_click_topic': '/assist/perception/surface_click_json',
            'depth_scale_16u': 0.001,
            'max_rgb_depth_delta_ms': 50.0,
            'pixel_median_radius': 3,
            'local_plane_radius_px': 35,
            'table_plane_radius_px': 110,
        }
        for name, default in defaults.items():
            self.declare_parameter(name, default)
        self.cfg = {key: self.get_parameter(key).value for key in defaults}
        self.bridge = CvBridge()
        self.lock = threading.RLock()
        self.pending = OrderedDict()
        self.depths = OrderedDict()
        self.latest = None
        self.frozen = None
        self.table_plane = None
        self.points = []
        self.point_tid = None
        self.current_result = None
        self.last_mouse_xy = None
        self.window = 'RIM V3 SURFACE DEPTH: LEFT=A/B  T=TABLE  C=clear  SPACE=live  Q=quit'
        self.last_warn = 0.0
        self.info = None
        self.create_subscription(
            Image, str(self.cfg['stable_image_topic']), self.on_image,
            qos_profile_sensor_data)
        self.create_subscription(
            Image, str(self.cfg['stable_ids_topic']), self.on_ids,
            qos_profile_sensor_data)
        self.create_subscription(
            String, str(self.cfg['stable_scene_topic']), self.on_scene, 10)
        self.create_subscription(
            Image, str(self.cfg['processed_depth_topic']), self.on_depth,
            qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, str(self.cfg['camera_info_topic']), self.on_info,
            qos_profile_sensor_data)
        self.pub = self.create_publisher(
            String, str(self.cfg['surface_click_topic']), 10)
        self.get_logger().info(
            'Click local 3D point, optionally table-relative height/tilt. '
            'No grasp command or robot movement. Expected stable_depth_image topic.')

    def on_info(self, msg):
        if msg.k[0] <= 0 or msg.k[4] <= 0:
            return
        with self.lock:
            self.info = (int(msg.width), int(msg.height),
                         str(msg.header.frame_id).lstrip('/'), tuple(msg.k))

    def _complete_locked(self):
        # Tie scene to RGB-stamped stable view & map, then depth-stamped input.
        for key in list(self.pending.keys()):
            item = self.pending[key]
            if not all(kind in item for kind in ('image', 'ids', 'scene')):
                continue
            scene = item['scene']
            depth_key = scene.get('depth_stamp_ns')
            if depth_key is None or int(depth_key) not in self.depths:
                continue
            depth = self.depths[int(depth_key)]
            rgb_depth_delta_ms = abs(key-int(depth_key))/1e6
            if rgb_depth_delta_ms > float(self.cfg['max_rgb_depth_delta_ms']):
                self.get_logger().warn(
                    f'RGB/Depth timestamp gap {rgb_depth_delta_ms:.1f}ms too large; '
                    'do not use click XYZ')
                del self.pending[key]
                continue
            if (item['image'].shape[:2] != item['ids'].shape or
                    item['ids'].shape != depth.shape):
                self.get_logger().warn('Stable RGB, instance IDs, and processed depth shapes differ')
                del self.pending[key]
                continue
            self.latest = {
                'stamp_ns': key, 'image': item['image'], 'ids': item['ids'],
                'scene': scene, 'depth': depth,
                'rgb_depth_delta_ms': rgb_depth_delta_ms,
            }
            del self.pending[key]
        while len(self.pending) > 40:
            self.pending.popitem(last=False)
        while len(self.depths) > 40:
            self.depths.popitem(last=False)

    def _piece(self, key, name, value):
        with self.lock:
            self.pending.setdefault(int(key), {})[name] = value
            self._complete_locked()

    def on_image(self, msg):
        try:
            self._piece(stamp_ns(msg.header.stamp), 'image',
                        self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8').copy())
        except Exception as exc:
            self.get_logger().warn(f'Image decoding error: {exc}')

    def on_ids(self, msg):
        try:
            ids = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            self._piece(stamp_ns(msg.header.stamp), 'ids',
                        np.asarray(ids, dtype=np.uint16).copy())
        except Exception as exc:
            self.get_logger().warn(f'IDs decoding error: {exc}')

    def on_scene(self, msg):
        try:
            scene = json.loads(msg.data)
            self._piece(int(scene['stamp_ns']), 'scene', scene)
        except Exception as exc:
            self.get_logger().warn(f'Scene JSON error: {exc}')

    def on_depth(self, msg):
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if msg.encoding in ('mono16', '16UC1'):
                depth = np.asarray(img, dtype=np.float32)*float(self.cfg['depth_scale_16u'])
            elif msg.encoding == '32FC1':
                depth = np.asarray(img, dtype=np.float32)
            else:
                raise ValueError(f'Unsupported depth encoding {msg.encoding!r}')
            with self.lock:
                self.depths[stamp_ns(msg.header.stamp)] = depth.copy()
                self._complete_locked()
        except Exception as exc:
            self.get_logger().warn(f'Depth decoding error: {exc}')

    def get_snapshot(self):
        with self.lock:
            return self.frozen if self.frozen is not None else self.latest

    def freeze(self):
        with self.lock:
            if self.frozen is None:
                self.frozen = self.latest
            return self.frozen

    def intrinsics(self, snap):
        with self.lock:
            ci = self.info
        if ci is None:
            raise ValueError('Waiting for color CameraInfo')
        width, height, ci_frame, k = ci
        h, w = snap['depth'].shape
        if (width, height) != (w, h):
            raise ValueError(f'CameraInfo {width}x{height} vs Depth {w}x{h} mismatch')
        scene_frame = str(snap['scene'].get('camera_frame', '')).lstrip('/')
        if not scene_frame or scene_frame != ci_frame:
            raise ValueError(f'CameraInfo frame {ci_frame!r} != RGB frame {scene_frame!r}')
        return k

    def table_click(self, x, y, snap):
        ids, depth = snap['ids'], snap['depth']
        if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
            return
        if int(ids[y,x]) != 0:
            print('[TABLE] Right-click on EMPTY table background, outside masks', flush=True)
            return
        k = self.intrinsics(snap)
        plane = local_plane_from_depth(
            depth, ids, x, y, k, code=0,
            radius=int(self.cfg['table_plane_radius_px']), min_inliers=130)
        if plane is None:
            print('[TABLE] Cannot reliably fit table plane. Select a wider, flat, empty tabletop area.', flush=True)
            return
        with self.lock:
            self.table_plane = plane
            self.current_result = None
        print(f'[TABLE] Normal(camera)={np.round(plane["normal"], 4).tolist()} '
              f'RMS={plane["rms_mm"]:.2f}mm inliers={plane["inliers"]} '
              '-> measured height now means signed perpendicular distance to this plane.', flush=True)

    def object_click(self, x, y, snap):
        ids = snap['ids']
        if not (0 <= x < ids.shape[1] and 0 <= y < ids.shape[0]):
            return
        code = int(ids[y, x])
        if code == 65535:
            print('[CLICK] Inferred / occluded / unconfirmed pixel: NO XYZ.', flush=True)
            return
        if code <= 0:
            print('[CLICK] Background. LEFT-click a stable instance (colored mask).', flush=True)
            return
        track_id = code-1
        scene = snap['scene']
        obj = next((it for it in scene['objects']
                    if int(it['track_id']) == track_id), None)
        if obj is None:
            print(f'[CLICK] track_id {track_id} missing from this scene.', flush=True)
            return
        k = self.intrinsics(snap)
        measurement = get_clicked_depth(
            snap['depth'], ids, x, y, code,
            radius=int(self.cfg['pixel_median_radius']))
        xyz = pixel_to_xyz(x, y, measurement['selected_z_m'], k)
        local = local_plane_from_depth(
            snap['depth'], ids, x, y, k, code=code,
            radius=int(self.cfg['local_plane_radius_px']),
            anchor_z=measurement['selected_z_m'])
        with self.lock:
            if self.point_tid != track_id:
                self.points.clear()
            self.point_tid = track_id
            self.points.append({'pixel': [x,y], 'xyz': xyz})
            self.points = self.points[-2:]
            table = self.table_plane
        pair = None
        if len(self.points) == 2:
            try:
                pair = two_point_optical_slope(self.points[0]['xyz'], self.points[1]['xyz'])
            except ValueError:
                pair = None
        height = signed_height_above_plane(xyz, table)*1000 if table else None
        tilt_table = relative_plane_angle_deg(local, table) if local and table else None
        obj_class = str(obj['class'])
        axis = (elongated_mask_axis_image_deg(ids, code)
                if obj_class in ('spoon', 'fork', 'chopsticks') else None)
        out = {
            'stamp_ns': int(snap['stamp_ns']),
            'depth_stamp_ns': int(scene['depth_stamp_ns']),
            'camera_frame': str(scene.get('camera_frame', '')),
            'track_id': track_id, 'class': obj_class,
            'pixel_uv': [x,y],
            'raw_depth_m': measurement['raw_z_m'],
            'used_depth_m': round(float(measurement['selected_z_m']), 6),
            'depth_source': measurement['depth_source'],
            'camera_xyz_m': [round(float(a), 6) for a in xyz],
            'object_median_xyz_m': obj.get('camera_xyz_m'),
            'local_normal_camera': ([round(float(a), 5) for a in local['normal']]
                                    if local else None),
            'local_tilt_to_optical_deg': (round(local['tilt_to_optical_deg'], 2)
                                          if local else None),
            'local_plane_rms_mm': round(local['rms_mm'], 2) if local else None,
            'local_plane_inliers': local['inliers'] if local else None,
            'height_above_table_mm': round(height, 2) if height is not None else None,
            'local_tilt_to_table_deg': round(tilt_table, 2) if tilt_table is not None else None,
            'two_point_A_B': pair,
            'image_long_axis_deg': (axis['image_long_axis_deg'] if axis else None),
            'image_elongation_ratio': (axis['elongation_ratio'] if axis else None),
            'rgb_depth_delta_ms': snap['rgb_depth_delta_ms'],
            'debug_only': True,
            'warning': 'Pixel Depth and local surface estimates only. NOT a grasp orientation or robot command.',
        }
        with self.lock:
            self.current_result = out
        msg = String()
        msg.data = json.dumps(out, ensure_ascii=False)
        self.pub.publish(msg)
        print('\n[POINT] ' + json.dumps(out, ensure_ascii=False, indent=2), flush=True)

    def mouse(self, event, x, y, flags, userdata):
        # The Qt OpenCV image viewer reserves right-click for its Zoom menu.
        # Save the current cursor position, then use 't' to calibrate the table.
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN):
            self.last_mouse_xy = (int(x), int(y))
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        snap = self.freeze()
        if snap is None:
            print('[WAIT] No 4-stream matched frame yet.', flush=True)
            return
        try:
            self.object_click(x, y, snap)
        except Exception as exc:
            print(f'[CLICK ERROR] {exc}', flush=True)

    def render(self, snap):
        frame = snap['image'].copy()
        h, w = frame.shape[:2]
        with self.lock:
            frozen = self.frozen is not None
            points = list(self.points)
            table = self.table_plane
            result = self.current_result
        # High-contrast panel: depth in camera optical Z, not table height.
        lines = [
            ('FROZEN' if frozen else 'LIVE') +
            ' | LEFT: sample point A/B | t: set table | c: clear | SPACE: live | q: quit',
            f'RIM V3 | ~ inferred, NO XYZ | Stable: {len(snap["scene"].get("objects", []))}  '
            f'RGB-DEPTH delta: {snap["rgb_depth_delta_ms"]:.1f}ms  '
            f'TABLE plane: {"SET" if table else "NOT SET"}',
        ]
        if result:
            xyz = result['camera_xyz_m']
            lines.append(f'ID{result["track_id"]} {result["class"]} '
                         f'pixel {result["pixel_uv"]}  camera XYZ(m): '
                         f'{xyz[0]:+.4f}, {xyz[1]:+.4f}, {xyz[2]:.4f}')
            lines.append(f'Z (camera distance) = {result["used_depth_m"]*1000:.1f}mm '
                         f'[{result["depth_source"]}]  '
                         f'Height above table = {safe_float(result["height_above_table_mm"],1)}mm')
            lines.append(f'Local surface tilt vs optical Z = '
                         f'{safe_float(result["local_tilt_to_optical_deg"],1)}deg  '
                         f'vs TABLE = {safe_float(result["local_tilt_to_table_deg"],1)}deg  '
                         f'plane RMS = {safe_float(result["local_plane_rms_mm"],1)}mm')
            if result.get('image_long_axis_deg') is not None:
                lines.append(f'Utensil long-axis angle in image: '
                             f'{result["image_long_axis_deg"]:.1f}deg (NOT TCP yaw)')
            if result['two_point_A_B']:
                v = result['two_point_A_B']
                lines.append(f'A->B: Delta Z = {v["delta_z_mm"]:+.1f}mm  '
                             f'optical XY distance={v["camera_xy_distance_mm"]:.1f}mm  '
                             f'line slope={v["slope_deg_along_A_B"]:+.1f}deg')
        panel_h = 18 + 26*len(lines)
        cv2.rectangle(frame, (0,0), (w-1,min(h-1,panel_h)), (15,15,15), -1)
        for i,line in enumerate(lines):
            cv2.putText(frame, line[:160], (8,25+26*i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.54, (255,255,255) if i<2 else (0,255,255), 1, cv2.LINE_AA)
        for i, pt in enumerate(points):
            u,v = pt['pixel']
            cv2.circle(frame, (u,v), 7, (0,255,255), 2)
            cv2.putText(frame, 'AB'[i], (u+8,v-8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75, (0,255,255), 2, cv2.LINE_AA)
        if len(points)==2:
            cv2.line(frame, tuple(points[0]['pixel']), tuple(points[1]['pixel']), (0,255,255), 2)
        return frame

    def display(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.mouse)
        last_notice = 0.0
        while rclpy.ok():
            snap = self.get_snapshot()
            if snap is None:
                img = np.zeros((270, 1030, 3), np.uint8)
                cv2.putText(img, 'Waiting for processed stable RGB + IDs + scene + depth ...',
                            (20,130), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (250,250,250),2)
                if time.monotonic() - last_notice > 8.0:
                    self.get_logger().warn('Waiting for stable_depth_image. '
                        'Start tableware_seg_depth_rim_v3.py (NOT old stable node).')
                    last_notice = time.monotonic()
            else:
                img = self.render(snap)
            cv2.imshow(self.window, img)
            key = cv2.waitKey(30) & 0xff
            if key in (ord('q'), 27):
                break
            if key == ord(' '):
                with self.lock:
                    self.frozen = None
                    self.table_plane = None
                    self.points.clear()
                    self.point_tid = None
                    self.current_result = None
            elif key in (ord('t'), ord('T')):
                snap = self.freeze()
                xy = self.last_mouse_xy
                if snap is None:
                    print('[WAIT] No matched depth frame yet.', flush=True)
                elif xy is None:
                    print('[TABLE] Hover over an empty tabletop area first.', flush=True)
                else:
                    try:
                        self.table_click(xy[0], xy[1], snap)
                    except Exception as exc:
                        print(f'[TABLE ERROR] {exc}', flush=True)
            elif key == ord('c'):
                with self.lock:
                    self.points.clear()
                    self.point_tid = None
                    self.current_result = None
        cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = SurfaceClickViewer()
    worker = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    try:
        node.display()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        worker.join(timeout=2.0)


if __name__ == '__main__':
    main()
