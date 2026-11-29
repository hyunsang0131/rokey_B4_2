#!/usr/bin/env python3
"""Read-only M0609/RealSense chessboard Eye-in-Hand data collection (25 mm default)."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from tf2_ros import Buffer, TransformListener
from chessboard_geometry import object_points, detect_corners, estimate_pose


def as_bgr(msg):
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(f'Unsupported image encoding: {msg.encoding} (expected rgb8 or bgr8)')
    data = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    data = data[:, :msg.width * 3].reshape(msg.height, msg.width, 3).copy()
    return cv2.cvtColor(data, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' else data


def transform_to_matrix(transform):
    t, q = transform.translation, transform.rotation
    q = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
    magnitude = np.linalg.norm(q)
    if magnitude < 1e-8:
        raise ValueError('Invalid zero-length TF quaternion')
    x, y, z, w = q / magnitude
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t.x, t.y, t.z]
    return T


class Collector(Node):
    def __init__(self, args):
        super().__init__('handeye_chessboard_collector')
        self.args = args
        self.image = None
        self.camera_info = None
        self.image_sub = self.create_subscription(Image, args.image_topic, self.on_image, qos_profile_sensor_data)
        self.info_sub = self.create_subscription(CameraInfo, args.camera_info_topic, self.on_info, qos_profile_sensor_data)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.object_points = object_points(args.squares_x, args.squares_y, args.square_mm)
        self.out = Path(args.out).expanduser()
        (self.out / 'images').mkdir(parents=True, exist_ok=True)
        self.records_path = self.out / 'samples.jsonl'
        self.board_meta = {
            'board_type': 'chessboard',
            'squares_x': args.squares_x,
            'squares_y': args.squares_y,
            'inner_corners_x': args.squares_x-1,
            'inner_corners_y': args.squares_y-1,
            'square_size_m': args.square_mm / 1000.0,
        }
        self.sample_count = 0
        self.last_pose = None
        self._validate_existing_samples()
        self.last_detection = None
        self.last_detection_time = 0.0
        self.get_logger().info('OpenCV %s; board %dx%d squares = %dx%d inner corners; square %.2f mm; %s' % (
            cv2.__version__, args.squares_x, args.squares_y,
            args.squares_x-1, args.squares_y-1, args.square_mm,
            'SB' if hasattr(cv2, 'findChessboardCornersSB') else 'classic'))

    def _validate_existing_samples(self):
        if not self.records_path.exists():
            return
        lines = [s for s in self.records_path.read_text().splitlines() if s.strip()]
        for i, line in enumerate(lines):
            data = json.loads(line)
            for key, value in self.board_meta.items():
                old = data.get(key)
                if old != value and not (isinstance(value, float) and isinstance(old, (int, float)) and abs(value-old) < 1e-9):
                    raise ValueError(f'{self.records_path} contains a different board on line {i+1} ({key}: {old} != {value}). Use a NEW --out folder.')
            if (data.get('base_frame'), data.get('tool_frame')) != (self.args.base_frame, self.args.tool_frame):
                raise ValueError('Existing samples use different robot frames. Use another --out folder.')
            last = np.asarray(data['T_base_tool'], dtype=np.float64)
            self.last_pose = last
        self.sample_count = len(lines)
        if self.sample_count:
            self.get_logger().info(f'Resuming existing collection: {self.sample_count} records')

    def on_image(self, msg):
        self.image = msg

    def on_info(self, msg):
        self.camera_info = msg

    def detect(self):
        image, info = self.image, self.camera_info
        if image is None or info is None:
            return None
        if image.width != info.width or image.height != info.height:
            return None
        if image.header.frame_id and info.header.frame_id and image.header.frame_id != info.header.frame_id:
            raise ValueError(f'Image optical frame {image.header.frame_id} != CameraInfo frame {info.header.frame_id}')
        bgr = as_bgr(image)
        corners = detect_corners(bgr, self.args.squares_x, self.args.squares_y)
        annotated = bgr.copy()
        if corners is not None:
            cv2.drawChessboardCorners(annotated, (self.args.squares_x-1, self.args.squares_y-1),
                                     corners.astype(np.float32), True)
        return annotated, corners, image, info

    def read_T_base_tool(self, img):
        if self.args.pose_file:
            path = Path(self.args.pose_file).expanduser()
            data = json.loads(path.read_text())
            if (data.get('base_frame'), data.get('tool_frame')) != (self.args.base_frame, self.args.tool_frame):
                raise ValueError('Pose-file frame labels do not match selected frames')
            T = np.asarray(data['T_base_tool'], dtype=np.float64)
            if T.shape != (4, 4) or not np.isfinite(T).all():
                raise ValueError('T_base_tool must be a finite 4x4 matrix')
            if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-7):
                raise ValueError('T_base_tool last row invalid')
            if not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=0.01) or np.linalg.det(T[:3,:3]) < 0.99:
                raise ValueError('T_base_tool rotation invalid')
            return T
        stamp = Time.from_msg(img.header.stamp)
        tf = self.tf_buffer.lookup_transform(self.args.base_frame, self.args.tool_frame,
                                             stamp, timeout=Duration(seconds=0.5))
        return transform_to_matrix(tf.transform)

    def save(self, det):
        if det is None:
            print('Cannot save: waiting for RGB + CameraInfo', flush=True)
            return
        _annotated, corners, image, info = det
        if corners is None:
            print('Cannot save: FULL checkerboard is not detected. Check --squares-x/--squares-y.', flush=True)
            return
        # This is a read-only collector; robot must be stopped before S.
        K = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
        D = np.asarray(info.d, dtype=np.float64).reshape(-1, 1)
        try:
            T_camera_board, rmse = estimate_pose(self.object_points, corners, K, D)
        except (cv2.error, ValueError) as exc:
            print('Reject: PnP failure:', exc, flush=True)
            return
        if rmse > self.args.max_reprojection_px:
            print(f'Reject: reprojection RMS {rmse:.3f}px > {self.args.max_reprojection_px:.3f}px', flush=True)
            return
        try:
            T_base_tool = self.read_T_base_tool(image)
        except Exception as exc:
            print('Cannot save: robot pose unavailable at RGB timestamp:', exc, flush=True)
            print('Check TF base/tool names, robot_state_publisher, or updated --pose-file.', flush=True)
            return
        if self.last_pose is not None:
            delta_mm = np.linalg.norm(T_base_tool[:3, 3] - self.last_pose[:3, 3]) * 1000
            delta_R = self.last_pose[:3, :3].T @ T_base_tool[:3, :3]
            delta_deg = float(np.degrees(np.arccos(np.clip((np.trace(delta_R)-1)/2, -1, 1))))
            if delta_mm < 5.0 and delta_deg < 3.0:
                print(f'Reject: near-duplicate pose ({delta_mm:.1f}mm, {delta_deg:.1f}deg)', flush=True)
                return
        stamp_ns = int(image.header.stamp.sec) * 1_000_000_000 + int(image.header.stamp.nanosec)
        image_relpath = f'images/{stamp_ns}.png'
        if (self.out / image_relpath).exists():
            print('Reject: image timestamp already saved', flush=True)
            return
        record = {
            'stamp_ns': stamp_ns,
            'image': image_relpath,
            'camera_frame': image.header.frame_id,
            'base_frame': self.args.base_frame,
            'tool_frame': self.args.tool_frame,
            **self.board_meta,
            'n_chessboard_corners': int(len(corners)),
            'reprojection_rmse_px': rmse,
            'K': K.tolist(),
            'D': D.ravel().tolist(),
            'T_base_tool': T_base_tool.tolist(),
            'T_camera_board': T_camera_board.tolist(),
        }
        img_path = self.out / image_relpath
        if not cv2.imwrite(str(img_path), as_bgr(image)):
            print(f'Cannot save image: {img_path}', flush=True)
            return
        with self.records_path.open('a', encoding='utf-8') as out:
            out.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.last_pose = T_base_tool
        self.sample_count += 1
        print(f'SAVED #{self.sample_count}: {len(corners)} corners; reproj {rmse:.3f}px; depth of board {T_camera_board[2,3]*1000:.1f}mm', flush=True)

    def run_ui(self):
        title = 'Hand-Eye Chessboard 25mm (s: save, q: quit)'
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.04)
            if time.monotonic() - self.last_detection_time > 0.25:
                try:
                    self.last_detection = self.detect()
                except Exception as exc:
                    self.get_logger().warning(f'Detection error: {exc}')
                    self.last_detection = None
                self.last_detection_time = time.monotonic()
            det = self.last_detection
            if det is not None:
                frame = det[0].copy()
                label = f'Checkerboard {self.args.squares_x}x{self.args.squares_y} squares / {self.args.square_mm:g}mm: '
                label += ('DETECTED' if det[1] is not None else 'NOT FOUND')
                color = (0, 255, 0) if det[1] is not None else (0, 0, 255)
                cv2.putText(frame, label, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                cv2.putText(frame, f'Saved {self.sample_count} | s:save q:quit | robot must be STOPPED',
                            (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 220, 0), 2)
                cv2.imshow(title, frame)
            key = cv2.waitKey(1) & 0xff
            if key == ord('q'):
                break
            if key == ord('s'):
                self.save(self.last_detection)
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Read-only 25mm chessboard M0609 eye-in-hand collector')
    parser.add_argument('--squares-x', type=int, required=True, help='Number of printed black/white SQUARES across the board (NOT corners)')
    parser.add_argument('--squares-y', type=int, required=True, help='Number of printed black/white SQUARES vertically (NOT corners)')
    parser.add_argument('--square-mm', type=float, default=25.0, help='Measured printed side length per square; default 25mm')
    parser.add_argument('--out', default='calibration/samples_chessboard_25mm')
    parser.add_argument('--image-topic', default='/camera/camera/color/image_raw')
    parser.add_argument('--camera-info-topic', default='/camera/camera/color/camera_info')
    parser.add_argument('--base-frame', default='base_link')
    parser.add_argument('--tool-frame', required=True, help='Exact moving robot TF frame; do not invent the frame name')
    parser.add_argument('--pose-file', default='', help='Read-only manual T_base_tool JSON adapter (meters); must refresh before EVERY capture')
    parser.add_argument('--max-reprojection-px', type=float, default=2.5)
    args = parser.parse_args()
    object_points(args.squares_x, args.squares_y, args.square_mm)  # Validate before ROS starts
    if args.max_reprojection_px <= 0:
        parser.error('--max-reprojection-px must be positive')
    rclpy.init()
    node = None
    try:
        node = Collector(args)
        print(f'Chessboard {args.squares_x}x{args.squares_y} squares; '
              f'{args.squares_x-1}x{args.squares_y-1} INNER corners; '
              f'square={args.square_mm}mm. NO robot movement commands.', flush=True)
        print('Rigidly fix the board; stop the M0609 fully before pressing s; take 20-30 varied poses.', flush=True)
        node.run_ui()
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
