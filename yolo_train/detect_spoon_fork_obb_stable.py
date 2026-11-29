#!/usr/bin/env python3
"""ROS 2 debug viewer: YOLO11 OBB + per-object duplicate removal + temporal vote.

- Designed for the existing yolo-detection Docker + RealSense RGB topic.
- Publishes an unfiltered view and a stabilized view, with NO robot motion.
- It is NOT /assist/get_snapshot and must not be used as a grasp-safety check.

Example inside Docker:
  python3 /yolo_train/detect_spoon_fork_obb_stable.py --ros-args \
    -p model:=/yolo_train/cutlery_yolo_starter/runs/<RUN>/weights/best.pt \
    -p device:=cpu -p conf:=0.15 -p imgsz:=960

Viewer on Ubuntu host:
  ros2 run rqt_image_view rqt_image_view
  # Choose /assist/perception/debug_image (stable) or /assist/perception/debug_raw.

All parameter names are ROS 2 parameters; modify with --ros-args -p name:=value.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Optional

import cv2
import numpy as np


@dataclass
class Detection:
    corners: np.ndarray  # 4 x 2, pixel coords, Ultralytics OBB corners
    cls_id: int
    conf: float


@dataclass
class Track:
    track_id: int
    corners: np.ndarray
    history: deque = field(default_factory=deque)
    label: Optional[int] = None
    missed: int = 0
    seen_this_frame: bool = False

    def add(self, det: Detection) -> None:
        self.corners = det.corners.copy()
        self.history.append((det.cls_id, det.conf))
        self.missed = 0
        self.seen_this_frame = True


def polygon_area(pts: np.ndarray) -> float:
    return abs(float(cv2.contourArea(pts.astype(np.float32))))


def polygon_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection-over-union of two convex quadrilateral OBB polygons."""
    pa = np.ascontiguousarray(a.astype(np.float32))
    pb = np.ascontiguousarray(b.astype(np.float32))
    area_a, area_b = polygon_area(pa), polygon_area(pb)
    if area_a <= 1e-3 or area_b <= 1e-3:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(pa, pb)
    except cv2.error:
        return 0.0
    return float(inter) / max(area_a + area_b - float(inter), 1e-6)


def center(pts: np.ndarray) -> np.ndarray:
    return np.asarray(pts, dtype=np.float32).mean(axis=0)


def short_edge(pts: np.ndarray) -> float:
    xy = np.asarray(pts, dtype=np.float32)
    return max(1., min(float(np.linalg.norm(xy[1] - xy[0])),
                       float(np.linalg.norm(xy[2] - xy[1]))))


class OBBTemporalFilter:
    """Assigns temporary spatial track IDs *without class-based association*.

    Only suppresses near-identical boxes in one frame; keeps distinct overlapping
    objects whenever their predicted OBB footprints are separable.
    """

    def __init__(self, history=7, min_votes=4, switch_ratio=1.55,
                 new_label_share=0.65, maintain_share=0.52,
                 duplicate_iou=0.68, max_missed=4):
        self.history_len = max(3, int(history))
        self.min_votes = min(max(2, int(min_votes)), self.history_len)
        self.switch_ratio = float(switch_ratio)
        self.new_label_share = float(new_label_share)
        self.maintain_share = float(maintain_share)
        self.duplicate_iou = float(duplicate_iou)
        self.max_missed = int(max_missed)
        self.tracks: list[Track] = []
        self.next_id = 1

    def deduplicate(self, detections: list[Detection]) -> list[Detection]:
        """Drop near-identical OBB detections even if they have different classes.

        A fully overlapping spoon and fork can be mistakenly merged; do not use
        this heuristic as proof that two physical objects are absent.
        """
        kept = []
        for det in sorted(detections, key=lambda x: x.conf, reverse=True):
            is_duplicate = False
            for previous in kept:
                if polygon_iou(det.corners, previous.corners) < self.duplicate_iou:
                    continue
                area_ratio = min(polygon_area(det.corners), polygon_area(previous.corners)) / max(
                    polygon_area(det.corners), polygon_area(previous.corners), 1e-6)
                if area_ratio >= 0.55:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(det)
        return kept

    def _update_label(self, track: Track) -> None:
        items = list(track.history)
        counts = Counter(cls for cls, _ in items)
        weight = {}
        for cls, conf in items:
            weight[cls] = weight.get(cls, 0.0) + max(0.0, conf)
        if not weight:
            return
        winner = max(weight, key=weight.get)
        total = sum(weight.values())
        share = weight[winner] / max(total, 1e-6)
        if track.label is None:
            if counts[winner] >= self.min_votes and share >= self.new_label_share:
                track.label = winner
        elif winner != track.label:
            old = weight.get(track.label, 0.0)
            # Hysteresis: never switch on a single weaker frame.
            if (counts[winner] >= self.min_votes and
                    share >= max(self.new_label_share, 0.70) and
                    weight[winner] >= old * self.switch_ratio):
                track.label = winner

    def update(self, detections: list[Detection]) -> list[Track]:
        ds = self.deduplicate(detections)
        for track in self.tracks:
            track.seen_this_frame = False
            track.missed += 1

        # Greedy one-to-one matching by position/OBB, NOT predicted class.
        candidates = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(ds):
                overlap = polygon_iou(track.corners, det.corners)
                distance = float(np.linalg.norm(center(track.corners) - center(det.corners)))
                # Small motion gate relative to utensil thickness/length.
                gate = max(18.0, 1.25 * max(short_edge(track.corners), short_edge(det.corners)))
                if overlap >= 0.08 or distance <= gate:
                    similarity = 3.0 * overlap + max(0.0, 1.0 - distance / gate)
                    candidates.append((similarity, ti, di))
        candidates.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in candidates:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.tracks[ti].add(ds[di])
            self._update_label(self.tracks[ti])

        for di, det in enumerate(ds):
            if di in used_d:
                continue
            t = Track(track_id=self.next_id, corners=det.corners.copy(),
                      history=deque(maxlen=self.history_len))
            self.next_id += 1
            t.add(det)
            self.tracks.append(t)
            self._update_label(t)

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        # Never draw an old box when the object is not visible in this frame.
        return [t for t in self.tracks if t.seen_this_frame]

    def display_label(self, track: Track) -> tuple[Optional[int], float, str]:
        """Return label (or uncertain), smoothed raw confidence and vote metadata."""
        items = list(track.history)
        if track.label is None or not items:
            return None, 0.0, f"uncertain {len(items)}/{self.history_len}"
        current = [(cls, conf) for cls, conf in items if cls == track.label]
        total_weight = sum(conf for _, conf in items)
        own_weight = sum(conf for _, conf in current)
        if own_weight / max(total_weight, 1e-6) < self.maintain_share:
            return None, 0.0, "uncertain (class conflict)"
        avg_conf = own_weight / max(len(current), 1)
        return track.label, avg_conf, f"votes {len(current)}/{len(items)}"


def draw_stabilized(bgr: np.ndarray, tracks: list[Track], filt: OBBTemporalFilter,
                    names) -> np.ndarray:
    out = bgr.copy()
    for tr in tracks:
        label_id, avg_conf, vote_str = filt.display_label(tr)
        if label_id is None:
            text = f"#{tr.track_id} uncertain ({vote_str})"
            color = (0, 180, 255)  # orange
        else:
            name = names[int(label_id)] if isinstance(names, (dict, list)) else str(label_id)
            text = f"#{tr.track_id} {name} avg={avg_conf:.2f} ({vote_str})"
            color = (80, 220, 80)
        polygon = np.round(tr.corners).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [polygon], isClosed=True, color=color, thickness=2)
        x = int(np.min(tr.corners[:, 0]))
        y = int(np.min(tr.corners[:, 1]))
        x = max(0, min(out.shape[1] - 1, x))
        y = max(20, min(out.shape[0] - 1, y - 7))
        cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, color, 2, cv2.LINE_AA)
    return out


def main(args=None):
    # Keep the temporal filter independently testable without ROS/Ultralytics.
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from cv_bridge import CvBridge
    from ultralytics import YOLO

    class CutleryOBBStableViewer(Node):
        def __init__(self):
            super().__init__('cutlery_obb_stable_viewer')
            self.declare_parameter('image_topic', '/camera/color/image_raw')
            self.declare_parameter('output_topic', '/assist/perception/debug_image')
            self.declare_parameter('raw_topic', '/assist/perception/debug_raw')
            self.declare_parameter('model', '')
            self.declare_parameter('device', 'cpu')
            self.declare_parameter('conf', 0.15)  # collect candidates; vote before confirmation
            self.declare_parameter('imgsz', 960)
            self.declare_parameter('history', 7)
            self.declare_parameter('min_votes', 4)
            self.declare_parameter('duplicate_iou', 0.68)
            self.declare_parameter('switch_ratio', 1.55)
            self.declare_parameter('agnostic_nms', False)  # can remove a real overlapping utensil

            def param(name):
                return self.get_parameter(name).value

            model_file = str(param('model')).strip()
            if not model_file or not Path(model_file).is_file():
                raise FileNotFoundError(f'Pass -p model:=/absolute/path/to/best.pt; got {model_file!r}')
            self.model = YOLO(model_file)
            if self.model.task != 'obb':
                raise ValueError(f'Expected an OBB model, not {self.model.task!r}')
            self.device = str(param('device'))
            self.conf = float(param('conf'))
            self.imgsz = int(param('imgsz'))
            self.agnostic_nms = bool(param('agnostic_nms'))
            self.filt = OBBTemporalFilter(
                history=int(param('history')),
                min_votes=int(param('min_votes')),
                duplicate_iou=float(param('duplicate_iou')),
                switch_ratio=float(param('switch_ratio')),
            )
            self.bridge = CvBridge()
            self.last_log = 0.0
            self.last_err = 0.0
            self.names = self.model.names
            items = self.names.items() if isinstance(self.names, dict) else enumerate(self.names)
            self.class_ids = [int(i) for i, name in items if str(name).lower() in ('spoon', 'fork')]
            if not self.class_ids:
                raise ValueError(f'Model classes do not include spoon/fork: {self.names}')
            image_topic = str(param('image_topic'))
            stable_topic = str(param('output_topic'))
            raw_topic = str(param('raw_topic'))
            self.pub_stable = self.create_publisher(Image, stable_topic, 10)
            self.pub_raw = self.create_publisher(Image, raw_topic, 10)
            self.sub = self.create_subscription(Image, image_topic, self.on_image,
                                                qos_profile_sensor_data)
            self.get_logger().info(f'Model: {model_file}, classes={self.names}')
            self.get_logger().info(f'Input: {image_topic}')
            self.get_logger().info(f'Raw: {raw_topic} | Stabilized: {stable_topic}')
            self.get_logger().info(f'conf={self.conf}, imgsz={self.imgsz}, '
                                   f'window={self.filt.history_len}, votes={self.filt.min_votes}, '
                                   f'duplicate_iou={self.filt.duplicate_iou}, '
                                   f'agnostic_nms={self.agnostic_nms}')

        def on_image(self, msg: Image):
            try:
                bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                result = self.model.predict(
                    source=bgr, device=self.device, conf=self.conf,
                    imgsz=self.imgsz, classes=self.class_ids,
                    agnostic_nms=self.agnostic_nms, verbose=False,
                )[0]
                raw = result.plot(labels=True, conf=True)
                detections = []
                if result.obb is not None and len(result.obb) > 0:
                    corners = result.obb.xyxyxyxy.cpu().numpy()
                    ids = result.obb.cls.int().cpu().numpy()
                    scores = result.obb.conf.cpu().numpy()
                    detections = [Detection(xy.astype(np.float32), int(cls), float(conf))
                                  for xy, cls, conf in zip(corners, ids, scores)]
                visible_tracks = self.filt.update(detections)
                stable = draw_stabilized(bgr, visible_tracks, self.filt, self.names)
                for img, pub in [(raw, self.pub_raw), (stable, self.pub_stable)]:
                    out_msg = self.bridge.cv2_to_imgmsg(img, encoding='bgr8')
                    out_msg.header = msg.header
                    pub.publish(out_msg)

                now = time.monotonic()
                if now - self.last_log > 3.0:
                    texts = []
                    for t in visible_tracks:
                        cls, avg, votes = self.filt.display_label(t)
                        name = 'uncertain' if cls is None else self.names[int(cls)]
                        texts.append(f'#{t.track_id}:{name}:{avg:.2f} {votes}')
                    self.get_logger().info('tracks: ' + (', '.join(texts) or 'none'))
                    self.last_log = now
            except Exception as exc:
                now = time.monotonic()
                if now - self.last_err > 2.0:
                    self.get_logger().error(f'Frame processing failed: {exc}')
                    self.last_err = now

    rclpy.init(args=args)
    node = None
    try:
        node = CutleryOBBStableViewer()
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
