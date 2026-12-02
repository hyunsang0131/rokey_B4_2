#!/usr/bin/env python3
# 은상 cobot2_tableware_vision_v23/ros_debug/temporal_filter.py 그대로 복사 (12-01, assist_detection 안정화용). 고치지 말고 원본과 맞출 것
"""ROS-independent mask-based multi-object association and temporal scene filter.

Input detections have the per-frame object JSON fields plus a binary mask.
A returned stable object is a DEBUG position estimate, never a grasp point.
No robot control or ROS imports.  Requires numpy and OpenCV.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional
import math
import numpy as np
import cv2


def _bbox_iou(a, b):
    left = max(float(a[0]), float(b[0]))
    top = max(float(a[1]), float(b[1]))
    right = min(float(a[2]), float(b[2]))
    bottom = min(float(a[3]), float(b[3]))
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(a[2])-float(a[0])) * max(0.0, float(a[3])-float(a[1]))
    area_b = max(0.0, float(b[2])-float(b[0])) * max(0.0, float(b[3])-float(b[1]))
    return inter / (area_a + area_b - inter + 1e-9)


def _mask_iou(a: np.ndarray, b: np.ndarray):
    both = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    return both / union if union else 0.0


def _center(box):
    return np.asarray([(float(box[0])+float(box[2]))*0.5,
                       (float(box[1])+float(box[3]))*0.5], dtype=float)


def _mask_small(mask: np.ndarray) -> np.ndarray:
    # Conservative downsampling for fast per-frame mask overlap association.
    h, w = mask.shape
    new_w = max(32, min(160, round(w / max(h, w) * 160)))
    new_h = max(32, min(160, round(h / max(h, w) * 160)))
    return cv2.resize(mask.astype(np.uint8), (new_w, new_h),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


@dataclass
class _Track:
    tid: int
    last: dict
    small_mask: np.ndarray
    ext_id: Optional[int]
    history: deque = field(default_factory=deque)
    missed: int = 0
    last_stamp: int = 0
    confidence_ema: Optional[float] = None
    ambiguous_until: int = 0
    mask_history: deque = field(default_factory=deque)


class TemporalInstanceFilter:
    """Windowed multi-object filter; associations combine mask, box, center and depth.

    External ByteTrack IDs are used only as a *hint*, not as ground truth.
    No stale/missing objects are published as stable.  The tracking state is
    reset whenever the caller says the camera is not stationary.
    """

    def __init__(self, window=5, min_hits=4, min_class_votes=3,
                 min_class_score_ratio=0.65, ema_alpha=0.3,
                 max_missing=6, max_center_spread_px=35.0,
                 max_xyz_inlier_radius_m=0.040, max_xyz_spread_m=0.025,
                 min_depth_ratio=0.20, max_depth_spread_m=0.080,
                 max_gap_sec=2.0, overlap_warning_ratio=0.55):
        self.window = int(window)
        self.min_hits = int(min_hits)
        if not 2 <= self.min_hits <= self.window:
            raise ValueError('Require 2 <= min_hits <= window')
        self.min_class_votes = int(min_class_votes)
        self.min_class_score_ratio = float(min_class_score_ratio)
        self.ema_alpha = float(ema_alpha)
        self.max_missing = int(max_missing)
        self.max_center_spread_px = float(max_center_spread_px)
        self.max_xyz_inlier_radius_m = float(max_xyz_inlier_radius_m)
        self.max_xyz_spread_m = float(max_xyz_spread_m)
        self.min_depth_ratio = float(min_depth_ratio)
        self.max_depth_spread_m = float(max_depth_spread_m)
        self.max_gap_ns = int(float(max_gap_sec) * 1e9)
        self.overlap_warning_ratio = float(overlap_warning_ratio)
        self.tracks: dict[int, _Track] = {}
        self.next_id = 0
        self.frame_idx = 0
        self.last_stamp_ns = None

    def reset(self):
        self.tracks.clear()
        self.frame_idx = 0
        self.last_stamp_ns = None
        # Do not reuse IDs across resets within one process.

    def _match_score(self, track: _Track, det: dict):
        box_a = track.last['bbox_xyxy']
        box_b = det['bbox_xyxy']
        ba = _bbox_iou(box_a, box_b)
        ma = _mask_iou(track.small_mask, det['_small_mask'])
        a, b = _center(box_a), _center(box_b)
        distance = float(np.linalg.norm(a-b))
        scale = max(20.0, float(np.linalg.norm(
            np.asarray([box_a[2]-box_a[0], box_a[3]-box_a[1]], dtype=float))))
        if distance > max(75.0, 0.8 * scale):
            return None
        if ma < 0.03 and ba < 0.08:
            return None
        near_score = max(0.0, 1.0 - distance / max(35.0, 0.65 * scale))
        z_score = 0.5
        if track.last.get('valid') and det.get('valid'):
            za = track.last.get('camera_xyz_m')
            zb = det.get('camera_xyz_m')
            if za is not None and zb is not None:
                dz = abs(float(za[2])-float(zb[2]))
                # A far-away different-depth object should not inherit this track.
                if dz > 0.12:
                    return None
                z_score = max(0.0, 1.0 - dz / 0.08)
        score = 0.48 * ma + 0.24 * ba + 0.18 * near_score + 0.10 * z_score
        if track.ext_id is not None and det.get('external_track_id') == track.ext_id:
            score += 0.10  # hint, still subject to geometry gate
        return score

    def _new_track(self, det, stamp):
        tid = self.next_id
        self.next_id += 1
        t = _Track(tid=tid, last=det, small_mask=det['_small_mask'],
                   ext_id=det.get('external_track_id'),
                   history=deque(maxlen=self.window), last_stamp=stamp)
        t.history.append(det)
        t.mask_history = deque(maxlen=self.window)
        t.mask_history.append((det['_smooth_mask'], _center(det['bbox_xyxy'])))
        t.confidence_ema = float(det['confidence'])
        self.tracks[tid] = t
        return t

    def _update_track(self, tr, det, stamp):
        tr.last = det
        tr.small_mask = det['_small_mask']
        tr.ext_id = det.get('external_track_id')
        tr.last_stamp = stamp
        tr.missed = 0
        tr.history.append(det)
        tr.mask_history.append((det['_smooth_mask'], _center(det['bbox_xyxy'])))
        tr.confidence_ema = (self.ema_alpha * float(det['confidence']) +
                              (1-self.ema_alpha)*float(tr.confidence_ema))

    def smoothed_mask(self, track_id: int, current_mask: np.ndarray,
                      min_fraction: float = 0.60) -> np.ndarray:
        """Per-pixel vote of 5 masks aligned to the CURRENT bounding-box center.

        Guardrails prevent thin objects vanishing or giant masks growing. Only
        for already-stable tracks, and only a debug segmentation visualization.
        """
        tr = self.tracks.get(int(track_id))
        if tr is None:
            return np.asarray(current_mask, dtype=np.uint8)
        snapshots = [v for v in tr.mask_history if v is not None]
        if len(snapshots) < self.min_hits:
            return np.asarray(current_mask, dtype=np.uint8)
        current_center = _center(tr.last['bbox_xyxy'])
        small_h, small_w = snapshots[-1][0].shape
        full_h, full_w = current_mask.shape
        sx, sy = small_w/full_w, small_h/full_h
        aligned = []
        for small, center in snapshots:
            if small.shape != (small_h, small_w):
                return np.asarray(current_mask, dtype=np.uint8)
            delta = current_center-center
            affine = np.float32([[1, 0, float(delta[0])*sx],
                                 [0, 1, float(delta[1])*sy]])
            aligned.append(cv2.warpAffine(
                small, affine, (small_w, small_h), flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0))
        thresh = int(math.ceil(float(min_fraction)*len(aligned)))
        voted = (np.sum(np.stack(aligned, axis=0), axis=0) >= thresh).astype(np.uint8)
        up = cv2.resize(voted, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        raw_count = int(np.count_nonzero(current_mask))
        smooth_count = int(np.count_nonzero(up))
        if raw_count < 1 or smooth_count < max(8, int(raw_count*0.55)) or \
                smooth_count > int(raw_count*1.45):
            return np.asarray(current_mask, dtype=np.uint8)
        return up

    def _stabilize(self, tr, ambiguous):
        items = [v for v in tr.history if v is not None]
        # Require n detections in last window AND this track observed now.
        if len(tr.history) < self.window or len(items) < self.min_hits:
            return None, 'not_enough_frames'
        if ambiguous:
            return None, 'ambiguous_overlap_or_id'
        if any(v is None for v in list(tr.history)[-1:]):
            return None, 'not_observed_now'
        centers = np.array([_center(v['bbox_xyxy']) for v in items], dtype=float)
        center_spread = float(np.max(np.linalg.norm(centers-np.median(centers, axis=0), axis=1)))
        if center_spread > self.max_center_spread_px:
            return None, 'object_or_camera_moving'
        # Sudden large mask-area changes can indicate hand occlusion, merged
        # instances or unstable polygon boundaries. Never extrapolate through it.
        areas = [max(1, float(v['mask_pixels'])) if 'mask_pixels' in v
                 else max(1, (v['bbox_xyxy'][2]-v['bbox_xyxy'][0]) *
                          (v['bbox_xyxy'][3]-v['bbox_xyxy'][1])) for v in items]
        med_area = float(np.median(areas))
        if (float(areas[-1]) < 0.55*med_area or
                float(areas[-1]) > 1.7*med_area):
            return None, 'mask_area_jump_or_occlusion'
        scores: dict[str, float] = {}
        votes = Counter()
        for v in items:
            label = str(v['class'])
            votes[label] += 1
            scores[label] = scores.get(label, 0.0) + float(v['confidence'])
        chosen = max(scores, key=scores.get)
        share = scores[chosen] / max(1e-8, sum(scores.values()))
        if votes[chosen] < self.min_class_votes or share < self.min_class_score_ratio:
            return None, 'class_ambiguous'

        valid = []
        for v in items:
            if not v.get('valid', False):
                continue
            if v.get('camera_xyz_m') is None:
                continue
            if float(v.get('valid_ratio', 0.0)) < self.min_depth_ratio:
                continue
            if float(v.get('depth_spread_m', float('inf'))) > self.max_depth_spread_m:
                continue
            p = np.asarray(v['camera_xyz_m'], dtype=float)
            if p.shape == (3,) and np.all(np.isfinite(p)):
                valid.append(p)
        if len(valid) < self.min_hits:
            return None, 'not_enough_valid_depth_frames'
        xyz = np.stack(valid)
        med = np.median(xyz, axis=0)
        inlier = np.linalg.norm(xyz-med, axis=1) <= self.max_xyz_inlier_radius_m
        if int(np.count_nonzero(inlier)) < self.min_hits:
            return None, 'xyz_outliers'
        xyz_inliers = xyz[inlier]
        med = np.median(xyz_inliers, axis=0)
        jitter = float(np.max(np.linalg.norm(xyz_inliers-med, axis=1)))
        if jitter > self.max_xyz_spread_m:
            return None, 'xyz_unstable'

        last = items[-1]
        out = {k: v for k, v in last.items() if not k.startswith('_')}
        out.update({
            'id': int(tr.tid),  # zero-based; MONO16 instance map = id+1
            'track_id': int(tr.tid),
            'source_detection_id': int(last['id']),
            'class': chosen,
            'confidence': round(float(tr.confidence_ema), 4),
            'raw_confidence': round(float(last['confidence']), 4),
            'class_vote_ratio': round(float(share), 3),
            'class_votes': dict(votes),
            'hits_in_window': len(items),
            'window_size': self.window,
            'xyz_samples_used': int(xyz_inliers.shape[0]),
            'xyz_jitter_m': round(jitter, 5),
            'camera_xyz_m': [round(float(v), 5) for v in med],
            'valid': True,
            'stable': True,
            'debug_only': True,
            # The latest frame's base coordinates cannot be reused after changing Camera XYZ.
            'base_xyz_m': None,
            'base_xyz_mm': None,
        })
        return out, 'stable'

    def update(self, detections, masks, stamp_ns, stationary=True):
        """Update state. Returns (stable_objects, all_current_candidates).

        All masks must be full-size numpy arrays corresponding to detections.
        Detected objects are associated even when their class changes.
        """
        stamp_ns = int(stamp_ns)
        if not stationary:
            self.reset()
            return [], []
        if self.last_stamp_ns is not None:
            dt = stamp_ns - self.last_stamp_ns
            if dt <= 0 or dt > self.max_gap_ns:
                self.reset()
        self.last_stamp_ns = stamp_ns
        self.frame_idx += 1
        if len(detections) != len(masks):
            raise ValueError('detections and masks must have the same length')
        dets = []
        for det, mask in zip(detections, masks):
            d = dict(det)
            d['_small_mask'] = _mask_small(np.asarray(mask, dtype=np.uint8))
            # Preserve enough detail for optional mask voting without keeping
            # full-resolution copies of every instance across all frames.
            hh, ww = mask.shape
            factor = min(1.0, 480.0/max(hh, ww))
            d['_smooth_mask'] = cv2.resize(
                np.asarray(mask, dtype=np.uint8),
                (max(1, round(ww*factor)), max(1, round(hh*factor))),
                interpolation=cv2.INTER_NEAREST)
            dets.append(d)

        matches = []
        # Candidate pairs and runner-ups: a near tie is an ID-switch risk.
        pairs = []
        scored_by_det = {i: [] for i in range(len(dets))}
        for tid, tr in self.tracks.items():
            for j, det in enumerate(dets):
                score = self._match_score(tr, det)
                if score is not None:
                    pairs.append((float(score), tid, j))
                    scored_by_det[j].append((float(score), tid))
        used_tracks, used_dets = set(), set()
        for score, tid, j in sorted(pairs, key=lambda v: v[0], reverse=True):
            if tid in used_tracks or j in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(j)
            matches.append((tid, j))
        current = {}
        for tid, j in matches:
            tr = self.tracks[tid]
            contenders = sorted(scored_by_det[j], reverse=True)
            if len(contenders) >= 2 and contenders[0][0]-contenders[1][0] < 0.055:
                tr.ambiguous_until = max(tr.ambiguous_until, self.frame_idx + self.window - 1)
            self._update_track(tr, dets[j], stamp_ns)
            current[tid] = j
        for tid, tr in list(self.tracks.items()):
            if tid in used_tracks:
                continue
            tr.history.append(None)
            tr.mask_history.append(None)
            tr.missed += 1
            if tr.missed > self.max_missing:
                del self.tracks[tid]
        for j, det in enumerate(dets):
            if j not in used_dets:
                tr = self._new_track(det, stamp_ns)
                current[tr.tid] = j

        # Detect masks that occupy essentially the same pixels, indicating
        # a merged/duplicate segmentation. Suppress both tracks temporarily.
        ambiguous_ids = set()
        for ta, ia in current.items():
            for tb, ib in current.items():
                if ta >= tb:
                    continue
                ma = dets[ia]['_small_mask']
                mb = dets[ib]['_small_mask']
                smaller = min(int(ma.sum()), int(mb.sum()))
                overlap_ratio = (int(np.count_nonzero(ma & mb)) / smaller) if smaller else 0.0
                if overlap_ratio >= self.overlap_warning_ratio:
                    ambiguous_ids.update((ta, tb))
                    self.tracks[ta].ambiguous_until = self.frame_idx + self.window - 1
                    self.tracks[tb].ambiguous_until = self.frame_idx + self.window - 1

        stable, candidates = [], []
        for tid, j in sorted(current.items()):
            tr = self.tracks[tid]
            ambiguous = tid in ambiguous_ids or self.frame_idx <= tr.ambiguous_until
            obj, reason = self._stabilize(tr, ambiguous)
            candidates.append({
                'track_id': tid,
                'source_detection_id': int(dets[j]['id']),
                'class_raw': str(dets[j]['class']),
                'confidence_raw': float(dets[j]['confidence']),
                'hits_in_window': sum(1 for x in tr.history if x is not None),
                'stable': obj is not None,
                'status': reason,
            })
            if obj is not None:
                stable.append(obj)
        return stable, candidates
