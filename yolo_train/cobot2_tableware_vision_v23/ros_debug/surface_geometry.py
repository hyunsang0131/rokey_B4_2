#!/usr/bin/env python3
"""Click-pixel depth and robust local 3D plane geometry (no ROS dependencies).

All points and depths are in meters, in the REALSENSE COLOR OPTICAL frame:
+X image right, +Y image down, +Z away from camera. These numbers are not robot BASE
coordinates and not independently validated grasp poses.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


def pixel_to_xyz(u: int, v: int, z_m: float, k) -> np.ndarray:
    fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
    if fx <= 0 or fy <= 0 or not np.isfinite(z_m) or z_m <= 0:
        raise ValueError('Invalid intrinsics or depth')
    return np.asarray([(u-cx)*z_m/fx, (v-cy)*z_m/fy, z_m], dtype=np.float64)


def get_clicked_depth(depth_m: np.ndarray, ids: np.ndarray, u: int, v: int,
                      code: int, radius: int = 3,
                      z_min: float = 0.12, z_max: float = 2.0) -> dict:
    """Return raw Z, robust 3x3/7x7 median Z and deprojection pixel.

    If the exact pixel is valid and agrees with the mask-neighborhood median,
    preserve that Z so clicking different surface pixels gives different heights.
    Otherwise substitute the local median, explicitly reporting the fallback.
    """
    h, w = depth_m.shape
    if not (0 <= u < w and 0 <= v < h and int(ids[v, u]) == code):
        raise ValueError('Clicked point is outside selected mask')
    z = float(depth_m[v, u])
    raw_ok = np.isfinite(z) and z_min <= z <= z_max
    x1, x2 = max(0, u-radius), min(w, u+radius+1)
    y1, y2 = max(0, v-radius), min(h, v+radius+1)
    patch = depth_m[y1:y2, x1:x2]
    same_mask = ids[y1:y2, x1:x2] == code
    good = same_mask & np.isfinite(patch) & (patch >= z_min) & (patch <= z_max)
    values = patch[good]
    if values.size == 0:
        raise ValueError('No valid depth near this clicked pixel')
    med = float(np.median(values))
    use_raw = bool(raw_ok and abs(z - med) <= 0.012)
    return {
        'raw_z_m': round(z, 6) if raw_ok else None,
        'selected_z_m': z if use_raw else med,
        'depth_source': 'raw_pixel' if use_raw else 'masked_neighborhood_median',
        'support_pixels': int(values.size),
    }


def _backproject_dense(us, vs, z, k):
    fx, fy, cx, cy = float(k[0]), float(k[4]), float(k[2]), float(k[5])
    if fx <= 0 or fy <= 0:
        raise ValueError('Invalid intrinsics')
    return np.column_stack(((us - cx) / fx * z, (vs - cy) / fy * z, z))


def robust_plane(points: np.ndarray, threshold_m: float = 0.005,
                 trials: int = 100, min_inliers: int = 70,
                 min_inlier_ratio: float = 0.55,
                 max_rms_m: float = 0.005) -> Optional[dict]:
    """RANSAC plane followed by SVD refinement; normal faces the camera (-Z).

    A plane of almost collinear points (e.g. a very thin fork handle) is rejected;
    its 3D surface tilt cannot be robustly inferred from one depth view.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < min_inliers:
        return None
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < min_inliers:
        return None
    rng = np.random.default_rng(1647)
    best = None
    best_count = 0
    best_error = float('inf')
    for _ in range(trials):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b-a, c-a)
        length = float(np.linalg.norm(n))
        if length < 1e-9:
            continue
        n /= length
        residual = np.abs((pts-a) @ n)
        inliers = residual < threshold_m
        count = int(np.count_nonzero(inliers))
        if count < min_inliers:
            continue
        err = float(np.median(residual[inliers]))
        if count > best_count or (count == best_count and err < best_error):
            best, best_count, best_error = inliers, count, err
    if best is None or best_count / len(pts) < min_inlier_ratio:
        return None
    inlier_points = pts[best]
    xy_cov = np.cov(inlier_points[:, :2], rowvar=False)
    eigvals = np.linalg.eigvalsh(xy_cov)
    # Guard against a 1D line: many surface orientations fit an ideal line.
    if eigvals[1] <= 1e-11 or eigvals[0] / eigvals[1] < 0.008:
        return None
    centroid = np.mean(inlier_points, axis=0)
    _, _, vt = np.linalg.svd(inlier_points-centroid, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    if normal[2] > 0:
        normal = -normal
    rms = float(np.sqrt(np.mean(((inlier_points-centroid) @ normal)**2)))
    if rms > max_rms_m:
        return None
    optical_tilt_deg = math.degrees(math.acos(float(np.clip(-normal[2], -1, 1))))
    return {
        'normal': normal,
        'centroid': centroid,
        'inliers': int(len(inlier_points)),
        'sample_count': int(len(pts)),
        'inlier_ratio': float(len(inlier_points)/len(pts)),
        'rms_mm': 1000.0*rms,
        'tilt_to_optical_deg': optical_tilt_deg,
    }


def local_plane_from_depth(depth_m: np.ndarray, ids: np.ndarray, u: int, v: int,
                           k, code: int, radius: int,
                           anchor_z: float | None = None,
                           min_inliers: int = 70) -> Optional[dict]:
    """Fit local tangent plane from Depth pixels with the SAME instance code.

    code==0 is background and may be used as a TABLE reference only when the user
    explicitly clicks a flat empty section of the table.
    """
    h, w = depth_m.shape
    xa, xb = max(0, u-radius), min(w, u+radius+1)
    ya, yb = max(0, v-radius), min(h, v+radius+1)
    patch = depth_m[ya:yb, xa:xb]
    same = ids[ya:yb, xa:xb] == code
    valid = same & np.isfinite(patch) & (patch >= 0.12) & (patch <= 2.0)
    if anchor_z is not None:
        valid &= np.abs(patch - anchor_z) <= 0.035
    vv, uu = np.nonzero(valid)
    if len(uu) < min_inliers:
        return None
    us, vs = uu.astype(np.float64) + xa, vv.astype(np.float64) + ya
    zs = patch[valid].astype(np.float64)
    if len(zs) > 2500:
        take = np.linspace(0, len(zs)-1, 2500, dtype=int)
        us, vs, zs = us[take], vs[take], zs[take]
    pts = _backproject_dense(us, vs, zs, k)
    return robust_plane(pts, min_inliers=min_inliers)


def signed_height_above_plane(point_xyz: np.ndarray, plane: dict) -> float:
    """Height in meters along the plane's CAMERA-FACING normal.

    Only meaningful if plane is the real table and its normal points toward the
    object above it. No robot BASE/vertical frame is needed for signed distance.
    """
    return float(np.dot(plane['normal'], point_xyz-plane['centroid']))


def relative_plane_angle_deg(a: dict, b: dict) -> float:
    return math.degrees(math.acos(float(np.clip(
        abs(np.dot(a['normal'], b['normal'])), -1.0, 1.0))))


def two_point_optical_slope(a: np.ndarray, b: np.ndarray) -> dict:
    """Slope along clicked A->B in camera optical XY; NOT gripper yaw/pose."""
    delta = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    horiz = float(np.linalg.norm(delta[:2]))
    if horiz < 0.004:
        raise ValueError('A and B must be at least 4mm apart in camera XY')
    return {
        'delta_xyz_m': [float(v) for v in delta],
        'delta_z_mm': float(delta[2]*1000.0),
        'camera_xy_distance_mm': horiz*1000.0,
        'slope_deg_along_A_B': math.degrees(math.atan2(float(delta[2]), horiz)),
    }


def elongated_mask_axis_image_deg(ids: np.ndarray, code: int,
                                  max_points: int = 5000) -> Optional[dict]:
    """2D principal-axis direction for long objects like forks/spoons.

    Angle is in the CAMERA IMAGE (u right, v down), modulo 180 degrees. It is
    NOT the 3D gripper yaw, and nonelongated masks deliberately return None.
    """
    vs, us = np.nonzero(ids == code)
    if len(us) < 80:
        return None
    if len(us) > max_points:
        idx = np.linspace(0, len(us)-1, max_points, dtype=int)
        us, vs = us[idx], vs[idx]
    uv = np.column_stack((us, vs)).astype(np.float64)
    cov = np.cov(uv, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[-1] < 25.0 or eigvals[-2] <= 0:
        return None
    ratio = float(eigvals[-1] / eigvals[-2])
    if ratio < 3.5:
        return None
    vec = eigvecs[:, -1]
    angle = float(np.degrees(np.arctan2(vec[1], vec[0])) % 180)
    return {'image_long_axis_deg': round(angle, 2),
            'elongation_ratio': round(ratio, 2)}
