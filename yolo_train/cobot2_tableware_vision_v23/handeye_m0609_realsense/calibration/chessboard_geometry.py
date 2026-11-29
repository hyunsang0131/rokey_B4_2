#!/usr/bin/env python3
"""Pure OpenCV helpers for a *printed square* chessboard (no ArUco markers).

All board coordinates are in meters. X follows increasing detected corner
columns and Y follows increasing rows. The board is planar (Z=0).
"""
import cv2
import numpy as np


def object_points(squares_x: int, squares_y: int, square_mm: float):
    if squares_x < 4 or squares_y < 4:
        raise ValueError('Use at least 4 squares along each axis (>=3 inner corners).')
    if not 0 < square_mm < 1000:
        raise ValueError('square_mm must be a positive physical side length in mm.')
    nx, ny = squares_x - 1, squares_y - 1
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    pts = np.zeros((nx * ny, 3), dtype=np.float64)
    pts[:, :2] = np.column_stack((xs.ravel(), ys.ravel())) * (square_mm / 1000.0)
    return pts.reshape(-1, 1, 3)



def has_checkerboard_quadrants(gray, corners, squares_x, squares_y):
    """Reject chessboard patterns using edge/non-chessboard points.

    Some OpenCV SB versions may accept part of an outer square boundary as an
    additional inner corner. A true checkerboard junction must have two dark
    and two bright quadrants in an alternating pattern.
    """
    nx, ny = squares_x - 1, squares_y - 1
    pts = np.asarray(corners, dtype=np.float64).reshape(ny, nx, 2)
    h, w = gray.shape
    positions = [(0,0), (0,nx-1), (ny-1,0), (ny-1,nx-1), (ny//2,nx//2)]
    for i,j in positions:
        p = pts[i,j]
        ux = pts[i, j+1]-p if j+1<nx else p-pts[i,j-1]
        uy = pts[i+1,j]-p if i+1<ny else p-pts[i-1,j]
        if np.linalg.norm(ux) < 5 or np.linalg.norm(uy) < 5:
            return False
        # Four samples are each ~one quarter of a cell from the corner.
        intensities = []
        for sx, sy in ((-1,-1), (-1,1), (1,-1), (1,1)):
            q = p + 0.23*sx*ux + 0.23*sy*uy
            xi, yi = np.rint(q).astype(int)
            if xi < 2 or yi < 2 or xi>=w-2 or yi>=h-2:
                return False
            intensities.append(float(np.median(gray[yi-2:yi+3, xi-2:xi+3])))
        a,b,c,d = intensities  # diagonals (a,d) vs (b,c)
        diag1,diag2=(a+d)/2.0,(b+c)/2.0
        contrast = abs(diag1-diag2)
        if contrast < 20:
            return False
        if abs(a-d)>max(50, 0.75*contrast) or abs(b-c)>max(50, 0.75*contrast):
            return False
    return True

def detect_corners(image_bgr, squares_x: int, squares_y: int):
    """Return corners (N,1,2) with full checkerboard detection, or None.

    Prefer findChessboardCornersSB when present; otherwise use traditional
    OpenCV detection + cornerSubPix refinement. All *inner* corners are required.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    pattern = (squares_x - 1, squares_y - 1)
    corners = None
    if hasattr(cv2, 'findChessboardCornersSB'):
        # Available in OpenCV 4.6 and later. SB already returns subpixel points.
        ok, found = cv2.findChessboardCornersSB(gray, pattern, flags=0)
        if ok and has_checkerboard_quadrants(gray, found, squares_x, squares_y):
            corners = found
    if corners is None:
        flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, found = cv2.findChessboardCorners(gray, pattern, flags=flags)
        if ok:
            refined = cv2.cornerSubPix(
                gray, found, (7, 7), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001),
            )
            if has_checkerboard_quadrants(gray, refined, squares_x, squares_y):
                corners = refined
    if corners is None or len(corners) != pattern[0] * pattern[1]:
        return None
    return np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 1, 2)


def estimate_pose(obj_pts, corners, camera_matrix, distortion):
    """Return (T_camera_board, RMSE pixels) or raise ValueError."""
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    D = np.asarray(distortion, dtype=np.float64).reshape(-1, 1)
    obj = np.ascontiguousarray(obj_pts, dtype=np.float64).reshape(-1, 1, 3)
    img = np.ascontiguousarray(corners, dtype=np.float64).reshape(-1, 1, 2)
    if len(img) != len(obj):
        raise ValueError('number of detected corners does not match configured board')
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('solvePnP failed')
    R, _ = cv2.Rodrigues(rvec)
    if float(tvec[2]) <= 0:
        raise ValueError('Board is behind the camera (invalid PnP solution)')
    reproj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    rmse = float(np.sqrt(np.mean(np.sum((reproj.reshape(-1, 2) - img.reshape(-1, 2))**2, axis=1))))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    return T, rmse
