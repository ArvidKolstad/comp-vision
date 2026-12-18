"""Camera calibration from views of a flat checkerboard (Zhang 2000), via OpenCV.

Zhang's method: each view of the board (plane Z = 0) gives a homography H ~ K [r1 r2 t]; since r1
and r2 are orthonormal, every view gives two equations on K, so K has a closed form from >= 3
views. OpenCV then refines K, the distortion (k1, k2, p1, p2, k3) and every board pose with
Levenberg-Marquardt on the reprojection error of all corners, i.e. bundle adjustment with known
3D points.
"""

import cv2
import numpy as np


def make_board(cols, rows, square_px, margin_px=None):
    """Checkerboard image with cols x rows INNER corners, i.e. (cols + 1) x (rows + 1) squares,
    on a white margin (the detector needs a light border around the outer squares)."""
    margin = square_px if margin_px is None else margin_px
    ii, jj = np.indices((rows + 1, cols + 1))
    board = np.kron((ii + jj) % 2, np.ones((square_px, square_px))) * 255
    return np.pad(board, margin, constant_values=255).astype(np.uint8)


def board_points(cols, rows, square):
    """The inner corners in the board's own plane Z = 0, (cols * rows, 3), row by row as OpenCV
    orders them; square = side length of one square (sets the unit of the board poses)."""
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    return np.hstack([grid * square, np.zeros((len(grid), 1))]).astype(np.float32)


def detect_corners(gray, cols, rows):
    """Inner corners (cols * rows, 2) in pixels, or None. findChessboardCornersSB (sector-based)
    is more accurate than the classic detector and already gives sub-pixel positions."""
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, (cols, rows), flags=flags)
    return corners.reshape(-1, 2) if ok else None


def sharpness(gray):
    """Variance of the Laplacian: low for blurred images, whose corners are inaccurate."""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def calibrate(corners, image_size, cols, rows, square, max_err_factor=2.0, simple_dist=True):
    """K and distortion from detected corners of several views, in two passes:

        1. calibrate on all views,
        2. drop views whose RMS reprojection error is above max_err_factor * the median view
           (blurred or badly detected), and calibrate again on the rest.

    Distortion model (Brown-Conrady, as OpenCV), r^2 = x^2 + y^2 in normalised coordinates:
        x_d = x (1 + k1 r^2 + k2 r^4 + k3 r^6) + 2 p1 x y + p2 (r^2 + 2 x^2)   (y alike)
    simple_dist=True estimates only k1, k2 (k3 = p1 = p2 = 0). On the phone video the full model
    lowered the RMS by 0.002 px but made the edge correction lopsided (17 vs 31 px) and moved the
    principal point: the extra terms fit noise where the board was rarely seen (overfitting).

    corners : list of (cols * rows, 2) pixel arrays, image_size : (width, height).
    Returns a dict with K, dist (5,), rms (overall, pixels), per_view (pixels) and kept (bool mask).
    """
    obj = board_points(cols, rows, square)
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST if simple_dist else 0

    def run(views):
        rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
            [obj] * len(views), [c.astype(np.float32) for c in views], image_size, None, None,
            flags=flags)
        return rms, K, dist.ravel(), per_view.ravel()

    _, _, _, per_view = run(corners)
    kept = per_view <= max_err_factor * np.median(per_view)
    rms, K, dist, per_view_kept = run([c for c, k in zip(corners, kept) if k])
    return {"K": K, "dist": dist, "rms": rms, "per_view": per_view_kept, "kept": kept}
