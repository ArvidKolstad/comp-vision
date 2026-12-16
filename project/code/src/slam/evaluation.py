"""Comparing estimated poses with a reference (ground truth or COLMAP)."""

import numpy as np


def rotation_error_deg(R, R_true):
    """Angle of the rotation R_true^T R that takes R_true to R, from trace = 1 + 2 cos(angle)."""
    return np.degrees(np.arccos(np.clip((np.trace(R_true.T @ R) - 1) / 2, -1.0, 1.0)))


def direction_error_deg(t, t_true):
    """Angle between two translation directions (monocular scale is unknown)."""
    c = t @ t_true / (np.linalg.norm(t) * np.linalg.norm(t_true))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def relative_pose(R_wa, p_a, R_wb, p_b):
    """Pose (R, t) of camera b relative to camera a, x_b = R x_a + t, from camera-to-world poses.

    x_world = R_wa x_a + p_a and x_b = R_wb^T (x_world - p_b) give
        R = R_wb^T R_wa,   t = R_wb^T (p_a - p_b)
    """
    return R_wb.T @ R_wa, R_wb.T @ (p_a - p_b)
