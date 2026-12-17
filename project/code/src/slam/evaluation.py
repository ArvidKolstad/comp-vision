"""Comparing estimated poses with a reference (ground truth or COLMAP)."""

import warnings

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


def camera_centres(R, t):
    """Camera centres C = -R^T t of world-to-camera poses (R: (n, 3, 3), t: (n, 3)), as (3, n).

    From x_cam = R X + t: the centre is the world point that lands at the camera origin, 0 = R C + t.
    """
    return -np.einsum("nji,nj->in", R, t)


def umeyama(X, Y, min_sv_ratio=1e-3):
    """Similarity transform (s, R, t) that best maps the points X onto Y (Umeyama 1991):

        minimise  sum_i | Y_i - (s R X_i + t) |^2   over scale s, rotation R (det R = +1), t

    X, Y: (3, n) corresponding points, e.g. our camera centres and the reference ones. Closed form:
        centre both sets:  X' = X - mean(X),  Y' = Y - mean(Y)
        H = Y' X'^T / n = U D V^T                     (SVD of the cross-covariance)
        R = U S V^T,  S = diag(1, 1, det(U) det(V))   (S turns a mirror image into a rotation)
        s = sum_i Y'_i . (R X'_i) / sum_i |X'_i|^2    (1D least-squares fit of the size)
        t = mean(Y) - s R mean(X)                     (puts the two centres of mass on each other)
    Points on a line can be spun about that line without changing the fit, so R is then not
    determined: warn when the second singular value is tiny compared with the first.
    """
    mu_x = X.mean(axis=1, keepdims=True)
    mu_y = Y.mean(axis=1, keepdims=True)
    Xc, Yc = X - mu_x, Y - mu_y
    U, D, Vt = np.linalg.svd(Yc @ Xc.T / X.shape[1])
    if D[1] < min_sv_ratio * D[0]:
        warnings.warn("points are (almost) on a line: the rotation about it is not determined")
    S = np.diag([1.0, 1.0, np.linalg.det(U) * np.linalg.det(Vt)])
    R = U @ S @ Vt
    s = np.sum(Yc * (R @ Xc)) / np.sum(Xc**2)
    t = mu_y[:, 0] - s * R @ mu_x[:, 0]
    return s, R, t


def apply_sim3(s, R, t, X):
    """Map (3, n) points with the similarity transform X -> s R X + t."""
    return s * R @ X + t[:, None]
