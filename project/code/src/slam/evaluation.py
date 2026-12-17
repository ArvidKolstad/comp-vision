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


def match_frames(frames_a, frames_b):
    """Indices (ia, ib) of the frame ids that both trajectories have, so frames_a[ia] == frames_b[ib].

    Frames one side lost (or COLMAP could not register) are left out of the comparison.
    """
    _, ia, ib = np.intersect1d(frames_a, frames_b, return_indices=True)
    return ia, ib


def ate(C_est, C_ref):
    """Absolute trajectory error (Sturm et al. 2012) after the best Sim(3) alignment.

    C_est, C_ref: (3, n) camera centres of the same frames. Our path is moved onto the reference:
        (s, R, t) = umeyama(C_est, C_ref),   e_i = | C_ref_i - (s R C_est_i + t) |
        ATE = sqrt(mean(e_i^2))   (RMSE, in the reference's units)
    """
    s, R, t = umeyama(C_est, C_ref)
    C_aligned = apply_sim3(s, R, t, C_est)
    e = np.linalg.norm(C_ref - C_aligned, axis=0)
    return {"s": s, "R": R, "t": t, "C_aligned": C_aligned, "errors": e,
            "rmse": np.sqrt(np.mean(e**2)), "median": np.median(e), "max": e.max()}


def relative_motion(R_i, t_i, R_j, t_j):
    """Motion from camera i to camera j, in camera i's own coordinates: x_j = R_rel x_i + t_rel.

    With x = R X + t for both cameras, X = R_i^T (x_i - t_i) gives
        R_rel = R_j R_i^T,   t_rel = t_j - R_rel t_i,   and |t_rel| = |C_j - C_i|.
    Works on stacks: R (n, 3, 3), t (n, 3).
    """
    R_rel = R_j @ np.swapaxes(R_i, -1, -2)
    t_rel = t_j - np.einsum("nab,nb->na", R_rel, t_i)
    return R_rel, t_rel


def rpe(frames, R_est, t_est, R_ref, t_ref, delta, s):
    """Relative pose error (Sturm et al. 2012) and scale ratio over windows of delta frames.

    Inputs are the poses of the same frames (see match_frames), world-to-camera. For every frame i
    whose frame id + delta is also present (= j), compare the motions i -> j:
        rotation error    = angle of R_rel_ref^T R_rel_est                    (degrees)
        translation error = | s t_rel_est - t_rel_ref |                       (reference units)
        scale ratio       = s |t_rel_est| / |t_rel_ref|   (1 = no scale drift; noisy if the
                                                           camera hardly moved, e.g. turning on the spot)
    The motions are in camera i's own coordinates, so where each system put its world does not
    matter; only the global scale s (from the ATE alignment) is needed.
    """
    i = np.flatnonzero(np.isin(frames + delta, frames))
    j = np.searchsorted(frames, frames[i] + delta)
    Re, te = relative_motion(R_est[i], t_est[i], R_est[j], t_est[j])
    Rr, tr = relative_motion(R_ref[i], t_ref[i], R_ref[j], t_ref[j])
    rot = np.array([rotation_error_deg(a, b) for a, b in zip(Re, Rr)])
    trans = np.linalg.norm(s * te - tr, axis=1)
    ratio = s * np.linalg.norm(te, axis=1) / np.linalg.norm(tr, axis=1)
    return {"frame": frames[i], "rot_err_deg": rot, "trans_err": trans, "scale_ratio": ratio,
            "rot_rmse": np.sqrt(np.mean(rot**2)), "trans_rmse": np.sqrt(np.mean(trans**2))}


def anchored_drift(frames, R_est, t_est, R_ref, t_ref, scale_frames):
    """Total drift: distance between the two paths when they are pinned together at the first frame.

    Both paths are written in their own first camera's coordinates, p_k = R_0 (C_k - C_0), so they
    start at the same place looking the same way. The scale comes only from the start, as the
    distance travelled after scale_frames frames:
        s0 = |C_ref_m - C_ref_0| / |C_est_m - C_est_0|,   m = first frame with id >= frames[0] + scale_frames
        drift_k = | s0 p_est_k - p_ref_k |   (reference units)
    Nothing is fitted later on, so every error made after the start adds up in this curve.
    """
    m = np.searchsorted(frames, frames[0] + scale_frames)
    C_est, C_ref = camera_centres(R_est, t_est), camera_centres(R_ref, t_ref)
    p_est = R_est[0] @ (C_est - C_est[:, :1])
    p_ref = R_ref[0] @ (C_ref - C_ref[:, :1])
    s0 = np.linalg.norm(p_ref[:, m]) / np.linalg.norm(p_est[:, m])
    return np.linalg.norm(s0 * p_est - p_ref, axis=0), s0


def loop_gap(C):
    """Distance between the first and last camera centre of a (3, n) path. The video starts and
    ends at the same place, so this is the total drift, with no reference needed."""
    return np.linalg.norm(C[:, -1] - C[:, 0])
