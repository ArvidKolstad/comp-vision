"""Reprojection residuals, Jacobians, robust weights and the Schur complement solver for pose
refinement and bundle adjustment.

Residuals of N observations are stacked per point, r = (e_1x, e_1y, e_2x, e_2y, ...), in
normalised coordinates (multiply by f for pixels).
"""

import numpy as np
import scipy.sparse

from slam.geometry import skew, so3_exp
from slam.lm import levenberg_marquardt


def huber_weights(r, k):
    """IRLS weights of the Huber loss, per point s = |e_i|: 1 if s <= k, else k / s (repeated
    for both coordinates). Far-off points keep a bounded influence instead of a growing one."""
    s = np.linalg.norm(r.reshape(-1, 2), axis=1)
    return np.repeat(np.where(s <= k, 1.0, k / np.maximum(s, 1e-300)), 2)


def huber_cost(r, k):
    """Huber cost sum_i rho(|e_i|), rho(s) = s^2 if s <= k, else 2 k s - k^2."""
    s = np.linalg.norm(r.reshape(-1, 2), axis=1)
    return float(np.sum(np.where(s <= k, s**2, 2 * k * s - k**2)))


def pose_residual(pose, X, x):
    """Reprojection errors of N points for a camera pose (R, t):

        e_i = pi(R X_i + t) - x_i,    pi(a, b, c) = (a / c, b / c)

    X : (4, N) or (3, N) world points, x : (3, N) observed normalised points. Returns r : (2N,).
    """
    R, t = pose
    Xc = R @ X[:3] + t[:, None]
    return (Xc[:2] / Xc[2] - x[:2]).T.ravel()


def pose_jacobian(pose, X, x):
    """Jacobian of pose_residual for the update R <- exp([dw]_x) R, t <- t + dt, shape (2N, 6).

    With x_c = R X + t and exp([dw]_x) ~ I + [dw]_x:
        d x_c / d dw = -[R X]_x,    d x_c / d dt = I
    and the projection
        d pi / d x_c = [[1/c, 0, -a/c^2], [0, 1/c, -b/c^2]],   x_c = (a, b, c).
    Columns are (dw_x, dw_y, dw_z, dt_x, dt_y, dt_z).
    """
    R, t = pose
    RX = R @ X[:3]  # (3, N)
    a, b, c = RX + t[:, None]  # camera coordinates
    N = X.shape[1]
    D = np.zeros((N, 2, 3))  # d pi / d x_c for each point
    D[:, 0, 0] = 1 / c
    D[:, 0, 2] = -a / c**2
    D[:, 1, 1] = 1 / c
    D[:, 1, 2] = -b / c**2
    S = np.stack([-skew(p) for p in RX.T])  # (N, 3, 3), d x_c / d dw = -[R X_i]_x
    J = np.concatenate([D @ S, D], axis=2)  # (N, 2, 6)
    return J.reshape(2 * N, 6)


def pose_update(pose, d):
    """Apply a step d = (dw, dt): R <- exp([dw]_x) R keeps R a rotation, t <- t + dt."""
    R, t = pose
    return so3_exp(d[:3]) @ R, t + d[3:]


def refine_pose(R, t, X, x, f, huber_px=2.0, max_iter=20):
    """Refine a camera pose by minimising the (Huber-robust) reprojection error with own LM.

    X : (4, N) world points, x : (3, N) observed normalised points, f : focal length in pixels,
    so that huber_px is in pixels. huber_px=None gives plain least squares.
    Returns R, t and the LM log.
    """
    if huber_px is None:
        weight_fn = cost_fn = None
    else:
        k = huber_px / f
        weight_fn = lambda r: huber_weights(r, k)
        cost_fn = lambda r: huber_cost(r, k)
    (R, t), log = levenberg_marquardt(
        (R, t),
        residual_fn=lambda p: pose_residual(p, X, x),
        jacobian_fn=lambda p: pose_jacobian(p, X, x),
        update_fn=pose_update,
        weight_fn=weight_fn,
        cost_fn=cost_fn,
        max_iter=max_iter,
    )
    return R, t, log


def schur_solve(M, b, n_cam):
    """Solve M d = b for a bundle-adjustment system by first eliminating the points (Schur complement).

    The unknowns are ordered cameras first (n_cam numbers, 6 per free keyframe), then points
    (3 each). M (sparse) then has the arrow structure
        M = [[U,   W],      U : cameras x cameras, small
             [W^T, V]]      V : block-diagonal, one 3x3 block per point (no residual has two points)
    The second block row gives  d_p = V^-1 (b_p - W^T d_c).  Putting that into the first leaves the
    small reduced camera system
        (U - W V^-1 W^T) d_c = b_c - W V^-1 b_p
    V^-1 is cheap because each 3x3 block is inverted on its own. The result equals a direct solve
    of M d = b; only the work is smaller (n_cam x n_cam instead of the full size).
    """
    M = M.tocsr()
    n_pts = (M.shape[0] - n_cam) // 3
    U = M[:n_cam, :n_cam].toarray()
    W = M[:n_cam, n_cam:]

    # Diagonal 3x3 blocks of V: entry (a, c) of point j sits at row/column n_cam + 3 j + a / + c.
    j = np.arange(n_pts)
    rows = n_cam + 3 * j[:, None, None] + np.arange(3)[None, :, None]   # (n_pts, 3, 1)
    cols = n_cam + 3 * j[:, None, None] + np.arange(3)[None, None, :]   # (n_pts, 1, 3)
    rows, cols = np.broadcast_arrays(rows, cols)
    V = np.asarray(M[rows.ravel(), cols.ravel()]).reshape(n_pts, 3, 3)
    # V^-1 as a sparse block-diagonal matrix: block j in block-row j, block-column j.
    V_inv = scipy.sparse.bsr_matrix((np.linalg.inv(V), j, np.arange(n_pts + 1)),
                                    shape=(3 * n_pts, 3 * n_pts))

    b_c, b_p = b[:n_cam], b[n_cam:]
    WV_inv = W @ V_inv
    S = U - (WV_inv @ W.T).toarray()          # reduced camera system, n_cam x n_cam
    d_c = np.linalg.solve(S, b_c - WV_inv @ b_p)
    d_p = V_inv @ (b_p - W.T @ d_c)
    return np.concatenate([d_c, d_p])
