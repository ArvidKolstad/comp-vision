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


def projection_derivative(Xc):
    """d pi / d x_c for points in camera coordinates Xc (N, 3), shape (N, 2, 3):

        pi(a, b, c) = (a / c, b / c)   ->   [[1/c, 0, -a/c^2], [0, 1/c, -b/c^2]]
    """
    a, b, c = Xc.T
    D = np.zeros((len(Xc), 2, 3))
    D[:, 0, 0] = 1 / c
    D[:, 0, 2] = -a / c**2
    D[:, 1, 1] = 1 / c
    D[:, 1, 2] = -b / c**2
    return D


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
    D = projection_derivative((RX + t[:, None]).T)  # (N, 2, 3), d pi / d x_c for each point
    S = np.stack([-skew(p) for p in RX.T])  # (N, 3, 3), d x_c / d dw = -[R X_i]_x
    J = np.concatenate([D @ S, D], axis=2)  # (N, 2, 6)
    return J.reshape(2 * X.shape[1], 6)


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


# Bundle adjustment. Cameras are numbered free ones first (0 .. n_free-1, refined) and then the
# fixed ones (only their observations count; holding them still removes the gauge freedom).
# params = (R_free (n_free, 3, 3), t_free (n_free, 3), X (3, n_pts)); the step d is ordered
# cameras first (6 each: dw, dt), then points (3 each), as schur_solve expects.


def ba_residual(params, R_fixed, t_fixed, cam, pt, x):
    """Reprojection errors of all observations, r = (e_1x, e_1y, e_2x, e_2y, ...):

        e_i = pi(R_k X_j + t_k) - x_i,   camera k = cam[i], point j = pt[i]

    cam, pt : (n_obs,) indices, x : (2 or 3, n_obs) observed normalised points.
    """
    R_free, t_free, X = params
    R, t = np.concatenate([R_free, R_fixed]), np.concatenate([t_free, t_fixed])
    Xc = np.einsum("nab,bn->na", R[cam], X[:, pt]) + t[cam]  # (n_obs, 3) camera coordinates
    return (Xc[:, :2] / Xc[:, 2:] - x[:2].T).ravel()


def ba_jacobian(params, R_fixed, t_fixed, cam, pt, x):
    """Sparse Jacobian of ba_residual, shape (2 n_obs, 6 n_free + 3 n_pts).

    Each observation (2 rows) depends on one camera and one point only, so it has 9 non-zeros:
        camera k (if free):  D [-[R_k X_j]_x | I]       (as in pose_jacobian)
        point j:             D R_k                      (x_c = R_k X_j + t_k moves by R_k dX)
    with D = d pi / d x_c. A fixed camera gets no columns: it cannot move.
    """
    R_free, t_free, X = params
    n_free, n_pts, n_obs = len(R_free), X.shape[1], len(cam)
    R, t = np.concatenate([R_free, R_fixed]), np.concatenate([t_free, t_fixed])
    RX = np.einsum("nab,bn->na", R[cam], X[:, pt])  # (n_obs, 3)
    D = projection_derivative(RX + t[cam])  # (n_obs, 2, 3)
    J_cam = np.concatenate([D @ -np.stack([skew(p) for p in RX]), D], axis=2)  # (n_obs, 2, 6)
    J_pt = D @ R[cam]  # (n_obs, 2, 3)

    rows = 2 * np.arange(n_obs)[:, None, None] + np.arange(2)[None, :, None]  # (n_obs, 2, 1)
    free = cam < n_free
    cam_cols = 6 * cam[free][:, None, None] + np.arange(6)  # (n_obs_free, 1, 6)
    pt_cols = 6 * n_free + 3 * pt[:, None, None] + np.arange(3)  # (n_obs, 1, 3)
    r_cam, c_cam = np.broadcast_arrays(rows[free], cam_cols)
    r_pt, c_pt = np.broadcast_arrays(rows, pt_cols)
    data = np.concatenate([J_cam[free].ravel(), J_pt.ravel()])
    row_idx = np.concatenate([r_cam.ravel(), r_pt.ravel()])
    col_idx = np.concatenate([c_cam.ravel(), c_pt.ravel()])
    return scipy.sparse.csr_matrix((data, (row_idx, col_idx)), shape=(2 * n_obs, 6 * n_free + 3 * n_pts))


def ba_update(params, d):
    """Apply a step d: R_k <- exp([dw_k]_x) R_k, t_k <- t_k + dt_k for each free camera, X_j <- X_j + dX_j."""
    R_free, t_free, X = params
    n_free = len(R_free)
    dc = d[: 6 * n_free].reshape(n_free, 6)
    R_new = np.array([so3_exp(dw) @ R for dw, R in zip(dc[:, :3], R_free)])
    return R_new, t_free + dc[:, 3:], X + d[6 * n_free :].reshape(-1, 3).T


def bundle_adjust(R_free, t_free, X, R_fixed, t_fixed, cam, pt, x, f, huber_px=2.0, max_iter=10):
    """Refine the free cameras and all points together by minimising the (Huber-robust) reprojection
    error of every observation with own LM, solving each step with the Schur complement:

        minimise  sum_i rho(| pi(R_k X_j + t_k) - x_i |)   over free (R_k, t_k) and all X_j

    Fixed cameras (R_fixed, t_fixed; may be empty, shape (0, 3, 3) / (0, 3)) keep the gauge: with
    at least two of them, the window cannot be moved, rotated or scaled as a whole. Every point
    must be seen at least once. f : focal length in pixels, so huber_px is in pixels.
    Gross outliers must be removed first: Huber's cost still grows linearly with the error, so a
    point with two observations hundreds of px off can have a lower cost at infinity than at its
    true place; LM then sends it there and its 3x3 block in schur_solve becomes singular.
    Returns R_free, t_free, X and the LM log.
    """
    n_cam = 6 * len(R_free)
    if huber_px is None:
        weight_fn = cost_fn = None
    else:
        k = huber_px / f
        weight_fn = lambda r: huber_weights(r, k)
        cost_fn = lambda r: huber_cost(r, k)
    (R_free, t_free, X), log = levenberg_marquardt(
        (R_free, t_free, X),
        residual_fn=lambda p: ba_residual(p, R_fixed, t_fixed, cam, pt, x),
        jacobian_fn=lambda p: ba_jacobian(p, R_fixed, t_fixed, cam, pt, x),
        update_fn=ba_update,
        weight_fn=weight_fn,
        cost_fn=cost_fn,
        solve_fn=lambda M, b: schur_solve(M, b, n_cam),
        max_iter=max_iter,
    )
    return R_free, t_free, X, log
