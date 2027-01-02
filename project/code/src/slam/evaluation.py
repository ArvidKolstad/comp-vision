"""Comparing estimated poses and map points with a reference (ground truth or COLMAP)."""

import warnings

import numpy as np
from scipy.spatial import cKDTree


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


def umeyama_ransac(X, Y, thr, iters=1000, conf=0.999, seed=0, residual_fn=None):
    """Similarity transform (s, R, t) with Y ~ s R X + t from point pairs that include wrong matches.

    RANSAC (Fischler & Bolles 1981) around umeyama: fit 3 random pairs (the minimum; 3 points not
    on a line fix R, t and s), count the pairs whose residual is below thr, keep the sample with
    the most inliers, then refit on all of them and classify again with that fit. The residual
    is the 3D distance |Y_i - (s R X_i + t)| by default; residual_fn(s, R, t) -> (n,) replaces
    it, e.g. with reprojection errors in pixels (fair to far points, whose depth is uncertain).
    The number of samples adapts to the best inlier ratio w found so far (Hartley & Zisserman
    2004, sec. 4.7), capped at iters:
        N = log(1 - conf) / log(1 - w^3)
    Samples with the points (almost) on a line, or a negative scale, are skipped.

    X, Y : (3, n) corresponding points, n >= 3, e.g. the same map points in two map segments.
    thr  : inlier threshold in the residual's units: for the 3D distance in Y's units (map units
           are arbitrary: pass a fraction of the scene depth), in pixels for reprojection errors.
    Returns (s, R, t, inliers) with inliers (n,) bool for the returned fit; (None, None, None,
    all False) if no sample works. The caller decides whether enough pairs are inliers.
    """
    if residual_fn is None:
        residual_fn = lambda s, R, t: np.linalg.norm(Y - apply_sim3(s, R, t, X), axis=0)
    rng = np.random.default_rng(seed)  # fixed seed: the same input gives the same result
    n = X.shape[1]
    best = np.zeros(n, dtype=bool)
    n_samples, i = iters, 0
    while i < min(n_samples, iters):
        i += 1
        idx = rng.choice(n, 3, replace=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # umeyama warns on points on a line: skip the sample
            try:
                s, R, t = umeyama(X[:, idx], Y[:, idx])
            except UserWarning:
                continue
        if s <= 0:
            continue
        inliers = residual_fn(s, R, t) < thr
        if inliers.sum() > best.sum():
            best = inliers
            w = best.mean()
            n_samples = 0 if w == 1 else np.log(1 - conf) / np.log(1 - w**3)
    if best.sum() < 3:
        return None, None, None, best
    s, R, t = umeyama(X[:, best], Y[:, best])
    inliers = residual_fn(s, R, t) < thr
    return s, R, t, inliers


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


def split_at_gaps(frames, max_gap):
    """Index arrays of the continuous stretches of sorted frame ids: a new stretch starts where
    two consecutive frames are more than max_gap apart. One map can have gaps in time: a
    tracking loss it recovered from, or two segments far apart in time joined by fusion.
    Lines (plots) and running medians must not bridge such a gap."""
    cut = np.flatnonzero(np.diff(frames) > max_gap) + 1
    return np.split(np.arange(len(frames)), cut)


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


def top_view_basis(C, R):
    """Two horizontal axes (e1, e2) for a top view of the path C (3, n), seen from above.

    The world axes of COLMAP are arbitrary, so the view direction comes from the path: n is the
    direction in which C varies least (third left singular vector of the centred C), close to
    vertical for a roughly level walk or flight. Singular vectors have no fixed sign, so 'up'
    comes from the cameras: the image y-axis points down, and in world coordinates it is
    R_i^T [0, 1, 0]^T, the second row of R_i (x_cam = R X + t):
        down = mean_i R_i^T [0, 1, 0]^T,   n flipped so that n . down < 0   (n points up)
        e1 = first singular vector (longest extent),   e2 = n x e1
    (e1, e2, n) is right-handed, so plotting (e1 . X, e2 . X) looks down from above and is never a
    mirror image. R: (n, 3, 3) world-to-camera rotations of the same frames. Returns (3, 2) [e1 e2].
    """
    U = np.linalg.svd(C - C.mean(axis=1, keepdims=True))[0]
    down = R[:, 1, :].mean(axis=0)
    n = -U[:, 2] if U[:, 2] @ down > 0 else U[:, 2]
    return np.column_stack([U[:, 0], np.cross(n, U[:, 0])])


# Point clouds (M4). Our points are first moved into the reference frame with the Sim(3) of the
# trajectory alignment (ate), so a wrong trajectory shows up in the cloud error too.


def nearest_distances(X_from, X_to):
    """Distance from each point of X_from (3, n) to its nearest point in X_to (3, m).
    A k-d tree (scipy) finds the nearest neighbours in O(n log m) instead of comparing all n m pairs."""
    if X_to.shape[1] == 0:
        return np.full(X_from.shape[1], np.inf)
    return cKDTree(X_to.T).query(X_from.T)[0]


def median_scene_depth(X, C):
    """Median distance from the points X (3, n) to their nearest camera centre C (3, m): a scale
    of the scene in the reference's own units, used to make the threshold tau unit-free."""
    return float(np.median(nearest_distances(X, C)))


def cloud_accuracy(X_est, X_ref, tau):
    """Accuracy and completeness of an aligned point cloud (Seitz et al. 2006; Knapitsch et al.
    2017, Tanks and Temples), with X_est already in the reference frame.

        accuracy     d_i = distance from our point i to the nearest reference point
                     precision P = fraction of our points with d_i < tau (are our points right?)
        completeness e_j = distance from reference point j to the nearest of our points
                     recall    R = fraction of reference points with e_j < tau (is the scene covered?)
        F = 2 P R / (P + R)
    Both clouds are sparse, so a correct point where the reference has no point nearby still
    counts as inaccurate; compare areas with each other rather than reading the numbers alone.
    Returns a dict with the per-point distances d (n,) and e (m,) and the summary numbers.
    """
    d = nearest_distances(X_est, X_ref)
    e = nearest_distances(X_ref, X_est)
    P, R = float(np.mean(d < tau)), float(np.mean(e < tau))
    return {"d": d, "e": e, "tau": tau, "precision": P, "recall": R,
            "f_score": 2 * P * R / (P + R) if P + R > 0 else 0.0,
            "acc_median": float(np.median(d)), "acc_p90": float(np.percentile(d, 90)),
            "comp_median": float(np.median(e)), "comp_p90": float(np.percentile(e, 90))}


# Per-area analysis (M4): frames are labelled with the area types of data/<seq>/segments.yaml.


def area_labels(frames, ranges):
    """Area name of every frame id, from io.load_segments ranges (name, first, last); 'other' if
    a frame is in no range. frames : (n,) int. Returns an (n,) object array of names."""
    frames = np.asarray(frames)
    labels = np.full(len(frames), "other", dtype=object)
    for name, first, last in ranges:
        labels[(frames >= first) & (frames <= last)] = name
    return labels


def by_area(labels, values, reduce=np.nanmedian):
    """reduce(values) for each area, as a dict area -> number, areas in order of first appearance.
    values may contain NaN (e.g. no error for a frame that was not tracked); an area with only
    NaN (nothing tracked there) gives NaN."""
    values = np.asarray(values, dtype=float)
    result = {}
    for a in dict.fromkeys(labels):
        v = values[labels == a]
        result[a] = np.nan if np.all(np.isnan(v)) else float(reduce(v))
    return result


def loss_events(frames, success):
    """Frames where tracking is lost: a failed frame right after a tracked one (or the first
    frame, if it fails). One event per run of failures, so a 40-frame loss counts once."""
    success = np.asarray(success, dtype=bool)
    starts = ~success & np.concatenate([[True], success[:-1]])
    return np.asarray(frames)[starts]


def predicted_depth_error(angle_deg, sigma_px, f):
    """Relative depth error expected from two views with triangulation angle alpha (theory link).

    Two cameras with baseline b see a point at depth Z with disparity d = f b / Z, so
        dZ/dd = -Z^2 / (f b)   ->   sigma_Z = Z^2 sigma_d / (f b).
    With alpha ~ b / Z (small angles) and sigma_d = sqrt(2) sigma_px (noise in both images):
        sigma_Z / Z ~ sqrt(2) sigma_px / (f alpha)
    angle_deg : triangulation angle(s) in degrees, sigma_px : pixel noise per image, f : focal
    length in pixels. Returns sigma_Z / Z (a fraction).
    """
    return np.sqrt(2) * sigma_px / (f * np.radians(angle_deg))


def binned_median(x, y, edges):
    """Median of y in each bin [edges[i], edges[i+1]) of x, and the number of samples per bin;
    NaN for empty bins. Used to compare measured errors per triangulation angle with theory."""
    x, y = np.asarray(x), np.asarray(y)
    med, n = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (x >= lo) & (x < hi)
        med.append(np.median(y[sel]) if sel.any() else np.nan)
        n.append(int(sel.sum()))
    return np.array(med), np.array(n)


def cell_stats(X, values, cell, min_count=1, origin=None, reduce=np.median):
    """reduce(values) (default the median) per cell of a regular grid with side `cell`, in any dimension (2D maps,
    3D voxels): a mean picture of an error that is too noisy to read point by point.

    Point i lies in cell floor((X_i - origin) / cell). Cells with fewer than min_count points are
    dropped, so a single wrong point does not colour a whole cell.
    X : (d, n) points, values : (n,). origin : (d,) grid corner, default the minimum of X.
    reduce=np.mean of a 0/1 value gives a share per cell (e.g. of points outside tau).
    Returns cells (k, d) integer cell indices, centres (d, k), the statistic (k,) and counts (k,).
    """
    X, values = np.asarray(X, dtype=float), np.asarray(values, dtype=float)
    origin = X.min(axis=1) if origin is None else np.asarray(origin, dtype=float)
    idx = np.floor((X - origin[:, None]) / cell).astype(int).T            # (n, d)
    cells, inverse, counts = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.ravel(), kind="stable")                    # group points by cell
    groups = np.split(values[order], np.cumsum(counts)[:-1])
    stats = np.array([reduce(g) for g in groups])
    keep = counts >= min_count
    centres = origin[:, None] + (cells[keep].T + 0.5) * cell
    return cells[keep], centres, stats[keep], counts[keep]
