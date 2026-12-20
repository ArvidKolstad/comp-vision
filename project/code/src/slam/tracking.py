"""Tracking: the pose of a new frame against the fixed map (camera resectioning with outliers).

Per frame: map points of the local keyframes (a reference keyframe and its covisible ones) -> 2D-3D matches by descriptor -> robust pose with
RANSAC + P3P (OpenCV) -> own LM refinement, re-classifying the matches until the inlier set is
stable. The map is only read here; mapping (keyframes, new points) uses the returned matches.
"""

import cv2
import numpy as np

from slam.bundle_adjustment import refine_pose
from slam.features import match_descriptors, normalise_points
from slam.geometry import reprojection_error


def pnp_ransac(X, x, f, thr_px=2.0, iters=1000, conf=0.999):
    """Robust pose from 2D-3D matches x_i ~ [R | t] X_i: RANSAC with the minimal P3P solver (OpenCV).

    Each sample takes 4 matches: 3 give up to 4 poses, the 4th picks one. With inlier ratio w a
    sample is outlier-free with probability w^4, so RANSAC needs N = log(1 - conf) / log(1 - w^4)
    samples (5-point EPnP, OpenCV's default, would need w^5). OpenCV updates N from the best w
    found so far, so iters is only a cap. Works in normalised coordinates (K = I, threshold thr_px / f).

    X : (4, M) world points, x : (3, M) normalised points.
    Returns R, t and the inlier mask (M,), or None if RANSAC finds no pose.
    """
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        np.ascontiguousarray(X[:3].T),
        np.ascontiguousarray(x[:2].T),
        np.eye(3),
        None,
        iterationsCount=iters,
        reprojectionError=thr_px / f,
        confidence=conf,
        flags=cv2.SOLVEPNP_P3P,
    )
    if not ok or inl is None:
        return None
    mask = np.zeros(X.shape[1], dtype=bool)
    mask[inl.ravel()] = True
    return cv2.Rodrigues(rvec)[0], tvec.ravel(), mask


def classify(R, t, X, x, f, thr_px):
    """Inliers under the pose (R, t): in front of the camera and reprojection error below thr_px.

    Returns the mask (M,) and the errors in pixels (M,).
    """
    depth = (R @ X[:3] + t[:, None])[2]
    err = reprojection_error(np.hstack([R, t[:, None]]), X, x, f)
    return (depth > 0) & (err < thr_px), err


def refine_and_classify(
    R, t, X, x, mask, f, thr_px=2.0, huber_px=2.0, lm_max_iter=20, max_rounds=3
):
    """Own LM on the inliers, then re-classify all matches with the better pose; repeat until the
    inlier set no longer changes (at most max_rounds).

    RANSAC labels the matches with a pose from only 4 noisy points, so true inliers just above
    the threshold are lost; LM alone cannot bring them back because it never sees them.
    Returns R, t, the final mask, the errors in pixels and the total number of LM iterations.
    """
    n_iter = 0
    for _ in range(max_rounds):
        R, t, log = refine_pose(
            R, t, X[:, mask], x[:, mask], f, huber_px=huber_px, max_iter=lm_max_iter
        )
        n_iter += log["n_iter"]
        new_mask, err = classify(R, t, X, x, f, thr_px=thr_px)
        stable = np.array_equal(new_mask, mask)
        mask = new_mask
        if stable or mask.sum() < 3:  # P3P minimum: fewer points cannot fix a pose
            break
    return R, t, mask, err, n_iter


def empty_result(reason=None):
    """A track_frame result for a frame without a pose. Shared by track_frame (filled in as it
    goes), relocalise (no candidate to verify) and run_slam (no map yet), so the log always has
    the same keys."""
    return {
        "success": False,
        "reason": reason,
        "R": None,
        "t": None,
        "matches": np.zeros((0, 2), dtype=int),
        "n_local": 0,
        "n_matches": 0,
        "n_inliers": 0,
        "inlier_ratio": 0.0,
        "err_px_before": np.nan,
        "err_px_after": np.nan,
        "lm_iter": 0,
    }


def track_frame(
    m,
    kp_px,
    desc,
    K,
    ref_kf=None,
    n_local_keyframes=5,
    thr_px=2.0,
    min_inliers=30,
    ransac_iters=1000,
    ransac_conf=0.999,
    huber_px=2.0,
    lm_max_iter=20,
    max_rounds=3,
    ratio=0.8,
    mutual=True,
):
    """Pose of a new frame in the map, plus the diagnostics logged per frame.

    Steps: points seen in the local keyframes -> descriptor matching (ratio test + mutual)
    -> pnp_ransac -> refine_and_classify -> success if at least min_inliers inliers remain.
    Parameter defaults match config/default.yaml (sections tracking and matching), so a call is
    track_frame(m, kp_px, desc, K, **cfg["tracking"], **cfg["matching"]).

    Parameters
        m      : Map (not changed)
        kp_px  : (2, N) keypoints of the frame in pixels
        desc   : (N, 128) their descriptors
        K      : (3, 3) camera matrix
        ref_kf : reference keyframe id, None = the newest. The local keyframes are ref_kf and
                 its most covisible ones (Map.covisible_keyframes, n_local_keyframes in all);
                 after relocalisation the reference is an old keyframe, not the newest.
    Returns dict with
        success, reason : reason is None on success, else "too few matches", "pnp failed"
                          or "too few inliers"
        R, t            : pose (None if no pose was found)
        matches         : (M, 2) int, rows (keypoint index, map point id) of the final inliers
        n_local, n_matches, n_inliers, inlier_ratio (inliers / matches),
        err_px_before   : median error of the RANSAC inliers under the RANSAC pose
        err_px_after    : median error of the final inliers under the refined pose
        lm_iter         : LM iterations over all rounds
    """
    f = K[0, 0]
    res = empty_result()

    def fail(reason):
        res["reason"] = reason
        return res

    if ref_kf is None:
        ref_kf = len(m.keyframes) - 1
    ids, X_local, desc_local = m.local_points(
        m.covisible_keyframes(ref_kf, n_local_keyframes)
    )
    res["n_local"] = len(ids)
    pairs = match_descriptors(
        desc, desc_local, ratio, mutual
    )  # rows (keypoint i, local point j)
    res["n_matches"] = len(pairs)
    if len(pairs) < min_inliers:
        return fail("too few matches")
    X = X_local[:, pairs[:, 1]]
    x = normalise_points(kp_px[:, pairs[:, 0]], K)

    ransac = pnp_ransac(X, x, f, thr_px=thr_px, iters=ransac_iters, conf=ransac_conf)
    if ransac is None:
        return fail("pnp failed")
    R, t, mask = ransac
    _, err = classify(R, t, X, x, f, thr_px=thr_px)
    res["err_px_before"] = float(np.median(err[mask]))

    R, t, mask, err, n_iter = refine_and_classify(
        R,
        t,
        X,
        x,
        mask,
        f,
        thr_px=thr_px,
        huber_px=huber_px,
        lm_max_iter=lm_max_iter,
        max_rounds=max_rounds,
    )
    res.update(
        R=R,
        t=t,
        matches=np.stack([pairs[mask, 0], ids[pairs[mask, 1]]], axis=1),
        n_inliers=int(mask.sum()),
        inlier_ratio=float(mask.mean()),
        lm_iter=n_iter,
        err_px_after=float(np.median(err[mask])) if mask.any() else np.nan,
    )
    if mask.sum() < min_inliers:
        return fail("too few inliers")
    res["success"] = True
    return res
