"""Two-view initialisation: decide whether a frame pair is a good start for the map, and build it.

A pair is rejected when it cannot give well-determined 3D points: a planar scene or pure rotation
(a homography explains the matches as well as E), an ambiguous pose (points split between the
cheirality candidates), or too little parallax (small triangulation angles).
"""

import cv2
import numpy as np

from slam.features import match_descriptors, normalise_points
from slam.geometry import estimate_E, pose_from_E, reprojection_error, triangulation_angle


def try_initialise(x1, x2, f, thr_px=2.0, min_matches=100, max_h_ratio=0.8, min_front_ratio=0.9,
                   min_median_angle_deg=1.0, min_point_angle_deg=0.5, min_points=50):
    """Test a frame pair and, if it is good, return the initial map with median depth 1.

    Steps: E with RANSAC -> H/E inlier ratio -> pose from E (fraction in front) -> median
    triangulation angle -> keep points in front, with small reprojection error and enough angle
    -> scale so that the median depth in camera 1 is 1 (monocular scale is unknown).
    Parameter defaults match config/default.yaml (section init).

    Parameters
        x1, x2 : (3, N) matching points in normalised coordinates, frame 1 and frame 2
        f      : focal length in pixels
    Returns
        result : None if rejected, else dict with
                 R, t : pose of camera 2 (camera 1 is [I | 0]), scaled
                 X    : (4, M) map points, median depth 1
                 idx  : (M,) indices of the matches that became map points
        info   : dict with the diagnostics and "reason" (None if accepted)
    """
    info = {"n_matches": x1.shape[1], "reason": None}

    def reject(reason):
        info["reason"] = reason
        return None, info

    if x1.shape[1] < min_matches:
        return reject("too few matches")
    E, inl = estimate_E(x1, x2, f, thr_px)
    info["n_inliers_E"] = int(inl.sum())
    if E is None or inl.sum() < min_points:
        return reject("too few E inliers")

    # The H error is a transfer distance in image 2 only, while Sampson spreads the error over
    # both images, so H gets a sqrt(2) larger threshold to compare like with like.
    H, mask_H = cv2.findHomography(x1[:2].T, x2[:2].T, cv2.USAC_ACCURATE, np.sqrt(2) * thr_px / f)
    n_H = 0 if H is None else int(mask_H.sum())
    info["h_ratio"] = n_H / inl.sum()
    if info["h_ratio"] > max_h_ratio:
        return reject("planar scene or pure rotation")

    idx = np.flatnonzero(inl)
    R, t, X, in_front, _ = pose_from_E(E, x1[:, idx], x2[:, idx])
    info["front_ratio"] = in_front.mean()
    if info["front_ratio"] < min_front_ratio:
        return reject("ambiguous pose")

    angle = triangulation_angle(X, np.zeros(3), -R.T @ t)
    info["median_angle_deg"] = float(np.median(angle[in_front]))
    if info["median_angle_deg"] < min_median_angle_deg:
        return reject("too little parallax")

    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, t[:, None]])
    err = np.maximum(reprojection_error(P1, X, x1[:, idx], f),
                     reprojection_error(P2, X, x2[:, idx], f))
    good = in_front & (err < thr_px) & (angle >= min_point_angle_deg)
    info["n_points"] = int(good.sum())
    if good.sum() < min_points:
        return reject("too few good points")

    depth = np.median(X[2, good])          # camera 1 is [I | 0], so depth = Z
    X = X[:, good]
    X = np.vstack([X[:3] / depth, X[3:]])  # scaling X and t together keeps all projections
    return {"R": R, "t": t / depth, "X": X, "idx": idx[good]}, info


# Searching a video for the first good pair (shared by run_slam, init_demo and track_demo).


def try_pair(kp_a, desc_a, kp_b, desc_b, K, cfg):
    """Match two frames and run try_initialise on them; cfg holds the sections init and matching.
    Returns (result or None, info, pairs) with pairs (M, 2) the descriptor matches."""
    pairs = match_descriptors(desc_a, desc_b, **cfg["matching"])
    x1, x2 = normalise_points(kp_a[:, pairs[:, 0]], K), normalise_points(kp_b[:, pairs[:, 1]], K)
    result, info = try_initialise(x1, x2, K[0, 0], **cfg["init"])
    return result, info, pairs


class InitSearch:
    """Causal search for an initial pair with a sliding reference frame.

    Frame ref is kept as the first frame of the pair while later frames k are tried as its
    partner (more parallax as the camera moves). ref moves to the current frame when
      - the pair has too few matches: the reference's view has left the image, and no later
        frame brings it back (ORB-SLAM2 drops its reference below 100 matches as well), or
      - no pair was accepted within `window` frames of ref (e.g. a white wall: plenty of matches,
        but always "planar scene").
    run_slam uses it for the first init and after a tracking loss, init_demo and track_demo
    through find_initial_pair; the window is config init_search.window.
    """

    def __init__(self, ref, window, K, cfg, features):
        """features(k) -> (kp_px, desc) of frame k (e.g. a cached load_or_detect)."""
        self.ref, self.window, self.K, self.cfg, self.features = ref, window, K, cfg, features

    def step(self, k):
        """Try the pair (ref, k). Returns (pair, row): pair = (result, ref, k, kp_ref, kp_k, pairs)
        if accepted, else None; row = {ref, frame, **info} for the log."""
        kp_a, desc_a = self.features(self.ref)
        kp_b, desc_b = self.features(k)
        result, info, pairs = try_pair(kp_a, desc_a, kp_b, desc_b, self.K, self.cfg)
        row = {"ref": self.ref, "frame": k, **info}
        if result is not None:
            return (result, self.ref, k, kp_a, kp_b, pairs), row
        if info["reason"] == "too few matches" or k - self.ref >= self.window:
            self.ref = k  # this reference will not find a partner: try a newer one
        return None, row


def find_initial_pair(features, K, cfg, start, end, window):
    """Run InitSearch from frame start over frames start+1 .. end-1 until a pair is accepted.
    Returns (pair or None, log): pair as InitSearch.step, log one row per tried pair."""
    search, log = InitSearch(start, window, K, cfg, features), []
    for k in range(start + 1, end):
        pair, row = search.step(k)
        log.append(row)
        if pair is not None:
            return pair, log
    return None, log
