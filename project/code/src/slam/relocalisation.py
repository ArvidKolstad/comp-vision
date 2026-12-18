"""Relocalisation: find where a frame is in the map after normal tracking has failed.

Normal tracking only looks at the local map around the current reference keyframe. Here every
keyframe is a candidate (Mur-Artal et al. 2015, Sec. V-C, with brute-force matching instead of a
bag-of-words index, Galvez-Lopez & Tardos 2012):
  1. rank all keyframes by the number of descriptor matches between the frame and their mapped
     keypoints (place recognition: looks similar, but may be a repeated pattern elsewhere);
  2. verify the best candidates geometrically with track_frame around each of them
     (PnP RANSAC -> own LM -> re-classify), requiring more inliers than normal tracking,
     because a false relocalisation puts the camera in the wrong place and corrupts the map.
The map is only read here. Ranking + verification is also the loop detection step of E6.
"""

import numpy as np

from slam.features import match_descriptors
from slam.tracking import track_frame


def rank_keyframes(m, desc, ratio=0.8, mutual=True):
    """All keyframes ordered by similarity to a frame, as number of descriptor matches.

    Only keypoints that are map points count, since only they can give a 2D-3D pose.
    The keyframe's own descriptor of each point is used (its view of that place), not the
    point's descriptor, which comes from its newest keyframe.
    Returns kf_ids (K,) and n_matches (K,), most matches first (ties: newer first).
    """
    counts = np.zeros(len(m.keyframes), dtype=int)
    for kf in m.keyframes:
        counts[kf.id] = len(match_descriptors(desc, kf.desc[kf.point_ids >= 0], ratio, mutual))
    order = np.lexsort((-np.arange(len(counts)), -counts))  # last key sorts first
    return order, counts[order]


def relocalise(m, kp_px, desc, K, n_candidates=3, min_inliers=50, tracking=None,
               ratio=0.8, mutual=True):
    """Pose of a frame anywhere in the map, or failure.

    The n_candidates best-ranked keyframes with at least min_inliers matches are verified with
    track_frame(ref_kf=candidate), i.e. against the candidate and its covisible keyframes, with
    min_inliers instead of the tracking threshold. Of those that pass, the one with the most
    inliers wins; its keyframe becomes the new reference for tracking.
    Typical call: relocalise(m, kp_px, desc, K, **cfg["reloc"], tracking=cfg["tracking"],
    **cfg["matching"]).

    Parameters
        kp_px, desc : (2, N) keypoints in pixels and (N, 128) descriptors of the frame
        tracking    : dict of track_frame parameters (config section tracking)
    Returns the track_frame result of the winning candidate (success, R, t, matches, ...) with
        ref_kf     : its keyframe id (None on failure)
        candidates : list of (keyframe id, n_matches, n_inliers) for the log
        top_ranked : (keyframe id, n_matches) of the most similar keyframe, also when it has too
                     few matches to be a candidate (shows how close relocalisation came)
    and on failure reason "no candidate" (no keyframe has enough matches) or "not verified".
    """
    tracking = {**(tracking or {}), "min_inliers": min_inliers}
    kf_ids, n_matches = rank_keyframes(m, desc, ratio, mutual)
    keep = n_matches >= min_inliers
    candidates, best = [], None
    for kf_id, n in zip(kf_ids[keep][:n_candidates], n_matches[keep][:n_candidates]):
        res = track_frame(m, kp_px, desc, K, ref_kf=int(kf_id), **tracking,
                          ratio=ratio, mutual=mutual)
        res["ref_kf"] = int(kf_id)
        candidates.append((int(kf_id), int(n), res["n_inliers"]))
        # Best = a verified one with the most inliers; while none passes, keep the closest
        # failure so the log shows how near it came.
        if best is None or (res["success"], res["n_inliers"]) > (best["success"], best["n_inliers"]):
            best = res
    if best is None:
        best = {"success": False, "R": None, "t": None, "matches": np.zeros((0, 2), dtype=int),
                "n_local": 0, "n_matches": 0, "n_inliers": 0, "inlier_ratio": 0.0,
                "err_px_before": np.nan, "err_px_after": np.nan, "lm_iter": 0}
    if not best["success"]:
        best.update(ref_kf=None, reason="no candidate" if not candidates else "not verified")
    best["candidates"] = candidates
    best["top_ranked"] = (int(kf_ids[0]), int(n_matches[0])) if len(kf_ids) else (-1, 0)
    return best
