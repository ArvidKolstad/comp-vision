"""Mapping: when a tracked frame becomes a keyframe, and how a new keyframe grows the map.

need_keyframe decides from the tracking inliers. insert_keyframe then adds the keyframe with its
tracked pose, links it to the map points it tracked (link_tracked), and triangulates its free
keypoints against earlier keyframes (triangulate_new_points). Poses are not corrected here;
that is bundle adjustment's job.
"""

import numpy as np

from slam.features import match_descriptors, normalise_points
from slam.geometry import (
    reprojection_error,
    sampson_error,
    skew,
    triangulate_dlt,
    triangulation_angle,
)


def need_keyframe(n_inliers, n_ref, frames_since_kf, tau=0.9, min_frames_between=5):
    """New keyframe when tracking has lost part of the map:

        frames_since_kf >= min_frames_between   and   n_inliers < tau * n_ref

    n_ref is the inlier count of the first frame tracked after the last keyframe. That frame
    sees almost what the keyframe sees, so n_ref is what our matcher can get from this map here
    (descriptor matching finds only ~80 % of the visible points). ORB-SLAM (Mur-Artal et al.
    2015, sec. V-E) compares with the reference keyframe's points instead, which works for its
    higher-recall projection matching. The frame gap stops one noisy frame from adding a
    keyframe at a tiny baseline.
    """
    return frames_since_kf >= min_frames_between and n_inliers < tau * n_ref


def link_tracked(m, kf_id, matches):
    """Record that keyframe kf_id sees the map points it tracked.

    matches : (M, 2) rows (keypoint index, map point id), the final inliers of track_frame.
    Must run before triangulate_new_points, which only uses keypoints without a point;
    otherwise the tracked keypoints would be triangulated again as duplicate points.
    """
    for kp_idx, pid in matches:
        m.add_observation(int(pid), kf_id, int(kp_idx))


def good_points(X, P1, P2, x1, x2, f, thr_px, min_angle_deg):
    """Mask of triangulated points worth keeping: in front of both cameras, reprojection error
    below thr_px in both views, and triangulation angle at least min_angle_deg.

    Depth error grows as 1 / angle (sigma_Z / Z ~ sigma_px / (f * angle)), so points seen with
    nearly parallel rays are dropped; their keypoints stay free and can be triangulated later
    from a wider baseline.
    P1, P2 : (3, 4) cameras [R | t] in normalised coordinates; x1, x2 : (3, N) normalised points.
    """
    in_front = ((P1 @ X)[2] > 0) & ((P2 @ X)[2] > 0)
    err = np.maximum(reprojection_error(P1, X, x1, f), reprojection_error(P2, X, x2, f))
    C1, C2 = -P1[:, :3].T @ P1[:, 3], -P2[:, :3].T @ P2[:, 3]
    angle = triangulation_angle(X, C1, C2)
    return in_front & (err < thr_px) & (angle >= min_angle_deg)


def triangulate_new_points(m, kf_id, K, n_keyframes=5, thr_px=2.0, min_point_angle_deg=1.0,
                           ratio=0.8, mutual=True):
    """New map points from the free keypoints of keyframe kf_id (the newest one).

    For each of n_keyframes partner keyframes, oldest first (widest baseline first). The partners
    are the keyframes most covisible with kf_id (Map.covisible_keyframes, filled with the newest),
    so after a relocalisation they are those of the revisited area, not the last ones in time:
      1. match the free keypoints (point_ids == -1) of both keyframes by descriptor;
      2. keep matches that fit the epipolar geometry of the known poses. With
         x_new = R x_old + t, where R = R_new R_old^T and t = t_new - R t_old,
         the constraint is x_new^T E x_old = 0 with E = [t]_x R (Sampson error < thr_px);
      3. triangulate with DLT and keep the good_points;
      4. add them to the map, so their keypoints are no longer free for the later pairs.
    Both poses are known, so no RANSAC is needed. A wrong match that happens to lie on its
    epipolar line can still pass step 2.

    Returns a list with one dict per keyframe pair: keyframe, n_matches, n_epipolar, n_new.
    """
    f = K[0, 0]
    new = m.keyframes[kf_id]
    P_new = np.hstack([new.R, new.t[:, None]])
    stats = []
    partners = sorted(m.covisible_keyframes(kf_id, n_keyframes + 1)[1:])
    for old in (m.keyframes[k] for k in partners):
        free_old = np.flatnonzero(old.point_ids == -1)
        free_new = np.flatnonzero(new.point_ids == -1)
        pairs = match_descriptors(old.desc[free_old], new.desc[free_new], ratio, mutual)
        i_old, i_new = free_old[pairs[:, 0]], free_new[pairs[:, 1]]
        x_old = normalise_points(old.kp_px[:, i_old], K)
        x_new = normalise_points(new.kp_px[:, i_new], K)

        R = new.R @ old.R.T
        t = new.t - R @ old.t
        on_line = sampson_error(skew(t) @ R, x_old, x_new) * f < thr_px
        row = {"keyframe": old.id, "n_matches": len(pairs), "n_epipolar": int(on_line.sum()),
               "n_new": 0}
        stats.append(row)
        if not on_line.any():
            continue

        i_old, i_new, x_old, x_new = i_old[on_line], i_new[on_line], x_old[:, on_line], x_new[:, on_line]
        P_old = np.hstack([old.R, old.t[:, None]])
        X = triangulate_dlt([x_old, x_new], [P_old, P_new])
        good = good_points(X, P_old, P_new, x_old, x_new, f, thr_px, min_point_angle_deg)
        for X_i, a, b in zip(X[:3, good].T, i_old[good], i_new[good]):
            m.add_point(X_i, [(old.id, int(a)), (kf_id, int(b))])
        row["n_new"] = int(good.sum())
    return stats


def insert_keyframe(m, frame, res, kp_px, desc, K, n_keyframes=5, thr_px=2.0,
                    min_point_angle_deg=1.0, ratio=0.8, mutual=True):
    """Add a tracked frame as a keyframe: store it with its tracked pose, link the points it
    tracked, then triangulate new points. res is the track_frame result for this frame.

    Returns the new keyframe id and the triangulate_new_points stats.
    """
    kf_id = m.add_keyframe(frame, res["R"], res["t"], kp_px, desc)
    link_tracked(m, kf_id, res["matches"])
    stats = triangulate_new_points(m, kf_id, K, n_keyframes=n_keyframes, thr_px=thr_px,
                                   min_point_angle_deg=min_point_angle_deg, ratio=ratio,
                                   mutual=mutual)
    return kf_id, stats
