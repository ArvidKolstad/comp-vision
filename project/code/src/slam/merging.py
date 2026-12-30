"""Fusing map segments offline: where two segments see the same place, and the similarity
transform between their frames (Sim(3): each segment has its own origin and its own scale).

For a pair of segments (i older, j newer):
  1. find_overlap: relocalise every keyframe of j in map i (rank + PnP/LM verification), and
     turn the 2D-3D inliers into 3D-3D pairs where j's keypoint is also a map point of j;
  2. estimate_sim3: RANSAC Umeyama on the pairs of all verified keyframes,
         X_i = s R X_j + t,
     with inliers by reprojection error in both maps (sim3_residual_px);
  3. join_maps: move j's keyframes and points into i's frame, add them to map i, and merge the
     duplicates of the agreeing pairs.
Steps 1-2 only read the maps; join_maps changes map i. Map merging as in ORB-SLAM3 (Campos et
al. 2021); the Sim(3) check in both keyframes as in ORB-SLAM's loop closing (Mur-Artal et al.
2015, Sec. VII).
"""

import numpy as np

from slam.evaluation import umeyama_ransac
from slam.relocalisation import relocalise


def find_overlap(m_i, m_j, K, kf_step=1, reloc=None, tracking=None, matching=None):
    """Keyframes of map j that relocalise in map i, with the 3D-3D point pairs they give.

    Every kf_step-th keyframe of j is relocalised in i as if it were a new frame. An inlier match
    (keypoint k of j's keyframe, point p_i of i) whose keypoint is also a map point p_j of j
    links the same scene point in both maps:
        p_i  <-relocalise->  keypoint k  <-point_ids[k]->  p_j
    A pixel has no depth, so keypoints without a point in j are skipped: the scale between the
    maps needs the point's 3D position in both.
    reloc, tracking, matching: config sections, as for relocalise in run_slam.
    Returns a list with one dict per verified keyframe of j: kf_j, ref_kf_i (the keyframe of i it
    was verified against), n_inliers, pairs (P, 3) int rows (keypoint index, p_i, p_j).
    """
    overlap = []
    for kf in m_j.keyframes[::kf_step]:
        res = relocalise(m_i, kf.kp_px, kf.desc, K, **(reloc or {}), tracking=tracking,
                         **(matching or {}))
        if not res["success"]:
            continue
        kp, p_i = res["matches"].T
        p_j = kf.point_ids[kp]
        has_point = p_j >= 0
        overlap.append({
            "kf_j": kf.id,
            "ref_kf_i": res["ref_kf"],
            "n_inliers": res["n_inliers"],
            "pairs": np.stack([kp[has_point], p_i[has_point], p_j[has_point]], axis=1),
        })
    return overlap


def errors_px(R, t, X, x, K):
    """Pixel distance between the projections of points X (3, P) with poses R (P, 3, 3),
    t (P, 3), one pose per point, and the keypoints x (2, P); inf behind the camera."""
    Xc = np.einsum("pab,bp->pa", R, X) + t
    proj = (K @ (Xc / Xc[:, 2:]).T)[:2]
    return np.where(Xc[:, 2] > 0, np.linalg.norm(proj - x, axis=0), np.inf)


def sim3_residual_px(m_i, m_j, pairs, K):
    """residual_fn for umeyama_ransac: reprojection error in pixels of each pair, checked in both
    maps; the larger of the two, so a pair agrees only if it fits in both.

    For a candidate Sim(3) X_i = s R X_j + t:
        in j:  X = R^T (X_i - t) / s   (p_i moved into j), projected into keyframe kf_j of j,
               against its keypoint k;
        in i:  X = s R X_j + t         (p_j moved into i), projected into the newest keyframe of i
               that sees p_i, against that keypoint.
    Pixels, not 3D distances: a keypoint's noise is about the same at any depth, while the 3D
    error of a triangulated point grows with depth.
    pairs: (P, 4) int rows (kf_j, keypoint index, p_i, p_j). Returns residual_fn(s, R, t) -> (P,).
    """
    kf_j, kp, p_i, p_j = pairs.T
    X_i = np.array([m_i.points[p].X for p in p_i]).reshape(-1, 3).T
    X_j = np.array([m_j.points[p].X for p in p_j]).reshape(-1, 3).T
    # Where each pair is seen: keyframe kf_j of j at keypoint k, and a keyframe of i that sees p_i.
    views_j = [m_j.keyframes[k] for k in kf_j]
    obs_i = [max(m_i.points[p].observations.items()) for p in p_i]  # (newest kf id, keypoint)
    views_i = [m_i.keyframes[k] for k, _ in obs_i]
    R_j, t_j = np.array([v.R for v in views_j]), np.array([v.t for v in views_j])
    R_i, t_i = np.array([v.R for v in views_i]), np.array([v.t for v in views_i])
    x_j = np.array([v.kp_px[:, k] for v, k in zip(views_j, kp)]).reshape(-1, 2).T
    x_i = np.array([v.kp_px[:, k] for v, (_, k) in zip(views_i, obs_i)]).reshape(-1, 2).T

    def residual(s, R, t):
        in_j = errors_px(R_j, t_j, R.T @ (X_i - t[:, None]) / s, x_j, K)
        in_i = errors_px(R_i, t_i, s * R @ X_j + t[:, None], x_i, K)
        return np.maximum(in_j, in_i)

    return residual


def estimate_sim3(m_i, m_j, overlap, K, thr_px=4.0, min_pairs=50, min_keyframes=2, seed=0):
    """Sim(3) X_i = s R X_j + t between two maps from find_overlap's result, or why there is none.

    The pairs of all verified keyframes are pooled (several viewpoints fix scale and rotation
    better than one); a pair found from two keyframes counts once (the first keeps it). RANSAC
    Umeyama on the 3D positions, inliers by sim3_residual_px < thr_px. Accepted with at least
    min_pairs inlier pairs from at least min_keyframes keyframes of j: a wrong join glues part of
    the house in the wrong place, a missed one only leaves the segments apart, so the test is
    strict. A point of one map may still pair with two points of the other (duplicates); the
    join resolves that.
    Returns dict
        success, reason : reason None, "no verified keyframe", "too few keyframes",
                          "too few pairs" or "too few inliers"
        s, R, t         : the transform (None if RANSAC found none)
        pairs           : (P, 4) int rows (kf_j, keypoint index, p_i, p_j)
        inliers         : (P,) bool
        n_keyframes     : keyframes of j with at least one inlier pair
    """
    out = {"success": False, "reason": None, "s": None, "R": None, "t": None,
           "pairs": np.zeros((0, 4), dtype=int), "inliers": np.zeros(0, dtype=bool),
           "n_keyframes": 0}

    def fail(reason):
        out["reason"] = reason
        return out

    if not overlap:
        return fail("no verified keyframe")
    pairs = np.vstack([np.column_stack([np.full(len(o["pairs"]), o["kf_j"]), o["pairs"]])
                       for o in overlap]).astype(int)
    _, first = np.unique(pairs[:, 2:], axis=0, return_index=True)  # unique (p_i, p_j)
    out["pairs"] = pairs = pairs[np.sort(first)]
    out["inliers"] = np.zeros(len(pairs), dtype=bool)
    if len(overlap) < min_keyframes:
        return fail("too few keyframes")
    if len(pairs) < min_pairs:
        return fail("too few pairs")

    X_i = np.array([m_i.points[p].X for p in pairs[:, 2]]).T
    X_j = np.array([m_j.points[p].X for p in pairs[:, 3]]).T
    s, R, t, inliers = umeyama_ransac(X_j, X_i, thr_px, seed=seed,
                                      residual_fn=sim3_residual_px(m_i, m_j, pairs, K))
    out.update(s=s, R=R, t=t, inliers=inliers, n_keyframes=len(np.unique(pairs[inliers, 0])))
    if inliers.sum() < min_pairs or out["n_keyframes"] < min_keyframes:
        return fail("too few inliers")
    out["success"] = True
    return out


def sim3_pose(R_c, t_c, s, R, t):
    """World-to-camera pose of a camera of map j, written in map i's frame (X_i = s R X_j + t).

    With X_j = R^T (X_i - t) / s:  x_cam = R_c X_j + t_c = (R_c R^T (X_i - t) + s t_c) / s.
    Scaling the camera coordinates by s does not move the projection (x/z is unchanged), so
        R_c' = R_c R^T,   t_c' = s t_c - R_c R^T t
    (all of j's camera coordinates grow by s; a pose relative to a keyframe keeps its R and
    scales its t by s). Returns (R_c', t_c').
    """
    R_new = R_c @ R.T
    return R_new, s * t_c - R_new @ t


def join_maps(m_i, m_j, s, R, t, pairs, inliers):
    """Add map j to map i with the Sim(3) X_i = s R X_j + t, then merge the duplicates that the
    agreeing pairs found. Changes m_i only.

    1. j's keyframes are appended in order with new ids (an id is the position in the list, and
       j is newer than i, so ids stay in time order), at sim3_pose of their poses; keypoints and
       descriptors are unchanged (same image, only the world frame changes).
    2. j's points are added at s R X_j + t with their observations re-linked to the new ids.
    3. Each inlier pair (p_i, p_j) is one scene point, now twice in m_i: merge_points(keep=p_i,
       drop=p_j's new id), so p_i is seen by keyframes of both segments. A point of j paired with
       two points of i is merged into the first and the second pair is skipped (i's own
       duplicates are not joined here).
    pairs, inliers: from estimate_sim3, rows (kf_j, keypoint index, p_i, p_j).
    Returns dict kf_ids ((K_j,) new id of each keyframe of j), point_ids (old j point id -> its id
    in m_i after merging), n_added (j points kept as new points), n_merged, n_skipped.
    """
    kf_ids = np.zeros(len(m_j.keyframes), dtype=int)
    for kf in m_j.keyframes:
        R_new, t_new = sim3_pose(kf.R, kf.t, s, R, t)
        kf_ids[kf.id] = m_i.add_keyframe(kf.frame, R_new, t_new, kf.kp_px, kf.desc)
    point_ids = {}
    for p in m_j.points.values():
        X = s * R @ p.X + t
        point_ids[p.id] = m_i.add_point(X, [(kf_ids[k], i) for k, i in p.observations.items()])

    added = set(point_ids.values())  # j's points not merged yet
    n_merged = n_skipped = 0
    for p_i, p_j in pairs[inliers][:, 2:]:
        if point_ids[p_j] not in added:  # already merged into another point of i
            n_skipped += 1
            continue
        added.discard(point_ids[p_j])
        m_i.merge_points(int(p_i), point_ids[p_j])
        point_ids[p_j] = int(p_i)
        n_merged += 1
    return {"kf_ids": kf_ids, "point_ids": point_ids, "n_added": len(added),
            "n_merged": n_merged, "n_skipped": n_skipped}
