"""The map: keyframes, map points, and the observations that link them.

Keyframe k sees map point p as its keypoint i exactly when
    keyframes[k].point_ids[i] == p   and   points[p].observations[k] == i.
Only the Map methods change these links, and they always update both sides: tracking and
mapping go keypoint -> point, bundle adjustment and loop closure go point -> keyframes.
Poses are world-to-camera, x_cam = R X + t, and the world frame is the camera of keyframe 0.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Keyframe:
    id: int
    frame: int  # index of the video frame
    R: np.ndarray  # (3, 3) world-to-camera rotation
    t: np.ndarray  # (3,)
    kp_px: np.ndarray  # (2, N) keypoints in pixels
    desc: np.ndarray  # (N, 128) descriptors
    point_ids: np.ndarray  # (N,) map point seen at each keypoint, -1 if none

    @property
    def centre(self):
        """Camera centre in the world, C = -R^T t."""
        return -self.R.T @ self.t


@dataclass
class MapPoint:
    id: int
    X: np.ndarray  # (3,) position in the world
    desc: np.ndarray | None = None  # (128,) used to find the point in new frames
    observations: dict = field(default_factory=dict)  # keyframe id -> keypoint index


class Map:
    def __init__(self):
        self.keyframes = []  # never removed: loop closure must match against old ones
        self.points = {}  # id -> MapPoint; points can be removed
        self._next_point_id = 0

    def add_keyframe(self, frame, R, t, kp_px, desc):
        """New keyframe with no links yet; returns its id."""
        kf = Keyframe(
            len(self.keyframes),
            frame,
            R,
            t,
            kp_px,
            desc,
            np.full(kp_px.shape[1], -1, dtype=int),
        )
        self.keyframes.append(kf)
        return kf.id

    def add_point(self, X, observations):
        """New map point at X, seen as the given (keyframe id, keypoint index) pairs; returns its id."""
        pid = self._next_point_id
        self._next_point_id += 1
        self.points[pid] = MapPoint(pid, np.asarray(X, dtype=float))
        for kf_id, kp_idx in observations:
            self.add_observation(pid, kf_id, kp_idx)
        return pid

    def add_observation(self, pid, kf_id, kp_idx):
        """Link map point pid and keypoint kp_idx of keyframe kf_id, in both directions.

        The point takes the descriptor of its newest keyframe, which looks most like the next frame.
        """
        kf, point = self.keyframes[kf_id], self.points[pid]
        if kf.point_ids[kp_idx] != -1 or kf_id in point.observations:
            raise ValueError(
                "a keypoint shows one point, and a point appears once per keyframe"
            )
        kf.point_ids[kp_idx] = pid
        point.observations[kf_id] = kp_idx
        if kf_id == max(point.observations):
            point.desc = kf.desc[kp_idx]

    def remove_observation(self, pid, kf_id):
        """Unlink map point pid from keyframe kf_id (e.g. a wrong match found by bundle adjustment).

        The point keeps its other observations; its descriptor becomes that of its newest
        remaining keyframe. A point left with too few observations is removed by the caller.
        """
        point = self.points[pid]
        self.keyframes[kf_id].point_ids[point.observations.pop(kf_id)] = -1
        if point.observations:
            newest = max(point.observations)
            point.desc = self.keyframes[newest].desc[point.observations[newest]]

    def remove_point(self, pid):
        """Delete a map point (e.g. an outlier) and unlink it from every keyframe that saw it."""
        for kf_id, kp_idx in self.points.pop(pid).observations.items():
            self.keyframes[kf_id].point_ids[kp_idx] = -1

    def covisible_keyframes(self, kf_id, n):
        """Keyframe kf_id and the n - 1 keyframes that look at the same part of the scene.

        Covisibility weight = number of map points both keyframes see,
            w(a, b) = |points(a) ∩ points(b)|,
        counted by walking kf_id's points and their observations (Mur-Artal et al. 2015, Sec. III-C,
        keep this as a graph; here it is computed when needed, so it can never go out of date).
        Order: kf_id first, then by weight (ties: newer first). If fewer than n - 1 keyframes share
        a point, the newest remaining ones fill the list: a neighbour that sees the same area may
        still have few shared points, and those free keypoints are what mapping triangulates.
        Returns a list of keyframe ids.
        """
        weight = {}
        for pid in self.keyframes[kf_id].point_ids[
            self.keyframes[kf_id].point_ids >= 0
        ]:
            for other in self.points[pid].observations:
                if other != kf_id:
                    weight[other] = weight.get(other, 0) + 1
        ranked = sorted(weight, key=lambda k: (weight[k], k), reverse=True)[: n - 1]
        newest = [
            k
            for k in range(len(self.keyframes) - 1, -1, -1)
            if k != kf_id and k not in weight
        ]
        return [kf_id] + ranked + newest[: n - 1 - len(ranked)]

    def local_points(self, kf_ids):
        """Map points seen in the given keyframes, as arrays for matching a new frame.

        Returns
            ids  : (M,) point ids
            X    : (4, M) positions, homogeneous with last coordinate 1
            desc : (M, 128) descriptors
        """
        ids = np.unique(np.concatenate([self.keyframes[k].point_ids for k in kf_ids]))
        ids = ids[ids >= 0]
        X = np.array([self.points[p].X for p in ids]).reshape(-1, 3).T
        desc = np.array([self.points[p].desc for p in ids]).reshape(-1, 128)
        return ids, np.vstack([X, np.ones(len(ids))]), desc


def map_from_initialisation(
    result, frame_a, frame_b, kp_a, desc_a, kp_b, desc_b, pairs
):
    """The first map: keyframe 0 = frame a at [I | 0], keyframe 1 = frame b at (R, t), and one
    point per accepted match. result comes from try_initialise, pairs from match_descriptors."""
    m = Map()
    ka = m.add_keyframe(frame_a, np.eye(3), np.zeros(3), kp_a, desc_a)
    kb = m.add_keyframe(frame_b, result["R"], result["t"], kp_b, desc_b)
    for X, (i, j) in zip(result["X"][:3].T, pairs[result["idx"]]):
        m.add_point(X, [(ka, i), (kb, j)])
    return m
