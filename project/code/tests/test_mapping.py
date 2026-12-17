import numpy as np
from synthetic import make_scene

from slam.geometry import triangulation_angle
from slam.map import Map
from slam.mapping import (
    insert_keyframe,
    link_tracked,
    need_keyframe,
    triangulate_new_points,
)


def keyframes_only(
    n_points=200, n_cameras=2, baseline=0.5, noise_px=0.0, outlier_frac=0.0, seed=0
):
    """A map with one keyframe per scene camera at its true pose, and no points yet.

    Every scene point gets a random descriptor, seen with a little noise in each keyframe, so
    matching pairs keypoint i with keypoint i. The scene's outliers (random pixels in cameras
    1..) then become wrong matches, like a match on a repeated pattern.
    """
    s = make_scene(
        n_points=n_points,
        n_cameras=n_cameras,
        baseline=baseline,
        noise_px=noise_px,
        outlier_frac=outlier_frac,
        seed=seed,
    )
    rng = np.random.default_rng(seed)
    desc = rng.random((n_points, 128)).astype(np.float32)
    m = Map()
    for k in range(n_cameras):
        noisy = desc + rng.normal(scale=0.01, size=desc.shape).astype(np.float32)
        m.add_keyframe(k, s.R[k], s.t[k], s.x_px[k][:2], noisy)
    return s, m


def scene_index(p):
    """Index of the scene point a map point came from (keypoint i = scene point i everywhere)."""
    return next(iter(p.observations.values()))


def assert_links_consistent(m):
    """Every link holds in both directions, and no keypoint shows two points."""
    for p in m.points.values():
        for kf_id, kp_idx in p.observations.items():
            assert m.keyframes[kf_id].point_ids[kp_idx] == p.id
    for kf in m.keyframes:
        linked = kf.point_ids[kf.point_ids >= 0]
        assert len(linked) == len(np.unique(linked))
        for kp_idx in np.flatnonzero(kf.point_ids >= 0):
            assert m.points[kf.point_ids[kp_idx]].observations[kf.id] == kp_idx


def test_need_keyframe():
    # Numbers from track_demo on TUM: n_ref = 458, threshold 0.9 * 458 = 412.
    assert not need_keyframe(401, 458, frames_since_kf=3)  # below tau, but too soon
    assert need_keyframe(360, 458, frames_since_kf=5)
    assert not need_keyframe(424, 458, frames_since_kf=10)  # still tracks enough


def test_link_tracked():
    s, m = keyframes_only(n_cameras=3)
    for i in range(200):
        m.add_point(s.X[:3, i], [(0, i), (1, i)])
    tracked = np.arange(0, 200, 3)
    link_tracked(m, 2, np.stack([tracked, tracked], axis=1))
    kf2 = m.keyframes[2]
    assert np.array_equal(np.flatnonzero(kf2.point_ids >= 0), tracked)
    for i in tracked:
        assert m.points[i].observations[2] == i
        assert np.array_equal(m.points[i].desc, kf2.desc[i])  # newest view's descriptor
    assert_links_consistent(m)


def test_noise_free_points_are_exact():
    s, m = keyframes_only()
    stats = triangulate_new_points(m, 1, s.K)
    assert stats[0]["n_new"] == len(m.points) == 200
    for p in m.points.values():
        assert p.observations[0] == p.observations[1]  # right pairing
        assert np.allclose(p.X, s.X[:3, scene_index(p)], atol=1e-6)
    assert_links_consistent(m)


def test_noise_and_wrong_matches():
    s, m = keyframes_only(n_points=300, noise_px=1.0, outlier_frac=0.2)
    triangulate_new_points(m, 1, s.K, min_point_angle_deg=1.0)
    idx = np.array([scene_index(p) for p in m.points.values()])
    X = np.array([p.X for p in m.points.values()]).T
    assert s.is_outlier[idx].sum() <= 2  # epipolar check removes them
    assert (~s.is_outlier[idx]).sum() > 0.6 * (~s.is_outlier).sum()
    assert np.median(np.linalg.norm(X - s.X[:3, idx], axis=0)) < 0.1
    C0, C1 = m.keyframes[0].centre, m.keyframes[1].centre
    assert (triangulation_angle(np.vstack([X, np.ones(len(idx))]), C0, C1) >= 1.0).all()


def test_small_angle_points_are_rejected():
    # 5 cm baseline at 3-7 m gives angles of about 0.4-1 deg: most points must wait.
    s, m = keyframes_only(baseline=0.05)
    stats = triangulate_new_points(m, 1, s.K, min_point_angle_deg=1.0)
    assert stats[0]["n_epipolar"] == 200
    assert stats[0]["n_new"] < 100
    assert (m.keyframes[1].point_ids == -1).sum() == 200 - stats[0][
        "n_new"
    ]  # still free


def test_existing_points_are_not_duplicated():
    s, m = keyframes_only()
    for i in range(0, 200, 2):
        m.add_point(s.X[:3, i], [(0, i), (1, i)])
    stats = triangulate_new_points(m, 1, s.K)
    assert stats[0]["n_matches"] == 100  # only free keypoints matched
    assert len(m.points) == 200
    assert all(scene_index(p) % 2 == 1 for p in m.points.values() if p.id >= 100)
    assert_links_consistent(m)


def test_oldest_keyframe_first():
    # Keyframes at x = 0, 0.5, 1.0: pairing the new one with keyframe 0 gives the widest baseline.
    s, m = keyframes_only(n_cameras=3)
    stats = triangulate_new_points(m, 2, s.K)
    assert [row["keyframe"] for row in stats] == [0, 1]
    assert stats[0]["n_new"] == 200 and stats[1]["n_new"] == 0
    assert all(set(p.observations) == {0, 2} for p in m.points.values())
    assert (m.keyframes[1].point_ids == -1).all()


def test_insert_keyframe():
    """Half the points are in the map and tracked in frame 2; the other half get triangulated."""
    s, m = keyframes_only(n_cameras=3)
    m.keyframes.pop()  # camera 2 is the new frame
    kp, desc = s.x_px[2][:2], m.keyframes[0].desc.copy()
    for i in range(0, 200, 2):
        m.add_point(s.X[:3, i], [(0, i), (1, i)])
    tracked = np.arange(0, 200, 2)
    res = {
        "R": s.R[2],
        "t": s.t[2],
        "matches": np.stack([tracked, tracked // 2], axis=1),
    }
    kf_id, stats = insert_keyframe(m, 2, res, kp, desc, s.K)
    assert kf_id == 2
    assert (m.keyframes[2].point_ids >= 0).all()  # every keypoint has a point
    assert len(m.points) == 200 and sum(row["n_new"] for row in stats) == 100
    assert_links_consistent(m)
