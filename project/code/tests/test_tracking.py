import numpy as np

from slam.evaluation import rotation_error_deg
from slam.features import normalise_points
from slam.map import Map
from slam.tracking import pnp_ransac, refine_and_classify, track_frame
from synthetic import make_scene


def map_and_frame(n_points=300, noise_px=1.0, outlier_frac=0.0, seed=0):
    """A map with keyframes 0 and 1 at their true poses and one point per scene point (id = index),
    and camera 2 of the same scene as the new frame.

    Each point gets a random descriptor; the frame sees it plus a little noise, so descriptor
    matching pairs keypoint i with point i. The scene's outliers become wrong 2D-3D pairs: the
    right descriptor at a random pixel, like a match on a repeated pattern.
    """
    s = make_scene(n_points=n_points, n_cameras=3, noise_px=noise_px, outlier_frac=outlier_frac,
                   seed=seed)
    rng = np.random.default_rng(seed)
    desc = rng.random((n_points, 128)).astype(np.float32)
    m = Map()
    for k in range(2):
        m.add_keyframe(k, s.R[k], s.t[k], s.x_px[k][:2], desc)
    for i in range(n_points):
        m.add_point(s.X[:3, i], [(0, i), (1, i)])
    frame_desc = desc + rng.normal(scale=0.01, size=desc.shape).astype(np.float32)
    return s, m, s.x_px[2][:2], frame_desc


def test_noise_free_pose_is_exact():
    s, m, kp, desc = map_and_frame(noise_px=0.0)
    res = track_frame(m, kp, desc, s.K)
    assert res["success"] and res["reason"] is None
    assert np.allclose(res["R"], s.R[2], atol=1e-8) and np.allclose(res["t"], s.t[2], atol=1e-8)
    assert res["n_inliers"] == 300
    assert np.array_equal(res["matches"][:, 0], res["matches"][:, 1])  # keypoint i <-> point i


def test_noise_and_outliers():
    s, m, kp, desc = map_and_frame(noise_px=1.0, outlier_frac=0.3)
    res = track_frame(m, kp, desc, s.K)
    assert res["success"]
    assert rotation_error_deg(res["R"], s.R[2]) < 0.1
    assert np.linalg.norm(res["t"] - s.t[2]) < 0.01
    kept = res["matches"][:, 1]
    assert not s.is_outlier[kept].any()                           # no wrong pair survives
    assert len(kept) > 0.8 * (~s.is_outlier).sum()                 # ~86 % of true pairs at 2 sigma


def test_reclassification_recovers_inliers():
    """RANSAC labels with a 4-point pose; refining and re-classifying finds more true inliers."""
    s, _, _, _ = map_and_frame(noise_px=1.0, outlier_frac=0.3)
    f, x = s.K[0, 0], normalise_points(s.x_px[2][:2], s.K)
    R, t, mask = pnp_ransac(s.X, x, f)
    _, _, mask_refined, _, _ = refine_and_classify(R, t, s.X, x, mask, f)
    true = ~s.is_outlier
    assert (mask_refined & true).sum() > (mask & true).sum()
    assert not (mask_refined & s.is_outlier).any()


def test_too_few_matches():
    s, m, kp, desc = map_and_frame(n_points=20)
    res = track_frame(m, kp, desc, s.K)
    assert not res["success"] and res["reason"] == "too few matches"


def test_too_few_inliers():
    # 60 matches of which ~24 are right: RANSAC finds the pose, but below min_inliers = 30.
    s, m, kp, desc = map_and_frame(n_points=60, outlier_frac=0.6)
    res = track_frame(m, kp, desc, s.K)
    assert not res["success"] and res["reason"] == "too few inliers"
    assert res["n_matches"] == 60 and res["n_inliers"] < 30



def test_reference_keyframe_selects_its_area():
    """Two newer keyframes map another place; with them as the newest, the local map only has
    their points and tracking fails. With ref_kf = 1 the local map is the frame's area again,
    as after relocalisation into an old part of the map."""
    s, m, kp, desc = map_and_frame()
    rng = np.random.default_rng(5)
    other_desc = rng.random((100, 128)).astype(np.float32)
    other_kp = rng.uniform(0, 600, size=(2, 100))
    for k in range(2, 4):
        m.add_keyframe(k, np.eye(3), np.array([0.0, 0.0, 50.0]), other_kp, other_desc)
    for i in range(100):
        m.add_point(rng.normal(size=3), [(2, i), (3, i)])
    assert track_frame(m, kp, desc, s.K, n_local_keyframes=2)["reason"] == "too few matches"
    res = track_frame(m, kp, desc, s.K, ref_kf=1, n_local_keyframes=2)
    assert res["success"] and res["n_local"] == 300
    assert rotation_error_deg(res["R"], s.R[2]) < 0.5


def test_map_is_not_changed():
    s, m, kp, desc = map_and_frame(outlier_frac=0.3)
    before = ([kf.point_ids.copy() for kf in m.keyframes],
              {p.id: (p.X.copy(), dict(p.observations)) for p in m.points.values()})
    track_frame(m, kp, desc, s.K)
    assert all(np.array_equal(a, kf.point_ids) for a, kf in zip(before[0], m.keyframes))
    assert all(np.array_equal(X, m.points[pid].X) and obs == m.points[pid].observations
               for pid, (X, obs) in before[1].items())
