import numpy as np

from slam.bundle_adjustment import local_ba, local_window
from slam.evaluation import rotation_error_deg
from slam.geometry import so3_exp
from slam.map import Map
from synthetic import make_scene


def scene_map(n_cameras=6, n_points=80, noise_px=0.0, seed=0):
    """A map with one keyframe per scene camera at its true pose and one point per scene point,
    seen by every keyframe at keypoint index = point index."""
    s = make_scene(n_points=n_points, n_cameras=n_cameras, noise_px=noise_px, seed=seed)
    rng = np.random.default_rng(seed)
    m = Map()
    for k in range(n_cameras):
        m.add_keyframe(k, s.R[k], s.t[k], s.x_px[k][:2].copy(), rng.random((n_points, 128)))
    for j in range(n_points):
        m.add_point(s.X[:3, j], [(k, j) for k in range(n_cameras)])
    return s, m


def disturb(m, kf_ids, seed=0):
    """Rotate/move the given keyframes (~0.2 deg, ~0.5 cm) and every point (~1 cm): reprojection
    errors of a few px (median ~4, max ~18), like a real map when BA runs after a new keyframe."""
    rng = np.random.default_rng(seed)
    for k in kf_ids:
        kf = m.keyframes[k]
        kf.R, kf.t = so3_exp(rng.normal(0, 0.003, 3)) @ kf.R, kf.t + rng.normal(0, 0.005, 3)
    for p in m.points.values():
        p.X = p.X + rng.normal(0, 0.01, 3)


def test_local_window_fixes_older_keyframes_that_see_the_points():
    _, m = scene_map(n_cameras=6)
    free, fixed, pids = local_window(m, n_window=3)
    assert free == [3, 4, 5] and fixed == [0, 1, 2] and len(pids) == 80


def test_local_window_early_map_fixes_the_oldest_two():
    _, m = scene_map(n_cameras=3)
    free, fixed, _ = local_window(m, n_window=10)
    assert free == [2] and fixed == [0, 1]


def test_local_ba_recovers_disturbed_window():
    s, m = scene_map()
    disturb(m, [3, 4, 5])
    stats = local_ba(m, s.K, n_window=3, iters=(5, 30))
    for k in (3, 4, 5):
        assert rotation_error_deg(m.keyframes[k].R, s.R[k]) < 1e-5
        assert np.allclose(m.keyframes[k].t, s.t[k], atol=1e-6)
    for k in (0, 1, 2):                                      # fixed keyframes did not move
        assert np.array_equal(m.keyframes[k].R, s.R[k])
    assert stats["n_outliers"] == 0 and stats["err_px_after"] < 1e-4


def test_local_ba_removes_wrong_matches_and_survives_gross_ones():
    s, m = scene_map(noise_px=0.5)
    rng = np.random.default_rng(1)
    nearly = [(k, j) for k, j in zip(rng.integers(0, 6, 15), rng.choice(80, 15, replace=False))]
    for k, j in nearly:                                      # nearly-right wrong matches, 8 px off
        m.keyframes[k].kp_px[:, j] += [8.0, 0.0]
    for k in (3, 4):                                         # point 0: two observations 500 px off,
        m.keyframes[k].kp_px[:, 0] += [500.0, 0.0]           # which alone would pull it to infinity
    stats = local_ba(m, s.K, n_window=3)
    for k, j in nearly + [(3, 0), (4, 0)]:
        assert m.keyframes[k].point_ids[j] == -1 and k not in m.points[j].observations
    assert stats["n_gross"] == 2 and stats["n_outliers"] >= 17
    assert stats["err_px_after"] < 1.0
    assert np.linalg.norm(m.points[0].X - s.X[:3, 0]) < 0.05   # point 0 stays at its true place
