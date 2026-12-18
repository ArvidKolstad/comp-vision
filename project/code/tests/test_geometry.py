import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from slam.evaluation import direction_error_deg, rotation_error_deg
from slam.geometry import (estimate_E, max_triangulation_angle, pflat, pose_from_E,
                           reprojection_error, sampson_error, skew, so3_exp, triangulate_dlt,
                           triangulation_angle)
from synthetic import make_scene


def test_noise_free_two_views_is_exact():
    s = make_scene()
    X = triangulate_dlt(s.x_norm, [s.P(i, normalised=True) for i in range(2)])
    assert np.allclose(X, s.X)


def test_noise_free_many_views_is_exact():
    s = make_scene(n_cameras=4)
    X = triangulate_dlt(s.x_norm, [s.P(i, normalised=True) for i in range(4)])
    assert np.allclose(X, s.X)


def test_noisy_reprojection_error_is_at_noise_level():
    s = make_scene(noise_px=1.0)
    X = triangulate_dlt(s.x_norm, [s.P(i, normalised=True) for i in range(2)])
    for i in range(2):
        err = np.linalg.norm(pflat(s.P(i) @ X)[:2] - s.x_px[i][:2], axis=0)
        assert np.median(err) < 1.0  # fitting X absorbs some noise, so below sigma


def test_small_baseline_gives_larger_depth_error():
    # Depth error grows like sigma Z^2 / (f b): the doorway / turning-on-the-spot problem.
    errors = []
    for baseline in [0.5, 0.05]:
        s = make_scene(baseline=baseline, noise_px=1.0)
        X = triangulate_dlt(s.x_norm, [s.P(i, normalised=True) for i in range(2)])
        errors.append(np.median(np.linalg.norm(X[:3] - s.X[:3], axis=0)))
    assert errors[1] > 5 * errors[0]


def test_matches_opencv():
    s = make_scene(noise_px=1.0)
    P = [s.P(i, normalised=True) for i in range(2)]
    X = triangulate_dlt(s.x_norm, P)
    X_cv = pflat(cv2.triangulatePoints(P[0], P[1], s.x_norm[0][:2], s.x_norm[1][:2]))
    assert np.allclose(X, X_cv, atol=1e-6)


def true_E(s):
    """Camera 0 is [I | 0] in the synthetic scene, so E = [t1]_x R1."""
    return skew(s.t[1]) @ s.R[1]


def test_skew_is_cross_product():
    v, w = np.array([1.0, -2.0, 3.0]), np.array([0.5, 4.0, -1.0])
    assert np.allclose(skew(v) @ w, np.cross(v, w))


def test_sampson_zero_for_noise_free_matches():
    s = make_scene()
    assert np.allclose(sampson_error(true_E(s), s.x_norm[0], s.x_norm[1]), 0.0)


def test_sampson_separates_inliers_from_outliers():
    s = make_scene(noise_px=1.0, outlier_frac=0.2)
    d_px = sampson_error(true_E(s), s.x_norm[0], s.x_norm[1]) * s.K[0, 0]
    assert 0.4 < np.median(d_px[~s.is_outlier]) < 1.0   # theory: ~0.67 sigma
    assert np.mean(d_px[s.is_outlier] > 3.0) > 0.9       # wrong matches far off


def test_sampson_independent_of_E_scale():
    s = make_scene(noise_px=1.0)
    E = true_E(s)
    assert np.allclose(sampson_error(E, s.x_norm[0], s.x_norm[1]),
                       sampson_error(-7.0 * E, s.x_norm[0], s.x_norm[1]))


def test_sampson_batched_equals_single():
    s = make_scene(noise_px=1.0)
    rng = np.random.default_rng(0)
    E_stack = np.stack([true_E(s), rng.normal(size=(3, 3)), rng.normal(size=(3, 3))])
    d = sampson_error(E_stack, s.x_norm[0], s.x_norm[1])
    assert d.shape == (3, s.X.shape[1])
    for m in range(3):
        assert np.allclose(d[m], sampson_error(E_stack[m], s.x_norm[0], s.x_norm[1]))


def test_estimate_E_with_outliers():
    s = make_scene(n_points=500, noise_px=1.0, outlier_frac=0.5)
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    E_true = true_E(s) / np.linalg.norm(true_E(s))
    E = E / np.linalg.norm(E)
    assert min(np.linalg.norm(E - E_true), np.linalg.norm(E + E_true)) < 0.05  # sign is arbitrary
    assert np.mean(inl[~s.is_outlier]) > 0.9      # keeps most true matches
    assert np.mean(inl[s.is_outlier]) < 0.05      # rejects almost all wrong ones


def test_estimate_E_inliers_are_sampson_below_threshold():
    s = make_scene(n_points=300, noise_px=1.0, outlier_frac=0.3)
    f = s.K[0, 0]
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], f, thr_px=2.0)
    assert np.array_equal(inl, sampson_error(E, s.x_norm[0], s.x_norm[1]) * f < 2.0)


def test_estimate_E_is_reproducible():
    s = make_scene(n_points=300, noise_px=1.0, outlier_frac=0.3)
    E1, _ = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    E2, _ = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    assert np.array_equal(E1, E2)


def test_estimate_E_too_few_points():
    s = make_scene(n_points=4)
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    assert E is None and not inl.any()


def test_estimate_E_planar_scene_is_ambiguous():
    # A plane is explained about equally well by more than one motion, so the returned E
    # can differ from the truth while fitting the data as well. Documents a known failure mode.
    s = make_scene(n_points=500, noise_px=1.0, planar=True)
    f = s.K[0, 0]
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], f)
    n_true = np.sum(sampson_error(true_E(s), s.x_norm[0], s.x_norm[1]) * f < 2.0)
    assert inl.sum() >= 0.9 * n_true


def test_pose_from_E_noise_free_is_exact():
    s = make_scene()
    R, t, X, in_front, counts = pose_from_E(true_E(s), s.x_norm[0], s.x_norm[1])
    scale = np.linalg.norm(s.t[1])               # our t has unit length
    assert np.allclose(R, s.R[1])
    assert np.allclose(t * scale, s.t[1])
    assert np.allclose(X[:3] * scale, s.X[:3])   # camera 1 is at the origin
    assert in_front.all()


def test_pose_from_E_exactly_one_candidate_in_front():
    s = make_scene()
    _, _, _, _, counts = pose_from_E(true_E(s), s.x_norm[0], s.x_norm[1])
    assert np.sort(counts)[-1] == s.X.shape[1]
    assert np.all(np.sort(counts)[:3] == 0)


def test_pose_from_E_with_noise_and_outliers():
    s = make_scene(n_points=500, noise_px=1.0, outlier_frac=0.3)
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    R, t, _, in_front, _ = pose_from_E(E, s.x_norm[0][:, inl], s.x_norm[1][:, inl])
    assert rotation_error_deg(R, s.R[1]) < 1.0
    assert direction_error_deg(t, s.t[1]) < 2.0
    assert in_front.mean() > 0.95


def test_pose_from_E_matches_opencv():
    s = make_scene(n_points=500, noise_px=1.0, outlier_frac=0.3)
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    x1, x2 = s.x_norm[0][:, inl], s.x_norm[1][:, inl]
    R, t, _, _, _ = pose_from_E(E, x1, x2)
    _, R_cv, t_cv, _ = cv2.recoverPose(E, x1[:2].T, x2[:2].T, np.eye(3))
    assert np.allclose(R, R_cv, atol=1e-6)
    assert np.allclose(t, t_cv.ravel(), atol=1e-6)


def test_pose_from_E_small_baseline_rotation_ok_translation_unreliable():
    # Rotation is seen from how the whole image turns; translation needs parallax. With a
    # 5 cm baseline R stays accurate, but the points split between candidates (warning signal).
    s = make_scene(n_points=500, noise_px=1.0, outlier_frac=0.3, baseline=0.05)
    E, inl = estimate_E(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    R, _, _, in_front, _ = pose_from_E(E, s.x_norm[0][:, inl], s.x_norm[1][:, inl])
    assert rotation_error_deg(R, s.R[1]) < 2.0
    assert in_front.mean() < 0.9


def test_triangulation_angle_45_degrees():
    X = np.array([[0.0], [0.0], [1.0], [1.0]])
    angle = triangulation_angle(X, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert np.allclose(angle, 45.0)


def test_reprojection_error_zero_without_noise():
    s = make_scene()
    for i in range(2):
        assert np.allclose(reprojection_error(s.P(i, normalised=True), s.X, s.x_norm[i], s.K[0, 0]), 0.0)


def test_so3_exp_is_rotation_and_matches_scipy():
    w = np.array([0.3, -1.2, 0.5])
    R = so3_exp(w)
    assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R, Rotation.from_rotvec(w).as_matrix())


def test_so3_exp_90_degrees_about_z_and_tiny_angle():
    assert np.allclose(so3_exp(np.array([0.0, 0.0, np.pi / 2])), [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    w = np.array([1e-12, -2e-12, 3e-12])
    assert np.allclose(so3_exp(w), np.eye(3) + skew(w))


def test_max_triangulation_angle():
    """Point at (0, 0, 1); cameras at x = -1, 0, +1 on z = 0: the outer pair sees it at 90 deg."""
    X = np.array([0.0, 0.0, 1.0])
    C = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert np.isclose(max_triangulation_angle(X, C), 90.0)
    assert np.isclose(max_triangulation_angle(X, C[:2]), 45.0)
    assert max_triangulation_angle(X, C[:1]) == 0.0   # one view: no triangulation
