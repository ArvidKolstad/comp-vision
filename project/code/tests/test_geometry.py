import cv2
import numpy as np

from slam.geometry import estimate_E, pflat, sampson_error, skew, triangulate_dlt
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
