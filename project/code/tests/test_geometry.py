import cv2
import numpy as np

from slam.geometry import pflat, triangulate_dlt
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
