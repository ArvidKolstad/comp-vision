import numpy as np

from slam.evaluation import rotation_error_deg
from slam.initialisation import try_initialise
from synthetic import make_scene


def run(**scene_kwargs):
    s = make_scene(n_points=500, noise_px=1.0, outlier_frac=0.3, **scene_kwargs)
    result, info = try_initialise(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    return s, result, info


def test_good_scene_is_accepted():
    s, result, info = run()
    assert info["reason"] is None
    assert rotation_error_deg(result["R"], s.R[1]) < 1.0
    assert np.isclose(np.median(result["X"][2]), 1.0)
    assert s.is_outlier[result["idx"]].mean() < 0.02          # map points come from true matches
    # Same shape as the truth up to the unknown scale: rescale to the true median depth.
    X_true = s.X[:3, result["idx"]]
    X = result["X"][:3] * np.median(X_true[2])
    rel_err = np.linalg.norm(X - X_true, axis=0) / np.linalg.norm(X_true, axis=0)
    assert np.median(rel_err) < 0.05


def test_planar_scene_is_rejected():
    _, result, info = run(planar=True)
    assert result is None and info["reason"] == "planar scene or pure rotation"


def test_pure_rotation_is_rejected():
    _, result, info = run(pure_rotation=True)
    assert result is None and info["reason"] == "planar scene or pure rotation"


def test_small_baseline_is_rejected():
    _, result, _ = run(baseline=0.05)
    assert result is None


def test_too_few_matches_is_rejected():
    s = make_scene(n_points=80)
    result, info = try_initialise(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    assert result is None and info["reason"] == "too few matches"
