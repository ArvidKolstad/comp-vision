import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from slam.evaluation import (
    apply_sim3,
    camera_centres,
    direction_error_deg,
    relative_pose,
    rotation_error_deg,
    umeyama,
)
from slam.io import associate, load_tum_groundtruth
from synthetic import make_scene


def test_relative_pose_recovers_scene_pose():
    s = make_scene(n_cameras=3)
    # Camera-to-world pose of camera i: orientation R_i^T, position C_i = -R_i^T t_i.
    R_wc = [R.T for R in s.R]
    p_wc = [-R.T @ t for R, t in zip(s.R, s.t)]
    for i in (1, 2):
        R, t = relative_pose(R_wc[0], p_wc[0], R_wc[i], p_wc[i])
        assert np.allclose(R, s.R[i]) and np.allclose(t, s.t[i])   # camera 0 is [I | 0]


def test_associate_nearest_within_tolerance():
    ref = np.array([0.00, 0.01, 0.02, 0.03, 1.00])
    idx = associate([0.004, 0.026, 0.5, 1.015, 1.5], ref)
    assert list(idx) == [0, 3, -1, 4, -1]


def test_load_tum_groundtruth(tmp_path):
    (tmp_path / "groundtruth.txt").write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        "1.0 1 2 3 0 0 0 1\n"
        "2.0 4 5 6 0 0 0.7071068 0.7071068\n")
    stamps, R_wc, p_wc = load_tum_groundtruth(tmp_path)
    assert np.allclose(stamps, [1.0, 2.0])
    assert np.allclose(R_wc[0], np.eye(3))
    assert np.allclose(R_wc[1], Rotation.from_euler("z", 90, degrees=True).as_matrix(), atol=1e-6)
    assert np.allclose(p_wc[1], [4, 5, 6])


def test_rotation_and_direction_errors():
    Rz = Rotation.from_euler("z", 10, degrees=True).as_matrix()
    assert np.isclose(rotation_error_deg(Rz, np.eye(3)), 10.0)
    assert np.isclose(direction_error_deg(np.array([1.0, 0.0, 0.0]), np.array([0.0, 2.0, 0.0])), 90.0)


def known_sim3(seed):
    """A random similarity transform (s, R, t) to hide in the test data."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.2, 5.0), Rotation.random(random_state=seed).as_matrix(), rng.normal(0, 3, 3)


def random_path(n=60, seed=0, planar=False):
    """A wiggly (3, n) camera path, a random walk with steps of about 0.1."""
    steps = np.random.default_rng(seed).normal(0, 0.1, (3, n))
    if planar:
        steps[2] = 0.0
    return np.cumsum(steps, axis=1)


def test_camera_centres_land_at_camera_origin():
    sc = make_scene(n_cameras=3)
    R, t = np.array(sc.R), np.array(sc.t)
    C = camera_centres(R, t)
    assert C.shape == (3, 3)
    for i in range(3):
        assert np.allclose(R[i] @ C[:, i] + t[i], 0)


def test_umeyama_recovers_known_sim3():
    s, R, t = known_sim3(seed=1)
    X = random_path(seed=1)
    s_hat, R_hat, t_hat = umeyama(X, apply_sim3(s, R, t, X))
    assert np.isclose(s_hat, s) and np.allclose(R_hat, R) and np.allclose(t_hat, t)


def test_umeyama_with_noise():
    s, R, t = known_sim3(seed=2)
    X = random_path(n=200, seed=2)
    noise = 0.01 * s     # 1 cm on a path with 10 cm steps, in the reference's units
    Y = apply_sim3(s, R, t, X) + np.random.default_rng(2).normal(0, noise, X.shape)
    s_hat, R_hat, t_hat = umeyama(X, Y)
    assert abs(s_hat / s - 1) < 0.01
    assert rotation_error_deg(R_hat, R) < 0.5
    # The fitted path stays within the noise of the reference (3D rms of N(0, noise) per axis).
    rms = np.sqrt(np.mean(np.sum((Y - apply_sim3(s_hat, R_hat, t_hat, X))**2, axis=0)))
    assert rms < 2 * noise


def test_umeyama_planar_path_gives_rotation_not_mirror():
    # Flat path: H has rank 2, so the SVD's third directions have a random sign and U V^T can be a
    # mirror image. Several seeds so that both signs occur; S must fix every one of them.
    for seed in range(10):
        s, R, t = known_sim3(seed)
        X = random_path(seed=seed, planar=True)
        s_hat, R_hat, t_hat = umeyama(X, apply_sim3(s, R, t, X))
        assert np.isclose(np.linalg.det(R_hat), 1.0)
        assert np.isclose(s_hat, s) and np.allclose(R_hat, R) and np.allclose(t_hat, t)


def test_umeyama_warns_on_straight_line():
    X = np.outer([1.0, 2.0, 0.5], np.linspace(0, 1, 20))
    with pytest.warns(UserWarning, match="line"):
        umeyama(X, 2 * X)
