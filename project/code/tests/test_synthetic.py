import numpy as np

from synthetic import IMAGE_SIZE, make_scene, pflat


def test_points_in_front_of_all_cameras_and_inside_image():
    s = make_scene(n_cameras=4)
    for i in range(4):
        depth = (s.P(i, normalised=True) @ s.X)[2]
        assert np.all(depth > 0)
        x = pflat(s.P(i) @ s.X)
        assert np.all((x[:2] >= 0) & (x[:2] <= np.array(IMAGE_SIZE)[:, None]))


def test_noise_free_observations_are_exact_projections():
    s = make_scene()
    for i in range(2):
        assert np.allclose(pflat(s.P(i) @ s.X), s.x_px[i])
        assert np.allclose(pflat(s.P(i, normalised=True) @ s.X), s.x_norm[i])


def test_rotations_are_valid():
    s = make_scene(n_cameras=3)
    for R in s.R:
        assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1.0)


def test_pure_rotation_has_common_centre():
    s = make_scene(n_cameras=3, pure_rotation=True)
    for R, t in zip(s.R, s.t):
        assert np.allclose(-R.T @ t, 0.0)
