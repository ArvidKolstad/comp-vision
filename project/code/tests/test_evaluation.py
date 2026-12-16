import numpy as np
from scipy.spatial.transform import Rotation

from slam.evaluation import direction_error_deg, relative_pose, rotation_error_deg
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
