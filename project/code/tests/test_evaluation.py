import numpy as np
import pycolmap
import pytest
from scipy.spatial.transform import Rotation

from slam.evaluation import (
    anchored_drift,
    apply_sim3,
    ate,
    camera_centres,
    direction_error_deg,
    loop_gap,
    match_frames,
    relative_motion,
    relative_pose,
    rotation_error_deg,
    rpe,
    umeyama,
)
from slam.io import associate, load_colmap_trajectory, load_tum_groundtruth, load_tum_trajectory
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


def make_trajectory(n=90, seed=0):
    """Reference poses (frames, R (n, 3, 3), t (n, 3)), world-to-camera, along a random walk."""
    R = Rotation.random(n, random_state=seed).as_matrix()
    C = random_path(n, seed)
    return np.arange(n), R, -np.einsum("nab,bn->na", R, C)


def in_other_world(R, t, s, R_a, t_a):
    """The same cameras described in another world frame, X_ref = s R_a X_other + t_a, like a
    second SLAM system that picked its own origin, axes and unit:
        R_other = R R_a,   C_other = R_a^T (C - t_a) / s
    """
    R_o = R @ R_a
    C_o = R_a.T @ (camera_centres(R, t) - t_a[:, None]) / s
    return R_o, -np.einsum("nab,bn->na", R_o, C_o)


def test_match_frames():
    ia, ib = match_frames(np.array([0, 1, 2, 5, 6]), np.array([0, 3, 6, 9]))
    assert list(ia) == [0, 4] and list(ib) == [0, 2]


def test_ate_zero_for_same_path_in_other_world():
    frames, R, t = make_trajectory()
    s, R_a, t_a = known_sim3(seed=3)
    R_o, t_o = in_other_world(R, t, s, R_a, t_a)
    res = ate(camera_centres(R_o, t_o), camera_centres(R, t))
    assert np.isclose(res["s"], s) and res["rmse"] < 1e-9


def test_ate_error_where_the_path_is_wrong():
    frames, R, t = make_trajectory()
    C_ref = camera_centres(R, t)
    C_est = C_ref.copy()
    C_est[:, 40] += [0.5, 0, 0]       # one bad frame
    e = ate(C_est, C_ref)["errors"]
    assert np.argmax(e) == 40 and e[40] > 0.4


def test_relative_motion_maps_camera_i_to_camera_j():
    frames, R, t = make_trajectory(n=2)
    R_rel, t_rel = relative_motion(R[:1], t[:1], R[1:], t[1:])
    X = np.array([0.3, -1.0, 2.0])
    assert np.allclose(R_rel[0] @ (R[0] @ X + t[0]) + t_rel[0], R[1] @ X + t[1])


def test_rpe_zero_for_same_path_in_other_world():
    # Relative motions do not depend on the world frame: only the scale s is needed.
    frames, R, t = make_trajectory()
    s, R_a, t_a = known_sim3(seed=4)
    R_o, t_o = in_other_world(R, t, s, R_a, t_a)
    res = rpe(frames, R_o, t_o, R, t, delta=10, s=s)
    assert len(res["frame"]) == 80
    assert res["rot_rmse"] < 1e-6 and res["trans_rmse"] < 1e-9
    assert np.allclose(res["scale_ratio"], 1.0)


def test_rpe_skips_missing_frames():
    frames, R, t = make_trajectory(n=30)
    keep = np.r_[0:12, 15:30:3]        # a tracking gap, then every 3rd frame (like COLMAP)
    res = rpe(frames[keep], R[keep], t[keep], R[keep], t[keep], delta=6, s=1.0)
    # A window needs frame id + 6 to be kept: 6-8, 10, 11 fall in the gap, 24 and 27 run past the end.
    assert set(res["frame"]) == {0, 1, 2, 3, 4, 5, 9, 15, 18, 21}


def test_rpe_scale_ratio_shows_shrinking_scale():
    # Our map shrinks steadily: step k of our path is (1 - 0.005 k) times the true step.
    frames, R, t = make_trajectory()
    C = camera_centres(R, t)
    steps = np.diff(C, axis=1) * (1 - 0.005 * np.arange(1, len(frames)))
    C_est = np.hstack([C[:, :1], C[:, :1] + np.cumsum(steps, axis=1)])
    t_est = -np.einsum("nab,bn->na", R, C_est)
    ratio = rpe(frames, R, t_est, R, t, delta=10, s=1.0)["scale_ratio"]
    assert ratio[0] > 0.95 and ratio[-1] < 0.65
    assert np.all(np.diff(ratio) < 0.05)    # going down (random-walk steps make it a bit bumpy)


def test_anchored_drift_zero_before_and_growing_after_an_error():
    frames, R, t = make_trajectory()
    s, R_a, t_a = known_sim3(seed=5)
    R_o, t_o = in_other_world(R, t, s, R_a, t_a)
    drift, s0 = anchored_drift(frames, R_o, t_o, R, t, scale_frames=10)
    assert np.isclose(s0, s) and np.all(drift < 1e-9)
    # A sudden 0.3 jump in our path at frame 50 (e.g. a bad pose at a doorway) stays in the curve.
    C_o = camera_centres(R_o, t_o)
    C_o[:, 50:] += R_a.T @ np.array([0.3, 0, 0])[:, None] / s
    t_o = -np.einsum("nab,bn->na", R_o, C_o)
    drift, _ = anchored_drift(frames, R_o, t_o, R, t, scale_frames=10)
    assert np.all(drift[:50] < 1e-9) and np.allclose(drift[50:], 0.3)


def test_loop_gap():
    C = np.array([[0.0, 1.0, 1.0, 0.1], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    assert np.isclose(loop_gap(C), 0.1)


def test_load_tum_trajectory(tmp_path):
    (tmp_path / "rgb.txt").write_text(
        "# timestamp filename\n1.00 rgb/1.00.png\n1.50 rgb/1.50.png\n2.01 rgb/2.01.png\n")
    (tmp_path / "groundtruth.txt").write_text(
        "# timestamp tx ty tz qx qy qz qw\n"
        "1.0 1 2 3 0 0 0 1\n"
        "2.0 4 5 6 0 0 0.7071068 0.7071068\n")
    frames, R, t = load_tum_trajectory(tmp_path)
    assert list(frames) == [0, 2]                       # frame 1 (t = 1.5 s) has no ground truth
    assert np.allclose(camera_centres(R, t).T, [[1, 2, 3], [4, 5, 6]])
    R_wc = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    assert np.allclose(R[1], R_wc.T, atol=1e-6)


def test_load_colmap_trajectory(tmp_path):
    names = ["rgb/0.png", "rgb/1.png", "rgb/2.png", "rgb/3.png"]
    _, R, t = make_trajectory(n=4)
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(
        pycolmap.Camera(model="PINHOLE", width=640, height=480, params=[500, 500, 320, 240], camera_id=1))
    for k in (3, 0, 2):                                 # frame 1 not placed; any order
        rec.add_image_with_trivial_frame(pycolmap.Image(name=names[k], camera_id=1, image_id=k + 1),
                                         pycolmap.Rigid3d(np.hstack([R[k], t[k][:, None]])))
    rec.write(tmp_path)
    frames, R_c, t_c = load_colmap_trajectory(tmp_path, names)
    assert list(frames) == [0, 2, 3]
    assert np.allclose(R_c, R[[0, 2, 3]]) and np.allclose(t_c, t[[0, 2, 3]])
