import numpy as np
import pycolmap
import pytest
from scipy.spatial.transform import Rotation

from slam.evaluation import (
    split_at_gaps,
    anchored_drift,
    apply_sim3,
    area_labels,
    binned_median,
    by_area,
    cell_stats,
    ate,
    camera_centres,
    cloud_accuracy,
    direction_error_deg,
    loop_gap,
    loss_events,
    match_frames,
    median_scene_depth,
    nearest_distances,
    predicted_depth_error,
    relative_motion,
    relative_pose,
    rotation_error_deg,
    rpe,
    umeyama,
    umeyama_ransac,
)
from slam.geometry import pflat, triangulate_dlt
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


def corrupted_pairs(n, outlier_ratio, noise, seed):
    """(X, Y, s, R, t, is_inlier): map points X (a 4 x 3 x 2 room), Y = s R X + t with noise
    (in Y's units), and a share of the pairs replaced by random points of the room (wrong matches)."""
    rng = np.random.default_rng(seed)
    s, R, t = known_sim3(seed)
    X = rng.uniform([-2, -1.5, 0], [2, 1.5, 2], (n, 3)).T
    Y = apply_sim3(s, R, t, X) + rng.normal(0, noise, X.shape)
    is_inlier = rng.random(n) >= outlier_ratio
    wrong = rng.uniform([-2, -1.5, 0], [2, 1.5, 2], (n, 3)).T
    Y[:, ~is_inlier] = apply_sim3(s, R, t, wrong[:, ~is_inlier])
    return X, Y, s, R, t, is_inlier


def test_umeyama_ransac_exact_with_half_outliers():
    X, Y, s, R, t, is_inlier = corrupted_pairs(200, 0.5, 0.0, seed=3)
    s_hat, R_hat, t_hat, inliers = umeyama_ransac(X, Y, thr=1e-6 * s)
    assert np.isclose(s_hat, s) and np.allclose(R_hat, R) and np.allclose(t_hat, t)
    assert np.array_equal(inliers, is_inlier)


def test_umeyama_ransac_with_noise_and_outliers():
    # Noise sigma 0.01 and threshold 3 sigma, both in Y's units; 30 % wrong matches.
    X, Y, s, R, t, is_inlier = corrupted_pairs(300, 0.3, 0.01, seed=4)
    s_hat, R_hat, t_hat, inliers = umeyama_ransac(X, Y, thr=0.03)
    assert abs(s_hat / s - 1) < 0.01 and rotation_error_deg(R_hat, R) < 0.5
    assert np.mean(inliers[is_inlier]) > 0.95       # true pairs kept
    # Wrong matches are rejected, except those that land near the true point by chance.
    far = np.linalg.norm(Y - apply_sim3(s, R, t, X), axis=0) > 0.1
    assert not np.any(inliers & far)
    # Plain umeyama on the same pairs is pulled off by the wrong matches.
    assert rotation_error_deg(umeyama(X, Y)[1], R) > rotation_error_deg(R_hat, R)


def test_umeyama_ransac_same_seed_same_result():
    X, Y, *_ = corrupted_pairs(100, 0.6, 0.01, seed=5)
    a, b = umeyama_ransac(X, Y, thr=0.05, seed=7), umeyama_ransac(X, Y, thr=0.05, seed=7)
    assert a[0] == b[0] and np.array_equal(a[3], b[3])


def test_umeyama_ransac_residual_fn_replaces_distance():
    # Noise grows with depth, as for triangulated points (sigma ~ Z^2). A fixed 3D threshold
    # rejects the far true pairs; a residual in units of the expected noise keeps them (what a
    # reprojection error in pixels does in merging).
    rng = np.random.default_rng(6)
    s, R, t = known_sim3(6)
    X = rng.uniform([-1, -1, 1], [1, 1, 8], (300, 3)).T  # depth Z = X[2] from 1 to 8
    sigma = 0.002 * X[2] ** 2 * s  # in Y's units
    Y = apply_sim3(s, R, t, X) + rng.normal(0, 1, X.shape) * sigma
    is_inlier = np.arange(300) >= 60  # the first 20 % are wrong matches
    Y[:, ~is_inlier] = apply_sim3(s, R, t, rng.uniform([-1, -1, 1], [1, 1, 8], (60, 3)).T)
    far = X[2] > 5

    *_, fixed = umeyama_ransac(X, Y, thr=3 * 0.002 * 2**2 * s)  # 3 sigma at depth 2
    noise_units = lambda s_, R_, t_: np.linalg.norm(Y - apply_sim3(s_, R_, t_, X), axis=0) / sigma
    *_, scaled = umeyama_ransac(X, Y, thr=4.0, residual_fn=noise_units)  # chi2(3) 99.9 % ~ 4^2
    assert fixed[is_inlier & far].mean() < 0.5
    assert scaled[is_inlier & far].mean() > 0.9
    assert scaled[~is_inlier].mean() < 0.05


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


def test_nearest_distances():
    X_to = np.array([[0.0, 1.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    X_from = np.array([[0.2, 4.0], [0.0, 0.0], [0.0, 0.0]])
    assert np.allclose(nearest_distances(X_from, X_to), [0.2, 1.0])
    assert np.all(np.isinf(nearest_distances(X_from, np.zeros((3, 0)))))


def test_median_scene_depth():
    X = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 3.0, 4.0]])   # 2, 3, 4 from the camera
    assert np.isclose(median_scene_depth(X, np.zeros((3, 1))), 3.0)


def test_cloud_accuracy_after_trajectory_alignment():
    """The reference: 2000 points in a room-sized box and a camera path through it. Our run: the
    same path and the left half of the points (x < 0), both in another world frame and scale,
    with noise; 10 % of our points are badly wrong (e.g. wrong matches). Aligning with the
    trajectory's Sim(3), as analyse_run does, should give precision ~0.9 and recall ~0.45."""
    rng = np.random.default_rng(0)
    X_ref = rng.uniform([-3, -1, 2], [3, 1, 6], (2000, 3)).T
    u = np.linspace(0, np.pi, 50)   # a curved walk: on a straight line the rotation about it is free
    C_ref = np.vstack([2 * np.cos(u), 0.3 * np.sin(2 * u), 1.5 * np.sin(u)])
    s, R, t = 0.3, Rotation.from_euler("xyz", [10, -40, 25], degrees=True).as_matrix(), np.array([1.0, 2.0, 3.0])
    to_ours = lambda X: apply_sim3(s, R, t, X)                       # reference -> our frame

    left = X_ref[:, X_ref[0] < 0]
    X_est = to_ours(left + rng.normal(scale=0.005, size=left.shape))
    wrong = rng.random(X_est.shape[1]) < 0.1
    X_est[:, wrong] += s * rng.normal(scale=1.0, size=(3, wrong.sum()))   # ~1 m off
    C_est = to_ours(C_ref + rng.normal(scale=0.005, size=C_ref.shape))

    a = ate(C_est, C_ref)
    X_aligned = apply_sim3(a["s"], a["R"], a["t"], X_est)
    tau = 0.02 * median_scene_depth(X_ref, C_ref)
    res = cloud_accuracy(X_aligned, X_ref, tau)
    assert abs(res["precision"] - (1 - wrong.mean())) < 0.03
    # Reference points lie ~0.3 apart, far more than tau, so a reference point is only covered
    # by its own counterpart: the wrong 10 % leave theirs uncovered.
    assert abs(res["recall"] - np.mean(X_ref[0] < 0) * (1 - wrong.mean())) < 0.02
    assert res["d"].shape == (X_est.shape[1],) and res["e"].shape == (X_ref.shape[1],)
    assert np.median(res["d"][wrong]) > 10 * np.median(res["d"][~wrong])   # the wrong points stand out
    assert 0 < res["f_score"] < 1


def test_area_labels_and_by_area():
    ranges = [("plain_wall", 0, 99), ("doorway", 100, 349), ("repetitive", 1850, 2099)]
    frames = np.array([0, 99, 100, 500, 1900])
    labels = area_labels(frames, ranges)
    assert list(labels) == ["plain_wall", "plain_wall", "doorway", "other", "repetitive"]
    values = np.array([1.0, 3.0, 5.0, np.nan, 7.0])
    med = by_area(labels, values)
    assert list(med) == ["plain_wall", "doorway", "other", "repetitive"]   # order of appearance
    assert med["plain_wall"] == 2.0 and med["doorway"] == 5.0 and np.isnan(med["other"])
    assert by_area(labels, values, np.nansum)["plain_wall"] == 4.0


def test_loss_events():
    frames = np.arange(10, 20)
    success = [1, 1, 0, 0, 0, 1, 0, 1, 1, 0]
    assert list(loss_events(frames, success)) == [12, 16, 19]
    assert list(loss_events([5, 6], [0, 1])) == [5]          # failing from the start counts too


def test_predicted_depth_error_matches_monte_carlo():
    """Two cameras 0.1 apart look at a point 3 away (angle ~1.9 deg), 0.5 px noise in both images,
    f = 1435 px: the spread of the DLT depth should match sqrt(2) sigma / (f alpha) within 10 %."""
    rng = np.random.default_rng(0)
    f, sigma, b, Z, n = 1435.0, 0.5, 0.1, 3.0, 20000
    P1 = np.hstack([np.eye(3), [[b / 2], [0], [0]]])        # centre (-b/2, 0, 0)
    P2 = np.hstack([np.eye(3), [[-b / 2], [0], [0]]])       # centre (+b/2, 0, 0)
    X = np.tile([[0.0], [0.0], [Z], [1.0]], n)
    x1, x2 = pflat(P1 @ X), pflat(P2 @ X)
    x1[:2] += rng.normal(scale=sigma / f, size=(2, n))
    x2[:2] += rng.normal(scale=sigma / f, size=(2, n))
    Z_est = pflat(triangulate_dlt([x1, x2], [P1, P2]))[2]
    alpha = np.degrees(2 * np.arctan(b / 2 / Z))
    assert abs(np.std(Z_est) / Z / predicted_depth_error(alpha, sigma, f) - 1) < 0.1


def test_binned_median():
    med, n = binned_median([0.5, 1.5, 1.6, 3.5], [1.0, 2.0, 4.0, 9.0], np.array([0, 1, 2, 3, 4]))
    assert np.allclose(med[[0, 1, 3]], [1.0, 3.0, 9.0]) and np.isnan(med[2])
    assert list(n) == [1, 2, 0, 1]


def test_cell_stats_2d_and_3d():
    """Two 2D cells of side 1 with known values, one point alone in a third cell (dropped with
    min_count 2); the same in 3D."""
    X = np.array([[0.1, 0.2, 0.3, 1.5, 1.6, 1.7, 5.0],
                  [0.1, 0.5, 0.9, 0.2, 0.4, 0.6, 5.0]])
    values = np.array([1.0, 2.0, 9.0, 4.0, 5.0, 6.0, 100.0])
    cells, centres, med, n = cell_stats(X, values, cell=1.0, min_count=2, origin=[0.0, 0.0])
    assert cells.tolist() == [[0, 0], [1, 0]] and med.tolist() == [2.0, 5.0] and n.tolist() == [3, 3]
    assert np.allclose(centres, [[0.5, 1.5], [0.5, 0.5]])
    X3 = np.vstack([X, np.zeros(7)])
    _, _, med3, _ = cell_stats(X3, values, cell=1.0, min_count=2, origin=[0.0, 0.0, 0.0])
    assert med3.tolist() == [2.0, 5.0]
    _, _, share, _ = cell_stats(X, values > 4.5, cell=1.0, min_count=2, origin=[0.0, 0.0], reduce=np.mean)
    assert np.allclose(share, [1 / 3, 2 / 3])   # share of points above 4.5 per cell


def test_split_at_gaps():
    # A fused map: frames 0-24 and 300-312 (joined segments), plus a short loss at 18 -> 24.
    frames = np.array([0, 6, 12, 18, 24, 300, 306, 312])
    parts = split_at_gaps(frames, max_gap=30)
    assert [frames[p].tolist() for p in parts] == [[0, 6, 12, 18, 24], [300, 306, 312]]
    assert len(split_at_gaps(frames, max_gap=300)) == 1      # no gap above 300
    assert len(split_at_gaps(np.array([5]), max_gap=30)) == 1  # one frame: one stretch
