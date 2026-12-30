import numpy as np
from scipy.spatial.transform import Rotation

from slam.evaluation import rotation_error_deg
from slam.map import Map
from slam.merging import estimate_sim3, find_overlap, join_maps
from synthetic import make_scene
from test_map import links_consistent

# Hidden transform from map j's frame to map i's: X_i = S * R_S @ X_j + T.
S = 2.5
R_S = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
T = np.array([1.0, -2.0, 0.5])


def build_map(sc, cams, X, R, t, desc, rng):
    """Keyframes for the given cameras (poses R, t in this map's frame) and one point per scene
    point at X (3, n), seen at keypoint n in every keyframe; descriptors with a little noise."""
    m = Map()
    for c in cams:
        noisy = desc + rng.normal(scale=0.01, size=desc.shape).astype(np.float32)
        m.add_keyframe(c, R[c], t[c], sc.x_px[c][:2], noisy)
    for n in range(X.shape[1]):
        m.add_point(X[:, n], [(k, n) for k in range(len(cams))])
    return m


def two_maps(noise_px=1.0, seed=0):
    """Map i from cameras 0-1 in the scene's frame, map j from cameras 2-3 in another frame
    (scale, rotation and origin hidden in S, R_S, T), both of the same 300 scene points.

    A camera with pose (R_c, t_c) in i: R_c X_i + t_c = s (R_c R_S X_j + (R_c T + t_c) / s), so its
    pose in j is (R_c R_S, (R_c T + t_c) / S) up to the scale s, which projection ignores."""
    sc = make_scene(n_points=300, n_cameras=4, noise_px=noise_px, seed=seed)
    rng = np.random.default_rng(seed)
    desc = rng.random((300, 128)).astype(np.float32)
    X_i = sc.X[:3]
    X_j = R_S.T @ (X_i - T[:, None]) / S
    R_j = [R @ R_S for R in sc.R]
    t_j = [(R @ T + t) / S for R, t in zip(sc.R, sc.t)]
    m_i = build_map(sc, [0, 1], X_i, sc.R, sc.t, desc, rng)
    m_j = build_map(sc, [2, 3], X_j, R_j, t_j, desc, rng)
    return sc, m_i, m_j


def test_find_overlap_pairs_the_same_scene_points():
    sc, m_i, m_j = two_maps()
    overlap = find_overlap(m_i, m_j, sc.K)
    assert [o["kf_j"] for o in overlap] == [0, 1]
    for o in overlap:
        kp, p_i, p_j = o["pairs"].T
        # ~85 % of the points pass tracking's 2 px with 1 px noise; every pair is one scene point.
        assert len(kp) > 200 and np.array_equal(p_i, kp) and np.array_equal(p_j, kp)


def test_estimate_sim3_recovers_hidden_transform():
    sc, m_i, m_j = two_maps()
    res = estimate_sim3(m_i, m_j, find_overlap(m_i, m_j, sc.K), sc.K)
    assert res["success"] and res["reason"] is None and res["n_keyframes"] == 2
    assert abs(res["s"] / S - 1) < 0.01 and rotation_error_deg(res["R"], R_S) < 0.5
    assert np.linalg.norm(res["t"] - T) < 0.05 * S
    assert res["inliers"].mean() > 0.9


def test_estimate_sim3_rejects_wrong_pairs():
    sc, m_i, m_j = two_maps()
    overlap = find_overlap(m_i, m_j, sc.K)
    rng = np.random.default_rng(1)
    wrong = []
    for o in overlap:  # 30 % of the pairs point at another scene point of j
        bad = rng.random(len(o["pairs"])) < 0.3
        o["pairs"][bad, 2] = rng.permutation(o["pairs"][bad, 2])
        wrong.append(o["pairs"][:, 1] != o["pairs"][:, 2])
    res = estimate_sim3(m_i, m_j, overlap, sc.K)
    assert res["success"] and abs(res["s"] / S - 1) < 0.01
    assert rotation_error_deg(res["R"], R_S) < 0.5
    is_wrong = res["pairs"][:, 2] != res["pairs"][:, 3]
    assert is_wrong.sum() > 50 and not np.any(res["inliers"] & is_wrong)


def test_other_place_has_no_overlap():
    sc, m_i, _ = two_maps()
    _, _, m_other = two_maps(seed=5)  # another scene with other descriptors
    overlap = find_overlap(m_i, m_other, sc.K)
    res = estimate_sim3(m_i, m_other, overlap, sc.K)
    assert overlap == [] and not res["success"] and res["reason"] == "no verified keyframe"


def test_pairs_that_agree_on_no_sim3_are_rejected():
    """j's keyframes relocalise in i (their 2D-3D matches are right), but j's own 3D points are
    shuffled, so the 3D-3D pairs fit no single Sim(3)."""
    sc, m_i, m_j = two_maps()
    X = np.array([m_j.points[p].X for p in range(300)])
    for p, n in enumerate(np.random.default_rng(2).permutation(300)):
        m_j.points[p].X = X[n]
    overlap = find_overlap(m_i, m_j, sc.K)
    res = estimate_sim3(m_i, m_j, overlap, sc.K)
    assert len(overlap) == 2 and not res["success"] and res["reason"] == "too few inliers"


def test_one_keyframe_is_not_enough():
    sc, m_i, m_j = two_maps()
    overlap = find_overlap(m_i, m_j, sc.K)[:1]
    res = estimate_sim3(m_i, m_j, overlap, sc.K)
    assert not res["success"] and res["reason"] == "too few keyframes"


def all_pairs(n=300):
    """Rows (kf_j, keypoint, p_i, p_j): in two_maps, keypoint n of every keyframe is scene point n."""
    ids = np.arange(n)
    return np.stack([np.zeros(n, dtype=int), ids, ids, ids], axis=1), np.ones(n, dtype=bool)


def test_join_puts_keyframes_at_their_true_poses():
    sc, m_i, m_j = two_maps(noise_px=0.0)
    out = join_maps(m_i, m_j, S, R_S, T, *all_pairs())
    assert list(out["kf_ids"]) == [2, 3] and len(m_i.keyframes) == 4
    for c in (2, 3):  # sim3_pose undoes how two_maps wrote cameras 2-3 in j's frame
        assert np.allclose(m_i.keyframes[c].R, sc.R[c]) and np.allclose(m_i.keyframes[c].t, sc.t[c])
        assert m_i.keyframes[c].frame == c


def test_join_merges_every_agreeing_pair():
    sc, m_i, m_j = two_maps(noise_px=0.0)
    out = join_maps(m_i, m_j, S, R_S, T, *all_pairs())
    assert out["n_merged"] == 300 and out["n_added"] == 0 and out["n_skipped"] == 0
    assert len(m_i.points) == 300
    assert all(sorted(p.observations) == [0, 1, 2, 3] for p in m_i.points.values())
    assert links_consistent(m_i)


def test_join_adds_unpaired_points_at_their_position_in_i():
    sc, m_i, m_j = two_maps(noise_px=0.0)
    pairs, inliers = all_pairs()
    inliers[200:] = False  # points 200-299 of j have no agreeing pair
    out = join_maps(m_i, m_j, S, R_S, T, pairs, inliers)
    assert out["n_merged"] == 200 and out["n_added"] == 100 and len(m_i.points) == 400
    for n in range(200, 300):
        new = m_i.points[out["point_ids"][n]]
        assert np.allclose(new.X, sc.X[:3, n]) and sorted(new.observations) == [2, 3]
    assert links_consistent(m_i)


def test_join_point_of_j_paired_twice_is_merged_once():
    sc, m_i, m_j = two_maps(noise_px=0.0)
    pairs = np.array([[0, 0, 0, 0], [0, 0, 1, 0]])  # j's point 0 paired with i's points 0 and 1
    out = join_maps(m_i, m_j, S, R_S, T, pairs, np.ones(2, dtype=bool))
    assert out["n_merged"] == 1 and out["n_skipped"] == 1 and out["point_ids"][0] == 0
    assert sorted(m_i.points[1].observations) == [0, 1]  # i's point 1 is left alone
    assert links_consistent(m_i)


def test_join_leaves_map_j_unchanged():
    sc, m_i, m_j = two_maps(noise_px=0.0)
    before = [(kf.R.copy(), kf.t.copy(), kf.point_ids.copy()) for kf in m_j.keyframes]
    X_before = {p.id: (p.X.copy(), dict(p.observations)) for p in m_j.points.values()}
    join_maps(m_i, m_j, S, R_S, T, *all_pairs())
    for kf, (R, t, ids) in zip(m_j.keyframes, before):
        assert np.array_equal(kf.R, R) and np.array_equal(kf.t, t) and np.array_equal(kf.point_ids, ids)
    assert all(np.array_equal(p.X, X_before[p.id][0]) and p.observations == X_before[p.id][1]
               for p in m_j.points.values())


def test_overlap_sim3_join_end_to_end():
    sc, m_i, m_j = two_maps(noise_px=1.0)
    res = estimate_sim3(m_i, m_j, find_overlap(m_i, m_j, sc.K), sc.K)
    join_maps(m_i, m_j, res["s"], res["R"], res["t"], res["pairs"], res["inliers"])
    for c in (2, 3):
        kf = m_i.keyframes[c]
        C_true = -sc.R[c].T @ sc.t[c]
        assert rotation_error_deg(kf.R, sc.R[c]) < 0.5
        assert np.linalg.norm(kf.centre - C_true) < 0.02 * 5.0  # 2 % of the scene depth
    assert links_consistent(m_i)
