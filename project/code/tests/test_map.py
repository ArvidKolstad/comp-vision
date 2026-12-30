import numpy as np
import pytest

from slam.initialisation import try_initialise
from slam.map import Map, load_segment_maps, map_from_initialisation, save_segment_maps
from synthetic import make_scene


def links_consistent(m):
    """Both directions of every keypoint <-> point link agree."""
    for kf in m.keyframes:
        for i in np.flatnonzero(kf.point_ids >= 0):
            if m.points[kf.point_ids[i]].observations.get(kf.id) != i:
                return False
    for p in m.points.values():
        for kf_id, i in p.observations.items():
            if m.keyframes[kf_id].point_ids[i] != p.id:
                return False
    return True


def synthetic_map():
    """Initialise on a synthetic scene where keypoint i in both images is scene point i."""
    s = make_scene(n_points=300, noise_px=1.0, outlier_frac=0.2)
    result, info = try_initialise(s.x_norm[0], s.x_norm[1], s.K[0, 0])
    assert result is not None, info["reason"]
    rng = np.random.default_rng(0)
    desc = [rng.random((300, 128)).astype(np.float32) for _ in range(2)]
    pairs = np.stack([np.arange(300), np.arange(300)], axis=1)
    m = map_from_initialisation(result, 0, 1, s.x_px[0][:2], desc[0], s.x_px[1][:2], desc[1], pairs)
    return m, result


def test_map_from_initialisation():
    m, result = synthetic_map()
    assert len(m.keyframes) == 2 and len(m.points) == len(result["idx"])
    assert np.allclose(m.keyframes[0].R, np.eye(3)) and np.allclose(m.keyframes[0].t, 0.0)
    assert np.allclose(m.keyframes[1].R, result["R"])
    assert links_consistent(m)
    X = np.array([p.X for p in m.points.values()]).T
    assert np.allclose(X, result["X"][:3])


def test_add_observation_links_both_ways_and_rejects_double_links():
    m = Map()
    kp, desc = np.zeros((2, 5)), np.eye(5, 128, dtype=np.float32)
    k0 = m.add_keyframe(0, np.eye(3), np.zeros(3), kp, desc)
    k1 = m.add_keyframe(5, np.eye(3), np.zeros(3), kp, desc)
    p = m.add_point([0.0, 0.0, 1.0], [(k0, 2)])
    m.add_observation(p, k1, 4)
    assert m.keyframes[k1].point_ids[4] == p and m.points[p].observations == {k0: 2, k1: 4}
    q = m.add_point([1.0, 0.0, 1.0], [])
    with pytest.raises(ValueError):
        m.add_observation(q, k0, 2)       # keypoint 2 already shows point p
    with pytest.raises(ValueError):
        m.add_observation(p, k0, 3)       # p is already seen in keyframe 0
    assert links_consistent(m)


def test_point_descriptor_is_from_newest_keyframe():
    m = Map()
    kp, rng = np.zeros((2, 3)), np.random.default_rng(1)
    descs = [rng.random((3, 128)).astype(np.float32) for _ in range(3)]
    ids = [m.add_keyframe(f, np.eye(3), np.zeros(3), kp, d) for f, d in enumerate(descs)]
    p = m.add_point([0.0, 0.0, 1.0], [(ids[1], 0)])
    assert np.array_equal(m.points[p].desc, descs[1][0])
    m.add_observation(p, ids[0], 1)       # older keyframe: descriptor unchanged
    assert np.array_equal(m.points[p].desc, descs[1][0])
    m.add_observation(p, ids[2], 2)       # newer keyframe: descriptor updated
    assert np.array_equal(m.points[p].desc, descs[2][2])


def test_remove_point_unlinks_everywhere():
    m, _ = synthetic_map()
    pid = next(iter(m.points))
    observations = dict(m.points[pid].observations)
    m.remove_point(pid)
    assert pid not in m.points
    for kf_id, i in observations.items():
        assert m.keyframes[kf_id].point_ids[i] == -1
    assert links_consistent(m)


def test_local_points_only_from_given_keyframes():
    m = Map()
    kp, desc = np.zeros((2, 4)), np.random.default_rng(2).random((4, 128)).astype(np.float32)
    k = [m.add_keyframe(f, np.eye(3), np.zeros(3), kp, desc) for f in range(3)]
    m.add_point([0.0, 0.0, 1.0], [(k[0], 0)])                      # only the oldest keyframe
    shared = m.add_point([1.0, 0.0, 1.0], [(k[1], 1), (k[2], 1)])  # both recent keyframes
    new = m.add_point([2.0, 0.0, 1.0], [(k[2], 2)])
    ids, X, d = m.local_points([k[1], k[2]])
    assert sorted(ids) == sorted([shared, new])                     # each once, old one excluded
    assert X.shape == (4, 2) and np.allclose(X[3], 1.0) and d.shape == (2, 128)
    assert np.allclose(X[:3, list(ids).index(new)], [2.0, 0.0, 1.0])



def test_covisible_keyframes_ranked_by_shared_points_then_newest():
    m = Map()
    kp, desc = np.zeros((2, 8)), np.random.default_rng(3).random((8, 128)).astype(np.float32)
    for f in range(5):
        m.add_keyframe(f, np.eye(3), np.zeros(3), kp, desc)
    for i in range(3):                                   # keyframe 3 shares 3 points with 0,
        m.add_point([i, 0.0, 1.0], [(0, i), (3, i)])
    m.add_point([3.0, 0.0, 1.0], [(1, 3), (3, 3)])       # 1 with 1, and 1 with 2
    m.add_point([4.0, 0.0, 1.0], [(2, 4), (3, 4)])
    assert m.covisible_keyframes(3, 3) == [3, 0, 2]      # most shared first; tie 1/2 -> newer
    assert m.covisible_keyframes(3, 5) == [3, 0, 2, 1, 4]  # keyframe 4 shares none: fill
    assert m.covisible_keyframes(4, 3) == [4, 3, 2]      # no points at all: newest ones
    assert m.covisible_keyframes(1, 3) == [1, 3, 4]      # shared first, then newest
    assert m.covisible_keyframes(0, 1) == [0]


def test_remove_observation_unlinks_both_sides_and_updates_descriptor():
    m = Map()
    rng = np.random.default_rng(0)
    for k in range(3):
        m.add_keyframe(k, np.eye(3), np.zeros(3), np.zeros((2, 5)), rng.random((5, 128)))
    pid = m.add_point([0.0, 0.0, 5.0], [(0, 1), (1, 2), (2, 3)])
    m.remove_observation(pid, 2)                        # the newest keyframe
    assert m.keyframes[2].point_ids[3] == -1 and 2 not in m.points[pid].observations
    assert np.array_equal(m.points[pid].desc, m.keyframes[1].desc[2])   # now keyframe 1's
    assert links_consistent(m)


def three_keyframes():
    m = Map()
    rng = np.random.default_rng(0)
    for k in range(3):
        m.add_keyframe(k, np.eye(3), np.zeros(3), np.zeros((2, 5)), rng.random((5, 128)))
    return m


def test_merge_points_moves_observations_and_keeps_position():
    m = three_keyframes()
    keep = m.add_point([0.0, 0.0, 5.0], [(0, 1)])
    drop = m.add_point([0.1, 0.0, 5.2], [(1, 2), (2, 3)])
    m.merge_points(keep, drop)
    assert drop not in m.points and m.points[keep].observations == {0: 1, 1: 2, 2: 3}
    assert m.keyframes[2].point_ids[3] == keep
    assert np.allclose(m.points[keep].X, [0.0, 0.0, 5.0])
    assert np.array_equal(m.points[keep].desc, m.keyframes[2].desc[3])   # newest keyframe
    assert links_consistent(m)


def test_merge_points_conflict_keeps_existing_link_and_frees_keypoint():
    m = three_keyframes()
    keep = m.add_point([0.0, 0.0, 5.0], [(0, 1)])
    drop = m.add_point([0.0, 0.0, 5.0], [(0, 3), (1, 2)])   # keyframe 0 sees both points
    m.merge_points(keep, drop)
    assert m.points[keep].observations == {0: 1, 1: 2}
    assert m.keyframes[0].point_ids[3] == -1               # drop's keypoint is free again
    assert links_consistent(m)


def test_merge_points_with_itself_raises():
    m = three_keyframes()
    p = m.add_point([0.0, 0.0, 5.0], [(0, 1)])
    with pytest.raises(ValueError):
        m.merge_points(p, p)


def test_segment_maps_round_trip_reloads_features(tmp_path):
    m = three_keyframes()
    feats = {kf.frame: (kf.kp_px, kf.desc) for kf in m.keyframes}  # stands in for the feature cache
    p = m.add_point([0.0, 0.0, 5.0], [(0, 1), (2, 3)])
    seg = {"m": m, "start": 0, "traj": [(0, np.eye(3), np.zeros(3))]}
    save_segment_maps(tmp_path / "s.pkl", [seg], {"n_features": 5})
    assert m.keyframes[0].desc is not None  # the saved copy is stripped, not the map itself
    (back,) = load_segment_maps(tmp_path / "s.pkl", {"n_features": 5}, lambda k: feats[k])
    assert back["start"] == 0 and back["m"].points[p].observations == {0: 1, 2: 3}
    for a, b in zip(back["m"].keyframes, m.keyframes):
        assert np.array_equal(a.desc, b.desc) and np.array_equal(a.point_ids, b.point_ids)
    assert np.array_equal(back["m"].points[p].desc, m.points[p].desc)  # rebuilt from keyframe 2
    assert m.points[p].desc is not None  # the run's own map keeps its descriptors
    assert links_consistent(back["m"])
    with pytest.raises(ValueError):
        load_segment_maps(tmp_path / "s.pkl", {"n_features": 9}, lambda k: feats[k])
