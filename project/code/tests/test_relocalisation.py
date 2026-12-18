import numpy as np

from slam.evaluation import rotation_error_deg
from slam.map import Map
from slam.relocalisation import rank_keyframes, relocalise
from test_tracking import map_and_frame

TRACKING = {"n_local_keyframes": 2}


def add_area(m, desc, n_points=300, seed=1):
    """Two keyframes of another place: random 3D points with the given descriptors, so it looks
    like the frame (a repeated pattern) when desc is the frame's, and unlike it otherwise."""
    rng = np.random.default_rng(seed)
    kp = rng.uniform(0, 600, size=(2, n_points))
    first = len(m.keyframes)
    for k in range(2):
        m.add_keyframe(first + k, np.eye(3), np.array([0.0, 0.0, 50.0]), kp, desc)
    for i in range(n_points):
        m.add_point(rng.uniform(-5, 5, size=3), [(first, i), (first + 1, i)])
    return [first, first + 1]


def test_rank_keyframes_puts_the_frames_place_first():
    s, m, kp, desc = map_and_frame()
    add_area(m, np.random.default_rng(7).random((300, 128)).astype(np.float32))
    kf_ids, n = rank_keyframes(m, desc)
    assert set(kf_ids[:2]) == {0, 1} and n[0] > 200 and n[2] < 30
    assert np.all(np.diff(n) <= 0)


def test_relocalise_finds_the_old_area():
    """The newest keyframes show another place, so normal tracking fails; relocalisation finds
    keyframes 0/1 and the true pose."""
    s, m, kp, desc = map_and_frame()
    add_area(m, np.random.default_rng(7).random((300, 128)).astype(np.float32))
    res = relocalise(m, kp, desc, s.K, tracking=TRACKING)
    assert res["success"] and res["ref_kf"] in (0, 1) and res["n_inliers"] > 250
    assert rotation_error_deg(res["R"], s.R[2]) < 0.5
    assert np.linalg.norm(res["t"] - s.t[2]) < 0.05
    assert len(res["candidates"]) == 2  # the other area has too few matches to be tried


def test_unknown_place_has_no_candidate():
    s, m, kp, _ = map_and_frame()
    desc = np.random.default_rng(8).random((300, 128)).astype(np.float32)
    res = relocalise(m, kp, desc, s.K, tracking=TRACKING)
    assert not res["success"] and res["reason"] == "no candidate" and res["ref_kf"] is None


def test_repeated_pattern_is_rejected_by_geometry():
    """A place with the same descriptors but other 3D points ranks high, but its matches agree
    on no camera pose: alone it is not verified, next to the true place it loses."""
    s, m, kp, desc = map_and_frame()
    only_decoy = Map()
    add_area(only_decoy, m.keyframes[0].desc)
    res = relocalise(only_decoy, kp, desc, s.K, tracking=TRACKING)
    assert not res["success"] and res["reason"] == "not verified"
    assert len(res["candidates"]) == 2 and max(c[2] for c in res["candidates"]) < 50

    decoy = add_area(m, m.keyframes[0].desc)
    kf_ids, _ = rank_keyframes(m, desc)
    assert set(kf_ids[:2]) == set(decoy)  # newer, so first on equal counts
    res = relocalise(m, kp, desc, s.K, tracking=TRACKING)
    assert res["success"] and res["ref_kf"] in (0, 1)
