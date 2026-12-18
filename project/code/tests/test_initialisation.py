import numpy as np

from slam.evaluation import rotation_error_deg
from slam.initialisation import InitSearch, find_initial_pair, try_initialise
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


def video(start="blank", n_start=6, n_frames=14, step=0.15, seed=0):
    """A fake video. Frames 0 .. n_start-1 are a hard start:
        start="blank" : nothing matchable (random descriptors), like a featureless wall;
        start="plane" : a textured plane seen by a camera moving sideways (plenty of matches,
                        but every pair is "planar scene"), like a poster on a wall.
    From frame n_start on, camera k sees one 3D scene and moves `step` sideways per frame.
    Returns the scene's K and features(k) -> (kp_px, desc)."""
    s = make_scene(n_points=300, n_cameras=n_frames, baseline=step, noise_px=0.5, seed=seed)
    wall = make_scene(n_points=300, n_cameras=n_frames, baseline=step, noise_px=0.5, planar=True,
                      seed=seed + 1)
    rng = np.random.default_rng(seed)
    desc, wall_desc = rng.random((2, 300, 128)).astype(np.float32)
    noisy = lambda d: d + rng.normal(scale=0.01, size=d.shape).astype(np.float32)

    def features(k):
        if k >= n_start:
            return s.x_px[k][:2], noisy(desc)
        if start == "plane":
            return wall.x_px[k][:2], noisy(wall_desc)
        return rng.uniform(0, 600, (2, 300)), rng.random((300, 128)).astype(np.float32)
    return s.K, features


CFG = {"init": {}, "matching": {}}   # function defaults


def test_init_search_slides_when_matches_run_out():
    """Blank start: every pair has too few matches, so the reference moves on at once, frame by
    frame, without waiting for the window; frame 6 is the first with texture, (6, 7) is accepted."""
    K, features = video("blank")
    pair, log = find_initial_pair(features, K, CFG, start=0, end=14, window=100)
    assert pair is not None and pair[1:3] == (6, 7) and pair[0]["X"].shape[1] > 100
    assert [row["ref"] for row in log] == [0, 1, 2, 3, 4, 5, 6]


def test_init_search_slides_after_the_window():
    """Planar start: plenty of matches but always "planar scene", so the reference only moves
    after the window (3 frames): 0 -> 3 -> 6. (3, 6) has too few matches (another scene)."""
    K, features = video("plane")
    pair, log = find_initial_pair(features, K, CFG, start=0, end=14, window=3)
    assert pair is not None and pair[1:3] == (6, 7)
    assert [row["ref"] for row in log] == [0, 0, 0, 3, 3, 3, 6]
    assert {row["reason"] for row in log[:5]} == {"planar scene or pure rotation"}
