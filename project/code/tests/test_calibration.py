import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from slam.calibration import board_points, calibrate, detect_corners, make_board

# Roughly an iPhone main camera at 1080p, with mild barrel distortion.
K_TRUE = np.array([[1450.0, 0.0, 955.0], [0.0, 1450.0, 545.0], [0.0, 0.0, 1.0]])
DIST_TRUE = np.array([0.08, -0.15, 0.0005, -0.0003, 0.05])
SIZE = (1920, 1080)
COLS, ROWS, SQUARE = 9, 6, 37.0     # mm, a 27" screen board


def synthetic_views(n=30, noise_px=0.2, seed=0, dist=DIST_TRUE):
    """Board corners seen from n random poses 0.8-2 m away, tilted up to ~40 degrees, spread over
    the image; only views with every corner inside the image are kept."""
    rng = np.random.default_rng(seed)
    obj = board_points(COLS, ROWS, SQUARE)
    obj = obj - obj.mean(axis=0)            # board centred on its own origin
    views = []
    while len(views) < n:
        rvec = Rotation.from_euler("xyz", rng.uniform(-40, 40, 3) * [1, 1, 0.5], degrees=True).as_rotvec()
        z = rng.uniform(800, 2000)
        tvec = np.array([rng.uniform(-0.45, 0.45) * z, rng.uniform(-0.25, 0.25) * z, z])
        px, _ = cv2.projectPoints(obj, rvec, tvec, K_TRUE, dist)
        px = px.reshape(-1, 2) + rng.normal(0, noise_px, (len(obj), 2))
        if np.all((px > 0) & (px < SIZE)):
            views.append(px)
    return views


def test_calibrate_recovers_known_camera():
    res = calibrate(synthetic_views(), SIZE, COLS, ROWS, SQUARE, simple_dist=False)
    K = res["K"]
    assert abs(K[0, 0] / K_TRUE[0, 0] - 1) < 0.005 and abs(K[1, 1] / K_TRUE[1, 1] - 1) < 0.005
    # The principal point is the least well-determined parameter (it trades off against the
    # tangential terms p1, p2): a few px off is normal, ~0.2 deg of direction at f = 1450 px.
    assert np.allclose(K[:2, 2], K_TRUE[:2, 2], atol=10.0)
    assert np.allclose(res["dist"][:2], DIST_TRUE[:2], atol=0.02)
    assert res["rms"] < 0.4                 # about the corner noise (0.2 px per axis)


def test_calibrate_drops_bad_views():
    views = synthetic_views()
    for i in (3, 11):                       # e.g. motion blur: corners several px off
        views[i] = views[i] + np.random.default_rng(i).normal(0, 3.0, views[i].shape)
    res = calibrate(views, SIZE, COLS, ROWS, SQUARE, simple_dist=False)
    assert not res["kept"][3] and not res["kept"][11] and res["kept"].sum() == len(views) - 2
    assert abs(res["K"][0, 0] / K_TRUE[0, 0] - 1) < 0.005


def test_simple_distortion_model():
    """A lens with only k1, k2 (as the phone measured): the default model recovers it and keeps
    k3, p1, p2 at exactly 0."""
    res = calibrate(synthetic_views(dist=np.array([0.06, -0.04, 0.0, 0.0, 0.0])), SIZE, COLS, ROWS, SQUARE)
    assert abs(res["K"][0, 0] / K_TRUE[0, 0] - 1) < 0.005
    assert np.allclose(res["K"][:2, 2], K_TRUE[:2, 2], atol=5.0)
    assert np.allclose(res["dist"][:2], [0.06, -0.04], atol=0.01)
    assert np.all(res["dist"][2:] == 0.0)


def test_detect_corners_on_a_rendered_board():
    # The board image as shown on screen, seen under a perspective warp: the detector must find all
    # corners where the homography puts them (OpenCV may start from either end of the board).
    square = 60
    board = make_board(COLS, ROWS, square)
    H = np.array([[0.8, 0.1, 150.0], [-0.05, 0.9, 80.0], [1e-4, 5e-5, 1.0]])
    img = cv2.warpPerspective(board, H, (1100, 800), borderValue=255)
    found = detect_corners(img, COLS, ROWS)
    # Inner corner (i, j) of the board image sits at margin + (i + 1) * square.
    grid = (board_points(COLS, ROWS, 1.0)[:, :2] + 1) * square + square
    expected = cv2.perspectiveTransform(grid[None].astype(np.float64), H)[0]
    assert found is not None and len(found) == COLS * ROWS
    err = min(np.abs(found - expected).max(), np.abs(found[::-1] - expected).max())
    assert err < 1.0
