import cv2
import numpy as np
import pycolmap
import pytest

from slam.calibration import detect_corners, make_board
from slam.io import (extract_frames, find_calibration, load_calibration, load_colmap_points,
                     load_groundtruth_index, load_segments, load_sequence)

# A small camera with strong barrel distortion, so straight lines are visibly bent.
K = np.array([[500.0, 0.0, 322.0], [0.0, 500.0, 238.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.3, 0.1, 0.0, 0.0, 0.0])
SIZE = (640, 480)


def distorted_board_video(path, n_frames=5):
    """A video of a board as the distorted camera sees it: render the ideal (pinhole) image, then
    move every pixel to where the lens would put it (remap from distorted to ideal positions)."""
    board = make_board(9, 6, 40)
    H = np.array([[0.75, 0.05, 70.0], [0.02, 0.72, 50.0], [0.0, 0.0, 1.0]])
    ideal = cv2.warpPerspective(board, H, SIZE, borderValue=255)
    uu, vv = np.meshgrid(np.arange(SIZE[0], dtype=np.float32), np.arange(SIZE[1], dtype=np.float32))
    distorted_px = np.stack([uu.ravel(), vv.ravel()], axis=1)[:, None]
    ideal_px = cv2.undistortPoints(distorted_px, K, DIST, None, None, K,
                                   (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-6))
    maps = ideal_px.reshape(SIZE[1], SIZE[0], 2)
    img = cv2.remap(ideal, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR, borderValue=255)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    for _ in range(n_frames):
        writer.write(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    writer.release()
    return img


def homography_residual_px(corners):
    """How far detected board corners are from the best homography: about 0 for a pinhole image
    (straight lines stay straight), large when lens distortion bends them."""
    grid = np.mgrid[0:9, 0:6].T.reshape(-1, 2).astype(np.float64)
    H, _ = cv2.findHomography(grid, corners.astype(np.float64), 0)
    return np.linalg.norm(cv2.perspectiveTransform(grid[None], H)[0] - corners, axis=1).max()


def test_extract_frames_removes_distortion(tmp_path):
    raw = distorted_board_video(tmp_path / "board.avi")
    n, K_new = extract_frames(tmp_path / "board.avi", tmp_path / "seq", K, DIST, SIZE, step=2)
    assert n == 3                                                  # frames 0, 2, 4
    frames = load_sequence(tmp_path / "seq")
    assert [p.name for _, p in frames] == ["000000.jpg", "000002.jpg", "000004.jpg"]
    assert np.allclose([t for t, _ in frames], [0, 2 / 30, 4 / 30], atol=1e-3)
    K_saved, dist_saved, size = load_calibration(find_calibration(tmp_path / "seq", "unused.yaml"))
    assert np.allclose(K_saved, K_new, atol=1e-3) and not dist_saved.any() and size == SIZE
    # Straight lines: bent in the raw video, straight again in the extracted frame.
    before = homography_residual_px(detect_corners(raw, 9, 6))
    after = homography_residual_px(detect_corners(cv2.imread(str(frames[0][1]), cv2.IMREAD_GRAYSCALE), 9, 6))
    assert before > 1.0 and after < 0.3 and after < before / 5      # measured: 1.7 px -> 0.08 px


def test_load_sequence_falls_back_to_tum_rgb_txt(tmp_path):
    (tmp_path / "rgb.txt").write_text("# timestamp filename\n1.0 rgb/1.0.png\n1.5 rgb/1.5.png\n")
    frames = load_sequence(tmp_path)
    assert [t for t, _ in frames] == [1.0, 1.5] and frames[1][1] == tmp_path / "rgb" / "1.5.png"
    assert find_calibration(tmp_path, "tum.yaml").name == "tum.yaml"   # no calib.yaml of its own


def test_no_ground_truth_gives_minus_one(tmp_path):
    gt_idx, R_wc, p_wc = load_groundtruth_index(tmp_path, [(0.0, None), (0.1, None)])
    assert list(gt_idx) == [-1, -1] and len(R_wc) == 0


def test_load_segments(tmp_path):
    (tmp_path / "segments.yaml").write_text(
        "white_wall: [[0, 200], [1400, 1600]]\nrepetitive: [1800, 2099]\ntextured: [300, 1300]\n")
    assert load_segments(tmp_path) == [("white_wall", 0, 200), ("textured", 300, 1300),
                                       ("white_wall", 1400, 1600), ("repetitive", 1800, 2099)]
    assert load_segments(tmp_path / "missing") == []


def test_load_segments_rejects_overlap(tmp_path):
    (tmp_path / "segments.yaml").write_text("white_wall: [0, 200]\ndoorway: [150, 250]\n")
    with pytest.raises(ValueError, match="overlap"):
        load_segments(tmp_path)


def test_load_colmap_points(tmp_path):
    rec = pycolmap.Reconstruction()
    rec.add_point3D(np.array([1.0, 2.0, 3.0]), pycolmap.Track(), np.zeros(3, np.uint8))
    rec.add_point3D(np.array([4.0, 5.0, 6.0]), pycolmap.Track(), np.zeros(3, np.uint8))
    rec.write(str(tmp_path))
    X, track, error = load_colmap_points(tmp_path)
    assert X.shape == (3, 2) and track.shape == (2,) and error.shape == (2,)
    assert np.allclose(np.sort(X[0]), [1.0, 4.0])
