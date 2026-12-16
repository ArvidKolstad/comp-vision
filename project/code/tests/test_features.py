import cv2
import numpy as np

from slam.features import (detect_sift, load_or_detect, match_descriptors, normalise_points,
                           params_hash)


def textured_image(seed=0, size=(480, 640)):
    """Blurred random noise plus random rectangles: plenty of blob- and corner-like structure."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, size).astype(np.float32), (0, 0), 3)
    for _ in range(60):
        x, y = rng.integers(0, size[1] - 40), rng.integers(0, size[0] - 40)
        w, h = rng.integers(10, 40, 2)
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), float(rng.uniform(0, 255)), -1)
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def warped_pair():
    """An image and a copy rotated by 15 degrees and scaled by 0.9 about the centre."""
    img = textured_image()
    A = cv2.getRotationMatrix2D((320, 240), 15, 0.9)          # (2, 3) affine map
    return img, cv2.warpAffine(img, A, (640, 480)), np.vstack([A, [0, 0, 1]])


def correct_fraction(kp_a, kp_b, pairs, A, tol_px=2.0):
    """Fraction of matches whose point in B lies within tol_px of the warped point from A."""
    pred = (A @ np.vstack([kp_a[:, pairs[:, 0]], np.ones(len(pairs))]))[:2]
    return np.mean(np.linalg.norm(pred - kp_b[:, pairs[:, 1]], axis=0) < tol_px)


def test_matches_follow_known_warp():
    img_a, img_b, A = warped_pair()
    kp_a, desc_a = detect_sift(img_a)
    kp_b, desc_b = detect_sift(img_b)
    pairs = match_descriptors(desc_a, desc_b)
    assert len(pairs) > 100
    assert correct_fraction(kp_a, kp_b, pairs, A) > 0.95


def test_filters_remove_matches_and_improve_precision():
    img_a, img_b, A = warped_pair()
    kp_a, desc_a = detect_sift(img_a)
    kp_b, desc_b = detect_sift(img_b)
    raw = match_descriptors(desc_a, desc_b, ratio=1.0, mutual=False)
    ratio = match_descriptors(desc_a, desc_b, ratio=0.8, mutual=False)
    both = match_descriptors(desc_a, desc_b, ratio=0.8, mutual=True)
    assert len(raw) > len(ratio) >= len(both)
    assert correct_fraction(kp_a, kp_b, both, A) > correct_fraction(kp_a, kp_b, raw, A)


def test_rootsift_descriptors_have_unit_length():
    _, desc = detect_sift(textured_image(), rootsift=True)
    assert np.all(desc >= 0)
    assert np.allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-3)   # sum of p_i = 1


def test_blank_image_gives_no_features():
    kp, desc = detect_sift(np.full((480, 640), 200, np.uint8))
    assert kp.shape == (2, 0) and desc.shape == (0, 128)
    assert match_descriptors(desc, desc).shape == (0, 2)


def test_normalise_points_is_K_inverse():
    K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])
    kp = np.array([[320.1, 0.0, 640.0], [247.6, 0.0, 480.0]])
    x = normalise_points(kp, K)
    assert np.allclose(x[:, 0], [0, 0, 1])
    assert np.allclose(K @ x, np.vstack([kp, np.ones(3)]))


def test_cache_roundtrip_and_separate_folders(tmp_path):
    img = textured_image()
    p1 = {"n_features": 500, "contrast_threshold": 0.04, "rootsift": True}
    p2 = {"n_features": 800, "contrast_threshold": 0.04, "rootsift": True}
    kp, desc = load_or_detect(tmp_path, 7, img, p1)
    kp_c, desc_c = load_or_detect(tmp_path, 7, img, p1)       # second call reads the file
    assert np.array_equal(kp, kp_c) and np.array_equal(desc, desc_c)
    load_or_detect(tmp_path, 7, img, p2)
    assert (tmp_path / f"features_{params_hash(p1)}" / "7.npz").exists()
    assert (tmp_path / f"features_{params_hash(p2)}" / "7.npz").exists()
    assert params_hash(p1) != params_hash(p2)
