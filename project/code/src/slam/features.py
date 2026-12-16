"""SIFT features, descriptor matching (ratio test + mutual check), and an on-disk feature cache."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def detect_sift(img_gray, n_features=2000, contrast_threshold=0.04, rootsift=True):
    """SIFT keypoints and 128-dimensional descriptors (Lowe 2004), detected with OpenCV.

    RootSIFT (Arandjelovic & Zisserman 2012): L1-normalise each descriptor and take the
    element-wise square root. Euclidean distance between the results then compares the
    original gradient histograms with the Hellinger kernel, which suits histograms better.

    Parameters
        img_gray           : (H, W) uint8 image
        n_features         : keep at most this many of the strongest keypoints
        contrast_threshold : lower keeps weaker keypoints (more points on low-texture surfaces)
        rootsift           : apply the RootSIFT mapping to the descriptors
    Returns
        kp_px : (2, N) keypoint positions in pixels
        desc  : (N, 128) float32 descriptors
    """
    sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast_threshold)
    keypoints, desc = sift.detectAndCompute(img_gray, None)
    if desc is None or len(keypoints) == 0:  # no keypoints at all, e.g. a blank wall
        return np.zeros((2, 0)), np.zeros((0, 128), dtype=np.float32)
    kp_px = np.array([kp.pt for kp in keypoints], dtype=float).T
    if rootsift:
        desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-12))
    return kp_px, desc.astype(np.float32)


def match_descriptors(desc_a, desc_b, ratio=0.8, mutual=True):
    """Nearest-neighbour matching with Lowe's ratio test and an optional mutual check.

    For each descriptor in A, with d1 and d2 the distances to its nearest and second-nearest
    neighbour in B, keep the match only if
        d1 < ratio * d2
    i.e. the best candidate is clearly better than the runner-up (ambiguous matches, e.g. on
    repeated patterns, fail this). With mutual=True, also require that the match is the nearest
    neighbour in the other direction (B -> A). Brute force with OpenCV's BFMatcher.

    Returns
        pairs : (M, 2) int array, row (i, j) means desc_a[i] matches desc_b[j]
    """
    if len(desc_a) < 2 or len(desc_b) < 2:
        return np.zeros((0, 2), dtype=int)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    pairs = np.array(
        [
            (m.queryIdx, m.trainIdx)
            for m, n in bf.knnMatch(desc_a, desc_b, k=2)
            if m.distance < ratio * n.distance
        ],
        dtype=int,
    ).reshape(-1, 2)
    if mutual and len(pairs):
        best_a_for_b = np.empty(len(desc_b), dtype=int)
        for m in bf.match(desc_b, desc_a):
            best_a_for_b[m.queryIdx] = m.trainIdx
        pairs = pairs[best_a_for_b[pairs[:, 1]] == pairs[:, 0]]
    return pairs


def normalise_points(kp_px, K):
    """Pixel positions (2, N) -> normalised homogeneous coordinates K^-1 [x; 1], shape (3, N)."""
    return np.linalg.solve(K, np.vstack([kp_px, np.ones(kp_px.shape[1])]))


def params_hash(params):
    """Short code for a parameter set, so caches made with different parameters never mix."""
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:8]


def load_or_detect(cache_dir, frame_id, img_gray, params):
    """detect_sift(img_gray, **params), cached in cache_dir/features_<hash>/<frame_id>.npz."""
    path = Path(cache_dir) / f"features_{params_hash(params)}" / f"{frame_id}.npz"
    if path.exists():
        cached = np.load(path)
        return cached["kp_px"], cached["desc"]
    kp_px, desc = detect_sift(img_gray, **params)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, kp_px=kp_px, desc=desc)
    return kp_px, desc
