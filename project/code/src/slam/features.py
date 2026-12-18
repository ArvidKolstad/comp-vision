"""SIFT features, descriptor matching (ratio test + mutual check), and an on-disk feature cache."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def detect_sift(img_gray, n_features=2000, contrast_threshold=0.04, rootsift=True, grid_cols=0,
                grid_rows=0):
    """SIFT keypoints and 128-dimensional descriptors (Lowe 2004), detected with OpenCV.

    RootSIFT (Arandjelovic & Zisserman 2012): L1-normalise each descriptor and take the
    element-wise square root. Euclidean distance between the results then compares the
    original gradient histograms with the Hellinger kernel, which suits histograms better.

    Parameters
        img_gray           : (H, W) uint8 image
        n_features         : keep at most this many keypoints
        contrast_threshold : lower keeps weaker keypoints (more points on low-texture surfaces)
        rootsift           : apply the RootSIFT mapping to the descriptors
        grid_cols, grid_rows : if both > 0, keep the strongest keypoints per image cell
                             (select_on_grid) instead of the strongest in the whole image
    Returns
        kp_px : (2, N) keypoint positions in pixels
        desc  : (N, 128) float32 descriptors
    """
    if grid_cols > 0 and grid_rows > 0:
        sift = cv2.SIFT_create(contrastThreshold=contrast_threshold)  # no cap: select below
        keypoints = sift.detect(img_gray, None)
        if keypoints:
            xy = np.array([kp.pt for kp in keypoints])
            response = np.array([kp.response for kp in keypoints])
            keep = select_on_grid(xy, response, img_gray.shape, grid_cols, grid_rows, n_features)
            # Descriptors only for the kept points; compute may drop points it cannot describe.
            keypoints, desc = sift.compute(img_gray, [keypoints[i] for i in keep])
    else:
        sift = cv2.SIFT_create(nfeatures=n_features, contrastThreshold=contrast_threshold)
        keypoints, desc = sift.detectAndCompute(img_gray, None)
    if not keypoints or desc is None:  # no keypoints at all, e.g. a blank wall
        return np.zeros((2, 0)), np.zeros((0, 128), dtype=np.float32)
    kp_px = np.array([kp.pt for kp in keypoints], dtype=float).T
    if rootsift:
        desc = np.sqrt(desc / (desc.sum(axis=1, keepdims=True) + 1e-12))
    return kp_px, desc.astype(np.float32)


def select_on_grid(xy, response, image_shape, cols, rows, n):
    """Indices of at most n keypoints spread over the image (bucketing, as ORB-SLAM's grid,
    Mur-Artal et al. 2015, Sec. III-A).

    The image is split into cols x rows cells. Each cell keeps its strongest keypoints (by
    detector response), at most quota = floor(n / (cols * rows)). Cells with fewer keypoints (a
    white wall) leave part of their quota unused; it goes to the strongest of the remaining
    keypoints anywhere, so the total is still n when the image has that many.

    xy : (N, 2) pixel positions, response : (N,), image_shape : (H, W).
    """
    if len(xy) <= n:
        return np.arange(len(xy))
    h, w = image_shape[:2]
    cell_col = np.minimum((xy[:, 0] * cols / w).astype(int), cols - 1)
    cell_row = np.minimum((xy[:, 1] * rows / h).astype(int), rows - 1)
    cell = cell_row * cols + cell_col
    quota = n // (cols * rows)

    order = np.lexsort((-response, cell))  # grouped by cell, strongest first within a cell
    sorted_cell = cell[order]
    rank = np.arange(len(order)) - np.searchsorted(sorted_cell, sorted_cell)  # 0 = strongest
    keep = np.zeros(len(xy), dtype=bool)
    keep[order[rank < quota]] = True

    rest = np.flatnonzero(~keep)
    rest = rest[np.argsort(-response[rest])][: n - keep.sum()]
    keep[rest] = True
    return np.flatnonzero(keep)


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
