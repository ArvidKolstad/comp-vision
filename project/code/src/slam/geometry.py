"""Two-view and multi-view geometry: triangulation, essential matrix, pose from E.

Conventions: 3D points homogeneous (4, N), 2D points homogeneous (3, N), last coordinate 1.
Cameras are world-to-camera, P = [R | t] when working in normalised coordinates K^-1 x.
"""

import cv2
import numpy as np


def pflat(x):
    """Divide each column by its last coordinate."""
    return x / x[-1]


def skew(v):
    """Cross-product matrix [v]_x, so that skew(v) @ w = np.cross(v, w)."""
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def so3_exp(w):
    """Rotation matrix exp([w]_x) for a rotation vector w (axis times angle), Rodrigues' formula:

        exp([w]_x) = I + (sin a / a) [w]_x + ((1 - cos a) / a^2) [w]_x^2,   a = |w|

    For tiny angles the first-order form I + [w]_x avoids dividing by zero.
    """
    a = np.linalg.norm(w)
    W = skew(w)
    if a < 1e-10:
        return np.eye(3) + W
    return np.eye(3) + (np.sin(a) / a) * W + ((1 - np.cos(a)) / a**2) * (W @ W)


def triangulate_dlt(x_list, P_list):
    """Triangulate N points seen in n >= 2 views with the linear DLT method (H&Z sec. 12.2).

    Each view i gives x_i x (P_i X) = 0, of which two rows are independent:
        (u_i p_i^3 - p_i^1) X = 0
        (v_i p_i^3 - p_i^2) X = 0
    Stacking all views gives A X = 0 with A of size (2n, 4). The solution minimising |A X|
    with |X| = 1 is the right singular vector of A with the smallest singular value.
    All N systems are solved at once with a batched SVD.

    This minimises an algebraic error, not the reprojection error; LM refines it later.
    Points seen with (almost) parallel rays get X_4 close to 0 and huge coordinates after
    pflat; the caller rejects them with a triangulation-angle / depth test.

    Parameters
        x_list : list of n arrays (3, N), homogeneous image points (normalised if P = [R | t])
        P_list : list of n arrays (3, 4), camera matrices
    Returns
        X : (4, N) triangulated points, homogeneous with last coordinate 1
    """
    rows = []
    for x, P in zip(x_list, P_list):
        # (N, 1) * (1, 4) - (1, 4) broadcasts to one (N, 4) row per point
        rows.append(x[0][:, None] * P[2] - P[0])
        rows.append(x[1][:, None] * P[2] - P[1])
    A = np.stack(rows, axis=1)  # (N, 2n, 4)

    _, _, Vt = np.linalg.svd(A)  # batched over the first axis
    X = Vt[:, -1, :].T  # last row of each V^T -> (4, N)
    return pflat(X)


def triangulation_angle(X, C1, C2):
    """Angle in degrees at each point X between the rays from camera centres C1 and C2.

        cos(a) = (X - C1) . (X - C2) / (|X - C1| |X - C2|)

    Small angles mean nearly parallel rays and a poorly determined depth.
    X : (4, N) points with last coordinate 1; C1, C2 : (3,) camera centres (C = -R^T t).
    """
    r1 = X[:3] - C1[:, None]
    r2 = X[:3] - C2[:, None]
    cos_a = np.sum(r1 * r2, axis=0) / (
        np.linalg.norm(r1, axis=0) * np.linalg.norm(r2, axis=0)
    )
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def max_triangulation_angle(X, C):
    """Largest angle in degrees between the rays from several camera centres to one point X.

    The best-conditioned pair of views decides how well the depth of X is known: with angle a,
    the relative depth error is about sigma_px / (f a) (two-view geometry, small angles).
    X : (3,) point; C : (n, 3) centres of the cameras that see it. 0 if n < 2.
    """
    rays = X[None, :] - C
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    cos_a = rays @ rays.T  # (n, n), cos of every pair's angle; the diagonal is 1
    return (
        float(np.degrees(np.arccos(np.clip(cos_a.min(), -1.0, 1.0))))
        if len(C) > 1
        else 0.0
    )


def reprojection_error(P, X, x, f):
    """Distance in pixels between the projection of X and the observed points x.

    P : (3, 4) camera in normalised coordinates, X : (4, N), x : (3, N) normalised points,
    f : focal length, converting normalised units to pixels.
    """
    return np.linalg.norm(pflat(P @ X)[:2] - x[:2], axis=0) * f


def sampson_error(E, x1, x2):
    """Sampson distance of each match to the epipolar geometry x2^T E x1 = 0 (H&Z sec. 11.4.3).

        d = |x2^T E x1| / sqrt((E x1)_1^2 + (E x1)_2^2 + (E^T x2)_1^2 + (E^T x2)_2^2)

    A first-order approximation of how far the two points must move (jointly, in both
    images) to satisfy the epipolar constraint exactly. E x1 is the epipolar line of x1 in
    image 2 and E^T x2 the line of x2 in image 1; their first two entries are the line normals.
    The scale of E cancels between numerator and denominator.

    Works in normalised coordinates, so d is in normalised units; multiply by f for pixels.
    E may be a stack (M, 3, 3) to score several candidate solutions at once.

    Parameters
        E      : (3, 3) or (M, 3, 3) essential matrix / matrices
        x1, x2 : (3, N) matching points in normalised coordinates K^-1 x
    Returns
        d : (N,) or (M, N) Sampson distances
    """
    Ex1 = E @ x1  # (..., 3, N) epipolar lines in image 2
    Etx2 = np.swapaxes(E, -1, -2) @ x2  # (..., 3, N) epipolar lines in image 1
    algebraic = np.sum(x2 * Ex1, axis=-2)  # x2^T E x1 for each match
    denom = (
        Ex1[..., 0, :] ** 2
        + Ex1[..., 1, :] ** 2
        + Etx2[..., 0, :] ** 2
        + Etx2[..., 1, :] ** 2
    )
    return np.abs(algebraic) / np.sqrt(denom)


def estimate_E(x1, x2, f, thr_px=2.0, prob=0.999):
    """Robust essential matrix from matches, with OpenCV's USAC (5-point solver in RANSAC,
    plus local optimisation on the inliers).

    Inliers are matches with Sampson distance (see sampson_error) below thr_px / f; we work in
    normalised coordinates, so K = I and the pixel threshold is divided by the focal length.
    USAC uses a fixed internal seed, so the result is reproducible.

    Parameters
        x1, x2 : (3, N) matching points in normalised coordinates K^-1 x
        f      : focal length in pixels (converts the threshold)
        thr_px : inlier threshold in pixels, about 2-3 x the keypoint noise
        prob   : RANSAC confidence of having drawn at least one all-inlier sample
    Returns
        E       : (3, 3) essential matrix with x2^T E x1 ~ 0, or None if no estimate
        inliers : (N,) bool
    """
    N = x1.shape[1]
    if N < 5:  # OpenCV raises an error below the minimal 5
        return None, np.zeros(N, dtype=bool)
    E, mask = cv2.findEssentialMat(
        x1[:2].T,
        x2[:2].T,
        np.eye(3),
        method=cv2.USAC_ACCURATE,
        prob=prob,
        threshold=thr_px / f,
    )
    if E is None:
        return None, np.zeros(N, dtype=bool)
    return E, mask.ravel().astype(bool)


def pose_from_E(E, x1, x2):
    """Camera pose [R | t] of view 2 relative to view 1 = [I | 0], from E and the inlier matches.

    With E = U diag(1, 1, 0) V^T and W a 90-degree rotation about z, the four candidates are
        R in {U W V^T, U W^T V^T},  t = +-u3   (H&Z sec. 9.6.2)
    since E^T t = 0 puts t in the left null space of E. Only one candidate puts the scene in
    front of both cameras (cheirality); we triangulate the matches for each candidate and keep
    the one with the most points at positive depth in both views. t has unit length.

    The fraction of points in front is a quality signal: it is close to 1 for a good E, and
    splits between candidates for small baselines or a wrong E on a planar scene.

    Parameters
        E      : (3, 3) essential matrix, x2^T E x1 = 0
        x1, x2 : (3, N) matching points (inliers) in normalised coordinates
    Returns
        R, t     : (3, 3) rotation and (3,) unit translation of view 2
        X        : (4, N) points triangulated with the chosen pose
        in_front : (N,) bool, positive depth in both views
        counts   : (4,) number of points in front for each candidate (diagnostics)
    """
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:  # flipping a sign only changes the sign of E, and
        U = -U  # makes U W V^T a rotation instead of a reflection
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])

    best, counts = None, []
    for R in (U @ W @ Vt, U @ W.T @ Vt):
        for t in (U[:, 2], -U[:, 2]):
            X = triangulate_dlt([x1, x2], [P1, np.hstack([R, t[:, None]])])
            in_front = (X[2] > 0) & ((R @ X[:3] + t[:, None])[2] > 0)
            counts.append(in_front.sum())
            if best is None or counts[-1] > best[4]:
                best = (R, t, X, in_front, counts[-1])
    R, t, X, in_front, _ = best
    return R, t, X, in_front, np.array(counts)
