"""Two-view and multi-view geometry: triangulation, essential matrix, pose from E.

Conventions: 3D points homogeneous (4, N), 2D points homogeneous (3, N), last coordinate 1.
Cameras are world-to-camera, P = [R | t] when working in normalised coordinates K^-1 x.
"""

import numpy as np


def pflat(x):
    """Divide each column by its last coordinate."""
    return x / x[-1]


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
    A = np.stack(rows, axis=1)          # (N, 2n, 4)

    _, _, Vt = np.linalg.svd(A)         # batched over the first axis
    X = Vt[:, -1, :].T                  # last row of each V^T -> (4, N)
    return pflat(X)
