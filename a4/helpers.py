# For your convenience:
# Paste the required functions from previous assignments here.

import numpy as np

from supplied import pflat, plot_camera, rital


def estimate_F_DLT(x1s, x2s):
    """
    x1s and x2s contain matching points
    x1s - 2D image points in the first image in homogenous coordinates (3xN)
    x2s - 2D image points in the second image in homogenous coordinates (3xN)
    """
    # Your code here
    assert (x1s.shape[1] >= 8) & (x1s.shape[1] == x2s.shape[1])
    M = (x1s[None, :, :] * x2s[:, None, :]).reshape(9, -1).T
    _, Sigma, Vt = np.linalg.svd(M)
    F = Vt[-1, :].reshape(3, 3)
    return F


def enforce_fundamental(F_approx):
    """
    F_approx - Approximate Fundamental matrix (3x3)
    """
    U, Sigma, Vt = np.linalg.svd(F_approx)
    Sigma[-1] = 0
    F = U @ np.diag(Sigma) @ Vt
    return F


def compute_epipolar_errors(F, x1s, x2s):
    """
    x1s and x2s contain matching points
    x1s - 2D image points in the first image in homogenous coordinates (3xN)
    x2s - 2D image points in the second image in homogenous coordinates (3xN)
    F - Fundamental matrix (3x3)
    """
    # Your code here
    lines = F @ x1s
    distance = np.abs(np.sum(lines * pflat(x2s), axis=0)) / (
        np.linalg.norm(lines[:-1], axis=0)
    )
    return distance


def enforce_essential(E_approx):
    """
    E_approx - Approximate Essential matrix (3x3)
    """
    # Your code here
    U, _, Vt = np.linalg.svd(E_approx)
    new_sigma = np.diag(np.array([1, 1, 0]))
    new_E = U @ new_sigma @ Vt
    return new_E


def convert_E_to_F(E, K1, K2):
    """
    A function that gives you a fundamental matrix from an essential matrix and the two calibration matrices
    E - Essential matrix (3x3)
    K1 - Calibration matrix for the first image (3x3)
    K2 - Calibration matrix for the second image (3x3)
    """
    return np.linalg.inv(K2).T @ E @ np.linalg.inv(K1)


def extract_P_from_E(E):
    """
    A function that extract the four P2 solutions given above
    E - Essential matrix (3x3)
    P - Array containing all four P2 solutions (4x3x4) (i.e. P[i,:,:] is the ith solution)
    """
    # Your code here
    assert E.shape == (3, 3)

    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt

    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])

    first_rot = U @ W @ Vt
    second_rot = U @ W.T @ Vt
    u3 = U[:, -1].reshape(3, 1)
    first_sol = np.hstack((first_rot, u3))
    second_sol = np.hstack((first_rot, -u3))

    third_sol = np.hstack((second_rot, u3))
    forth_sol = np.hstack((second_rot, -u3))
    solutions = np.array([first_sol, second_sol, third_sol, forth_sol])
    assert solutions.shape == (4, 3, 4)
    return solutions


def triangulate_3D_point_DLT(x1, x2, P1, P2):
    """
    Triangulate a single 3D point from two views using DLT.

    Parameters
    ----------
        x1, x2 : ndarray, (2, )
            2D points in the first/second image

        P1, P2 : ndarray, (3, 4)
            Camera matrices of the first/second image

    Returns
    -------
        X : ndarray, (4, )
            Estimated 3D point in homogeneous coordinates.
    """

    # Your code here
    M_camera = np.vstack((P1, P2))
    x_1_homo = np.append(x1, 1.0)
    x_2_homo = np.append(x2, 1.0)
    M_image_coords = np.vstack(
        (np.hstack((-x_1_homo, np.zeros(3))), np.hstack((np.zeros(3), -x_2_homo)))
    ).T

    M = np.hstack((M_camera, M_image_coords))

    _, _, Vt = np.linalg.svd(M, full_matrices=False)

    X = Vt.T[:4, -1]
    return X
