import numpy as np
from scipy.optimize import least_squares

from slam.bundle_adjustment import (huber_cost, huber_weights, pose_jacobian, pose_residual,
                                    pose_update, refine_pose)
from slam.evaluation import rotation_error_deg
from slam.geometry import so3_exp
from synthetic import make_scene


def disturbed_start(s):
    """Camera 1's true pose, rotated by about 5 degrees and shifted by about 0.14."""
    return so3_exp(np.array([0.05, -0.06, 0.04])) @ s.R[1], s.t[1] + np.array([0.1, -0.05, 0.08])


def test_pose_jacobian_matches_finite_differences():
    s = make_scene()
    pose, eps = disturbed_start(s), 1e-6
    J = pose_jacobian(pose, s.X, s.x_norm[1])
    J_num = np.stack([(pose_residual(pose_update(pose, eps * e), s.X, s.x_norm[1])
                       - pose_residual(pose_update(pose, -eps * e), s.X, s.x_norm[1])) / (2 * eps)
                      for e in np.eye(6)], axis=1)
    assert np.allclose(J, J_num, atol=1e-7)


def test_refine_pose_noise_free_is_exact():
    s = make_scene()
    R, t, log = refine_pose(*disturbed_start(s), s.X, s.x_norm[1], s.K[0, 0])
    assert np.allclose(R, s.R[1], atol=1e-9) and np.allclose(t, s.t[1], atol=1e-9)
    assert np.all(np.diff(log["cost"]) <= 0)


def test_refine_pose_with_noise():
    s = make_scene(noise_px=1.0)
    R, t, _ = refine_pose(*disturbed_start(s), s.X, s.x_norm[1], s.K[0, 0])
    assert rotation_error_deg(R, s.R[1]) < 0.1
    assert np.linalg.norm(t - s.t[1]) < 0.01


def test_huber_resists_outliers():
    s = make_scene(noise_px=1.0, outlier_frac=0.1)
    start, f = disturbed_start(s), s.K[0, 0]
    R_h, _, _ = refine_pose(*start, s.X, s.x_norm[1], f, huber_px=2.0)
    R_ls, _, _ = refine_pose(*start, s.X, s.x_norm[1], f, huber_px=None)
    assert rotation_error_deg(R_h, s.R[1]) < 0.1                  # about 0.03 deg
    assert rotation_error_deg(R_ls, s.R[1]) > 0.5                 # about 1.6 deg without Huber


def test_huber_weights_and_cost():
    k = 1.0
    r = np.array([0.6, 0.8, 3.0, 4.0])                            # |e_1| = 1 (inside), |e_2| = 5
    assert np.allclose(huber_weights(r, k), [1, 1, 0.2, 0.2])
    assert np.isclose(huber_cost(r, k), 1.0 + (2 * 5 - 1))


def test_matches_scipy_least_squares():
    s = make_scene(noise_px=1.0)
    R0, t0 = disturbed_start(s)
    R, t, _ = refine_pose(R0, t0, s.X, s.x_norm[1], s.K[0, 0], huber_px=None)
    ls = least_squares(lambda p: pose_residual((so3_exp(p[:3]) @ R0, t0 + p[3:]), s.X, s.x_norm[1]),
                       np.zeros(6), xtol=1e-15, ftol=1e-15, gtol=1e-15)
    assert rotation_error_deg(R, so3_exp(ls.x[:3]) @ R0) < 1e-6
    assert np.allclose(t, t0 + ls.x[3:], atol=1e-8)
