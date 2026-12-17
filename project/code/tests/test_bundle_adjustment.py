import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from scipy.optimize import least_squares

from slam.bundle_adjustment import (ba_jacobian, ba_residual, ba_update, bundle_adjust, huber_cost,
                                    huber_weights, pose_jacobian, pose_residual, pose_update,
                                    refine_pose, schur_solve)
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


def random_ba_system(n_cams=4, n_pts=50, n_obs=(2, 4), lam=1e-3, seed=0):
    """A damped normal-equation matrix M = J^T J + lam diag(J^T J) with BA's sparsity: every
    observation (2 rows of J) has a random 2x6 block for one camera and a 2x3 block for one point.
    Each point is seen by n_obs[0]..n_obs[1] random cameras. Returns M (sparse), a random b and
    n_cam = 6 n_cams."""
    rng = np.random.default_rng(seed)
    rows, cols, vals, r = [], [], [], 0
    for j in range(n_pts):
        for k in rng.choice(n_cams, size=rng.integers(n_obs[0], n_obs[1] + 1), replace=False):
            for row in (r, r + 1):
                rows += [row] * 9
                cols += list(range(6 * k, 6 * k + 6)) + list(range(6 * n_cams + 3 * j, 6 * n_cams + 3 * j + 3))
                vals += list(rng.normal(size=9))
            r += 2
    J = scipy.sparse.csr_matrix((vals, (rows, cols)), shape=(r, 6 * n_cams + 3 * n_pts))
    A = (J.T @ J).tocsr()
    M = A + lam * scipy.sparse.diags(A.diagonal())
    return M, rng.normal(size=M.shape[0]), 6 * n_cams


def test_schur_solve_matches_direct_sparse_solve():
    M, b, n_cam = random_ba_system()
    d_schur = schur_solve(M, b, n_cam)
    d_direct = scipy.sparse.linalg.spsolve(M.tocsc(), b)
    assert np.allclose(d_schur, d_direct, rtol=1e-8, atol=1e-10)


def test_schur_solve_point_seen_by_one_camera():
    # A point seen once has a singular undamped 3x3 block (2 rows, 3 unknowns); LM's damping
    # lam * diag makes it invertible, so the elimination still works.
    M, b, n_cam = random_ba_system(n_obs=(1, 1), seed=1)
    assert np.allclose(schur_solve(M, b, n_cam), scipy.sparse.linalg.spsolve(M.tocsc(), b))


def ba_problem(n_cameras=5, n_fixed=2, n_points=60, noise_px=0.0, outlier_frac=0.0, seed=0):
    """A synthetic BA problem where every camera sees every point. The first n_fixed scene cameras
    are the fixed ones; cameras are ordered free first, as bundle_adjust expects.
    outlier_frac of the single observations are moved 5-20 px in a random direction: a nearly-right
    wrong match, like the ones that pass the 2 px checks at creation (track_demo: most outliers in
    the map were 2-20 px). Gross outliers are a different story, see bundle_adjust.
    Returns the scene, the true (R_free, t_free, X), the fixed (R, t) and the observations."""
    s = make_scene(n_points=n_points, n_cameras=n_cameras, noise_px=noise_px, seed=seed)
    order = list(range(n_fixed, n_cameras)) + list(range(n_fixed))
    R, t = np.array(s.R)[order], np.array(s.t)[order]
    cam, pt = (a.ravel() for a in np.meshgrid(np.arange(n_cameras), np.arange(n_points), indexing="ij"))
    x = np.stack([s.x_norm[i] for i in order])[cam, :, pt].T      # (3, n_obs)
    rng = np.random.default_rng(seed)
    bad = rng.random(len(cam)) < outlier_frac
    angle = rng.uniform(0, 2 * np.pi, bad.sum())
    x[:2, bad] += rng.uniform(5, 20, bad.sum()) / s.K[0, 0] * np.vstack([np.cos(angle), np.sin(angle)])
    n_free = n_cameras - n_fixed
    return s, (R[:n_free], t[:n_free], s.X[:3].copy()), (R[n_free:], t[n_free:]), cam, pt, x


def perturbed(params, seed=0):
    """Free cameras rotated by ~2 degrees and moved by ~5 cm, points moved by ~10 cm."""
    rng = np.random.default_rng(seed)
    R, t, X = params
    R = np.array([so3_exp(rng.normal(0, 0.03, 3)) @ Rk for Rk in R])
    return R, t + rng.normal(0, 0.05, t.shape), X + rng.normal(0, 0.1, X.shape)


def test_ba_jacobian_matches_finite_differences():
    _, true, fixed, cam, pt, x = ba_problem(n_cameras=3, n_fixed=1, n_points=8)
    params, eps = perturbed(true), 1e-6
    J = ba_jacobian(params, *fixed, cam, pt, x).toarray()
    n = J.shape[1]
    J_num = np.stack([(ba_residual(ba_update(params, eps * e), *fixed, cam, pt, x)
                       - ba_residual(ba_update(params, -eps * e), *fixed, cam, pt, x)) / (2 * eps)
                      for e in np.eye(n)], axis=1)
    assert np.allclose(J, J_num, atol=1e-7)


def test_bundle_adjust_recovers_exact_scene():
    s, true, fixed, cam, pt, x = ba_problem()
    R, t, X, log = bundle_adjust(*perturbed(true), *fixed, cam, pt, x, s.K[0, 0],
                                 huber_px=None, max_iter=50)
    # Two fixed cameras pin rotation, translation and scale, so the exact scene is the only answer.
    assert max(rotation_error_deg(a, b) for a, b in zip(R, true[0])) < 1e-5
    assert np.allclose(t, true[1], atol=1e-7) and np.allclose(X, true[2], atol=1e-6)
    assert log["cost"][-1] < 1e-20


def test_bundle_adjust_huber_beats_plain_least_squares_with_outliers():
    # 1 px noise and 10 % nearly-right wrong matches (5-20 px). Huber only down-weights them
    # (removing them is the outlier step after BA), but it should still clearly beat plain LS.
    s, true, fixed, cam, pt, x = ba_problem(noise_px=1.0, outlier_frac=0.1)
    start = perturbed(true)
    errors = {}
    for huber_px in (2.0, None):
        R, t, X, log = bundle_adjust(*start, *fixed, cam, pt, x, s.K[0, 0], huber_px=huber_px, max_iter=50)
        assert np.all(np.diff(log["cost"]) < 0)
        errors[huber_px] = (np.median(np.linalg.norm(X - true[2], axis=0)),
                            max(rotation_error_deg(a, b) for a, b in zip(R, true[0])))
    assert errors[2.0][0] < 0.5 * errors[None][0] and errors[2.0][1] < errors[None][1]
    assert errors[2.0][0] < 0.02 < np.median(np.linalg.norm(start[2] - true[2], axis=0))


def test_bundle_adjust_matches_scipy_least_squares():
    # Cross-check with scipy's solver on the same residuals (plain least squares, 1 px noise).
    s, true, fixed, cam, pt, x = ba_problem(n_cameras=4, n_points=30, noise_px=1.0)
    start = perturbed(true)
    R, t, X, _ = bundle_adjust(*start, *fixed, cam, pt, x, s.K[0, 0], huber_px=None, max_iter=50)
    sol = least_squares(lambda d: ba_residual(ba_update(start, d), *fixed, cam, pt, x),
                        np.zeros(6 * len(start[0]) + 3 * start[2].shape[1]), xtol=1e-12, ftol=1e-12)
    R_s, t_s, X_s = ba_update(start, sol.x)
    assert max(rotation_error_deg(a, b) for a, b in zip(R, R_s)) < 1e-4
    assert np.allclose(t, t_s, atol=1e-6) and np.allclose(X, X_s, atol=1e-5)
