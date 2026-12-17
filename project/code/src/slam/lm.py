"""Generic Levenberg-Marquardt solver with optional robust (IRLS) weights."""

import numpy as np
import scipy.sparse
import scipy.sparse.linalg


def direct_solve(M, b):
    """Solve M d = b with a direct dense or sparse (SuperLU) solver; the default for LM."""
    if scipy.sparse.issparse(M):
        return scipy.sparse.linalg.spsolve(M.tocsc(), b)
    return np.linalg.solve(M, b)


def levenberg_marquardt(params, residual_fn, jacobian_fn, update_fn, weight_fn=None, cost_fn=None,
                        solve_fn=direct_solve, max_iter=20, lambda0=1e-3, rel_tol=1e-8, step_tol=1e-12):
    """Minimise a (robust) sum of squared residuals with Levenberg-Marquardt.

    Each iteration linearises r(p + d) ~ r + J d and solves the damped, weighted normal equations
        (J^T W J + lambda D) d = -J^T W r,    D = diag(J^T W J),  W = diag(w)
    Marquardt's scaling D makes the step independent of the parameters' units. A step that lowers
    the cost is accepted and lambda decreases (closer to Gauss-Newton); otherwise it is rejected
    and lambda increases (a shorter step, closer to gradient descent).

    The solver knows nothing about the problem; it only calls
        residual_fn(params)   -> r (m,)
        jacobian_fn(params)   -> J (m, n), dense or scipy.sparse
        update_fn(params, d)  -> new params, e.g. R <- exp([dw]_x) R for a rotation
        weight_fn(r)          -> w (m,), IRLS weights of a robust loss (default: all 1)
        cost_fn(r)            -> the cost steps are compared with (default: r^T r)
        solve_fn(M, b)        -> d with M d = b, M = J^T W J + lambda D (default: direct_solve;
                                 bundle adjustment passes its Schur complement solver)
    With a robust loss, cost_fn must be the robust cost, since the weights change between steps.

    Returns
        params : the refined parameters
        log    : dict with "cost" (initial + after each accepted step), "n_iter" and "lambda"
    """
    weight_fn = weight_fn or (lambda r: np.ones_like(r))
    cost_fn = cost_fn or (lambda r: float(r @ r))
    r = residual_fn(params)
    cost = cost_fn(r)
    lam = lambda0
    log = {"cost": [cost]}

    for _ in range(max_iter):
        J = jacobian_fn(params)
        w = weight_fn(r)
        sparse = scipy.sparse.issparse(J)
        JtW = J.T.multiply(w).tocsr() if sparse else J.T * w     # J^T W without forming W
        A = JtW @ J
        g = JtW @ r
        D = np.maximum(A.diagonal(), 1e-12)                        # guards parameters with no effect

        accepted = False
        while not accepted and lam < 1e10:
            M = A + lam * (scipy.sparse.diags(D) if sparse else np.diag(D))
            d = solve_fn(M, -g)
            new_params = update_fn(params, d)
            r_new = residual_fn(new_params)
            cost_new = cost_fn(r_new)
            accepted = cost_new < cost
            if not accepted:
                lam *= 10
        if not accepted:                                           # no step lowers the cost
            break

        rel_decrease = (cost - cost_new) / cost
        params, r, cost, lam = new_params, r_new, cost_new, lam / 10
        log["cost"].append(cost)
        if rel_decrease < rel_tol or np.linalg.norm(d) < step_tol:
            break

    log["n_iter"] = len(log["cost"]) - 1
    log["lambda"] = lam
    return params, log
