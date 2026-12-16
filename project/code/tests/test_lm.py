import numpy as np

from slam.lm import levenberg_marquardt


def test_generic_curve_fit():
    # The solver is generic: fit y = a exp(b s) with a plain additive update p <- p + d.
    s = np.linspace(0, 2, 30)
    y = 2.0 * np.exp(-0.7 * s)
    p, log = levenberg_marquardt(
        np.array([1.0, 0.0]),
        residual_fn=lambda p: p[0] * np.exp(p[1] * s) - y,
        jacobian_fn=lambda p: np.stack([np.exp(p[1] * s), p[0] * s * np.exp(p[1] * s)], axis=1),
        update_fn=lambda p, d: p + d,
        max_iter=100,
    )
    assert np.allclose(p, [2.0, -0.7], atol=1e-6)
    assert np.all(np.diff(log["cost"]) < 0)       # every accepted step lowers the cost
