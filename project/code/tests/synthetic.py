"""Synthetic two/multi-view scenes with known ground truth, for testing geometry functions.

Conventions (same as the pipeline, and as in the EEN020 course):
  - 3D points are homogeneous (4, N) and 2D points homogeneous (3, N), last coordinate = 1.
  - Cameras are world-to-camera: P = K [R | t], x ~ P X, camera centre C = -R^T t.
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

# Roughly an iPhone main camera at 1080p; replaced by the real calibration on real data.
K_DEFAULT = np.array([[1500.0, 0.0, 960.0], [0.0, 1500.0, 540.0], [0.0, 0.0, 1.0]])
IMAGE_SIZE = (1920, 1080)


@dataclass
class Scene:
    K: np.ndarray            # (3, 3)
    X: np.ndarray            # (4, N) true 3D points, homogeneous
    R: list                  # n_cameras x (3, 3) world-to-camera rotations
    t: list                  # n_cameras x (3,)  world-to-camera translations
    x_px: list               # n_cameras x (3, N) observed pixels, homogeneous (noise + outliers)
    x_norm: list             # n_cameras x (3, N) observed normalised coordinates, K^-1 x
    is_outlier: np.ndarray   # (N,) bool, True where cameras 1.. see a wrong match

    def P(self, i, normalised=False):
        """Camera matrix K [R | t], or [R | t] for normalised coordinates."""
        Rt = np.hstack([self.R[i], self.t[i][:, None]])
        return Rt if normalised else self.K @ Rt


def pflat(x):
    """Divide each column by its last coordinate."""
    return x / x[-1]


def make_scene(n_points=200, n_cameras=2, baseline=0.5, noise_px=0.0, outlier_frac=0.0,
               planar=False, pure_rotation=False, K=K_DEFAULT, seed=0):
    """Random points 3-7 m in front of camera 0, seen by cameras moved sideways along x.

    Camera i has centre C_i = (i * baseline, 0, 0) (or the origin if pure_rotation),
    a small random rotation, and is turned back towards the scene centre so the points
    stay in view. Then t_i = -R_i C_i.
    """
    rng = np.random.default_rng(seed)

    depth = rng.uniform(3.0, 7.0, n_points)
    if planar:
        depth[:] = 5.0  # all points on the wall z = 5
    # Box size chosen so that even the nearest points (3 m) stay well inside the image:
    # |u - cx| <= 1500 * 1.5 / 3 = 750 px of 960, |v - cy| <= 1500 * 0.8 / 3 = 400 px of 540.
    X = np.vstack([rng.uniform(-1.5, 1.5, n_points), rng.uniform(-0.8, 0.8, n_points),
                   depth, np.ones(n_points)])

    scene_centre = np.array([0.0, 0.0, 5.0])
    R_list, t_list = [], []
    for i in range(n_cameras):
        C = np.zeros(3) if pure_rotation else np.array([i * baseline, 0.0, 0.0])
        if i == 0:
            R = np.eye(3)
        else:
            # Yaw towards the scene centre, plus a small random perturbation (< ~3 degrees).
            to_centre = scene_centre - C
            yaw = np.arctan2(to_centre[0], to_centre[2])
            if pure_rotation:
                yaw = np.deg2rad(5.0 * i)  # turning on the spot
            jitter = rng.normal(scale=np.deg2rad(1.5), size=3)
            R = (Rotation.from_rotvec(jitter) * Rotation.from_euler("y", -yaw)).as_matrix()
        R_list.append(R)
        t_list.append(-R @ C)

    is_outlier = rng.random(n_points) < outlier_frac
    K_inv = np.linalg.inv(K)
    x_px, x_norm = [], []
    for i, (R, t) in enumerate(zip(R_list, t_list)):
        x = pflat(K @ np.hstack([R, t[:, None]]) @ X)
        x[:2] += rng.normal(scale=noise_px, size=(2, n_points))
        if i > 0:
            # A wrong match: the "same" point lands somewhere random in the other images.
            x[:2, is_outlier] = rng.uniform([0, 0], IMAGE_SIZE, size=(is_outlier.sum(), 2)).T
        x_px.append(x)
        x_norm.append(K_inv @ x)  # last row stays 1, since K's last row is (0, 0, 1)

    return Scene(K, X, R_list, t_list, x_px, x_norm, is_outlier)
