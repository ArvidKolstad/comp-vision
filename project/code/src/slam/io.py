"""Loading frames, camera calibrations and reference trajectories."""

from pathlib import Path

import cv2
import numpy as np
import pycolmap
import yaml
from scipy.spatial.transform import Rotation


def load_tum_sequence(seq_dir):
    """Frames of a TUM RGB-D sequence from its rgb.txt, as a list of (timestamp, image path).

    rgb.txt has comment lines starting with '#' and otherwise one 'timestamp filename' per line.
    """
    seq_dir = Path(seq_dir)
    frames = []
    for line in (seq_dir / "rgb.txt").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        stamp, name = line.split()
        frames.append((float(stamp), seq_dir / name))
    return frames


def load_gray(path):
    """Image as (H, W) uint8 grayscale; SIFT works on intensity only."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_calibration(path):
    """K (3, 3), distortion coefficients (5,) and image size (width, height) from a YAML file."""
    calib = yaml.safe_load(Path(path).read_text())
    return (
        np.array(calib["K"], dtype=float),
        np.array(calib["dist"], dtype=float),
        tuple(calib["image_size"]),
    )


def load_tum_groundtruth(seq_dir):
    """True camera poses from a TUM groundtruth.txt (motion capture, about 100 Hz).

    Each line is 'timestamp tx ty tz qx qy qz qw': the camera-to-world pose of the colour camera,
    i.e. its position p and its orientation R_wc as a unit quaternion (scalar last).
    Returns
        stamps : (N,) times in seconds
        R_wc   : (N, 3, 3) camera-to-world rotations
        p_wc   : (N, 3) camera positions in the world
    """
    data = np.loadtxt(
        Path(seq_dir) / "groundtruth.txt"
    )  # loadtxt skips the '#' comment lines
    return data[:, 0], Rotation.from_quat(data[:, 4:8]).as_matrix(), data[:, 1:4]


def associate(stamps, ref_stamps, max_dt=0.02):
    """For each time in stamps, the index of the nearest time in the sorted ref_stamps, or -1 if
    that is more than max_dt seconds away (0.02 s is the TUM benchmark's default)."""
    stamps = np.asarray(stamps)
    j = np.clip(np.searchsorted(ref_stamps, stamps), 1, len(ref_stamps) - 1)
    j = np.where(
        np.abs(ref_stamps[j - 1] - stamps) < np.abs(ref_stamps[j] - stamps), j - 1, j
    )
    return np.where(np.abs(ref_stamps[j] - stamps) <= max_dt, j, -1)


# Common trajectory format, for our SLAM output and for every reference: frame ids (n,) sorted,
# world-to-camera poses R (n, 3, 3) and t (n, 3), x_cam = R X + t. Frame id = position in the
# frame list (rgb.txt for TUM), as in run_slam.py.


def load_tum_trajectory(seq_dir, max_dt=0.02):
    """Ground-truth poses of the frames of a TUM sequence, in the common trajectory format.

    Frames with no ground truth within max_dt seconds are left out. TUM poses are camera-to-world
    (R_wc, p), so world-to-camera is
        R = R_wc^T,   t = -R_wc^T p      (and then C = -R^T t = p, the position)
    """
    frames = load_tum_sequence(seq_dir)
    stamps, R_wc, p_wc = load_tum_groundtruth(seq_dir)
    idx = associate([stamp for stamp, _ in frames], stamps, max_dt)
    ids = np.flatnonzero(idx >= 0)
    R = np.swapaxes(R_wc[idx[ids]], 1, 2)
    t = -np.einsum("nab,nb->na", R, p_wc[idx[ids]])
    return ids, R, t


def load_colmap_trajectory(model_dir, names):
    """Poses of the images in a COLMAP model, in the common trajectory format.

    names: the image name of every frame id, as given to COLMAP (frame id = position in the list).
    COLMAP stores cam_from_world, x_cam = R X + t, the same world-to-camera convention as ours.
    Images COLMAP could not place are not in the model, so they are simply absent.
    """
    frame_of = {name: k for k, name in enumerate(names)}
    rec = pycolmap.Reconstruction(str(model_dir))
    poses = sorted(((frame_of[im.name], im.cam_from_world()) for im in rec.images.values()
                    if im.has_pose), key=lambda kp: kp[0])
    frames = np.array([k for k, _ in poses])
    R = np.array([pose.rotation.matrix() for _, pose in poses])
    t = np.array([pose.translation for _, pose in poses])
    return frames, R, t


def read_video(path, step=1):
    """Yield (frame index, BGR image) for every step-th frame of a video.

    The index counts every frame of the video, so frame ids mean the same whatever the step.
    Calibration and frame extraction both read through here, so they see the images the same way
    (OpenCV applies the phone's rotation flag by default).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    k = 0
    while cap.grab():
        if k % step == 0:
            ok, img = cap.retrieve()
            if ok:
                yield k, img
        k += 1
    cap.release()
