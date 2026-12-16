"""Loading frames and camera calibrations."""

from pathlib import Path

import cv2
import numpy as np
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
