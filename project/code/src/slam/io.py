"""Loading frames and camera calibrations."""

from pathlib import Path

import cv2
import numpy as np
import yaml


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
    return np.array(calib["K"], dtype=float), np.array(calib["dist"], dtype=float), tuple(calib["image_size"])
