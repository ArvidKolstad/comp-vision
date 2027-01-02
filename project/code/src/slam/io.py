"""Loading frames, camera calibrations and reference trajectories; recording how a result was made."""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import yaml
from scipy.spatial.transform import Rotation


def read_frame_list(path):
    """Frame list file as a list of (timestamp, image path); frame id = position in the list.

    The format is TUM's rgb.txt: comment lines start with '#', otherwise one 'timestamp filename'
    per line, the filename relative to the file's folder.
    """
    path = Path(path)
    frames = []
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        stamp, name = line.split()
        frames.append((float(stamp), path.parent / name))
    return frames


def load_tum_sequence(seq_dir):
    """Frames of a TUM RGB-D sequence from its rgb.txt, as a list of (timestamp, image path)."""
    return read_frame_list(Path(seq_dir) / "rgb.txt")


def load_sequence(seq_dir):
    """Frames of any sequence: frames.txt (our own videos, see scripts/extract_frames.py) if it
    exists, otherwise a TUM rgb.txt. Same format, list of (timestamp, image path)."""
    seq_dir = Path(seq_dir)
    own = seq_dir / "frames.txt"
    return read_frame_list(own) if own.exists() else load_tum_sequence(seq_dir)


def find_calibration(seq_dir, fallback):
    """The sequence's own calib.yaml (written for undistorted frames by extract_frames.py) if it
    exists, otherwise fallback (e.g. the TUM camera)."""
    own = Path(seq_dir) / "calib.yaml"
    return own if own.exists() else Path(fallback)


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


def load_groundtruth_index(seq_dir, frames):
    """Ground truth for the frames, if the sequence has a TUM groundtruth.txt (our videos do not).

    Returns gt_idx (len(frames),) = row of each frame's ground-truth pose or -1, and R_wc, p_wc as
    in load_tum_groundtruth (empty without ground truth, so every gt_idx is -1).
    """
    if not (Path(seq_dir) / "groundtruth.txt").exists():
        return np.full(len(frames), -1), np.zeros((0, 3, 3)), np.zeros((0, 3))
    stamps, R_wc, p_wc = load_tum_groundtruth(seq_dir)
    return associate([stamp for stamp, _ in frames], stamps), R_wc, p_wc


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


def load_colmap_points(model_dir):
    """3D points of a COLMAP model: X (3, N), track length (N,) = number of images that see each
    point, and its mean reprojection error in pixels (N,)."""
    rec = pycolmap.Reconstruction(str(model_dir))
    points = list(rec.points3D.values())
    X = np.array([p.xyz for p in points]).reshape(-1, 3).T
    track = np.array([p.track.length() for p in points], dtype=int)
    error = np.array([p.error for p in points], dtype=float)
    return X, track, error


def load_segments(seq_dir, filename="segments.yaml"):
    """Area labels of a sequence from data/<seq>/segments.yaml (or another file name, e.g. the hand
    labels segments_manual.yaml), as (name, first, last) frame ranges (inclusive) sorted by first
    frame; [] if the file does not exist.

    Format, one entry per area type, one range or a list of ranges:
        white_wall: [[0, 200], [1400, 1600]]
        repetitive: [1800, 2099]
    Ranges may not overlap: each frame belongs to at most one area (unlabelled = 'other').
    """
    path = Path(seq_dir) / filename
    if not path.exists():
        return []
    ranges = []
    for name, value in (yaml.safe_load(path.read_text()) or {}).items():
        for first, last in ([value] if np.ndim(value) == 1 else value):
            if not 0 <= first <= last:
                raise ValueError(f"{path}: bad range {name}: [{first}, {last}]")
            ranges.append((name, int(first), int(last)))
    ranges.sort(key=lambda r: r[1])
    for (a, _, a_last), (b, b_first, _) in zip(ranges, ranges[1:]):
        if b_first <= a_last:
            raise ValueError(f"{path}: {a} and {b} overlap at frame {b_first}")
    return ranges


def read_video(path, step=1):
    """Yield (frame index, timestamp in s, BGR image) for every step-th frame of a video.

    The index counts every frame of the video, so frame ids mean the same whatever the step. The
    timestamp is the video's own (phone frame rates are not exactly 30.000 fps).
    Calibration and frame extraction both read through here, so they see the images the same way
    (OpenCV applies the phone's rotation flag by default).
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    k = 0
    while cap.grab():
        if k % step == 0:
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000     # of the frame just grabbed
            ok, img = cap.retrieve()
            if ok:
                yield k, stamp, img
        k += 1
    cap.release()


def undistortion_maps(K, dist, image_size):
    """Pixel maps that remove the lens distortion, and the camera matrix K_new of the result.

    getOptimalNewCameraMatrix with alpha = 0 scales the result so that every output pixel has a
    source pixel (no black borders, whose straight edges would give SIFT false corners): zoomed
    out for barrel distortion, in for pincushion. Horizontal and vertical are fitted separately,
    so fx and fy of K_new may differ a little. The undistorted frames are then ideal pinhole
    images with K_new and no distortion.
    """
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, image_size, 0)
    map_x, map_y = cv2.initUndistortRectifyMap(K, dist, None, K_new, image_size, cv2.CV_32FC1)
    return K_new, map_x, map_y


def extract_frames(video, seq_dir, K, dist, image_size, step=1, quality=95):
    """Undistorted frames of a video, written as seq_dir/frames/<frame number>.jpg, plus
    seq_dir/frames.txt (layout of TUM's rgb.txt, read by load_sequence) and seq_dir/calib.yaml
    (K_new of the undistorted frames, dist = 0, read by find_calibration). Returns n frames, K_new.
    """
    seq_dir = Path(seq_dir)
    (seq_dir / "frames").mkdir(parents=True, exist_ok=True)
    K_new, map_x, map_y = undistortion_maps(K, dist, image_size)
    lines = [f"# frames of {Path(video).name}, undistorted", "# timestamp filename"]
    for k, stamp, img in read_video(video, step):
        if img.shape[1::-1] != tuple(image_size):
            raise ValueError(f"frame {k} is {img.shape[1]}x{img.shape[0]}, the calibration is for "
                             f"{image_size[0]}x{image_size[1]}: record with the calibration's settings")
        name = f"frames/{k:06d}.jpg"
        cv2.imwrite(str(seq_dir / name), cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR),
                    [cv2.IMWRITE_JPEG_QUALITY, quality])
        lines.append(f"{stamp:.6f} {name}")
    (seq_dir / "frames.txt").write_text("\n".join(lines) + "\n")
    (seq_dir / "calib.yaml").write_text(
        f"# undistorted frames of {Path(video).name}\n"
        + yaml.safe_dump({"K": K_new.round(4).tolist(), "dist": [0.0] * 5,
                          "image_size": list(image_size)}, default_flow_style=None, sort_keys=False))
    return len(lines) - 2, K_new


def write_run_info(path, cfg, started=None, **extra):
    """Write run.yaml: how a result folder was made, so every number can be traced to its code.

    Holds the command line, the date, the git commit (dirty = uncommitted changes to tracked
    files, so the commit alone does not describe the code), the config as used (with command-line
    overrides applied) and any extra fields (e.g. seconds). Returns what it wrote.
    To update it at the end of a run, pass the first call's result as started (not 'start',
    which run_slam uses for its start frame): command, date and git state then stay those of
    the start (a commit made while the run was going does not describe the code that ran).
    """
    code = Path(__file__).resolve().parents[2]  # the code/ folder

    def git(*args):
        out = subprocess.run(["git", *args], cwd=code, capture_output=True, text=True)
        return out.stdout.strip()

    keep = ("command", "date", "git_commit", "git_dirty")
    if started is None:
        started = {
            "command": " ".join(sys.argv),
            "date": datetime.now().isoformat(timespec="seconds"),
            "git_commit": git("rev-parse", "--short", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        }
    info = {**{k: started[k] for k in keep}, **extra, "config": cfg}
    Path(path).write_text(yaml.safe_dump(info, sort_keys=False))
    return info


def run_seq(run_dir):
    """Sequence name of a run_slam output folder: 'seq' from its run.yaml, else the folder name
    (older runs without run.yaml were written to results/run_slam/<seq>/)."""
    info = Path(run_dir) / "run.yaml"
    if info.exists():
        return yaml.safe_load(info.read_text())["seq"]
    return Path(run_dir).name


def run_result_dir(run_dir, fused, final, kind):
    """Output folder of evaluate.py (kind 'eval') or analyse_run.py ('analysis') for a run folder:
    <run>/[fused/]<kind>[_final]. One folder per input (unfused / fused map, tracked / final
    trajectory), so no result overwrites another."""
    base = Path(run_dir) / "fused" if fused else Path(run_dir)
    return base / (kind + ("_final" if final else ""))
