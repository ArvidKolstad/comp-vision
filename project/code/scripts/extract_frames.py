"""Turn a phone video into undistorted frames the pipeline can read.

    uv run python scripts/extract_frames.py --video data/kitchen/kitchen.mov --seq kitchen

Writes to data/<seq>/ (see io.extract_frames):
    frames/000000.jpg ...   every --step-th frame, undistorted, JPEG quality --quality; the file
                            number is the frame number in the video, so frame ids stay the same
    frames.txt              'timestamp path' per frame, the layout of TUM's rgb.txt (load_sequence)
    calib.yaml              K of the undistorted frames, dist = 0 (find_calibration picks it up)
The distortion is removed here once (io.undistortion_maps), so SLAM and COLMAP both work on ideal
pinhole images with the same K.
"""

import argparse
from pathlib import Path

import yaml

from slam.io import extract_frames, load_calibration

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Video -> undistorted frames + frames.txt + calib.yaml"
    )
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--seq", required=True, help="folder name under --data-dir")
    parser.add_argument(
        "--calib",
        default=ROOT / "data" / "calib" / "dji_neo2_1080p.yaml",
        type=Path,
        help="calibration of the raw video (scripts/calibrate.py)",
    )
    parser.add_argument("--data-dir", default=ROOT / "data", type=Path)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--step", type=int, help="override config frames.step")
    parser.add_argument(
        "--quality", type=int, help="override config frames.jpeg_quality"
    )
    args = parser.parse_args()
    fc = yaml.safe_load((ROOT / args.config).read_text())["frames"]
    step = args.step or fc["step"]
    quality = args.quality or fc["jpeg_quality"]

    K, dist, size = load_calibration(args.calib)
    n, K_new = extract_frames(
        args.video, args.data_dir / args.seq, K, dist, size, step, quality
    )
    print(
        f"{n} frames -> {args.data_dir / args.seq}; K_new fx {K_new[0, 0]:.1f} "
        f"(zoom {100 * (K_new[0, 0] / K[0, 0] - 1):+.1f} % to avoid black borders), "
        f"cx {K_new[0, 2]:.1f}, cy {K_new[1, 2]:.1f}"
    )


if __name__ == "__main__":
    main()
