"""Calibrate the phone camera from a video of a checkerboard shown on a screen.

1. Make the board image and show it full-screen (then measure one square with a ruler: measure
   the whole board width and divide by cols + 1):
    uv run python scripts/calibrate.py --make-board board.png --square-px 140
2. Film it with the recording settings (1x lens, focus/exposure locked, 1080p30), moving slowly so
   the board appears in every part of the image, tilted up to ~45 degrees.
3. Calibrate:
    uv run python scripts/calibrate.py --video data/calib/checkerboard.mov --square-mm 37.0

Every --step-th frame is searched for the board; blurred frames (sharpness below half the median)
are dropped and at most --max-views frames, spread over the video, are used. Views with a high
error are dropped in a second pass (slam.calibration.calibrate).
Writes --out (K, dist, image_size, like tum_fr3.yaml) and an undistortion preview next to it.
"""

import argparse
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import yaml

from slam.calibration import calibrate, detect_corners, make_board, sharpness
from slam.io import read_video

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Checkerboard calibration from a video.")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--cols", type=int, default=9, help="inner corners per row")
    parser.add_argument("--rows", type=int, default=6, help="inner corners per column")
    parser.add_argument("--square-mm", type=float, help="measured side of one square on the screen")
    parser.add_argument("--step", type=int, default=10, help="search every n-th frame")
    parser.add_argument("--max-views", type=int, default=40)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "calib" / "iphone16.yaml")
    parser.add_argument("--make-board", type=Path, help="only write the board image to this file")
    parser.add_argument("--square-px", type=int, default=140, help="square size of the board image")
    args = parser.parse_args()

    if args.make_board:
        board = make_board(args.cols, args.rows, args.square_px)
        cv2.imwrite(str(args.make_board), board)
        print(f"{args.make_board}: {board.shape[1]} x {board.shape[0]} px, "
              f"{args.cols + 1} x {args.rows + 1} squares of {args.square_px} px")
        return
    if args.video is None or args.square_mm is None:
        parser.error("--video and --square-mm are needed to calibrate")

    found = []                                  # (frame, corners, sharpness)
    n_read, image_size, first = 0, None, None
    for k, _, img in read_video(args.video, args.step):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]           # (width, height)
        n_read += 1
        corners = detect_corners(gray, args.cols, args.rows)
        if corners is not None:
            found.append((k, corners, sharpness(gray)))
            first = img if first is None else first
    print(f"Board found in {len(found)} of {n_read} frames searched")
    if len(found) < 5:
        raise SystemExit("too few views; check --cols/--rows (inner corners) and the video")

    sharp = [f for f in found if f[2] >= 0.5 * np.median([f[2] for f in found])]
    pick = np.unique(np.linspace(0, len(sharp) - 1, min(args.max_views, len(sharp))).round().astype(int))
    views = [sharp[i] for i in pick]
    res = calibrate([c for _, c, _ in views], image_size, args.cols, args.rows, args.square_mm)

    K, dist = res["K"], res["dist"]
    print(f"{len(views)} views ({len(found) - len(sharp)} blurred dropped), "
          f"{int(np.sum(~res['kept']))} dropped for high error -> RMS {res['rms']:.3f} px")
    print(f"fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}  dist {np.round(dist, 4)}")
    print(f"per-view RMS: median {np.median(res['per_view']):.3f}, max {res['per_view'].max():.3f} px")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        f"# {args.video.name}, {len(views)} views, RMS {res['rms']:.3f} px, {date.today()}\n"
        + yaml.safe_dump({"K": K.round(4).tolist(), "dist": dist.round(6).tolist(),
                          "image_size": list(image_size), "rms_px": round(float(res["rms"]), 4)},
                         default_flow_style=None, sort_keys=False))
    # Preview: straight lines (door frames, shelves) should look straight on the right.
    preview = np.hstack([first, cv2.undistort(first, K, dist)])
    cv2.imwrite(str(args.out.with_suffix(".preview.jpg")), preview)
    print(f"-> {args.out} and {args.out.with_suffix('.preview.jpg').name}")


if __name__ == "__main__":
    main()
