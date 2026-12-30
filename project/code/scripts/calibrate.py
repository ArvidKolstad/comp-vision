"""Calibrate the phone camera from a video of a checkerboard shown on a screen.

1. Make the board image and show it full-screen (then measure one square with a ruler: measure
   the whole board width and divide by cols + 1):
    uv run python scripts/calibrate.py --make-board board.png --square-px 140
2. Film it with the recording settings (1x lens, focus/exposure locked, 1080p30), moving slowly so
   the board appears in every part of the image, tilted up to ~45 degrees.
3. Calibrate:
    uv run python scripts/calibrate.py --video data/calib/checkerboard.mov --square-mm 37.0

Settings are in config/default.yaml, section calibration (command-line options override them).
Every step-th frame is searched for the board; blurred frames (sharpness below min_sharpness_ratio
times the median) are dropped and at most max_views frames, spread over the video, are used. Views
with a high error are dropped in a second pass (slam.calibration.calibrate, max_err_factor). Distortion: k1, k2 only, unless
--full-dist (k1 k2 p1 p2 k3), which can overfit where the board was rarely seen.
Writes --out (K, dist, image_size, like tum_fr3.yaml), an undistortion preview and a coverage image
next to it. Coverage: every used corner as a dot; the board must reach the image edges and
corners, since that is where the distortion is largest and otherwise only extrapolated.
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


def save_coverage(views, image_size, path):
    """Draw every corner of the used views on a blank image (half size) with a 3 x 3 grid.
    Returns the corner count per grid cell (3, 3) and the fraction of corners in the outer ring
    (normalised radius > 0.8, where the distortion correction matters most)."""
    w, h = image_size
    pts = np.vstack([c.reshape(-1, 2) for c in views])
    canvas = np.full((h // 2, w // 2, 3), 255, np.uint8)
    for x, y in pts:
        cv2.circle(canvas, (int(x / 2), int(y / 2)), 2, (200, 60, 30), -1)
    for i in (1, 2):
        cv2.line(canvas, (i * w // 6, 0), (i * w // 6, h // 2), (0, 0, 0), 1)
        cv2.line(canvas, (0, i * h // 6), (w // 2, i * h // 6), (0, 0, 0), 1)
    cv2.imwrite(str(path), canvas)
    grid = np.zeros((3, 3), dtype=int)
    np.add.at(grid, (np.clip(pts[:, 1] * 3 // h, 0, 2).astype(int),
                     np.clip(pts[:, 0] * 3 // w, 0, 2).astype(int)), 1)
    r = np.hypot(pts[:, 0] / (w / 2) - 1, pts[:, 1] / (h / 2) - 1)
    return grid, float(np.mean(r > 0.8))


def main():
    parser = argparse.ArgumentParser(
        description="Checkerboard calibration from a video."
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--cols", type=int, help="override config calibration.cols (inner corners per row)")
    parser.add_argument("--rows", type=int, help="override config calibration.rows (inner corners per column)")
    parser.add_argument(
        "--square-mm", type=float, help="measured side of one square on the screen"
    )
    parser.add_argument("--step", type=int, help="override config calibration.step")
    parser.add_argument("--max-views", type=int, help="override config calibration.max_views")
    parser.add_argument("--full-dist", action="store_true",
                        help="estimate k1 k2 p1 p2 k3 instead of only k1 k2")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "data" / "calib" / "dji_neo2_1080p.yaml"
    )
    parser.add_argument(
        "--make-board", type=Path, help="only write the board image to this file"
    )
    parser.add_argument(
        "--square-px", type=int, help="override config calibration.square_px"
    )
    args = parser.parse_args()
    cc = yaml.safe_load((ROOT / args.config).read_text())["calibration"]
    for key in ("cols", "rows", "square_px", "step", "max_views"):   # command line wins
        if getattr(args, key) is None:
            setattr(args, key, cc[key])

    if args.make_board:
        board = make_board(args.cols, args.rows, args.square_px)
        cv2.imwrite(str(args.make_board), board)
        print(
            f"{args.make_board}: {board.shape[1]} x {board.shape[0]} px, "
            f"{args.cols + 1} x {args.rows + 1} squares of {args.square_px} px"
        )
        return
    if args.video is None or args.square_mm is None:
        parser.error("--video and --square-mm are needed to calibrate")

    found = []  # (frame, corners, sharpness)
    n_read, image_size, first = 0, None, None
    for k, _, img in read_video(args.video, args.step):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        image_size = gray.shape[::-1]  # (width, height)
        n_read += 1
        corners = detect_corners(gray, args.cols, args.rows)
        if corners is not None:
            found.append((k, corners, sharpness(gray)))
            first = img if first is None else first
    print(f"Board found in {len(found)} of {n_read} frames searched")
    if len(found) < 5:
        raise SystemExit(
            "too few views; check --cols/--rows (inner corners) and the video"
        )

    sharp = [f for f in found if f[2] >= cc["min_sharpness_ratio"] * np.median([f[2] for f in found])]
    pick = np.unique(
        np.linspace(0, len(sharp) - 1, min(args.max_views, len(sharp)))
        .round()
        .astype(int)
    )
    views = [sharp[i] for i in pick]
    res = calibrate(
        [c for _, c, _ in views], image_size, args.cols, args.rows, args.square_mm,
        max_err_factor=cc["max_err_factor"], simple_dist=not args.full_dist,
    )

    K, dist = res["K"], res["dist"]
    print(
        f"{len(views)} views ({len(found) - len(sharp)} blurred dropped), "
        f"{int(np.sum(~res['kept']))} dropped for high error -> RMS {res['rms']:.3f} px"
    )
    print(
        f"fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}  dist {np.round(dist, 4)}"
    )
    print(
        f"per-view RMS: median {np.median(res['per_view']):.3f}, max {res['per_view'].max():.3f} px"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        f"# {args.video.name}, {len(views)} views, RMS {res['rms']:.3f} px, {date.today()}\n"
        + yaml.safe_dump(
            {
                "K": K.round(4).tolist(),
                "dist": dist.round(6).tolist(),
                "image_size": list(image_size),
                "rms_px": round(float(res["rms"]), 4),
                "dist_model": "k1 k2 p1 p2 k3" if args.full_dist else "k1 k2",
            },
            default_flow_style=None,
            sort_keys=False,
        )
    )
    # Preview: straight lines (door frames, shelves) should look straight on the right.
    preview = np.hstack([first, cv2.undistort(first, K, dist)])
    cv2.imwrite(str(args.out.with_suffix(".preview.jpg")), preview)
    used = [c for (_, c, _), k in zip(views, res["kept"]) if k]
    grid, outer = save_coverage(used, image_size, args.out.with_suffix(".coverage.png"))
    print(f"coverage: corners per 3 x 3 image cell (top row first)\n{grid}\n"
          f"{100 * outer:.0f} % of corners in the outer ring (radius > 0.8)"
          + ("  <- some image cells are empty: film the board there too" if grid.min() == 0 else ""))
    print(f"-> {args.out}, {args.out.with_suffix('.preview.jpg').name}, "
          f"{args.out.with_suffix('.coverage.png').name}")


if __name__ == "__main__":
    main()
