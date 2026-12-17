"""Two-view initialisation on a TUM sequence: find the first good frame pair, compare it with
the ground truth, and plot it.

    uv run python scripts/init_demo.py --seq tum_fr3_structure_texture_far

Writes results/init_demo/<seq>/: log.csv (every tried pair), matches.png, map_3d.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from slam.evaluation import direction_error_deg, relative_pose, rotation_error_deg
from slam.features import load_or_detect, match_descriptors, normalise_points
from slam.initialisation import try_initialise
from slam.io import (
    find_calibration,
    load_calibration,
    load_gray,
    load_groundtruth_index,
    load_sequence,
)

ROOT = (
    Path(__file__).resolve().parents[1]
)  # the code/ folder, wherever the script is run from


def find_initial_pair(frames, K, cfg, cache_dir, start, max_frames):
    """Causal search: keep frame `start` as reference and try each later frame until one is accepted."""
    kp_a, desc_a = load_or_detect(
        cache_dir, start, load_gray(frames[start][1]), cfg["features"]
    )
    log = []
    for k in range(start + 1, min(start + max_frames, len(frames))):
        kp_b, desc_b = load_or_detect(
            cache_dir, k, load_gray(frames[k][1]), cfg["features"]
        )
        pairs = match_descriptors(desc_a, desc_b, **cfg["matching"])
        x1 = normalise_points(kp_a[:, pairs[:, 0]], K)
        x2 = normalise_points(kp_b[:, pairs[:, 1]], K)
        result, info = try_initialise(x1, x2, K[0, 0], **cfg["init"])
        log.append({"frame": k, **info})
        if result is not None:
            return k, result, kp_a, kp_b, pairs, log
    return None, None, None, None, None, log


def plot_matches(img_a, img_b, kp_a, kp_b, pairs, idx_map, path, n_show=150):
    """Images side by side. Green: matches that became map points (a random subset, for
    readability); red: matches rejected by RANSAC or the point checks."""
    w = img_a.shape[1]
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.imshow(np.hstack([img_a, img_b]), cmap="gray")
    rejected = np.setdiff1d(np.arange(len(pairs)), idx_map)
    shown = np.random.default_rng(0).permutation(idx_map)[:n_show]
    for sel, colour in [(rejected, "red"), (shown, "lime")]:
        a, b = kp_a[:, pairs[sel, 0]], kp_b[:, pairs[sel, 1]]
        ax.plot(
            [a[0], b[0] + w], [a[1], b[1]], color=colour, lw=0.6
        )  # one line per column
    ax.set_title(
        f"{len(idx_map)} map points (green, {len(shown)} shown), {len(rejected)} rejected (red)"
    )
    ax.axis("off")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_map(X, R, t, path):
    """3D points coloured by depth, with both cameras (centre + viewing direction), in 3D and
    from above. Camera 1 is [I | 0]; camera 2 has centre C = -R^T t and looks along R^T e_z."""
    centres = np.stack([np.zeros(3), -R.T @ t])
    axes = np.stack([[0.0, 0.0, 1.0], R.T @ [0.0, 0.0, 1.0]]) * 0.2
    fig = plt.figure(figsize=(13, 5.5))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.scatter(*X[:3], c=X[2], s=2, cmap="viridis")
    ax3.scatter(*centres.T, c="red", s=30)
    ax3.quiver(*centres.T, *axes.T, color="red")
    ax3.set(xlabel="x", ylabel="y", zlabel="z (depth)", title="map + cameras")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(X[0], X[2], c=X[2], s=2, cmap="viridis")
    ax2.scatter(centres[:, 0], centres[:, 2], c="red", s=30)
    ax2.quiver(
        centres[:, 0],
        centres[:, 2],
        axes[:, 0],
        axes[:, 2],
        color="red",
        angles="xy",
        scale_units="xy",
        scale=1,
    )
    ax2.set(xlabel="x", ylabel="z (depth)", title="top view", aspect="equal")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Two-view initialisation on a TUM sequence."
    )
    parser.add_argument("--seq", required=True, help="folder name under data/")
    parser.add_argument("--calib", help="default: data/<seq>/calib.yaml, else the TUM camera")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--start", type=int, help="reference frame (default: first with ground truth)"
    )
    parser.add_argument(
        "--max-frames", type=int, default=150, help="give up after this many frames"
    )
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    K, _, _ = load_calibration(ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml")))
    frames = load_sequence(seq_dir)
    gt_idx, R_wc, p_wc = load_groundtruth_index(seq_dir, frames)   # all -1 without ground truth
    start = args.start if args.start is not None else int(np.argmax(gt_idx >= 0))
    out = ROOT / "results" / "init_demo" / args.seq
    out.mkdir(parents=True, exist_ok=True)

    k, result, kp_a, kp_b, pairs, log = find_initial_pair(
        frames, K, cfg, seq_dir / "cache", start, args.max_frames
    )

    with open(out / "log.csv", "w", newline="") as f:
        fields = list(
            dict.fromkeys(key for row in log for key in row)
        )  # all keys, in order
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log)
    for row in log:
        print(f"{start:4d} - {row['frame']:4d}: {row['reason'] or 'ACCEPTED'}")
    if result is None:
        print(
            f"No pair accepted within {args.max_frames} frames; see {out / 'log.csv'}"
        )
        return

    R, t, X = result["R"], result["t"], result["X"]
    print(
        f"\nPair {start}-{k} ({frames[k][0] - frames[start][0]:.2f} s apart): "
        f"{X.shape[1]} map points, median triangulation angle {log[-1]['median_angle_deg']:.2f} deg"
    )
    if gt_idx[start] >= 0 and gt_idx[k] >= 0:
        a, b = gt_idx[start], gt_idx[k]
        R_gt, t_gt = relative_pose(R_wc[a], p_wc[a], R_wc[b], p_wc[b])
        print(
            f"Ground truth: baseline {np.linalg.norm(t_gt) * 100:.1f} cm; "
            f"rotation error {rotation_error_deg(R, R_gt):.2f} deg, "
            f"translation direction error {direction_error_deg(t, t_gt):.2f} deg"
        )

    plot_matches(
        load_gray(frames[start][1]),
        load_gray(frames[k][1]),
        kp_a,
        kp_b,
        pairs,
        result["idx"],
        out / "matches.png",
    )
    plot_map(X, R, t, out / "map_3d.png")
    print(f"Plots and log written to {out}")


if __name__ == "__main__":
    main()
