"""Tracking against a fixed two-view map on a TUM sequence: how good are the poses, and how long
does the map last before new keyframes are needed?

    uv run python scripts/track_demo.py --seq tum_fr3_structure_texture_far

The map from the initial pair is never changed (no keyframes, no new points), so this tests
track_frame alone. Failed frames are logged and tracking simply goes on with the next frame.
Writes results/track_demo/<seq>/: log.csv, diagnostics.png, trajectory.png, overlay.png.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from slam.evaluation import relative_pose, rotation_error_deg
from slam.features import load_or_detect, match_descriptors
from slam.geometry import pflat
from slam.initialisation import find_initial_pair
from slam.io import (
    associate,
    load_calibration,
    load_gray,
    load_tum_groundtruth,
    load_tum_sequence,
)
from slam.map import map_from_initialisation
from slam.tracking import track_frame

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from


def shade_failures(ax, frames, success):
    """Grey band behind every frame where tracking failed."""
    for k in np.asarray(frames)[~np.asarray(success)]:
        ax.axvspan(k - 0.5, k + 0.5, color="0.85", lw=0)


def plot_diagnostics(log, min_inliers, path):
    """Per-frame curves over the frame index: matches/inliers, inlier ratio, reprojection error
    before and after LM, and the error against ground truth. Failed frames are shaded."""
    col = {key: np.array([row[key] for row in log], dtype=float) for key in log[0] if key != "reason"}
    k, ok = col["frame"], col["success"].astype(bool)
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    for ax in axes:
        shade_failures(ax, k, ok)
    axes[0].plot(k, col["n_matches"], label="matches")
    axes[0].plot(k, col["n_inliers"], label="inliers")
    axes[0].axhline(min_inliers, color="red", ls="--", lw=0.8, label="min_inliers")
    axes[0].set(ylabel="count", title="Tracking against the fixed initial map (grey = failed)")
    axes[1].plot(k, col["inlier_ratio"])
    axes[1].set(ylabel="inlier ratio", ylim=(0, 1))
    axes[2].plot(k, col["err_px_before"], label="RANSAC pose")
    axes[2].plot(k, col["err_px_after"], label="after own LM")
    axes[2].set(ylabel="median reproj. error [px]")
    axes[3].plot(k, col["rot_err_deg"], label="rotation [deg]")
    axes[3].plot(k, col["pos_err_cm"], label="position [cm] (scale from init pair)")
    axes[3].set(xlabel="frame", ylabel="error vs. ground truth")
    for ax in axes[[0, 2, 3]]:
        ax.legend(loc="upper left")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(m, C_est, C_gt, s, path):
    """Top view (x, z of camera `start`): map points and camera centres, estimate scaled by s."""
    X = s * np.array([p.X for p in m.points.values()]).T
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(X[0], X[2], s=1, c="0.6", label="map points")
    ax.plot(C_gt[:, 0], C_gt[:, 2], "k.-", ms=3, lw=0.8, label="ground truth")
    ax.plot(s * C_est[:, 0], s * C_est[:, 2], "r.", ms=4, label="tracked (scaled)")
    ax.set(xlabel="x [m]", ylabel="z [m]", aspect="equal",
           title="Camera centres, frame of the first keyframe")
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_overlay(img, kp_px, pairs, ids, X_local, res, K, path):
    """All descriptor matches of one frame: inliers green, outliers red, and a line from each
    detection to where its map point projects under the tracked pose (length = residual)."""
    inlier = np.isin(pairs[:, 0], res["matches"][:, 0])
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(img, cmap="gray")
    if res["R"] is not None:
        proj = pflat(K @ np.hstack([res["R"], res["t"][:, None]]) @ X_local[:, pairs[:, 1]])[:2]
        det = kp_px[:, pairs[:, 0]]
        for sel, colour in [(~inlier, "red"), (inlier, "lime")]:
            ax.plot([det[0, sel], proj[0, sel]], [det[1, sel], proj[1, sel]], color=colour, lw=0.8)
    for sel, colour in [(~inlier, "red"), (inlier, "lime")]:
        ax.scatter(*kp_px[:, pairs[sel, 0]], s=6, c=colour)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_title(f"frame {res['frame']}: {inlier.sum()} inliers (green), "
                 f"{(~inlier).sum()} outliers (red); lines go to the projected map point")
    ax.axis("off")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tracking against a fixed two-view map.")
    parser.add_argument("--seq", required=True, help="folder name under data/")
    parser.add_argument("--calib", default="data/calib/tum_fr3.yaml")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--start", type=int, help="reference frame (default: first with ground truth)")
    parser.add_argument("--max-frames", type=int, help="override config init_search.window")
    parser.add_argument("--n-track", type=int, default=150, help="frames to track after the pair")
    parser.add_argument("--overlay-frame", type=int, help="default: last successful frame")
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    cache = seq_dir / "cache"
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    K, _, _ = load_calibration(ROOT / args.calib)
    frames = load_tum_sequence(seq_dir)
    gt_stamps, R_wc, p_wc = load_tum_groundtruth(seq_dir)
    gt_idx = associate([stamp for stamp, _ in frames], gt_stamps)
    start = args.start if args.start is not None else int(np.argmax(gt_idx >= 0))
    out = ROOT / "results" / "track_demo" / args.seq
    out.mkdir(parents=True, exist_ok=True)

    def features(k):
        return load_or_detect(cache, k, load_gray(frames[k][1]), cfg["features"])

    window = args.max_frames or cfg["init_search"]["window"]
    pair, _ = find_initial_pair(features, K, cfg, start, len(frames), window)
    if pair is None:
        print(f"No initial pair found from frame {start}; run init_demo.py to see why.")
        return
    init, start, k0, kp_a, kp_b, pairs = pair   # start = the reference that was accepted
    m = map_from_initialisation(init, start, k0, kp_a, features(start)[1], kp_b, features(k0)[1], pairs)
    print(f"Initial pair {start}-{k0}: {len(m.points)} map points")

    # Monocular scale is unknown: one factor s from the init pair turns map units into metres.
    # (Full Sim(3) alignment with Umeyama comes in M3; this s also carries the init pair's error.)
    a = gt_idx[start]
    R_gt0, t_gt0 = relative_pose(R_wc[a], p_wc[a], R_wc[gt_idx[k0]], p_wc[gt_idx[k0]])
    s = np.linalg.norm(t_gt0) / np.linalg.norm(init["t"])

    log, results, C_est, C_gt = [], {}, [], []
    for k in range(k0 + 1, min(k0 + 1 + args.n_track, len(frames))):
        res = track_frame(m, *features(k), K, **cfg["tracking"], **cfg["matching"])
        res["frame"] = k
        results[k] = res
        row = {key: res[key] for key in ["frame", "success", "reason", "n_local", "n_matches",
                                         "n_inliers", "inlier_ratio", "err_px_before",
                                         "err_px_after", "lm_iter"]}
        row["rot_err_deg"] = row["pos_err_cm"] = np.nan
        if res["success"] and gt_idx[k] >= 0:
            # Both poses relative to camera `start`, which is the map's world frame; C = -R^T t.
            R_gt, t_gt = relative_pose(R_wc[a], p_wc[a], R_wc[gt_idx[k]], p_wc[gt_idx[k]])
            c_est, c_gt = -res["R"].T @ res["t"], -R_gt.T @ t_gt
            row["rot_err_deg"] = rotation_error_deg(res["R"], R_gt)
            row["pos_err_cm"] = np.linalg.norm(s * c_est - c_gt) * 100
            C_est.append(c_est)
            C_gt.append(c_gt)
        log.append(row)
        print(f"{k:4d}: {row['n_inliers']:4d}/{row['n_matches']:4d} inliers, "
              f"rot {row['rot_err_deg']:6.2f} deg, pos {row['pos_err_cm']:6.1f} cm  "
              f"{res['reason'] or ''}")

    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    n_ok = sum(row["success"] for row in log)
    print(f"\nTracked {n_ok}/{len(log)} frames")

    plot_diagnostics(log, cfg["tracking"]["min_inliers"], out / "diagnostics.png")
    if C_est:
        plot_trajectory(m, np.array(C_est), np.array(C_gt), s, out / "trajectory.png")

    ok_frames = [row["frame"] for row in log if row["success"]]
    k_show = args.overlay_frame if args.overlay_frame is not None else (ok_frames or [k0 + 1])[-1]
    if k_show in results:
        kp_px, desc = features(k_show)
        local = m.covisible_keyframes(len(m.keyframes) - 1, cfg["tracking"]["n_local_keyframes"])
        ids, X_local, desc_local = m.local_points(local)
        all_pairs = match_descriptors(desc, desc_local, **cfg["matching"])  # incl. outliers
        plot_overlay(load_gray(frames[k_show][1]), kp_px, all_pairs, ids, X_local,
                     results[k_show], K, out / "overlay.png")
    print(f"Plots and log written to {out}")


if __name__ == "__main__":
    main()
