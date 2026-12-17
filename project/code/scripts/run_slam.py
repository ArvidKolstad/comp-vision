"""The whole pipeline on a sequence (TUM, or our own video after extract_frames.py): initialise,
then per frame track -> keyframe decision -> mapping, and compare with the ground truth if there is one.

    uv run python scripts/run_slam.py --seq tum_fr3_structure_texture_far

A failed frame is skipped and the next one is tracked against the same map; after run.max_lost
failures in a row the run stops and reports where tracking was lost (re-initialisation = step 8).
With ba.mode local, local bundle adjustment refines the newest keyframes and their points after
every new keyframe; local+global also adjusts all keyframes once at the end; off = no correction.
map.npz holds two trajectories: frames/R/t as tracked (what a live system knew at that moment),
and final_R/final_t, each frame re-attached to its reference keyframe's final, BA-refined pose
(as ORB-SLAM saves its trajectory). Without BA the two are the same.
Writes results/run_slam/<seq>/ (or --out): log.csv, diagnostics.png, trajectory.png, map_3d.png, map.npz.
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from init_demo import find_initial_pair  # scripts/ is on sys.path when this file is run
from slam.bundle_adjustment import local_ba
from slam.evaluation import relative_motion, relative_pose, rotation_error_deg
from slam.features import load_or_detect
from slam.io import find_calibration, load_calibration, load_gray, load_groundtruth_index, load_sequence
from slam.map import map_from_initialisation
from slam.mapping import insert_keyframe, need_keyframe
from slam.tracking import track_frame

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from

LOG_KEYS = ["frame", "success", "reason", "n_local", "n_matches", "n_inliers", "inlier_ratio",
            "err_px_before", "err_px_after", "lm_iter"]


def plot_diagnostics(log, min_inliers, path):
    """Per-frame curves over the frame index: matches/inliers, inlier ratio, map size and error
    against ground truth. Keyframes are thin vertical lines, failed frames grey bands."""
    col = {key: np.array([row[key] for row in log], dtype=float) for key in log[0] if key != "reason"}
    k, ok = col["frame"], col["success"].astype(bool)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for ax in axes:
        for kf in k[col["is_keyframe"].astype(bool)]:
            ax.axvline(kf, color="tab:green", lw=0.4, alpha=0.6)
        for bad in k[~ok]:
            ax.axvspan(bad - 0.5, bad + 0.5, color="0.8", lw=0)
    axes[0].plot(k, col["n_matches"], label="matches")
    axes[0].plot(k, col["n_inliers"], label="inliers")
    axes[0].axhline(min_inliers, color="red", ls="--", lw=0.8, label="min_inliers")
    axes[0].set(ylabel="count", title="Tracking + mapping (green = keyframe, grey = failed)")
    axes[1].plot(k, col["inlier_ratio"])
    axes[1].set(ylabel="inlier ratio", ylim=(0, 1))
    axes[2].plot(k, col["map_size"], label="map points")
    axes[2].plot(k, col["n_local"], label="local map points")
    axes[2].set(ylabel="count")
    axes[3].plot(k, col["rot_err_deg"], label="rotation [deg]")
    axes[3].plot(k, col["pos_err_cm"], label="position [cm] (scale from init pair)")
    axes[3].set(xlabel="frame", ylabel="error vs. ground truth")
    for ax in axes[[0, 2, 3]]:
        ax.legend(loc="upper left")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_trajectory(C_est, C_gt, C_kf, s, path):
    """Top view (x, z of camera `start`) of the camera centres, estimate scaled by s."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(C_gt[:, 0], C_gt[:, 2], "k-", lw=1, label="ground truth")
    ax.plot(s * C_est[:, 0], s * C_est[:, 2], "r-", lw=1, label="estimate (scaled)")
    ax.plot(s * C_kf[:, 0], s * C_kf[:, 2], "g^", ms=4, label="keyframes")
    ax.plot(*C_gt[0, [0, 2]], "ko", ms=6)
    ax.set(xlabel="x [m]", ylabel="z [m]", aspect="equal",
           title="Camera centres, frame of the first keyframe (dot = start)")
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_map(X, C_kf, s, path):
    """Final map points and keyframe centres, scaled by s, in 3D and from above."""
    X, C_kf = s * X, s * C_kf
    fig = plt.figure(figsize=(14, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.scatter(*X, c=X[2], s=1, cmap="viridis")
    ax3.plot(*C_kf.T, "r^-", ms=3, lw=0.8)
    ax3.set(xlabel="x", ylabel="y", zlabel="z", title=f"{X.shape[1]} map points + keyframes")
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(X[0], X[2], c=X[2], s=1, cmap="viridis")
    ax2.plot(C_kf[:, 0], C_kf[:, 2], "r^-", ms=3, lw=0.8)
    ax2.set(xlabel="x [m]", ylabel="z [m]", title="top view", aspect="equal")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tracking + mapping on a sequence.")
    parser.add_argument("--seq", required=True, help="folder name under data/")
    parser.add_argument("--calib", help="default: data/<seq>/calib.yaml, else the TUM camera")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--start", type=int, help="reference frame (default: first with ground truth)")
    parser.add_argument("--max-frames", type=int, default=150, help="init search window")
    parser.add_argument("--max-frames-run", type=int, help="stop after this many frames (default: all)")
    parser.add_argument("--ba", choices=["off", "local", "local+global"], help="override ba.mode (E3)")
    parser.add_argument("--out", type=Path, help="output folder (default: results/run_slam/<seq>)")
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    cache = seq_dir / "cache"
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    mc = cfg["mapping"]
    K, _, _ = load_calibration(ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml")))
    frames = load_sequence(seq_dir)
    gt_idx, R_wc, p_wc = load_groundtruth_index(seq_dir, frames)   # all -1 without ground truth
    start = args.start if args.start is not None else int(np.argmax(gt_idx >= 0))   # 0 without
    out = args.out or ROOT / "results" / "run_slam" / args.seq
    bc = cfg["ba"]
    ba_mode = args.ba or bc["mode"]
    ba_args = dict(huber_px=bc["huber_px"], outlier_px=bc["outlier_px"],
                   gross_factor=bc["gross_factor"], iters=tuple(bc["iters"]))
    out.mkdir(parents=True, exist_ok=True)

    def features(k):
        return load_or_detect(cache, k, load_gray(frames[k][1]), cfg["features"])

    k0, init, kp_a, kp_b, pairs, _ = find_initial_pair(frames, K, cfg, cache, start, args.max_frames)
    if init is None:
        print(f"No initial pair within {args.max_frames} frames; run init_demo.py to see why.")
        return
    m = map_from_initialisation(init, start, k0, kp_a, features(start)[1], kp_b, features(k0)[1], pairs)
    print(f"Initial pair {start}-{k0}: {len(m.points)} map points")

    # Monocular scale is unknown: one factor s from the init pair turns map units into metres.
    # Nothing corrects the scale afterwards, so scale drift shows up as a growing position error.
    # Without ground truth the map stays in its own units (s = 1); evaluate against COLMAP instead.
    a, s = gt_idx[start], 1.0
    if a >= 0 and gt_idx[k0] >= 0:
        _, t_gt0 = relative_pose(R_wc[a], p_wc[a], R_wc[gt_idx[k0]], p_wc[gt_idx[k0]])
        s = np.linalg.norm(t_gt0) / np.linalg.norm(init["t"])

    end = len(frames) if args.max_frames_run is None else min(len(frames), k0 + 1 + args.max_frames_run)
    log, traj, C_gt = [], [], []
    rel = []                  # per tracked frame: (reference keyframe id, pose relative to it)
    n_ref = None              # inliers of the first frame tracked after the last keyframe
    last_kf_frame, lost = k0, 0
    for k in range(k0 + 1, end):
        kp_px, desc = features(k)
        res = track_frame(m, kp_px, desc, K, **cfg["tracking"], **cfg["matching"])
        row = {key: res[key] for key in LOG_KEYS if key != "frame"}
        row = {"frame": k, **row, "is_keyframe": False, "n_new_points": 0,
               "rot_err_deg": np.nan, "pos_err_cm": np.nan, "ba_ms": np.nan, "ba_outliers": np.nan,
               "ba_points_removed": np.nan, "ba_err_before": np.nan, "ba_err_after": np.nan}

        if not res["success"]:
            lost += 1
        else:
            lost = 0
            if n_ref is None:
                n_ref = res["n_inliers"]
            elif need_keyframe(res["n_inliers"], n_ref, k - last_kf_frame, mc["tau"],
                               mc["min_frames_between"]):
                _, stats = insert_keyframe(m, k, res, kp_px, desc, K, mc["n_keyframes"],
                                           mc["thr_px"], mc["min_point_angle_deg"], **cfg["matching"])
                row["is_keyframe"] = True
                row["n_new_points"] = sum(pair["n_new"] for pair in stats)
                last_kf_frame, n_ref = k, None
                if ba_mode != "off":
                    tic = time.perf_counter()
                    ba = local_ba(m, K, n_window=bc["n_window"], **ba_args)
                    row.update(ba_ms=1000 * (time.perf_counter() - tic), ba_outliers=ba.get("n_outliers"),
                               ba_points_removed=ba.get("n_points_removed"),
                               ba_err_before=ba.get("err_px_before"), ba_err_after=ba.get("err_px_after"))
            traj.append((k, res["R"], res["t"]))
            # The newest keyframe is this frame's reference (itself if it just became one; BA may
            # have moved it, so take the keyframe's pose rather than the tracked one).
            kf = m.keyframes[-1]
            R_rel, t_rel = relative_motion(kf.R[None], kf.t[None], res["R"][None], res["t"][None])
            if row["is_keyframe"]:
                R_rel, t_rel = np.eye(3)[None], np.zeros((1, 3))
            rel.append((kf.id, R_rel[0], t_rel[0]))
            if a >= 0 and gt_idx[k] >= 0:
                # Both poses relative to camera `start`, the map's world frame; C = -R^T t.
                R_gt, t_gt = relative_pose(R_wc[a], p_wc[a], R_wc[gt_idx[k]], p_wc[gt_idx[k]])
                row["rot_err_deg"] = rotation_error_deg(res["R"], R_gt)
                row["pos_err_cm"] = np.linalg.norm(s * (-res["R"].T @ res["t"]) + R_gt.T @ t_gt) * 100
                C_gt.append(-R_gt.T @ t_gt)

        row["map_size"], row["n_keyframes"] = len(m.points), len(m.keyframes)
        log.append(row)
        note = f"KF +{row['n_new_points']}" if row["is_keyframe"] else res["reason"] or ""
        if not np.isnan(row["ba_ms"]):
            note += f", BA {row['ba_ms']:.0f} ms, {row['ba_outliers']} outlier obs"
        print(f"{k:4d}: {row['n_inliers']:4d}/{row['n_matches']:4d} inliers, map {row['map_size']:5d}, "
              f"rot {row['rot_err_deg']:6.2f} deg, pos {row['pos_err_cm']:6.1f} cm  {note}")
        if lost >= cfg["run"]["max_lost"]:
            print(f"\nLost: {lost} failed frames in a row, last at frame {k}")
            break

    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    n_ok = sum(row["success"] for row in log)
    print(f"\nTracked {n_ok}/{len(log)} frames, {len(m.keyframes)} keyframes, {len(m.points)} map points")
    if ba_mode == "local+global":
        # Global BA: every keyframe in the window; local_window then fixes the oldest two (the gauge).
        tic = time.perf_counter()
        ba = local_ba(m, K, n_window=len(m.keyframes), **{**ba_args, "iters": tuple(bc["global_iters"])})
        print(f"Global BA: {1000 * (time.perf_counter() - tic):.0f} ms, {ba}")
    # Final trajectory: every frame re-attached to its reference keyframe's final pose,
    # x_k = R_rel x_kf + t_rel  ->  R_k = R_rel R_kf,  t_k = R_rel t_kf + t_rel.
    final_R = np.array([R_rel @ m.keyframes[i].R for i, R_rel, _ in rel])
    final_t = np.array([R_rel @ m.keyframes[i].t + t_rel for i, R_rel, t_rel in rel])

    # Everything M3 evaluation needs, so it does not have to re-run the pipeline.
    X = np.array([p.X for p in m.points.values()]).T
    C_kf = np.array([kf.centre for kf in m.keyframes])
    np.savez(out / "map.npz",
             frames=np.array([k for k, _, _ in traj]), R=np.array([R for _, R, _ in traj]),
             t=np.array([t for _, _, t in traj]), final_R=final_R, final_t=final_t,
             kf_frames=np.array([kf.frame for kf in m.keyframes]),
             kf_R=np.array([kf.R for kf in m.keyframes]), kf_t=np.array([kf.t for kf in m.keyframes]),
             point_ids=np.array(list(m.points)), X=X, scale=s, start=start)

    plot_diagnostics(log, cfg["tracking"]["min_inliers"], out / "diagnostics.png")
    C_est = np.array([-R.T @ t for k, R, t in traj if a >= 0 and gt_idx[k] >= 0])
    if len(C_est):
        plot_trajectory(C_est, np.array(C_gt), C_kf, s, out / "trajectory.png")
    plot_map(X, C_kf, s, out / "map_3d.png")
    print(f"Plots, log and map written to {out}")


if __name__ == "__main__":
    main()
