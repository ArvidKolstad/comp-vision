"""The whole pipeline on a sequence (TUM, or our own video after extract_frames.py): initialise,
then per frame track -> keyframe decision -> mapping, and compare with the ground truth if there is one.

    uv run python scripts/run_slam.py --seq tum_fr3_structure_texture_far

The run starts with a search for the first init pair (slam.initialisation.InitSearch): frame --start
is the reference, and it moves forward when its matches run out or after init_search.window frames
without an accepted pair (e.g. a video that starts at a white wall). Frames before the first pair
are logged as 'search' (not tracked).
Tracking loss (step 8), per frame:
  track     tracked against the local map of the reference keyframe;
  reloc     tracking failed, but relocalisation against all keyframes of the current map found
            the place; that keyframe becomes the reference;
  lost      both failed; after run.max_lost such frames in a row a re-init search starts:
  search    each frame tries relocalisation first, then a new init pair (reference frame, this
            frame), with the same InitSearch as the first init;
  init      a pair was accepted: a new segment starts, a new map with its own world frame and scale.
Older segments are kept but not tracked against again (merging them would be loop closure, E6).
With ba.mode local, local bundle adjustment refines the newest keyframes and their points after
every new keyframe; local+global also adjusts all keyframes of each segment once at the end.
map.npz holds two trajectories: frames/R/t as tracked (what a live system knew at that moment),
and final_R/final_t, each frame re-attached to its reference keyframe's final, BA-refined pose
(as ORB-SLAM saves its trajectory). Without BA the two are the same. segment says which map
(world frame) each frame, keyframe and point belongs to.
Per point also: point_first_frame (frame of the keyframe that created it), point_n_obs and
point_angle_deg (largest triangulation angle), for the point-cloud analysis (scripts/analyse_run.py).
Writes results/run_slam/<seq>/ (or --out): log.csv, diagnostics.png, map.npz, and per segment i
trajectory.png / map_3d.png (suffix _seg<i> for i > 0).
"""

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from slam.bundle_adjustment import local_ba
from slam.evaluation import relative_motion, relative_pose, rotation_error_deg
from slam.features import load_or_detect
from slam.geometry import max_triangulation_angle
from slam.initialisation import InitSearch
from slam.io import (
    find_calibration,
    load_calibration,
    load_gray,
    load_groundtruth_index,
    load_sequence,
)
from slam.map import Map, map_from_initialisation
from slam.mapping import insert_keyframe, need_keyframe
from slam.relocalisation import relocalise
from slam.tracking import track_frame

ROOT = (
    Path(__file__).resolve().parents[1]
)  # the code/ folder, wherever the script is run from

LOG_KEYS = [
    "frame",
    "success",
    "reason",
    "n_local",
    "n_matches",
    "n_inliers",
    "inlier_ratio",
    "err_px_before",
    "err_px_after",
    "lm_iter",
]
TEXT_KEYS = ["reason", "state"]  # log columns that are not numbers


@dataclass
class Segment:
    """One map with its own world frame (camera `start`) and scale; re-initialisation starts a new one."""

    m: Map
    start: int  # reference frame of the init pair
    s: float  # metres per map unit from ground truth (1 without)
    ref_kf: int  # reference keyframe: the newest, or the one relocalisation found
    last_kf_frame: int  # frame of the last keyframe (or of the last relocalisation)
    n_ref: int = None  # inliers of the first frame tracked after last_kf_frame
    traj: list = field(default_factory=list)  # (frame, R, t) as tracked
    rel: list = field(
        default_factory=list
    )  # (reference keyframe id, R_rel, t_rel) per tracked frame


def plot_diagnostics(log, min_inliers, path):
    """Per-frame curves over the frame index: matches/inliers, inlier ratio, map size and error
    against ground truth. Keyframes are thin green lines, failed frames grey bands, relocalised
    frames blue lines and the start of a new segment a red line."""
    col = {
        key: np.array([row[key] for row in log], dtype=float)
        for key in log[0]
        if key not in TEXT_KEYS
    }
    state = np.array([row["state"] for row in log])
    k, ok = col["frame"], col["success"].astype(bool)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    for ax in axes:
        for kf in k[col["is_keyframe"].astype(bool)]:
            ax.axvline(kf, color="tab:green", lw=0.4, alpha=0.6)
        for bad in k[~ok]:
            ax.axvspan(bad - 0.5, bad + 0.5, color="0.8", lw=0)
        for f in k[state == "reloc"]:
            ax.axvline(f, color="tab:blue", lw=0.8)
        for f in k[state == "init"]:
            ax.axvline(f, color="tab:red", lw=1.5)
    axes[0].plot(k, col["n_matches"], label="matches")
    axes[0].plot(k, col["n_inliers"], label="inliers")
    axes[0].axhline(min_inliers, color="red", ls="--", lw=0.8, label="min_inliers")
    axes[0].set(
        ylabel="count",
        title="Tracking + mapping (green = keyframe, grey = failed, "
        "blue = relocalised, red = new segment)",
    )
    axes[1].plot(k, col["inlier_ratio"])
    axes[1].set(ylabel="inlier ratio", ylim=(0, 1))
    axes[2].plot(k, col["map_size"], label="map points")
    axes[2].plot(k, col["n_local"], label="local map points")
    axes[2].set(ylabel="count (current segment)")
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
    ax.set(
        xlabel="x [m]",
        ylabel="z [m]",
        aspect="equal",
        title="Camera centres, frame of the first keyframe (dot = start)",
    )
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
    ax3.set(
        xlabel="x", ylabel="y", zlabel="z", title=f"{X.shape[1]} map points + keyframes"
    )
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(X[0], X[2], c=X[2], s=1, cmap="viridis")
    ax2.plot(C_kf[:, 0], C_kf[:, 2], "r^-", ms=3, lw=0.8)
    ax2.set(xlabel="x [m]", ylabel="z [m]", title="top view", aspect="equal")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tracking + mapping on a sequence.")
    parser.add_argument("--seq", required=True, help="folder name under data/")
    parser.add_argument(
        "--calib", help="default: data/<seq>/calib.yaml, else the TUM camera"
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument(
        "--start", type=int, help="reference frame (default: first with ground truth)"
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        help="override config init_search.window (frames per reference frame)",
    )
    parser.add_argument(
        "--max-frames-run",
        type=int,
        help="stop after this many frames after --start (default: all)",
    )
    parser.add_argument(
        "--ba", choices=["off", "local", "local+global"], help="override ba.mode (E3)"
    )
    parser.add_argument(
        "--out", type=Path, help="output folder (default: results/run_slam/<seq>)"
    )
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    cache = seq_dir / "cache"
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    mc, rc = cfg["mapping"], cfg["run"]
    K, _, _ = load_calibration(
        ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml"))
    )
    frames = load_sequence(seq_dir)
    gt_idx, R_wc, p_wc = load_groundtruth_index(
        seq_dir, frames
    )  # all -1 without ground truth
    start = (
        args.start if args.start is not None else int(np.argmax(gt_idx >= 0))
    )  # 0 without
    out = args.out or ROOT / "results" / "run_slam" / args.seq
    bc = cfg["ba"]
    ba_mode = args.ba or bc["mode"]
    ba_args = dict(
        huber_px=bc["huber_px"],
        outlier_px=bc["outlier_px"],
        gross_factor=bc["gross_factor"],
        iters=tuple(bc["iters"]),
    )
    out.mkdir(parents=True, exist_ok=True)

    def features(k):
        return load_or_detect(cache, k, load_gray(frames[k][1]), cfg["features"])

    def gt_pose(r, k):
        """Ground-truth pose of frame k relative to camera r (a segment's world frame), or None."""
        if gt_idx[r] < 0 or gt_idx[k] < 0:
            return None
        return relative_pose(
            R_wc[gt_idx[r]], p_wc[gt_idx[r]], R_wc[gt_idx[k]], p_wc[gt_idx[k]]
        )

    def start_segment(init, r, k, kp_a, kp_b, pairs):
        """New map from an accepted init pair (r, k). Monocular scale is unknown: one factor s from
        the pair's ground-truth baseline turns map units into metres (s = 1 without ground truth;
        evaluate against COLMAP instead). Nothing corrects it afterwards, so scale drift shows up as
        a growing position error, and every segment has its own scale."""
        m = map_from_initialisation(
            init, r, k, kp_a, features(r)[1], kp_b, features(k)[1], pairs
        )
        gt = gt_pose(r, k)
        s = 1.0 if gt is None else np.linalg.norm(gt[1]) / np.linalg.norm(init["t"])
        return Segment(m, r, s, ref_kf=len(m.keyframes) - 1, last_kf_frame=k)

    def after_tracked(seg, k, res, kp_px, desc, row):
        """A frame with a pose: keyframe decision, mapping + local BA, trajectory, error vs. GT."""
        m = seg.m
        if seg.n_ref is None:
            seg.n_ref = res["n_inliers"]
        elif need_keyframe(
            res["n_inliers"],
            seg.n_ref,
            k - seg.last_kf_frame,
            mc["tau"],
            mc["min_frames_between"],
        ):
            kf_id, stats = insert_keyframe(
                m,
                k,
                res,
                kp_px,
                desc,
                K,
                mc["n_keyframes"],
                mc["thr_px"],
                mc["min_point_angle_deg"],
                **cfg["matching"],
            )
            row["is_keyframe"] = True
            row["n_new_points"] = sum(pair["n_new"] for pair in stats)
            seg.last_kf_frame, seg.n_ref, seg.ref_kf = k, None, kf_id
            if ba_mode != "off":
                tic = time.perf_counter()
                ba = local_ba(m, K, n_window=bc["n_window"], **ba_args)
                row.update(
                    ba_ms=1000 * (time.perf_counter() - tic),
                    ba_outliers=ba.get("n_outliers"),
                    ba_points_removed=ba.get("n_points_removed"),
                    ba_err_before=ba.get("err_px_before"),
                    ba_err_after=ba.get("err_px_after"),
                )
        seg.traj.append((k, res["R"], res["t"]))
        # The pose relative to the reference keyframe (itself if it just became one; BA may have
        # moved it, so take the keyframe's pose rather than the tracked one).
        kf = m.keyframes[seg.ref_kf]
        R_rel, t_rel = relative_motion(
            kf.R[None], kf.t[None], res["R"][None], res["t"][None]
        )
        if row["is_keyframe"]:
            R_rel, t_rel = np.eye(3)[None], np.zeros((1, 3))
        seg.rel.append((kf.id, R_rel[0], t_rel[0]))
        gt = gt_pose(seg.start, k)
        if gt is not None:
            # Both poses relative to camera seg.start, the segment's world frame; C = -R^T t.
            R_gt, t_gt = gt
            row["rot_err_deg"] = rotation_error_deg(res["R"], R_gt)
            row["pos_err_cm"] = (
                np.linalg.norm(seg.s * (-res["R"].T @ res["t"]) + R_gt.T @ t_gt) * 100
            )

    end = (
        len(frames)
        if args.max_frames_run is None
        else min(len(frames), start + 1 + args.max_frames_run)
    )
    segments, log = [], []
    lost = 0  # failed frames in a row
    # The first init is the same search as the re-init after a loss (InitSearch, shared with
    # init_demo), so a video that starts at a white wall waits for texture instead of failing.
    window = args.max_frames or cfg["init_search"]["window"]
    search = InitSearch(start, window, K, cfg, features)  # None while tracking
    no_map = {
        "success": False,
        "reason": "no map yet",
        "n_local": 0,
        "n_matches": 0,
        "n_inliers": 0,
        "inlier_ratio": 0.0,
        "err_px_before": np.nan,
        "err_px_after": np.nan,
        "lm_iter": 0,
    }
    for k in range(start + 1, end):
        seg = segments[-1] if segments else None
        kp_px, desc = features(k)
        res = no_map if seg is None else None
        if seg is not None and search is None:
            res = track_frame(
                seg.m,
                kp_px,
                desc,
                K,
                ref_kf=seg.ref_kf,
                **cfg["tracking"],
                **cfg["matching"],
            )
        reloc, reloc_ms = None, np.nan
        if seg is not None and (res is None or not res["success"]):
            tic = time.perf_counter()
            reloc = relocalise(
                seg.m,
                kp_px,
                desc,
                K,
                **cfg["reloc"],
                tracking=cfg["tracking"],
                **cfg["matching"],
            )
            reloc_ms = 1000 * (time.perf_counter() - tic)
            if reloc["success"] or res is None:
                res = (
                    reloc  # while searching there is no tracking attempt to log instead
                )
        best = (
            -1,
            0,
            0,
        )  # (keyframe, matches, inliers) of the best relocalisation attempt
        if reloc is not None:
            best = (
                max(reloc["candidates"], key=lambda c: c[2])
                if reloc["candidates"]
                else (*reloc["top_ranked"], 0)
            )
        row = {key: res[key] for key in LOG_KEYS if key != "frame"}
        row = {
            "frame": k,
            **row,
            "state": "track",
            "segment": len(segments) - 1,
            "is_keyframe": False,
            "n_new_points": 0,
            "rot_err_deg": np.nan,
            "pos_err_cm": np.nan,
            "reloc_ms": reloc_ms,
            "reloc_kf": best[0],
            "reloc_matches": best[1],
            "reloc_inliers": best[2],
            "ba_ms": np.nan,
            "ba_outliers": np.nan,
            "ba_points_removed": np.nan,
            "ba_err_before": np.nan,
            "ba_err_after": np.nan,
        }

        if res["success"]:
            if reloc is not None:
                # Back in the map. The found keyframe is the reference; the keyframe rule starts
                # over as after a new keyframe, so the uncertain first frames add no keyframes.
                row["state"] = "reloc"
                seg.ref_kf, seg.n_ref, seg.last_kf_frame = res["ref_kf"], None, k
            lost, search = 0, None
            after_tracked(seg, k, res, kp_px, desc, row)
        else:
            lost += 1
            row["state"] = "lost"
            if search is None and lost >= rc["max_lost"]:
                search = InitSearch(k, window, K, cfg, features)
                print(
                    f"Lost: {lost} failed frames in a row; searching for a new init pair from frame {k}"
                )
            elif search is not None:
                row["state"] = "search"
                pair, _ = search.step(k)
                if pair is not None:
                    segments.append(start_segment(*pair))
                    row.update(state="init", segment=len(segments) - 1)
                    print(
                        f"Segment {len(segments) - 1}: init pair {pair[1]}-{k}, "
                        f"{len(segments[-1].m.points)} map points"
                    )
                    lost, search = 0, None

        seg = segments[-1] if segments else None
        row["map_size"] = len(seg.m.points) if seg else 0
        row["n_keyframes"] = len(seg.m.keyframes) if seg else 0
        log.append(row)
        note = (
            f"KF +{row['n_new_points']}" if row["is_keyframe"] else res["reason"] or ""
        )
        if not np.isnan(row["ba_ms"]):
            note += f", BA {row['ba_ms']:.0f} ms, {row['ba_outliers']} outlier obs"
        if not np.isnan(reloc_ms):
            note += f", reloc {reloc_ms:.0f} ms (best KF {best[0]}: {best[1]} matches, {best[2]} inliers)"
        print(
            f"{k:4d} {row['state']:6s} s{row['segment']}: {row['n_inliers']:4d}/{row['n_matches']:4d} "
            f"inliers, map {row['map_size']:5d}, rot {row['rot_err_deg']:6.2f} deg, "
            f"pos {row['pos_err_cm']:6.1f} cm  {note}"
        )

    if not segments:
        print(
            f"No initial pair found in frames {start}-{end - 1}; run init_demo.py to see why."
        )
        return
    with open(out / "log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)
    states = [row["state"] for row in log]
    n_ok = sum(row["success"] for row in log)
    print(
        f"\nTracked {n_ok}/{len(log)} frames ({states.count('reloc')} by relocalisation), "
        f"{len(segments)} segment(s)"
    )
    for i, seg in enumerate(segments):
        print(
            f"  segment {i}: frames {seg.start}-{seg.traj[-1][0] if seg.traj else seg.start}, "
            f"{len(seg.traj)} tracked, {len(seg.m.keyframes)} keyframes, {len(seg.m.points)} map points"
        )
        if ba_mode == "local+global" and len(seg.m.keyframes) > 2:
            # Global BA: every keyframe in the window; local_window then fixes the oldest two (the gauge).
            tic = time.perf_counter()
            ba = local_ba(
                seg.m,
                K,
                n_window=len(seg.m.keyframes),
                **{**ba_args, "iters": tuple(bc["global_iters"])},
            )
            print(f"  global BA: {1000 * (time.perf_counter() - tic):.0f} ms, {ba}")

    # Final trajectory: every frame re-attached to its reference keyframe's final pose,
    # x_k = R_rel x_kf + t_rel  ->  R_k = R_rel R_kf,  t_k = R_rel t_kf + t_rel.
    def final_poses(seg):
        kfs = seg.m.keyframes
        return (
            [R_rel @ kfs[i].R for i, R_rel, _ in seg.rel],
            [R_rel @ kfs[i].t + t_rel for i, R_rel, t_rel in seg.rel],
        )

    def stack(per_segment, shape):
        """Concatenate per-segment lists into one array (empty segments give no rows)."""
        rows = [x for items in per_segment for x in items]
        return np.array(rows).reshape(-1, *shape)

    def point_info(seg):
        """Per map point (in seg.m.points order): video frame of the keyframe that created it
        (its oldest observation; gives the point its area in segments.yaml), number of
        observing keyframes, and the largest triangulation angle among them (theory link)."""
        kfs = seg.m.keyframes
        return [
            (
                kfs[min(p.observations)].frame,
                len(p.observations),
                max_triangulation_angle(
                    p.X, np.array([kfs[k].centre for k in p.observations])
                ),
            )
            for p in seg.m.points.values()
        ]

    # Everything evaluation needs, so it does not have to re-run the pipeline.
    finals = [final_poses(seg) for seg in segments]
    info = [row for seg in segments for row in point_info(seg)]
    np.savez(
        out / "map.npz",
        frames=np.array([k for seg in segments for k, _, _ in seg.traj], dtype=int),
        R=stack([[R for _, R, _ in seg.traj] for seg in segments], (3, 3)),
        t=stack([[t for _, _, t in seg.traj] for seg in segments], (3,)),
        final_R=stack([f[0] for f in finals], (3, 3)),
        final_t=stack([f[1] for f in finals], (3,)),
        segment=np.array(
            [i for i, seg in enumerate(segments) for _ in seg.traj], dtype=int
        ),
        kf_frames=np.array([kf.frame for seg in segments for kf in seg.m.keyframes]),
        kf_R=stack([[kf.R for kf in seg.m.keyframes] for seg in segments], (3, 3)),
        kf_t=stack([[kf.t for kf in seg.m.keyframes] for seg in segments], (3,)),
        kf_segment=np.array(
            [i for i, seg in enumerate(segments) for _ in seg.m.keyframes]
        ),
        point_ids=np.array([p for seg in segments for p in seg.m.points], dtype=int),
        X=stack([[p.X for p in seg.m.points.values()] for seg in segments], (3,)).T,
        point_segment=np.array(
            [i for i, seg in enumerate(segments) for _ in seg.m.points]
        ),
        point_first_frame=np.array([r[0] for r in info], dtype=int),
        point_n_obs=np.array([r[1] for r in info], dtype=int),
        point_angle_deg=np.array([r[2] for r in info]),
        scale=np.array([seg.s for seg in segments]),
        seg_start=np.array([seg.start for seg in segments]),
        start=start,
    )

    plot_diagnostics(log, cfg["tracking"]["min_inliers"], out / "diagnostics.png")
    for i, seg in enumerate(segments):
        suffix = f"_seg{i}" if i else ""
        X = np.array([p.X for p in seg.m.points.values()]).reshape(-1, 3).T
        C_kf = np.array([kf.centre for kf in seg.m.keyframes])
        with_gt = [
            (k, R, t) for k, R, t in seg.traj if gt_pose(seg.start, k) is not None
        ]
        if with_gt:
            C_est = np.array([-R.T @ t for _, R, t in with_gt])
            C_gt = np.array(
                [-R.T @ t for R, t in (gt_pose(seg.start, k) for k, _, _ in with_gt)]
            )
            plot_trajectory(C_est, C_gt, C_kf, seg.s, out / f"trajectory{suffix}.png")
        plot_map(X, C_kf, seg.s, out / f"map_3d{suffix}.png")
    print(f"Plots, log and map written to {out}")


if __name__ == "__main__":
    main()
