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
Older segments are kept but not tracked against again; scripts/fuse_segments.py can join them
afterwards where they see the same place.
With ba.mode local, local bundle adjustment refines the newest keyframes and their points after
every new keyframe; local+global also adjusts all keyframes of each segment once at the end.
map.npz holds two trajectories: frames/R/t as tracked (what a live system knew at that moment),
and final_R/final_t, each frame re-attached to its reference keyframe's final, BA-refined pose
(as ORB-SLAM saves its trajectory). Without BA the two are the same. segment says which map
(world frame) each frame, keyframe and point belongs to.
Per point also: point_first_frame (frame of the keyframe that created it), point_n_obs and
point_angle_deg (largest triangulation angle), for the point-cloud analysis (scripts/analyse_run.py).
Writes results/runs/<seq>/ba_<mode>/ (or --out): run.yaml (config, git commit, command, runtime),
log.csv, diagnostics.png, map.npz, segments.pkl (the full maps, for scripts/fuse_segments.py),
and per segment i trajectory.png / map_3d.png (suffix _seg<i> for i > 0).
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
    write_run_info,
)
from slam.map import Map, map_from_initialisation, save_segment_maps
from slam.mapping import insert_keyframe, need_keyframe
from slam.relocalisation import relocalise
from slam.tracking import empty_result, track_frame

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
    start: int  # reference frame of the init pair; its camera is the world origin
    # Monocular scale is unknown: map units -> metres from the init pair's ground-truth
    # baseline (1 without ground truth; then evaluate against COLMAP instead).
    metres_per_unit: float
    ref_kf: int  # keyframe tracked against: the newest, or the one reloc. found
    # Video frame the keyframe rule counts from (frames_since_kf in need_keyframe): the frame
    # of the last keyframe, or of the last relocalisation (the rule starts over there).
    kf_rule_start: int
    n_ref: int = None  # inliers of the first frame tracked after kf_rule_start
    traj: list = field(default_factory=list)  # (frame, R, t) as tracked (online)
    # (reference keyframe id, R_rel, t_rel) per tracked frame; gives final_R / final_t
    rel: list = field(default_factory=list)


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


def ba_note(ba_mode):
    """How the final keyframe poses relate to the tracked ones, for plot labels."""
    return "as tracked, BA off" if ba_mode == "off" else f"after {ba_mode} BA"


def plot_trajectory(C_est, C_gt, C_kf, s, ba_mode, path):
    """Top view (x, z of camera `start`) of the camera centres in metres (scaled by s, from
    the init pair's ground-truth baseline). The line is the online trajectory (poses as
    tracked); the keyframe markers are the keyframes' final poses, which BA may have moved
    off that line."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(C_gt[:, 0], C_gt[:, 2], "k-", lw=1, label="ground truth")
    ax.plot(s * C_est[:, 0], s * C_est[:, 2], "r-", lw=1, label="estimate, as tracked")
    ax.plot(
        s * C_kf[:, 0],
        s * C_kf[:, 2],
        "g^",
        ms=4,
        label=f"keyframes, final ({ba_note(ba_mode)})",
    )
    ax.plot(*C_gt[0, [0, 2]], "ko", ms=6)
    ax.set(
        xlabel="x [m]",
        ylabel="z [m]",
        aspect="equal",
        title="Camera centres; origin = init's first frame, dot = first tracked frame",
    )
    ax.legend()
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_map(X, C_kf, s, unit, ba_mode, path):
    """Final map points and keyframe centres (after BA, if on), scaled by s, in 3D and from
    above. unit: "m" with a ground-truth scale, else "map units" (s = 1)."""
    X, C_kf = s * X, s * C_kf
    fig = plt.figure(figsize=(14, 6))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.scatter(*X, c=X[2], s=1, cmap="viridis")
    ax3.plot(*C_kf.T, "r^-", ms=3, lw=0.8)
    ax3.set(
        xlabel="x",
        ylabel="y",
        zlabel="z",
        title=f"{X.shape[1]} map points + keyframes, final ({ba_note(ba_mode)})",
    )
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(X[0], X[2], c=X[2], s=1, cmap="viridis")
    ax2.plot(C_kf[:, 0], C_kf[:, 2], "r^-", ms=3, lw=0.8)
    ax2.set(
        xlabel=f"x [{unit}]", ylabel=f"z [{unit}]", title="top view", aspect="equal"
    )
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def new_row(k, res, reloc, reloc_ms, segment):
    """The log row of frame k, with defaults for what later steps fill in (state, keyframe,
    BA, error vs. ground truth). reloc is the relocalisation result, None if it did not run."""
    best = (-1, 0, 0)  # (keyframe, matches, inliers) of the best relocalisation attempt
    if reloc is not None:
        if reloc["candidates"]:
            best = max(reloc["candidates"], key=lambda c: c[2])
        else:
            best = (*reloc["top_ranked"], 0)
    return {
        "frame": k,
        **{key: res[key] for key in LOG_KEYS if key != "frame"},
        "state": "track",
        "segment": segment,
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


def print_row(row, res):
    """One console line per frame."""
    note = f"KF +{row['n_new_points']}" if row["is_keyframe"] else res["reason"] or ""
    if not np.isnan(row["ba_ms"]):
        note += f", BA {row['ba_ms']:.0f} ms, {row['ba_outliers']} outlier obs"
    if not np.isnan(row["reloc_ms"]):
        note += (
            f", reloc {row['reloc_ms']:.0f} ms (best KF {row['reloc_kf']}: "
            f"{row['reloc_matches']} matches, {row['reloc_inliers']} inliers)"
        )
    print(
        f"{row['frame']:4d} {row['state']:6s} s{row['segment']}: "
        f"{row['n_inliers']:4d}/{row['n_matches']:4d} inliers, map {row['map_size']:5d}, "
        f"rot {row['rot_err_deg']:6.2f} deg, pos {row['pos_err_cm']:6.1f} cm  {note}"
    )


class SlamRun:
    """The per-frame loop of the pipeline and its state.

    State: segments (one Map each; the last one is the current map), lost (failed frames in
    a row) and search (an InitSearch while looking for an init pair, else None).

    Per frame, step(k):
      1. locate      track against the local map of the reference keyframe; if that fails,
                     or while searching, relocalise against all keyframes of the current map
      2. on_pose     a pose was found: state 'track' (or 'reloc'), then keyframe decision
                     (+ local BA), trajectory and error vs. ground truth
         on_failure  no pose: state 'lost'; after max_lost lost frames in a row an init
                     search starts; while searching ('search') each frame tries the pair
                     (search reference, k), and an accepted pair starts a new segment ('init')
    The first init is the same search: a run starts with search set and no segment yet, so a
    video that starts at a white wall waits for texture instead of failing.
    """

    def __init__(self, K, cfg, features, gt, ba_mode, start, window):
        """features(k) -> (kp_px, desc) of frame k; gt = (gt_idx, R_wc, p_wc) from
        load_groundtruth_index (all -1 without ground truth); start = first reference frame;
        window = init_search.window."""
        self.K, self.cfg, self.features, self.gt = K, cfg, features, gt
        self.ba_mode, self.window = ba_mode, window
        bc = cfg["ba"]
        self.ba_args = dict(
            huber_px=bc["huber_px"],
            outlier_px=bc["outlier_px"],
            gross_factor=bc["gross_factor"],
            iters=tuple(bc["iters"]),
        )
        self.segments, self.log = [], []
        self.lost = 0
        self.search = InitSearch(start, window, K, cfg, features)

    @property
    def searching(self):
        return self.search is not None

    @property
    def seg(self):
        """The current segment (None before the first init)."""
        return self.segments[-1] if self.segments else None

    def step(self, k):
        """Process frame k and append its row to the log."""
        kp_px, desc = self.features(k)
        res, reloc, reloc_ms = self.locate(kp_px, desc)
        row = new_row(k, res, reloc, reloc_ms, len(self.segments) - 1)
        if res["success"]:
            self.on_pose(k, res, reloc is not None, kp_px, desc, row)
        else:
            self.on_failure(k, row)
        seg = self.seg  # on_failure may have started a new one
        row["map_size"] = len(seg.m.points) if seg else 0
        row["n_keyframes"] = len(seg.m.keyframes) if seg else 0
        self.log.append(row)
        print_row(row, res)

    def locate(self, kp_px, desc):
        """Try to find the pose of a frame in the current map.

        Returns (res, reloc, reloc_ms): res is the result to log and act on, reloc the
        relocalisation result (None if relocalisation did not run) and its time in ms.
        """
        seg = self.seg
        if seg is None:  # before the first init there is no map to locate in
            return empty_result("no map yet"), None, np.nan
        res = None
        if not self.searching:
            res = track_frame(
                seg.m,
                kp_px,
                desc,
                self.K,
                ref_kf=seg.ref_kf,
                **self.cfg["tracking"],
                **self.cfg["matching"],
            )
            if res["success"]:
                return res, None, np.nan
        tic = time.perf_counter()
        reloc = relocalise(
            seg.m,
            kp_px,
            desc,
            self.K,
            **self.cfg["reloc"],
            tracking=self.cfg["tracking"],
            **self.cfg["matching"],
        )
        reloc_ms = 1000 * (time.perf_counter() - tic)
        # Act on the relocalisation if it found the pose, or if there was no tracking attempt
        # (searching); otherwise log the failed tracking attempt, which says more.
        if reloc["success"] or res is None:
            res = reloc
        return res, reloc, reloc_ms

    def on_pose(self, k, res, relocalised, kp_px, desc, row):
        """A pose was found: back to tracking, then keyframe + BA, trajectory, GT error."""
        seg = self.seg
        if relocalised:
            # Back in the map. The found keyframe is the reference; the keyframe rule starts
            # over as after a new keyframe, so the uncertain first frames add no keyframes.
            row["state"] = "reloc"
            seg.ref_kf, seg.n_ref, seg.kf_rule_start = res["ref_kf"], None, k
        self.lost, self.search = 0, None
        self.keyframe_and_ba(seg, k, res, kp_px, desc, row)
        self.record_pose(seg, k, res, row)
        self.gt_error(seg, k, res, row)

    def on_failure(self, k, row):
        """No pose: count the failure. After max_lost failures in a row an init search starts
        from this frame (its first try is the next frame); while searching, try the pair
        (search reference, k) and start a new segment if it is accepted."""
        self.lost += 1
        row["state"] = "lost"
        if not self.searching:
            if self.lost >= self.cfg["run"]["max_lost"]:
                self.search = InitSearch(
                    k, self.window, self.K, self.cfg, self.features
                )
                print(
                    f"Lost: {self.lost} failed frames in a row; "
                    f"searching for a new init pair from frame {k}"
                )
            return
        row["state"] = "search"
        pair, _ = self.search.step(k)
        if pair is not None:
            self.segments.append(self.start_segment(*pair))
            row.update(state="init", segment=len(self.segments) - 1)
            print(
                f"Segment {len(self.segments) - 1}: init pair {pair[1]}-{k}, "
                f"{len(self.seg.m.points)} map points"
            )
            self.lost, self.search = 0, None

    def start_segment(self, init, r, k, kp_a, kp_b, pairs):
        """New map from an accepted init pair (r, k). Monocular scale is unknown: one factor
        from the pair's ground-truth baseline turns map units into metres (1 without ground
        truth). Nothing corrects it afterwards, so scale drift shows up as a growing position
        error, and every segment has its own scale."""
        desc_a, desc_b = self.features(r)[1], self.features(k)[1]
        m = map_from_initialisation(init, r, k, kp_a, desc_a, kp_b, desc_b, pairs)
        gt = self.gt_pose(r, k)
        if gt is None:
            metres_per_unit = 1.0
        else:
            metres_per_unit = np.linalg.norm(gt[1]) / np.linalg.norm(init["t"])
        return Segment(
            m, r, metres_per_unit, ref_kf=len(m.keyframes) - 1, kf_rule_start=k
        )

    def keyframe_and_ba(self, seg, k, res, kp_px, desc, row):
        """Keyframe decision; for a new keyframe also mapping and (if on) local BA."""
        mc = self.cfg["mapping"]
        # The first frame after a keyframe (or relocalisation) only sets the reference.
        if seg.n_ref is None:
            seg.n_ref = res["n_inliers"]
            return
        if not need_keyframe(
            res["n_inliers"],
            seg.n_ref,
            k - seg.kf_rule_start,
            tau=mc["tau"],
            min_frames_between=mc["min_frames_between"],
        ):
            return
        kf_id, stats = insert_keyframe(
            seg.m,
            k,
            res,
            kp_px,
            desc,
            self.K,
            n_keyframes=mc["n_keyframes"],
            thr_px=mc["thr_px"],
            min_point_angle_deg=mc["min_point_angle_deg"],
            **self.cfg["matching"],
        )
        row["is_keyframe"] = True
        row["n_new_points"] = sum(pair["n_new"] for pair in stats)
        seg.kf_rule_start, seg.n_ref, seg.ref_kf = k, None, kf_id
        if self.ba_mode != "off":
            tic = time.perf_counter()
            ba = local_ba(
                seg.m, self.K, n_window=self.cfg["ba"]["n_window"], **self.ba_args
            )
            row.update(
                ba_ms=1000 * (time.perf_counter() - tic),
                ba_outliers=ba.get("n_outliers"),
                ba_points_removed=ba.get("n_points_removed"),
                ba_err_before=ba.get("err_px_before"),
                ba_err_after=ba.get("err_px_after"),
            )

    def record_pose(self, seg, k, res, row):
        """Store the pose twice: as tracked (traj, the online trajectory) and relative to the
        reference keyframe (rel), which re-attaches the frame to that keyframe's final,
        BA-refined pose at the end of the run (final_R / final_t)."""
        seg.traj.append((k, res["R"], res["t"]))
        # The reference keyframe is the frame itself if it just became one; BA may have moved
        # it, so take the keyframe's pose rather than the tracked one.
        kf = seg.m.keyframes[seg.ref_kf]
        R_rel, t_rel = relative_motion(
            kf.R[None], kf.t[None], res["R"][None], res["t"][None]
        )
        if row["is_keyframe"]:
            R_rel, t_rel = np.eye(3)[None], np.zeros((1, 3))
        seg.rel.append((kf.id, R_rel[0], t_rel[0]))

    def gt_error(self, seg, k, res, row):
        """Rotation and position error vs. ground truth, for the live diagnostics (TUM only;
        without ground truth the columns stay NaN). The real evaluation is evaluate.py."""
        gt = self.gt_pose(seg.start, k)
        if gt is None:
            return
        # Both poses relative to camera seg.start, the segment's world frame; C = -R^T t.
        R_gt, t_gt = gt
        C = -res["R"].T @ res["t"]
        row["rot_err_deg"] = rotation_error_deg(res["R"], R_gt)
        err_m = np.linalg.norm(seg.metres_per_unit * C + R_gt.T @ t_gt)
        row["pos_err_cm"] = err_m * 100

    def gt_pose(self, r, k):
        """Ground-truth pose of frame k relative to camera r (a segment's world frame), or
        None without ground truth for either frame."""
        gt_idx, R_wc, p_wc = self.gt
        if gt_idx[r] < 0 or gt_idx[k] < 0:
            return None
        return relative_pose(
            R_wc[gt_idx[r]], p_wc[gt_idx[r]], R_wc[gt_idx[k]], p_wc[gt_idx[k]]
        )

    def finish(self):
        """End of the run: a summary per segment and, with ba.mode local+global, one global
        BA per segment (every keyframe in the window; local_window then fixes the oldest
        two, which removes the gauge freedom)."""
        states = [row["state"] for row in self.log]
        n_ok = sum(row["success"] for row in self.log)
        print(
            f"\nTracked {n_ok}/{len(self.log)} frames "
            f"({states.count('reloc')} by relocalisation), {len(self.segments)} segment(s)"
        )
        for i, seg in enumerate(self.segments):
            last = seg.traj[-1][0] if seg.traj else seg.start
            print(
                f"  segment {i}: frames {seg.start}-{last}, {len(seg.traj)} tracked, "
                f"{len(seg.m.keyframes)} keyframes, {len(seg.m.points)} map points"
            )
            if self.ba_mode == "local+global" and len(seg.m.keyframes) > 2:
                tic = time.perf_counter()
                iters = tuple(self.cfg["ba"]["global_iters"])
                ba = local_ba(
                    seg.m,
                    self.K,
                    n_window=len(seg.m.keyframes),
                    **{**self.ba_args, "iters": iters},
                )
                print(f"  global BA: {1000 * (time.perf_counter() - tic):.0f} ms, {ba}")


# Output: log.csv, map.npz (everything evaluation needs, so it never re-runs the
# pipeline) and the plots.


def write_log(log, path):
    """The per-frame log rows as CSV, one column per key."""
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


def final_poses(seg):
    """Final trajectory of a segment: every frame re-attached to its reference keyframe's
    final (BA-refined) pose, x_k = R_rel x_kf + t_rel  ->  R_k = R_rel R_kf,
    t_k = R_rel t_kf + t_rel. Equal to the tracked poses when BA is off."""
    kfs = seg.m.keyframes
    return (
        [R_rel @ kfs[i].R for i, R_rel, _ in seg.rel],
        [R_rel @ kfs[i].t + t_rel for i, R_rel, t_rel in seg.rel],
    )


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
                p.X, np.array([kfs[kf_id].centre for kf_id in p.observations])
            ),
        )
        for p in seg.m.points.values()
    ]


def stack(per_segment, shape):
    """Concatenate per-segment lists into one array (empty segments give no rows)."""
    rows = [x for items in per_segment for x in items]
    return np.array(rows).reshape(-1, *shape)


def save_map_npz(segments, start, path):
    """All segments in one map.npz. Arrays per tracked frame (frames, R, t, final_R,
    final_t, segment), per keyframe (kf_*), per point (point_ids, X, point_segment and the
    point_* info for analyse_run) and per segment (scale = metres per unit, seg_start)."""
    finals = [final_poses(seg) for seg in segments]
    info = [row for seg in segments for row in point_info(seg)]
    np.savez(
        path,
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
        scale=np.array([seg.metres_per_unit for seg in segments]),
        seg_start=np.array([seg.start for seg in segments]),
        start=start,
    )


def save_plots(run, min_inliers, out):
    """diagnostics.png for the whole run; per segment i a map_3d.png and, with ground
    truth, a trajectory.png (suffix _seg<i> for i > 0)."""
    plot_diagnostics(run.log, min_inliers, out / "diagnostics.png")
    for i, seg in enumerate(run.segments):
        suffix = f"_seg{i}" if i else ""
        X = np.array([p.X for p in seg.m.points.values()]).reshape(-1, 3).T
        C_kf = np.array([kf.centre for kf in seg.m.keyframes])
        s = seg.metres_per_unit
        gt = [(k, R, t, run.gt_pose(seg.start, k)) for k, R, t in seg.traj]
        with_gt = [(R, t, g) for _, R, t, g in gt if g is not None]
        if with_gt:
            C_est = np.array([-R.T @ t for R, t, _ in with_gt])
            C_gt = np.array([-R_g.T @ t_g for _, _, (R_g, t_g) in with_gt])
            path = out / f"trajectory{suffix}.png"
            plot_trajectory(C_est, C_gt, C_kf, s, run.ba_mode, path)
        # Without ground truth s = 1: the map keeps its own (arbitrary) unit.
        unit = "m" if with_gt else "map units"
        plot_map(X, C_kf, s, unit, run.ba_mode, out / f"map_3d{suffix}.png")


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
        "--out", type=Path, help="output folder (default: results/runs/<seq>/ba_<mode>)"
    )
    args = parser.parse_args()

    seq_dir = ROOT / "data" / args.seq
    cache = seq_dir / "cache"
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    K, _, _ = load_calibration(
        ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml"))
    )
    frames = load_sequence(seq_dir)
    # Ground truth (TUM only): gt_idx is -1 for every frame without it.
    gt_idx, R_wc, p_wc = load_groundtruth_index(seq_dir, frames)
    # Default start: the first frame with ground truth (frame 0 without ground truth).
    start = args.start if args.start is not None else int(np.argmax(gt_idx >= 0))
    ba_mode = args.ba or cfg["ba"]["mode"]
    # One folder per variant, so runs with another BA mode do not overwrite each other.
    out = args.out or ROOT / "results" / "runs" / args.seq / f"ba_{ba_mode}"
    out.mkdir(parents=True, exist_ok=True)

    def features(k):
        return load_or_detect(cache, k, load_gray(frames[k][1]), cfg["features"])

    end = (
        len(frames)
        if args.max_frames_run is None
        else min(len(frames), start + 1 + args.max_frames_run)
    )
    window = args.max_frames or cfg["init_search"]["window"]
    # Record the settings actually used (overrides applied) before the run, in case it crashes.
    cfg["ba"]["mode"], cfg["init_search"]["window"] = ba_mode, window
    run_info = dict(seq=args.seq, start=start, end=end)
    started = write_run_info(out / "run.yaml", cfg, **run_info, status="running")
    tic = time.perf_counter()
    run = SlamRun(K, cfg, features, (gt_idx, R_wc, p_wc), ba_mode, start, window)
    for k in range(start + 1, end):
        run.step(k)
    if not run.segments:
        write_run_info(out / "run.yaml", cfg, started, **run_info, status="no init pair")
        print(f"No initial pair found in frames {start}-{end - 1}; see init_demo.py.")
        return
    write_log(run.log, out / "log.csv")
    run.finish()
    save_map_npz(run.segments, start, out / "map.npz")
    # The full maps, for fusing the segments afterwards (scripts/fuse_segments.py).
    save_segment_maps(out / "segments.pkl", [vars(seg) for seg in run.segments], cfg["features"])
    save_plots(run, cfg["tracking"]["min_inliers"], out)
    seconds = round(time.perf_counter() - tic, 1)
    write_run_info(out / "run.yaml", cfg, started, **run_info, status="done", seconds=seconds)
    print(f"Plots, log and map written to {out}")


if __name__ == "__main__":
    main()
