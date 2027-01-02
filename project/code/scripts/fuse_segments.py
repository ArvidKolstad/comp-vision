"""Fuse the map segments of a run_slam result offline, where they see the same place.

    uv run python scripts/fuse_segments.py --run results/runs/flight_3/ba_local

A tracking loss starts a new map segment with its own world frame and scale (run_slam.py). This
script reads the run's segments.pkl and goes through the segments in time order, keeping a list of
fused maps: each segment j is tried against every fused map so far (slam.merging.find_overlap +
estimate_sim3, settings in config fusion:). If one or more accept, j is joined into the one with
the most agreeing pairs (join_maps), and its per-frame poses follow (sim3_pose for the tracked
poses; poses relative to a keyframe keep R and scale t by s). Otherwise j starts a fused map of
its own. Every fused map that got a join gets one global BA (all keyframes, the oldest two fixed).

Writes into <run>/fused/:
    map_fused.npz  same format as map.npz, one segment id per fused map, so evaluate.py and
                   analyse_run.py (--fused) align it with one Sim(3)
    fusion.yaml    every attempt (segment, target, verified keyframes, pairs, inliers, s, reason),
                   the joins and the BA statistics
    run.yaml       config, git commit, command, runtime
map.npz stays the unfused result: fusing the last segment onto the first closes the loop and
removes the loop gap, so E1-E4 use map.npz.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import yaml
from run_slam import Segment, save_map_npz  # scripts/ is on sys.path when this file is run

from slam.bundle_adjustment import local_ba
from slam.features import load_or_detect
from slam.io import (
    find_calibration,
    load_calibration,
    load_gray,
    load_sequence,
    run_seq,
    write_run_info,
)
from slam.map import load_segment_maps
from slam.merging import estimate_sim3, find_overlap, join_maps, sim3_pose

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from


def join_segment(seg_i, seg_j, res):
    """Join segment j into segment i with estimate_sim3's result res: the maps (join_maps), then
    the per-frame poses. Tracked poses move like keyframe poses (sim3_pose); a pose relative to
    its keyframe, x = R_rel x_kf + t_rel, keeps R_rel and scales t_rel by s (all of j's camera
    coordinates grow by s), and points to the keyframe's new id. Segment i keeps its start
    frame and metres_per_unit: j's units are now i's. Returns join_maps' statistics."""
    s, R, t = res["s"], res["R"], res["t"]
    out = join_maps(seg_i.m, seg_j.m, s, R, t, res["pairs"], res["inliers"])
    seg_i.traj += [(k, *sim3_pose(R_k, t_k, s, R, t)) for k, R_k, t_k in seg_j.traj]
    seg_i.rel += [(int(out["kf_ids"][kf]), R_rel, s * t_rel) for kf, R_rel, t_rel in seg_j.rel]
    return out


def attempt_row(j, target, overlap, res, seconds):
    """One try of segment j against a fused map (its source segments), for fusion.yaml."""
    return {
        "segment": j,
        "target": target,
        "verified_keyframes": len(overlap),
        "pairs": len(res["pairs"]),
        "inliers": int(res["inliers"].sum()),
        "s": None if res["s"] is None else float(res["s"]),
        "accepted": bool(res["success"]),
        "reason": res["reason"],
        "seconds": round(seconds, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Fuse the map segments of a run_slam result.")
    parser.add_argument("--run", required=True, type=Path, help="run_slam.py output folder")
    parser.add_argument("--seq", help="folder under data/ (default: from the run's run.yaml)")
    parser.add_argument("--calib", help="default: data/<seq>/calib.yaml, else the TUM camera")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    fc, bc = cfg["fusion"], cfg["ba"]
    seq = args.seq or run_seq(args.run)
    seq_dir = ROOT / "data" / seq
    out_dir = args.run / "fused"
    out_dir.mkdir(exist_ok=True)
    started = write_run_info(out_dir / "run.yaml", cfg, seq=seq, run=str(args.run), status="running")
    tic_all = time.perf_counter()
    K, _, _ = load_calibration(
        ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml"))
    )
    frames = load_sequence(seq_dir)

    def features(k):  # as in run_slam: the cached features of frame k
        return load_or_detect(seq_dir / "cache", k, load_gray(frames[k][1]), cfg["features"])

    segments = [
        Segment(**seg)
        for seg in load_segment_maps(args.run / "segments.pkl", cfg["features"], features)
    ]
    start = int(np.load(args.run / "map.npz")["start"])
    points_before = sum(len(seg.m.points) for seg in segments)  # joins change the maps in place

    fused, sources, attempts, joins = [], [], [], []
    for j, seg in enumerate(segments):
        best = None  # (index into fused, estimate_sim3 result)
        for g, target in enumerate(fused):
            tic = time.perf_counter()
            overlap = find_overlap(target.m, seg.m, K, fc["kf_step"], cfg["reloc"],
                                   cfg["tracking"], cfg["matching"])
            res = estimate_sim3(target.m, seg.m, overlap, K, thr_px=fc["thr_px"],
                                min_pairs=fc["min_pairs"], min_keyframes=fc["min_keyframes"],
                                seed=fc["seed"])
            # a copy: sources[g] grows when later segments join, the attempt shows the target at the time
            attempts.append(attempt_row(j, list(sources[g]), overlap, res, time.perf_counter() - tic))
            print(attempts[-1])
            if res["success"] and (best is None or res["inliers"].sum() > best[1]["inliers"].sum()):
                best = (g, res)
        if best is None:
            fused.append(seg)
            sources.append([j])
            continue
        g, res = best
        out = join_segment(fused[g], seg, res)
        joins.append({"segment": j, "into": list(sources[g]),
                      **{k: int(out[k]) for k in ("n_merged", "n_added", "n_skipped")}})
        sources[g].append(j)
        print(f"segment {j} joined into {sources[g][:-1]}: {joins[-1]}")

    # One global BA per fused map that got a join: the seam was only fitted by the Sim(3).
    ba = []
    for g, seg in enumerate(fused):
        if len(sources[g]) < 2:
            continue
        tic = time.perf_counter()
        stats = local_ba(seg.m, K, n_window=len(seg.m.keyframes), huber_px=bc["huber_px"],
                         outlier_px=bc["outlier_px"], gross_factor=bc["gross_factor"],
                         iters=tuple(bc["global_iters"]))
        ba.append({"sources": list(sources[g]), "seconds": round(time.perf_counter() - tic, 1),
                   **{k: None if v is None else float(v) for k, v in stats.items()}})
        print(f"global BA of {sources[g]}: {ba[-1]}")

    save_map_npz(fused, start, out_dir / "map_fused.npz")
    summary = {
        "settings": fc,
        "segments_before": len(segments),
        "fused_maps": [list(src) for src in sources],  # copies: no YAML aliases
        "points_before": points_before,
        "points_after": sum(len(s.m.points) for s in fused),
        "attempts": attempts,
        "joins": joins,
        "global_ba": ba,
    }
    (out_dir / "fusion.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    seconds = round(time.perf_counter() - tic_all, 1)
    write_run_info(out_dir / "run.yaml", cfg, started, seq=seq, run=str(args.run), status="done",
                   seconds=seconds)
    print(f"{len(segments)} segments -> {len(fused)} fused maps {sources}; "
          f"map_fused.npz and fusion.yaml written to {out_dir}")


if __name__ == "__main__":
    main()
