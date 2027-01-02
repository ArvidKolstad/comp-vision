"""Compare a trajectory with a reference: ATE, RPE, scale ratio, total drift and loop gap.

    uv run python scripts/evaluate.py --run results/runs/flight_3/ba_local [--fused] [--final]

With --run, the rest follows from the run folder: --est is its map.npz (fused/map_fused.npz with
--fused), --ref is <config evaluation.reference>/<seq>/trajectory.npz and --out is
<run>/[fused/]eval[_final]. Without --run, give them yourself:

    uv run python scripts/evaluate.py --est <map.npz> --ref <trajectory.npz or tum:<seq>> --out <folder>

--est and --ref take any .npz with frames, R, t (world-to-camera), i.e. our map.npz or COLMAP's
trajectory.npz. 'tum:<seq>' loads the TUM ground truth instead; that is a development check only,
the real video has no ground truth. Errors are in the reference's units; --units-scale converts
them (e.g. metres per COLMAP unit from a tape measure, or on TUM the scale of COLMAP vs ground truth).
Writes metrics.csv, per_frame.csv, per_window.csv, trajectory.png, errors.png and run.yaml to --out.
ref_frames_missing_in_est counts reference frames we do not have (tracking losses); it only means
that when --est has every frame, like our SLAM output, not for a subsampled one like COLMAP's.

Segments: after a tracking loss our map.npz holds several segments, each with its own world frame
and scale, so each gets its own Sim(3) alignment (one alignment over all would be meaningless).
Segments shorter than evaluation.min_segment_s are listed but not aligned: their scale and drift
are not well defined. The 'all' row pools the errors of the aligned segments (drift and loop gap
only exist for a single segment). With one segment, metrics.csv has the single row as before.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from slam.evaluation import (
    anchored_drift,
    ate,
    camera_centres,
    loop_gap,
    match_frames,
    rpe,
    split_at_gaps,
    top_view_basis,
)
from slam.io import load_tum_trajectory, run_result_dir, run_seq, write_run_info

ROOT = (
    Path(__file__).resolve().parents[1]
)  # the code/ folder, wherever the script is run from
REF_COLOUR, EST_COLOUR, SECOND_COLOUR = "#3d3d3a", "#2a78d6", "#eb6834"
# Segments in the top view: eight validated categorical hues in fixed order (blue, orange, aqua,
# yellow, magenta, green, violet, red). A 9th+ segment repeats the hues dashed instead of getting
# a made-up colour, and every segment is also numbered on the plot, so colour is never the only cue.
SEGMENT_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
REF_LINE = "#b4b2ab"  # the reference path: light grey underneath, so our segments stand out


def load_trajectory(spec, final=False):
    """(frames, R, t) from an .npz path, or from the TUM ground truth for 'tum:<seq>'.
    final=True takes our map.npz's final_R / final_t (frames re-attached to BA-refined keyframes)."""
    if spec.startswith("tum:"):
        return load_tum_trajectory(ROOT / "data" / spec[4:])
    d = np.load(spec)
    return (
        (d["frames"], d["final_R"], d["final_t"])
        if final
        else (d["frames"], d["R"], d["t"])
    )


def load_segments(spec, n):
    """Segment id per trajectory frame: map.npz's segment array, else all 0 (one segment)."""
    if not spec.startswith("tum:"):
        d = np.load(spec)
        if "segment" in d.files:
            return d["segment"]
    return np.zeros(n, dtype=int)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_pieces(ax, frames, y, max_gap, label=None, **style):
    """y over the frame index, one line per continuous stretch (split_at_gaps): a gap in a map
    (e.g. two segments far apart in time joined by fusion) stays empty instead of being
    bridged by a straight line."""
    for k, idx in enumerate(split_at_gaps(frames, max_gap)):
        ax.plot(frames[idx], y[idx], label=label if k == 0 else None, **style)


def plot_trajectory(C_ref, R_ref, aligned, max_gap, units, title, path):
    """Both paths seen from above, each estimate segment aligned on its own. The reference's 'up'
    axis is arbitrary (COLMAP picks its own), so the view comes from the reference path and its
    cameras (slam.evaluation.top_view_basis). R_ref: rotations of the frames in C_ref.
    aligned: list of (segment id, frames, (3, N) centres); gaps in time are not bridged."""
    mean = C_ref.mean(axis=1, keepdims=True)
    U = top_view_basis(C_ref, R_ref)
    ref = U.T @ (C_ref - mean)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(*ref, color=REF_LINE, lw=3, solid_capstyle="round", label="reference (COLMAP)")
    ax.plot(*ref[:, 0], "o", color=REF_COLOUR, ms=8, label="start", zorder=4)
    for i, (seg, frames, C_aligned) in enumerate(aligned):
        colour = SEGMENT_COLOURS[i % len(SEGMENT_COLOURS)]
        style = "-" if i < len(SEGMENT_COLOURS) else "--"
        label = "ours (Sim(3)-aligned)" if len(aligned) == 1 else f"segment {seg}"
        P = U.T @ (C_aligned - mean)
        for k, idx in enumerate(split_at_gaps(frames, max_gap)):
            ax.plot(*P[:, idx], color=colour, ls=style, lw=1.5, label=label if k == 0 else None)
        if len(aligned) > 1:  # the segment number at its middle frame (starts crowd at losses)
            ax.annotate(str(seg), P[:, P.shape[1] // 2], xytext=(4, 4), textcoords="offset points", fontsize=8,
                        color=REF_COLOUR, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=colour, lw=0.8))
    if len(aligned) > 1:
        title += f"\n{len(aligned)} segments, each aligned with its own Sim(3)"
    ax.set(xlabel=f"[{units}]", ylabel=f"[{units}]", title=title, aspect="equal")
    ax.grid(alpha=0.3)
    # Outside the plot, below: with many segments a legend inside covers the paths.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(5, len(aligned) + 2),
              frameon=False, handlelength=2.2)
    fig.savefig(
        path, dpi=150, bbox_inches="tight"
    )  # equal aspect leaves empty bands otherwise
    plt.close(fig)


def plot_errors(results, u, max_gap, units, title, path):
    """Errors over the frame index: position errors, RPE translation, RPE rotation, scale ratio.
    results: one dict per aligned segment (frames, a, drift, w); each segment is its own line
    (broken where it has a gap in time), and a dotted line marks where a new segment starts."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[3].axhline(1.0, color=REF_COLOUR, lw=1, ls="--")
    for i, r in enumerate(results):
        first = i == 0
        frames, w = r["frames"], r["w"]
        plot_pieces(axes[0], frames, u * r["a"]["errors"], max_gap, color=EST_COLOUR, lw=1.5,
                    label="ATE error (best Sim(3) fit)" if first else None)
        plot_pieces(axes[0], frames, u * r["drift"], max_gap, color=SECOND_COLOUR, lw=1.5,
                    label="total drift (pinned at start)" if first else None)
        plot_pieces(axes[1], w["frame"], u * w["trans_err"], max_gap, color=EST_COLOUR, lw=1.5)
        plot_pieces(axes[2], w["frame"], w["rot_err_deg"], max_gap, color=EST_COLOUR, lw=1.5)
        plot_pieces(axes[3], w["frame"], w["scale_ratio"], max_gap, color=EST_COLOUR, lw=1.5)
        if not first:
            for ax in axes:
                ax.axvline(frames[0], color=REF_COLOUR, lw=1, ls=":")
    axes[0].set(ylabel=f"position error [{units}]")
    axes[0].legend()
    axes[1].set(ylabel=f"RPE translation [{units}]")
    axes[2].set(ylabel="RPE rotation [deg]")
    axes[3].set(
        ylabel="scale ratio (1 = no drift)", xlabel="frame (RPE: start of the window)"
    )
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Trajectory vs reference: ATE, RPE, drift."
    )
    parser.add_argument("--run", type=Path, help="run_slam.py output folder (fills in the rest)")
    parser.add_argument(
        "--fused", action="store_true", help="with --run: the fused map (fused/map_fused.npz)"
    )
    parser.add_argument("--est", help=".npz with frames, R, t, or tum:<seq>")
    parser.add_argument("--ref", help=".npz with frames, R, t, or tum:<seq>")
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--name", help="label for metrics.csv and the plots (default: est vs ref)"
    )
    parser.add_argument(
        "--units-scale", type=float, help="multiply reference units by this (to metres)"
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="evaluate --est's final trajectory (after BA) instead of the one as tracked",
    )
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]
    if args.run:
        seq = run_seq(args.run)
        fused = args.run / "fused" / "map_fused.npz"
        args.est = args.est or str(fused if args.fused else args.run / "map.npz")
        args.ref = args.ref or str(ROOT / cfg["reference"] / seq / "trajectory.npz")
        args.out = args.out or run_result_dir(args.run, args.fused, args.final, "eval")
        args.name = args.name or " ".join(
            [seq, args.run.name] + ["fused"] * args.fused + ["final"] * args.final
        )
    if not (args.est and args.ref and args.out):
        raise SystemExit("give --run, or all of --est, --ref and --out")
    name = args.name or f"{args.est} vs {args.ref}"
    in_metres = args.units_scale is not None or args.ref.startswith("tum:")
    u = args.units_scale or 1.0
    units = "m" if in_metres else "ref units"
    args.out.mkdir(parents=True, exist_ok=True)

    f_est, R_est, t_est = load_trajectory(args.est, args.final)
    seg_est = load_segments(args.est, len(f_est))
    f_ref, R_ref, t_ref = load_trajectory(args.ref)
    ie, ir = match_frames(f_est, f_ref)
    if len(ie) < 3:
        raise SystemExit(
            f"only {len(ie)} common frames; check that both use the same frame ids"
        )
    # Reference frames inside our time span that we do not have: lost (or skipped) by us.
    in_span = (f_ref >= f_est.min()) & (f_ref <= f_est.max())
    common = {
        "units": units,
        "n_est": len(f_est),
        "n_ref": len(f_ref),
        "ref_frames_missing_in_est": int(np.sum(in_span & ~np.isin(f_ref, f_est))),
    }

    delta = round(cfg["fps"] * cfg["rpe_window_s"])
    min_frames = cfg["fps"] * cfg["min_segment_s"]
    rows, results, skipped = [], [], []
    for seg in np.unique(seg_est[ie]):
        sel = seg_est[ie] == seg
        frames = f_est[ie][sel]
        if frames[-1] - frames[0] < min_frames or sel.sum() < 3:
            skipped.append(f"segment {seg}: frames {frames[0]}-{frames[-1]}")
            continue
        Re, te, Rr, tr = R_est[ie][sel], t_est[ie][sel], R_ref[ir][sel], t_ref[ir][sel]
        C_est, C_ref = camera_centres(Re, te), camera_centres(Rr, tr)
        a = ate(C_est, C_ref)
        w = rpe(frames, Re, te, Rr, tr, delta, a["s"])
        drift, _ = anchored_drift(
            frames, Re, te, Rr, tr, round(cfg["fps"] * cfg["drift_scale_window_s"])
        )
        ratio = w["scale_ratio"][
            np.isfinite(w["scale_ratio"])
        ]  # inf if the reference stood still
        results.append(
            {"segment": int(seg), "frames": frames, "a": a, "w": w, "drift": drift}
        )
        rows.append(
            {
                "name": name,
                "segment": int(seg),
                "first_frame": frames[0],
                "last_frame": frames[-1],
                **common,
                "n_common": int(sel.sum()),
                "sim3_scale": a["s"],
                "ate_rmse": u * a["rmse"],
                "ate_median": u * a["median"],
                "ate_max": u * a["max"],
                "rpe_window_frames": delta,
                "n_windows": len(w["frame"]),
                "rpe_trans_rmse": u * w["trans_rmse"],
                "rpe_rot_rmse_deg": w["rot_rmse"],
                "scale_ratio_median": np.median(ratio),
                "scale_ratio_min": ratio.min(),
                "scale_ratio_max": ratio.max(),
                "drift_end": u * drift[-1],
                "drift_max": u * drift.max(),
                "loop_gap_est": u * a["s"] * loop_gap(C_est),
                "loop_gap_ref": u * loop_gap(C_ref),
                "ref_path_length": u
                * np.linalg.norm(np.diff(C_ref, axis=1), axis=0).sum(),
            }
        )
    if not results:
        raise SystemExit(
            f"no segment of at least {cfg['min_segment_s']} s to align: {skipped}"
        )

    n_segments = len(np.unique(seg_est))
    if n_segments == 1:
        summary = {**rows[0], "segment": "all"}
    else:
        # Pooled over the aligned segments; each error is measured after its own segment's Sim(3).
        e = np.concatenate([r["a"]["errors"] for r in results])
        rpe_t = np.concatenate([r["w"]["trans_err"] for r in results])
        rpe_r = np.concatenate([r["w"]["rot_err_deg"] for r in results])
        ratio = np.concatenate([r["w"]["scale_ratio"] for r in results])
        ratio = ratio[np.isfinite(ratio)]
        C_ref_all = camera_centres(R_ref[ir], t_ref[ir])
        summary = {
            "name": name,
            "segment": "all",
            "first_frame": f_est[ie][0],
            "last_frame": f_est[ie][-1],
            **common,
            "n_common": len(e),
            "sim3_scale": np.nan,
            "ate_rmse": u * np.sqrt(np.mean(e**2)),
            "ate_median": u * np.median(e),
            "ate_max": u * e.max(),
            "rpe_window_frames": delta,
            "n_windows": len(rpe_t),
            "rpe_trans_rmse": u * np.sqrt(np.mean(rpe_t**2)),
            "rpe_rot_rmse_deg": np.sqrt(np.mean(rpe_r**2)),
            "scale_ratio_median": np.median(ratio),
            "scale_ratio_min": ratio.min(),
            "scale_ratio_max": ratio.max(),
            "drift_end": np.nan,
            "drift_max": np.nan,
            "loop_gap_est": np.nan,
            "loop_gap_ref": u * loop_gap(C_ref_all),
            "ref_path_length": u
            * np.linalg.norm(np.diff(C_ref_all, axis=1), axis=0).sum(),
        }
    summary.update(n_segments=n_segments, n_aligned=len(results))
    for row in rows:
        row.update(n_segments=n_segments, n_aligned=len(results))
    metrics = summary
    write_csv(args.out / "metrics.csv", [summary] + (rows if n_segments > 1 else []))
    write_csv(
        args.out / "per_frame.csv",
        [
            {"frame": k, "segment": r["segment"], "ate_err": u * e, "drift": u * d}
            for r in results
            for k, e, d in zip(r["frames"], r["a"]["errors"], r["drift"])
        ],
    )
    write_csv(
        args.out / "per_window.csv",
        [
            {
                "frame": k,
                "segment": r["segment"],
                "rpe_trans": u * tr_,
                "rpe_rot_deg": ro,
                "scale_ratio": sr,
            }
            for r in results
            for k, tr_, ro, sr in zip(
                r["w"]["frame"],
                r["w"]["trans_err"],
                r["w"]["rot_err_deg"],
                r["w"]["scale_ratio"],
            )
        ],
    )
    plot_trajectory(
        camera_centres(R_ref[ir], t_ref[ir]),
        R_ref[ir],
        [(r["segment"], r["frames"], r["a"]["C_aligned"]) for r in results],
        cfg["fps"],  # a gap of more than 1 s is not bridged
        units,
        name,
        args.out / "trajectory.png",
    )
    plot_errors(results, u, cfg["fps"], units, name, args.out / "errors.png")

    print(f"{name}  [{units}]")
    for key, value in metrics.items():
        if key not in ("name", "units"):
            print(
                f"  {key:28s} {value:.4f}"
                if isinstance(value, float)
                else f"  {key:28s} {value}"
            )
    if n_segments > 1:
        for row in rows:
            print(
                f"  segment {row['segment']} (frames {row['first_frame']}-{row['last_frame']}): "
                f"ATE {row['ate_rmse']:.4f}, scale {row['sim3_scale']:.3f}, drift end {row['drift_end']:.4f}"
            )
    for line in skipped:
        print(f"  not aligned (shorter than {cfg['min_segment_s']} s): {line}")
    write_run_info(args.out / "run.yaml", cfg, est=args.est, ref=args.ref, final=args.final)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
