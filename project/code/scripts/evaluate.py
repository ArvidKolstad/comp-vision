"""Compare a trajectory with a reference: ATE, RPE, scale ratio, total drift and loop gap.

    uv run python scripts/evaluate.py --est results/E3/ba_off/map.npz \\
        --ref results/colmap/tum_fr3_structure_texture_far/trajectory.npz --out results/E3/ba_off/vs_colmap

--est and --ref take any .npz with frames, R, t (world-to-camera), i.e. our map.npz or COLMAP's
trajectory.npz. 'tum:<seq>' loads the TUM ground truth instead; that is a development check only,
the real video has no ground truth. Errors are in the reference's units; --units-scale converts
them (e.g. metres per COLMAP unit from a tape measure, or on TUM the scale of COLMAP vs ground truth).
Writes metrics.csv, per_frame.csv, per_window.csv, trajectory.png and errors.png to --out.
ref_frames_missing_in_est counts reference frames we do not have (tracking losses); it only means
that when --est has every frame, like our SLAM output, not for a subsampled one like COLMAP's.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml

from slam.evaluation import anchored_drift, ate, camera_centres, loop_gap, match_frames, rpe
from slam.io import load_tum_trajectory

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from
REF_COLOUR, EST_COLOUR, SECOND_COLOUR = "#3d3d3a", "#2a78d6", "#eb6834"


def load_trajectory(spec, final=False):
    """(frames, R, t) from an .npz path, or from the TUM ground truth for 'tum:<seq>'.
    final=True takes our map.npz's final_R / final_t (frames re-attached to BA-refined keyframes)."""
    if spec.startswith("tum:"):
        return load_tum_trajectory(ROOT / "data" / spec[4:])
    d = np.load(spec)
    return (d["frames"], d["final_R"], d["final_t"]) if final else (d["frames"], d["R"], d["t"])


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_trajectory(C_ref, C_aligned, units, title, path):
    """Both paths seen from above. The reference's 'up' axis is arbitrary (COLMAP picks its own),
    so look along the direction in which the reference path varies least (its third principal axis)."""
    mean = C_ref.mean(axis=1, keepdims=True)
    U = np.linalg.svd(C_ref - mean)[0][:, :2]
    ref, est = U.T @ (C_ref - mean), U.T @ (C_aligned - mean)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(*ref, color=REF_COLOUR, lw=1.5, label="reference")
    ax.plot(*est, color=EST_COLOUR, lw=1.5, label="estimate (Sim(3)-aligned)")
    ax.plot(*ref[:, 0], "o", color=REF_COLOUR, ms=8, label="start")
    ax.set(xlabel=f"[{units}]", ylabel=f"[{units}]", title=title, aspect="equal")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")   # equal aspect leaves empty bands otherwise
    plt.close(fig)


def plot_errors(frames, ate_err, drift, w, u, units, title, path):
    """Errors over the frame index: position errors, RPE translation, RPE rotation, scale ratio."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(frames, u * ate_err, color=EST_COLOUR, lw=1.5, label="ATE error (best Sim(3) fit)")
    axes[0].plot(frames, u * drift, color=SECOND_COLOUR, lw=1.5, label="total drift (pinned at start)")
    axes[0].set(ylabel=f"position error [{units}]")
    axes[0].legend()
    axes[1].plot(w["frame"], u * w["trans_err"], color=EST_COLOUR, lw=1.5)
    axes[1].set(ylabel=f"RPE translation [{units}]")
    axes[2].plot(w["frame"], w["rot_err_deg"], color=EST_COLOUR, lw=1.5)
    axes[2].set(ylabel="RPE rotation [deg]")
    axes[3].axhline(1.0, color=REF_COLOUR, lw=1, ls="--")
    axes[3].plot(w["frame"], w["scale_ratio"], color=EST_COLOUR, lw=1.5)
    axes[3].set(ylabel="scale ratio (1 = no drift)", xlabel="frame (RPE: start of the window)")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Trajectory vs reference: ATE, RPE, drift.")
    parser.add_argument("--est", required=True, help=".npz with frames, R, t, or tum:<seq>")
    parser.add_argument("--ref", required=True, help=".npz with frames, R, t, or tum:<seq>")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", help="label for metrics.csv and the plots (default: est vs ref)")
    parser.add_argument("--units-scale", type=float, help="multiply reference units by this (to metres)")
    parser.add_argument("--final", action="store_true",
                        help="evaluate --est's final trajectory (after BA) instead of the one as tracked")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]
    name = args.name or f"{args.est} vs {args.ref}"
    in_metres = args.units_scale is not None or args.ref.startswith("tum:")
    u = args.units_scale or 1.0
    units = "m" if in_metres else "ref units"
    args.out.mkdir(parents=True, exist_ok=True)

    f_est, R_est, t_est = load_trajectory(args.est, args.final)
    f_ref, R_ref, t_ref = load_trajectory(args.ref)
    ie, ir = match_frames(f_est, f_ref)
    if len(ie) < 3:
        raise SystemExit(f"only {len(ie)} common frames; check that both use the same frame ids")
    frames = f_est[ie]
    Re, te, Rr, tr = R_est[ie], t_est[ie], R_ref[ir], t_ref[ir]
    C_est, C_ref = camera_centres(Re, te), camera_centres(Rr, tr)

    a = ate(C_est, C_ref)
    delta = round(cfg["fps"] * cfg["rpe_window_s"])
    w = rpe(frames, Re, te, Rr, tr, delta, a["s"])
    drift, _ = anchored_drift(frames, Re, te, Rr, tr, round(cfg["fps"] * cfg["drift_scale_window_s"]))
    ratio = w["scale_ratio"][np.isfinite(w["scale_ratio"])]   # inf if the reference stood still
    # Reference frames inside our time span that we do not have: lost (or skipped) by us.
    in_span = (f_ref >= f_est.min()) & (f_ref <= f_est.max())

    metrics = {
        "name": name, "units": units,
        "n_est": len(f_est), "n_ref": len(f_ref), "n_common": len(ie),
        "ref_frames_missing_in_est": int(np.sum(in_span & ~np.isin(f_ref, f_est))),
        "sim3_scale": a["s"],
        "ate_rmse": u * a["rmse"], "ate_median": u * a["median"], "ate_max": u * a["max"],
        "rpe_window_frames": delta, "n_windows": len(w["frame"]),
        "rpe_trans_rmse": u * w["trans_rmse"], "rpe_rot_rmse_deg": w["rot_rmse"],
        "scale_ratio_median": np.median(ratio), "scale_ratio_min": ratio.min(),
        "scale_ratio_max": ratio.max(),
        "drift_end": u * drift[-1], "drift_max": u * drift.max(),
        "loop_gap_est": u * a["s"] * loop_gap(C_est), "loop_gap_ref": u * loop_gap(C_ref),
        "ref_path_length": u * np.linalg.norm(np.diff(C_ref, axis=1), axis=0).sum(),
    }
    write_csv(args.out / "metrics.csv", [metrics])
    write_csv(args.out / "per_frame.csv",
              [{"frame": k, "ate_err": u * e, "drift": u * d} for k, e, d in zip(frames, a["errors"], drift)])
    write_csv(args.out / "per_window.csv",
              [{"frame": k, "rpe_trans": u * tr_, "rpe_rot_deg": ro, "scale_ratio": sr}
               for k, tr_, ro, sr in zip(w["frame"], w["trans_err"], w["rot_err_deg"], w["scale_ratio"])])
    plot_trajectory(C_ref, a["C_aligned"], units, name, args.out / "trajectory.png")
    plot_errors(frames, a["errors"], drift, w, u, units, name, args.out / "errors.png")

    print(f"{name}  [{units}]")
    for key, value in metrics.items():
        if key not in ("name", "units"):
            print(f"  {key:28s} {value:.4f}" if isinstance(value, float) else f"  {key:28s} {value}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
