"""Failure analysis of one SLAM run against the COLMAP reference (M4): where does the model fail?

    uv run python scripts/analyse_run.py --run results/runs/flight_3/ba_local [--fused] [--final]

Inputs: the run folder of run_slam.py (map.npz, or fused/map_fused.npz with --fused; log.csv),
the COLMAP folder of run_colmap_reference.py (trajectory.npz, points.npz or sparse/<model>;
default <config evaluation.reference>/<seq>), and data/<seq>/ for segments.yaml (area labels)
and calib.yaml (focal length); seq from the run's run.yaml unless --seq is given.
Every segment of the run is aligned to the reference with the Sim(3) of its trajectory (as
evaluate.py does); its map points are moved with the same transform. Segments shorter than
evaluation.min_segment_s are left out. Then:
    cloud accuracy / completeness   (evaluation.cloud_accuracy, tau = cloud_tau_rel * scene depth)
    per-area table                  (areas from segments.yaml; points by the frame that created them)
    theory link                     (measured relative depth error vs. triangulation angle)
Writes to --out (default <run>/[fused/]analysis[_final]): run.yaml, metrics.yaml, per_area.csv, per_frame.csv,
areas.png (diagnostics over the frame index, areas shaded), trajectory.png, cloud.png,
cloud_bands.png (binned error maps from above, one per height band), theory.png, area_table.png,
and cloud_error.ply / reference.ply for Open3D or
MeshLab:
    uv run python -c "import open3d as o3d; o3d.visualization.draw_geometries(
        [o3d.io.read_point_cloud('<out>/cloud_error.ply'), o3d.io.read_point_cloud('<out>/reference.ply')])"
"""

import argparse
import csv
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import ListedColormap, Normalize
from scipy.spatial import cKDTree

from slam.evaluation import (
    apply_sim3,
    area_labels,
    ate,
    binned_median,
    by_area,
    camera_centres,
    cell_stats,
    cloud_accuracy,
    loss_events,
    match_frames,
    median_scene_depth,
    predicted_depth_error,
    top_view_basis,
)
from slam.io import (
    find_calibration,
    load_calibration,
    load_colmap_points,
    load_segments,
    load_sequence,
    run_result_dir,
    run_seq,
    write_run_info,
)

ROOT = Path(__file__).resolve().parents[1]
REF_GREY, MUTED = "#3d3d3a", "#b4b2ab"
AREA_COLOURS = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
]  # fixed order, validated
OTHER_COLOUR = "#d3d1cb"
# Single-hue sequential ramp (light = small error, dark = large), the blue steps 100..700.
ERROR_CMAP = ListedColormap(
    ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)


def load_reference(ref_dir):
    """Reference trajectory and 3D points from a run_colmap_reference.py folder. Runs made before
    points.npz existed: read the points from the reference model in sparse/."""
    ref_dir = Path(ref_dir)
    traj = np.load(ref_dir / "trajectory.npz")
    if (ref_dir / "points.npz").exists():
        X = np.load(ref_dir / "points.npz")["X"]
    else:
        best = yaml.safe_load((ref_dir / "summary.yaml").read_text())["reference_model"]
        X = load_colmap_points(ref_dir / "sparse" / str(best))[0]
    return traj["frames"], traj["R"], traj["t"], X


def read_log(path):
    """log.csv of run_slam.py as a dict of arrays (text columns stay text)."""
    rows = list(csv.DictReader(open(path)))
    col = {}
    for key in rows[0]:
        values = [r[key] for r in rows]
        try:
            col[key] = np.array(
                [float(v) if v not in ("", "nan") else np.nan for v in values]
            )
        except ValueError:
            col[key] = np.array(values, dtype=object)
    col["success"] = np.array([r["success"] == "True" for r in rows])
    col["frame"] = col["frame"].astype(int)
    return col


def align_segments(est, f_ref, R_ref, t_ref, final, min_frames):
    """Sim(3) per segment of the run from its trajectory (ate). Returns a list of dicts with the
    segment id, its frames, the transform and the per-frame ATE errors; skipped segments listed."""
    R_est, t_est = (est["final_R"], est["final_t"]) if final else (est["R"], est["t"])
    aligned, skipped = [], []
    for seg in np.unique(est["segment"]):
        sel = est["segment"] == seg
        ie, ir = match_frames(est["frames"][sel], f_ref)
        frames = est["frames"][sel][ie]
        if len(ie) < 3 or frames[-1] - frames[0] < min_frames:
            skipped.append(int(seg))
            continue
        with warnings.catch_warnings(
            record=True
        ) as caught:  # Umeyama warns on straight paths
            warnings.simplefilter("always")
            a = ate(
                camera_centres(R_est[sel][ie], t_est[sel][ie]),
                camera_centres(R_ref[ir], t_ref[ir]),
            )
        aligned.append(
            {
                "segment": int(seg),
                "frames": frames,
                "a": a,
                "warning": "; ".join(str(w.message) for w in caught),
            }
        )
    return aligned, skipped


def write_ply(path, X, colours):
    """ASCII PLY point cloud: X (3, n), colours (n, 3) floats in [0, 1]."""
    rgb = (np.clip(colours, 0, 1) * 255).astype(int)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {X.shape[1]}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with open(path, "w") as f:
        f.write(header)
        np.savetxt(f, np.hstack([X.T, rgb]), fmt="%.5f %.5f %.5f %d %d %d")


def area_colour(names):
    """Fixed colour per area name, in order of first appearance; 'other' is grey."""
    named = [n for n in dict.fromkeys(names) if n != "other"]
    colours = {n: AREA_COLOURS[i % len(AREA_COLOURS)] for i, n in enumerate(named)}
    colours["other"] = OTHER_COLOUR
    return colours


def shade_areas(ax, ranges, colours, label=False):
    """Shade each labelled frame range; with label=True also write the area name in the band, so
    the areas are not told apart by colour alone."""
    for name, first, last in ranges:
        ax.axvspan(first, last + 1, color=colours[name], alpha=0.18, lw=0)
        if label:
            ax.text(
                (first + last) / 2,
                1.01,
                name.replace("_", " "),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=7,
                color=REF_GREY,
            )


def top_view(C_ref, R_ref):
    """Projection for top views seen from above (slam.evaluation.top_view_basis, as evaluate.py)."""
    mean = C_ref.mean(axis=1, keepdims=True)
    U = top_view_basis(C_ref, R_ref)
    return lambda X: U.T @ (X - mean)


def scene_axes(C_ref, R_ref):
    """(mean, U): U[:, :2] the top view seen from above (as top_view), U[:, 2] = e1 x e2 'up'.
    COLMAP's own up axis is arbitrary; slam.evaluation.top_view_basis takes it from the cameras."""
    mean = C_ref.mean(axis=1, keepdims=True)
    E = top_view_basis(C_ref, R_ref)
    return mean, np.column_stack([E, np.cross(E[:, 0], E[:, 1])])


def main():
    parser = argparse.ArgumentParser(
        description="Failure analysis of a SLAM run vs. COLMAP (M4)."
    )
    parser.add_argument(
        "--run", required=True, type=Path, help="run_slam.py output folder"
    )
    parser.add_argument(
        "--ref", type=Path, help="run_colmap_reference.py folder (default: <evaluation.reference>/<seq>)"
    )
    parser.add_argument(
        "--seq", help="folder under data/ (segments.yaml, calib.yaml); default: from run.yaml"
    )
    parser.add_argument(
        "--final", action="store_true", help="final (BA-refined) trajectory"
    )
    parser.add_argument(
        "--fused", action="store_true", help="the fused map (fused/map_fused.npz) instead of map.npz"
    )
    parser.add_argument("--out", type=Path, help="default: <run>/[fused/]analysis[_final]")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    ec = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]
    args.seq = args.seq or run_seq(args.run)
    args.ref = args.ref or ROOT / ec["reference"] / args.seq
    out = args.out or run_result_dir(args.run, args.fused, args.final, "analysis")
    out.mkdir(parents=True, exist_ok=True)
    seq_dir = ROOT / "data" / args.seq
    f = load_calibration(ROOT / find_calibration(seq_dir, "data/calib/tum_fr3.yaml"))[
        0
    ][0, 0]
    ranges = load_segments(seq_dir)
    n_video = len(load_sequence(seq_dir))
    est = np.load(args.run / "fused" / "map_fused.npz" if args.fused else args.run / "map.npz")
    log = read_log(args.run / "log.csv")
    f_ref, R_ref, t_ref, X_ref = load_reference(args.ref)
    C_ref = camera_centres(R_ref, t_ref)

    # --- Alignment per segment, then the points of each aligned segment ---
    aligned, skipped = align_segments(
        est, f_ref, R_ref, t_ref, args.final, ec["fps"] * ec["min_segment_s"]
    )
    if not aligned:
        raise SystemExit("no segment long enough to align")
    keep = np.isin(est["point_segment"], [s["segment"] for s in aligned])
    X_est = np.zeros((3, keep.sum()))
    for s in aligned:
        sel = est["point_segment"][keep] == s["segment"]
        X_est[:, sel] = apply_sim3(
            s["a"]["s"], s["a"]["R"], s["a"]["t"], est["X"][:, keep][:, sel]
        )
    p_frame, p_angle = est["point_first_frame"][keep], est["point_angle_deg"][keep]

    # --- Cloud accuracy / completeness ---
    depth_ref = median_scene_depth(X_ref, C_ref)
    tau = ec["cloud_tau_rel"] * depth_ref
    acc = cloud_accuracy(X_est, X_ref, tau)
    ref_frame = f_ref[
        cKDTree(C_ref.T).query(X_ref.T)[1]
    ]  # reference point -> nearest camera's frame

    # --- Per frame: labels, tracking, ATE error ---
    labels = area_labels(log["frame"], ranges)
    ate_err = np.full(len(log["frame"]), np.nan)
    row_of = {k: i for i, k in enumerate(log["frame"])}
    for s in aligned:
        for k, e in zip(s["frames"], s["a"]["errors"]):
            ate_err[row_of[k]] = e
    # Losses only after the first tracked frame: before it, the search for the first pair is
    # running and there is nothing to lose yet.
    started = np.cumsum(log["success"]) > 0
    losses = loss_events(log["frame"][started], log["success"][started])

    # --- Per area ---
    p_labels, r_labels = area_labels(p_frame, ranges), area_labels(ref_frame, ranges)
    areas = list(dict.fromkeys([name for name, _, _ in ranges] + ["other"]))
    stats = {
        "frames": by_area(labels, np.ones(len(labels)), np.nansum),
        "tracked_pct": by_area(labels, 100.0 * log["success"], np.nanmean),
        "losses": by_area(area_labels(losses, ranges), np.ones(len(losses)), np.nansum)
        if len(losses)
        else {},
        "inliers": by_area(labels, log["n_inliers"]),
        "inlier_ratio": by_area(labels, log["inlier_ratio"]),
        "reproj_px": by_area(labels, log["err_px_after"]),
        "ate_rel_pct": by_area(labels, 100 * ate_err / depth_ref),
        "points": by_area(p_labels, np.ones(len(p_labels)), np.nansum),
        "angle_deg": by_area(p_labels, p_angle),
        "precision_pct": by_area(p_labels, 100.0 * (acc["d"] < tau), np.nanmean),
        "recall_pct": by_area(r_labels, 100.0 * (acc["e"] < tau), np.nanmean),
    }
    table = [
        {
            "area": a,
            **{
                k: v.get(a, 0.0 if k in ("losses", "points") else np.nan)
                for k, v in stats.items()
            },
        }
        for a in areas
        if a in stats["frames"] or a in stats["points"]
    ]
    with open(out / "per_area.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with open(out / "per_frame.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "frame",
                "area",
                "state",
                "success",
                "n_inliers",
                "inlier_ratio",
                "err_px_after",
                "ate_err",
            ]
        )
        for i, k in enumerate(log["frame"]):
            writer.writerow(
                [
                    k,
                    labels[i],
                    log["state"][i],
                    int(log["success"][i]),
                    log["n_inliers"][i],
                    log["inlier_ratio"][i],
                    log["err_px_after"][i],
                    ate_err[i],
                ]
            )

    # --- Theory link: measured relative depth error vs. triangulation angle ---
    sigma_px = float(
        np.nanmedian(log["err_px_after"])
    )  # tracking residual = pixel noise estimate
    rel_err = acc["d"] / nearest_dist(X_est, C_ref)
    edges = np.array([0.25, 0.5, 1, 2, 4, 8, 16, 32, 64])
    med, n_bin = binned_median(p_angle, rel_err, edges)

    metrics = {
        "run": str(args.run),
        "fused": args.fused,
        "reference": str(args.ref),
        "final": args.final,
        "frames_in_video": n_video,
        "frames_logged": len(log["frame"]),
        "frames_tracked": int(log["success"].sum()),
        "loss_events": [int(k) for k in losses],
        "segments_aligned": [s["segment"] for s in aligned],
        "segments_skipped": skipped,
        "alignment_warnings": {
            s["segment"]: s["warning"] for s in aligned if s["warning"]
        },
        "ref_scene_depth": depth_ref,
        "tau": tau,
        "tau_rel": ec["cloud_tau_rel"],
        "points_ours": int(keep.sum()),
        "points_ref": int(X_ref.shape[1]),
        **{
            k: float(acc[k])
            for k in (
                "precision",
                "recall",
                "f_score",
                "acc_median",
                "acc_p90",
                "comp_median",
                "comp_p90",
            )
        },
        "sigma_px": sigma_px,
        "focal_px": float(f),
    }
    (out / "metrics.yaml").write_text(yaml.safe_dump(metrics, sort_keys=False))

    # --- Figures ---
    colours = area_colour(labels)
    plot_areas(
        log, labels, ate_err / depth_ref, losses, ranges, colours, out / "areas.png"
    )
    proj = top_view(C_ref, R_ref)
    plot_trajectory(
        aligned, C_ref, proj, depth_ref, colours, ranges, out / "trajectory.png"
    )
    plot_cloud(X_est, X_ref, acc, tau, proj, out / "cloud.png")
    plot_theory(p_angle, rel_err, edges, med, n_bin, sigma_px, f, out / "theory.png")
    plot_table(table, out / "area_table.png")
    cell, min_pts = ec["cloud_cell_rel"] * depth_ref, ec["cloud_min_points"]
    plot_cloud_bands(
        X_est,
        acc["d"],
        tau,
        scene_axes(C_ref, R_ref),
        C_ref,
        cell,
        min_pts,
        ec["cloud_height_bands"],
        out / "cloud_bands.png",
    )
    norm = Normalize(0, 3 * tau)
    write_ply(out / "cloud_error.ply", X_est, ERROR_CMAP(norm(acc["d"]))[:, :3])
    write_ply(out / "reference.ply", X_ref, np.full((X_ref.shape[1], 3), 0.75))

    print(yaml.safe_dump(metrics, sort_keys=False))
    print("per area:")
    for row in table:
        print(
            "  "
            + ", ".join(
                f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}"
                for k, v in row.items()
            )
        )
    write_run_info(out / "run.yaml", ec, run=str(args.run), fused=args.fused,
                   reference=str(args.ref), final=args.final)
    print(f"-> {out}")


def nearest_dist(X, C):
    """Distance from each point to its nearest camera centre: the depth that turns an absolute
    point error into a relative one."""
    return cKDTree(C.T).query(X.T)[0]


def plot_areas(log, labels, ate_rel, losses, ranges, colours, path):
    """Diagnostics over the frame index with the areas shaded and named, loss events as ticks."""
    k = log["frame"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    panels = [
        (log["n_inliers"], "tracking inliers"),
        (log["inlier_ratio"], "inlier ratio"),
        (100 * ate_rel, "ATE error [% of scene depth]"),
    ]
    for i, (ax, (y, name)) in enumerate(zip(axes, panels)):
        shade_areas(ax, ranges, colours, label=i == 0)
        has = ~np.isnan(
            y
        )  # ATE exists only on reference frames (every 3rd): skip the gaps
        ax.plot(k[has], y[has], color=REF_GREY, lw=1)
        for loss in losses:
            ax.axvline(loss, color="#d03b3b", lw=0.8, ls=":")
        ax.set(ylabel=name)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_ylim(0, 1)
    axes[-1].set_xlabel("frame (dotted red: tracking lost)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_trajectory(aligned, C_ref, proj, depth_ref, colours, ranges, path):
    """Top view: left, our aligned path coloured by ATE error; right, coloured by area."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ref = proj(C_ref)
    errors = np.concatenate([s["a"]["errors"] for s in aligned]) / depth_ref * 100
    norm = Normalize(0, np.percentile(errors, 95))
    for ax in axes:
        ax.plot(*ref, color=MUTED, lw=1, label="reference")
        ax.set(aspect="equal")
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
    for s in aligned:
        P = proj(s["a"]["C_aligned"])
        sc = axes[0].scatter(
            *P, c=s["a"]["errors"] / depth_ref * 100, cmap=ERROR_CMAP, norm=norm, s=6
        )
        for name, c in colours.items():
            sel = area_labels(s["frames"], ranges) == name
            if sel.any():
                axes[1].scatter(*P[:, sel], color=c, s=6, label=name.replace("_", " "))
    fig.colorbar(sc, ax=axes[0], shrink=0.7, label="ATE error [% of scene depth]")
    axes[0].set_title("Aligned trajectory, coloured by position error")
    handles, names = axes[1].get_legend_handles_labels()
    unique = dict(zip(names, handles))
    axes[1].legend(
        unique.values(),
        unique.keys(),
        loc="best",
        fontsize=8,
        markerscale=2,
        frameon=False,
    )
    axes[1].set_title("Aligned trajectory, coloured by area")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cloud(X_est, X_ref, acc, tau, proj, path):
    """Top views: left, our points coloured by accuracy distance (clipped at 3 tau) over the grey
    reference; right, reference points we cover (within tau) vs. miss (completeness)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    R, E = proj(X_ref), proj(X_est)
    lim = np.percentile(
        R, [1, 99], axis=1
    )  # (2, 2): rows 1st / 99th percentile, columns x / y
    order = np.argsort(acc["d"])  # draw the largest errors last, on top
    axes[0].scatter(*R, color="#e4e2dc", s=0.5)
    sc = axes[0].scatter(
        *E[:, order],
        c=acc["d"][order],
        cmap=ERROR_CMAP,
        norm=Normalize(0, 3 * tau),
        s=0.8,
    )
    fig.colorbar(
        sc,
        ax=axes[0],
        shrink=0.7,
        label=f"distance to nearest reference point (tau = {tau:.3g})",
    )
    axes[0].set_title(
        f"Accuracy: {100 * acc['precision']:.0f} % of our points within tau"
    )
    covered = acc["e"] < tau
    axes[1].scatter(*R[:, ~covered], color="#e4e2dc", s=0.5, label="not covered")
    axes[1].scatter(
        *R[:, covered], color="#2a78d6", s=0.5, label="covered (within tau)"
    )
    axes[1].set_title(
        f"Completeness: {100 * acc['recall']:.0f} % of reference points covered"
    )
    axes[1].legend(loc="best", fontsize=8, markerscale=8, frameon=False)
    for ax in axes:
        ax.set(xlim=(lim[0, 0], lim[1, 0]), ylim=(lim[0, 1], lim[1, 1]), aspect="equal")
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cloud_bands(X_est, d, tau, axes3, C_ref, cell, min_pts, n_bands, path):
    """Binned error maps seen from above, one column per height band (equal point counts, low =
    floor). Row 1: median distance to the reference per cell; row 2: share of points farther
    than tau. Dark = bad in both; cells with fewer than min_pts points stay empty."""
    mean, U = axes3
    P = U.T @ (X_est - mean)  # rows: top-view x, y and height
    xy, h = P[:2], P[2]
    lo, hi = (
        np.percentile(xy, 1, axis=1),
        np.percentile(xy, 99, axis=1),
    )  # ignore far outliers
    shape = np.ceil((hi - lo) / cell).astype(int)
    edges = np.percentile(h, np.linspace(0, 100, n_bands + 1))
    path_xy = (U.T @ (C_ref - mean))[:2]
    rows = [
        (d, np.median, Normalize(0, 3 * tau), f"median distance (tau = {tau:.3g})"),
        (d > tau, np.mean, Normalize(0, 1), "share of points farther than tau"),
    ]
    fig, axes = plt.subplots(2, n_bands, figsize=(4.2 * n_bands, 8), squeeze=False)
    for b in range(n_bands):
        sel = (h >= edges[b]) & (h <= edges[b + 1])
        inside = sel & np.all((xy >= lo[:, None]) & (xy < hi[:, None]), axis=0)
        for r, (values, reduce, norm, label) in enumerate(rows):
            cells, _, stat, _ = cell_stats(
                xy[:, inside], values[inside], cell, min_pts, lo, reduce
            )
            grid = np.full(shape[::-1], np.nan)  # (rows = y, cols = x)
            grid[cells[:, 1], cells[:, 0]] = stat
            ax = axes[r, b]
            im = ax.imshow(
                grid,
                origin="lower",
                extent=(lo[0], hi[0], lo[1], hi[1]),
                cmap=ERROR_CMAP,
                norm=norm,
                interpolation="nearest",
            )
            ax.plot(*path_xy, color=MUTED, lw=0.8)
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if r == 0:
                name = ["low", "middle", "high"][b] if n_bands == 3 else f"band {b + 1}"
                ax.set_title(f"{name} ({sel.sum()} points)", fontsize=9)
            if b == n_bands - 1:
                fig.colorbar(im, ax=axes[r, :], shrink=0.8, label=label)
    fig.suptitle(
        "Point error from above, per height band (grey line: camera path)", fontsize=10
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_theory(angle, rel_err, edges, med, n_bin, sigma_px, f, path):
    """Measured relative error per angle bin vs. the two-view prediction sqrt(2) sigma / (f alpha)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(angle, 100 * rel_err, s=0.5, color="#cde2fb", label="map points")
    centre = np.sqrt(edges[:-1] * edges[1:])
    ok = n_bin >= 20
    ax.plot(
        centre[ok],
        100 * med[ok],
        "o-",
        color="#2a78d6",
        lw=2,
        ms=6,
        label="median per angle bin",
    )
    a = np.geomspace(edges[0], edges[-1], 100)
    ax.plot(
        a,
        100 * predicted_depth_error(a, sigma_px, f),
        color=REF_GREY,
        lw=2,
        ls="--",
        label=f"two-view prediction, sigma = {sigma_px:.2f} px",
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="largest triangulation angle [deg]",
        ylabel="error / depth [%]",
        ylim=(0.01, 100),
    )
    ax.grid(alpha=0.25, lw=0.5, which="both")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title(
        "Point error vs. triangulation angle (error includes reference sparsity)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_table(table, path):
    """The per-area table as a heatmap: each column shaded on its own scale (darker = higher), with
    the numbers written in, so it reads without colour too."""
    keys = [k for k in table[0] if k != "area"]
    values = np.array([[row[k] for k in keys] for row in table], dtype=float)
    lo, hi = np.nanmin(values, axis=0), np.nanmax(values, axis=0)
    shade = (values - lo) / np.where(hi > lo, hi - lo, 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(keys) + 1.5, 0.45 * len(table) + 1.2))
    ax.imshow(
        np.nan_to_num(shade, nan=0), cmap=ERROR_CMAP, vmin=0, vmax=1.6, aspect="auto"
    )
    for i in range(len(table)):
        for j in range(len(keys)):
            v = values[i, j]
            ax.text(
                j,
                i,
                "–" if np.isnan(v) else f"{v:.3g}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if shade[i, j] > 0.75 else REF_GREY,
            )
    ax.set_xticks(
        range(len(keys)),
        [k.replace("_", " ") for k in keys],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(
        range(len(table)), [row["area"].replace("_", " ") for row in table], fontsize=8
    )
    ax.set_title("Per area (each column shaded on its own scale)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
