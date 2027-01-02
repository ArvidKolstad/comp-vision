"""Figures for the report from finished results in results/runs/ (M5). Reads only, like make_tables.py.

    uv run python scripts/make_figures.py

Figure 2 (scale drift, E3): the scale ratio over time, ours / COLMAP per window, for BA off and
the main variant, one panel per sequence (flight_3 above flight_2), with the problem areas shaded. The ratios come from evaluate.py's
per_window.csv (eval_final/, or eval/ without BA), so each segment has its own Sim(3) alignment,
as in Table 2; a gap in a line is a tracking loss (a new segment). The 1 s windows are smoothed
with a running median over --smooth-s seconds, because single windows are too noisy to show a
trend. 1 = no scale drift.
Figure 1 (3D model, E2): top view of the fused map of the main variant, one figure per sequence
(fig_model_<seq>). Grey: the COLMAP reference cloud; blue: our points; the dots: our trajectory,
coloured by its position error (% of the median scene depth). Inputs and alignment are those of
analyse_run.py for fused/analysis_final (one Sim(3) per fused map, final trajectory), so the
figure matches the tables; a map that fusion could not join keeps its own Sim(3).
Writes results/experiments/figures/<name>.pdf (for the report) and .png, sized for one IEEE
column (3.5 in).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml
from analyse_run import align_segments, load_reference, top_view
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from make_tables import MAIN, SEQ_NAMES, SMOOTH_S, check_finished, smooth_stretches  # scripts/ on sys.path

from slam.evaluation import apply_sim3, camera_centres, median_scene_depth, split_at_gaps
from slam.io import load_segments

ROOT = Path(__file__).resolve().parents[1]
REF_GREY = "#3d3d3a"
# Fixed colour per problem area in every figure; textured (the control) is not shaded.
AREA_COLOURS = {
    "low_texture": "#2a78d6",
    "high_rotation": "#eb6834",
    "doorway": "#1baf7a",
    "corridor": "#8a63d2",
    "reflective": "#eda100",
    "repetitive": "#e87ba4",
}
AREA_NAMES = {
    "low_texture": "low texture",
    "high_rotation": "fast rotation",
    "doorway": "doorway",
    "corridor": "corridor",
    "reflective": "reflective",
    "repetitive": "repetitive",
}
RUN_STYLE = {"ba_off": ("BA off", "#3d3d3a"), MAIN: ("local + global BA", "#2a78d6")}
OTHER_RUN_COLOUR = "#1baf7a"  # a run folder without a style above (e.g. --compare ba_local)
COLUMN_IN = 3.5  # one IEEE column
# Single-hue orange ramp for the trajectory error (light = small), apart from the blue points.
TRAJ_CMAP = ListedColormap(["#fbd9c4", "#f5b48f", "#ee8d5c", "#e0672e", "#b84d1c", "#8a3713"])


def read_windows(path):
    """per_window.csv of evaluate.py as arrays: frame, segment, scale_ratio."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("frame", "segment", "scale_ratio")}


def shade(ax, ranges, fps):
    """Shade the problem areas (times in seconds); returns the legend handles of the areas shown."""
    shown = {}
    for name, first, last in ranges:
        if name in AREA_COLOURS:
            ax.axvspan(first / fps, (last + 1) / fps, color=AREA_COLOURS[name], alpha=0.2, lw=0)
            shown[name] = Patch(color=AREA_COLOURS[name], alpha=0.35, lw=0, label=AREA_NAMES[name])
    return [shown[n] for n in AREA_COLOURS if n in shown]


def drift_panel(ax, inputs, seq, smooth_s, fps):
    """One panel of Figure 2: the smoothed scale ratio of each run over time, areas shaded.
    Returns the legend handles of the runs and of the areas shown."""
    area_handles = shade(ax, load_segments(ROOT / "data" / seq), fps)
    run_handles = []
    for v, folder in inputs.items():
        w = read_windows(folder / "per_window.csv")
        step = np.median(np.diff(w["frame"]))  # frames between window starts (reference frames)
        n = max(1, round(smooth_s * fps / step))
        label, colour = RUN_STYLE.get(v, (v.replace("_", " "), OTHER_RUN_COLOUR))
        for seg in np.unique(w["segment"]):  # one line piece per segment: gaps = tracking losses
            f, r = w["frame"][w["segment"] == seg], w["scale_ratio"][w["segment"] == seg]
            smooth = smooth_stretches(f, r, n, fps)
            for idx in split_at_gaps(f, fps):  # and per stretch: a gap in time is not bridged
                (line,) = ax.plot(f[idx] / fps, smooth[idx], color=colour, lw=0.9)
        line.set_label(label)
        run_handles.append(line)
    ax.axhline(1.0, color=REF_GREY, lw=0.6, ls="--")
    ax.set_yscale("log")  # 0.5 and 2 are the same drift, in opposite directions
    lo, hi = ax.get_ylim()
    ticks = [t for t in (0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 4) if lo <= t <= hi]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_ylabel("scale ratio")
    ax.text(0.01, 0.04, SEQ_NAMES[seq], transform=ax.transAxes, fontsize=7, color=REF_GREY,
            bbox=dict(fc="white", ec="none", pad=1))
    ax.grid(alpha=0.3, lw=0.4)
    return run_handles, area_handles


def fig_scale_drift(runs, seqs, variants, smooth_s, fps, out):
    """Figure 2 (one panel per sequence); returns its sources, or None if an input is not finished."""
    inputs = {seq: {v: runs / seq / v / ("eval" if v == "ba_off" else "eval_final") for v in variants}
              for seq in seqs}
    infos = {(seq, v): check_finished(folder) for seq in seqs for v, folder in inputs[seq].items()}
    if any(info is None for info in infos.values()):
        return None

    plt.rcParams.update({"font.size": 7, "legend.fontsize": 6})
    fig, axes = plt.subplots(len(seqs), 1, figsize=(COLUMN_IN, 0.4 + 1.45 * len(seqs)), sharex=True)
    runs_h, areas_h = [], {}
    for ax, seq in zip(np.atleast_1d(axes), seqs):
        runs_h, a = drift_panel(ax, inputs[seq], seq, smooth_s, fps)
        areas_h.update({h.get_label(): h for h in a})  # one legend entry per area over all panels
    np.atleast_1d(axes)[-1].set_xlabel("time [s]")
    order = [AREA_NAMES[n] for n in AREA_COLOURS if AREA_NAMES[n] in areas_h]
    np.atleast_1d(axes)[0].legend(handles=runs_h + [areas_h[n] for n in order], ncol=4,
                                  loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
                                  handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.2, h_pad=0.4)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"  scale drift {', '.join(seqs)}: {' vs '.join(variants)} -> {out}.pdf")
    return {f"{seq} {v}": {"input": str(inputs[seq][v].relative_to(ROOT)), "commit": infos[seq, v]["git_commit"]}
            for seq in seqs for v in variants}


def fig_model(runs, seq, min_frames, out):
    """Figure 1 for one sequence; returns its sources entry, or None if an input is not finished."""
    run = runs / seq / MAIN
    folder = run / "fused" / "analysis_final"
    info = check_finished(folder)
    if info is None or check_finished(run / "fused") is None:
        return None
    est = np.load(run / "fused" / "map_fused.npz")
    f_ref, R_ref, t_ref, X_ref = load_reference(info["reference"])
    C_ref = camera_centres(R_ref, t_ref)
    aligned, _ = align_segments(est, f_ref, R_ref, t_ref, True, min_frames)
    # Each fused map with its own Sim(3) (as in the tables); points and cameras of all maps together.
    X = np.hstack([apply_sim3(m["a"]["s"], m["a"]["R"], m["a"]["t"],
                              est["X"][:, est["point_segment"] == m["segment"]]) for m in aligned])
    frames = np.concatenate([m["frames"] for m in aligned])
    order = np.argsort(frames)  # in time, so start and end are the first and last frame
    C = np.hstack([m["a"]["C_aligned"] for m in aligned])[:, order]
    err = (100 * np.concatenate([m["a"]["errors"] for m in aligned]) / median_scene_depth(X_ref, C_ref))[order]
    proj = top_view(C_ref, R_ref)
    R2, X2, P = proj(X_ref), proj(X), proj(C)

    plt.rcParams.update({"font.size": 7})
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 2.5))
    # Rasterised: 10^5 points as vectors would make the PDF slow; the line stays a vector.
    ax.scatter(*R2, color="#b4b2ab", s=0.15, lw=0, rasterized=True)
    ax.scatter(*X2, color="#2a78d6", s=0.1, lw=0, alpha=0.3, rasterized=True)
    norm = Normalize(0, np.percentile(err, 95))
    sc = ax.scatter(*P, c=err, cmap=TRAJ_CMAP, norm=norm, s=2.5, lw=0, zorder=3)
    ends = dict(ls="none", ms=4, mfc="none", mec=REF_GREY, mew=0.8)
    ax.plot(*P[:, :1], "o", zorder=4, **ends)
    ax.plot(*P[:, -1:], "s", zorder=4, **ends)
    lim = np.percentile(R2, [1, 99], axis=1)  # the reference's extent, without stray points
    pad = 0.03 * (lim[1] - lim[0])
    ax.set(xlim=(lim[0, 0] - pad[0], lim[1, 0] + pad[0]), ylim=(lim[0, 1] - pad[1], lim[1, 1] + pad[1]),
           aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    bar = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, aspect=40)
    bar.set_label("trajectory error [% of scene depth]")
    dot = dict(ls="none", marker="o", ms=3, mew=0)
    handles = [Line2D([], [], color="#b4b2ab", label="COLMAP reference", **dot),
               Line2D([], [], color="#2a78d6", label="our points", **dot),
               Line2D([], [], marker="o", label="start", **ends),
               Line2D([], [], marker="s", label="end", **ends)]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
              frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(pad=0.2)
    fig.savefig(out.with_suffix(".pdf"), dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"  model {seq}: {len(aligned)} map(s), {X.shape[1]} points, error median "
          f"{np.median(err):.1f} % -> {out}.pdf")
    return {"input": str(folder.relative_to(ROOT)), "commit": info["git_commit"]}


def main():
    parser = argparse.ArgumentParser(description="Report figures from finished results.")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "experiments")
    parser.add_argument("--compare", nargs=2, default=["ba_off", MAIN],
                        help="the two run folders in the scale-drift figure")
    parser.add_argument("--smooth-s", type=float, default=SMOOTH_S, help="running median over seconds")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    ec = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]
    fps = ec["fps"]
    out = args.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    print("Figures:")
    seqs = ["flight_3", "flight_2"]
    sources = {f"fig_model_{seq}": fig_model(args.runs, seq, fps * ec["min_segment_s"], out / f"fig_model_{seq}")
               for seq in seqs}
    sources["fig_scale_drift"] = fig_scale_drift(args.runs, seqs, args.compare, args.smooth_s, fps,
                                                 out / "fig_scale_drift")
    sources = {name: s for name, s in sources.items() if s is not None}
    (out / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False))


if __name__ == "__main__":
    main()
