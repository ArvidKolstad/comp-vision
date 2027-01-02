"""Figures for the report from finished results in results/runs/ (M5). Reads only, like make_tables.py.

    uv run python scripts/make_figures.py

Figure 2 (scale drift, E3): the scale ratio over time, ours / COLMAP per window, for BA off and
the main variant on flight_3, with the problem areas shaded. The ratios come from evaluate.py's
per_window.csv (eval_final/, or eval/ without BA), so each segment has its own Sim(3) alignment,
as in Table 2; a gap in a line is a tracking loss (a new segment). The 1 s windows are smoothed
with a running median over --smooth-s seconds, because single windows are too noisy to show a
trend. 1 = no scale drift.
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
from matplotlib.patches import Patch
from make_tables import MAIN, check_finished  # scripts/ is on sys.path when this file is run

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


def read_windows(path):
    """per_window.csv of evaluate.py as arrays: frame, segment, scale_ratio."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("frame", "segment", "scale_ratio")}


def running_median(x, n):
    """Centred running median over n samples (fewer at the ends); NaN (reference stood still) ignored."""
    h = n // 2
    return np.array([np.nanmedian(x[max(0, i - h) : i + h + 1]) for i in range(len(x))])


def shade(ax, ranges, fps):
    """Shade the problem areas (times in seconds); returns the legend handles of the areas shown."""
    shown = {}
    for name, first, last in ranges:
        if name in AREA_COLOURS:
            ax.axvspan(first / fps, (last + 1) / fps, color=AREA_COLOURS[name], alpha=0.2, lw=0)
            shown[name] = Patch(color=AREA_COLOURS[name], alpha=0.35, lw=0, label=AREA_NAMES[name])
    return [shown[n] for n in AREA_COLOURS if n in shown]


def fig_scale_drift(runs, seq, variants, smooth_s, fps, out):
    """Figure 2; returns its sources entry, or None if an input is not finished."""
    inputs = {v: runs / seq / v / ("eval" if v == "ba_off" else "eval_final") for v in variants}
    infos = {v: check_finished(folder) for v, folder in inputs.items()}
    if any(info is None for info in infos.values()):
        return None

    plt.rcParams.update({"font.size": 7, "legend.fontsize": 6})
    fig, ax = plt.subplots(figsize=(COLUMN_IN, 1.9))
    area_handles = shade(ax, load_segments(ROOT / "data" / seq), fps)
    run_handles = []
    for v, folder in inputs.items():
        w = read_windows(folder / "per_window.csv")
        step = np.median(np.diff(w["frame"]))  # frames between window starts (reference frames)
        n = max(1, round(smooth_s * fps / step))
        label, colour = RUN_STYLE.get(v, (v.replace("_", " "), OTHER_RUN_COLOUR))
        for seg in np.unique(w["segment"]):  # one line piece per segment: gaps = tracking losses
            sel = w["segment"] == seg
            (line,) = ax.plot(w["frame"][sel] / fps, running_median(w["scale_ratio"][sel], n),
                              color=colour, lw=0.9)
        line.set_label(label)
        run_handles.append(line)
    ax.axhline(1.0, color=REF_GREY, lw=0.6, ls="--")
    ax.set_yscale("log")  # 0.5 and 2 are the same drift, in opposite directions
    ticks = [t for t in (0.125, 0.25, 0.5, 1, 2, 4) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set(xlabel="time [s]", ylabel="scale ratio (ours / COLMAP)")
    ax.grid(alpha=0.3, lw=0.4)
    ax.legend(handles=run_handles + area_handles, ncol=4, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.2)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"  scale drift {seq}: {' vs '.join(variants)} -> {out}.pdf")
    return {v: {"input": str(inputs[v].relative_to(ROOT)), "commit": infos[v]["git_commit"]}
            for v in variants}


def main():
    parser = argparse.ArgumentParser(description="Report figures from finished results.")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "experiments")
    parser.add_argument("--compare", nargs=2, default=["ba_off", MAIN],
                        help="the two run folders in the scale-drift figure")
    parser.add_argument("--smooth-s", type=float, default=5.0, help="running median over seconds")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    fps = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]["fps"]
    out = args.out / "figures"
    out.mkdir(parents=True, exist_ok=True)
    print("Figures:")
    sources = {"fig_scale_drift": fig_scale_drift(args.runs, "flight_3", args.compare,
                                                  args.smooth_s, fps, out / "fig_scale_drift")}
    sources = {name: s for name, s in sources.items() if s is not None}
    (out / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False))


if __name__ == "__main__":
    main()
