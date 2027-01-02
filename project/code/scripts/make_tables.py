"""Tables for the report from finished results in results/runs/ (M5). Reads only, computes nothing new.

    uv run python scripts/make_tables.py            # every table whose inputs are finished

E1 (one table, both sequences under their own heading): the per-area table of analyse_run.py for
the main variant (ba_local+global, final trajectory, unfused map.npz):
    tracked %      frames of the area that were tracked
    losses         tracking-loss events that start in the area
    inlier ratio   median over the area's frames (a lost frame counts as 0)
    ATE %          median camera error after Sim(3) alignment, % of the median scene depth
    angle          median triangulation angle of the points created in the area (deg)
    precision %    points within tau (2 % of the scene depth) of the COLMAP cloud
Writes results/experiments/E1/areas.csv and areas.tex (a booktabs tabular for \\input in the
report; the caption lives in the report), and sources.yaml (every input folder with its commit).

E2_E3 (the fixes, one table for both sequences): per sequence BA off, local, local+global and
local+global fused, from evaluate.py (eval/ for BA off, else eval_final/) and the maps:
    maps           separate maps at the end: segments after tracking losses, fewer after fusion
    largest map %  frames of the video in the largest map (one consistent world frame)
    ATE %          RMSE after Sim(3) alignment, % of the reference path length; one Sim(3) per
                   map, so a run that splits into more, shorter maps is held to an easier test
                   (each break resets the drift), and a fused map to a stricter one
    RPE rot        RMSE of the rotation error per 1 s window (deg/s): every window counts the
                   same however long its map is, so it is fair between runs with different
                   numbers of maps, and unit-free
    scale ratio    5th-95th percentile of the scale ratio (ours / COLMAP per 1 s window),
                   smoothed with the same 5 s running median as the scale-drift figure
    minutes        run_slam runtime, plus fuse_segments for the fused row (CSV only; the
                   report gives the runtimes in the text)
Writes results/experiments/E2_E3/fixes.csv and fixes.tex, and sources.yaml.
Every input must have a finished run.yaml without uncommitted changes, so a table never mixes
results of unknown code.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml

from slam.evaluation import split_at_gaps
from slam.io import load_sequence

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from
MAIN = "ba_local+global"  # the full pipeline: local BA while tracking, global BA at the end
SMOOTH_S = 5.0  # running median of the scale ratio (seconds), here and in make_figures.py
# Rows of the fixes table: (run folder, fused, label in the report).
FIX_ROWS = [
    ("ba_off", False, "BA off"),
    ("ba_local", False, "Local BA"),
    (MAIN, False, "Local + global BA"),
    (MAIN, True, "\\quad + segment fusion"),
]
FIX_HEADER = ["Variant", "Maps|", "Largest|map \\%", "ATE|\\%", "RPE rot.|($^\\circ$/s)", "Scale ratio|5--95 \\%"]
FIX_KEYS = ["seq", "variant", "maps", "largest_map_pct", "ate_pct", "rpe_rot_deg_s", "scale_p5", "scale_p95",
            "minutes"]
# Area order and names in the report: the control first, then the measured and hand labels.
AREAS = {
    "textured": "Textured",  # the control; say so in the caption
    "low_texture": "Low texture",
    "high_rotation": "Fast rotation",
    "doorway": "Doorway",
    "corridor": "Corridor",
    "reflective": "Reflective",
    "repetitive": "Repetitive",
}
# (column in per_area.csv, header in the report, format); '|' splits a header over two lines
# (one IEEE column is 252 pt wide).
E1_COLUMNS = [
    ("tracked_pct", "Tracked|\\%", "{:.0f}"),
    ("losses", "Losses|", "{:.0f}"),
    ("inlier_ratio", "Inlier|ratio", "{:.2f}"),
    ("ate_rel_pct", "ATE|\\%", "{:.1f}"),
    ("angle_deg", "Angle|($^\\circ$)", "{:.1f}"),
    ("precision_pct", "Precision|\\%", "{:.0f}"),
]
SEQS = ["flight_3", "flight_2"]  # the main hard sequence first
# Names in the report: the place each flight shows (folders keep their names, for provenance).
SEQ_NAMES = {"flight_3": "House", "flight_2": "Mock-up"}


def check_finished(folder):
    """run.yaml of a result folder, if it is finished and made from committed code; else None
    with the reason printed (the table is then left out, not written from doubtful inputs)."""
    info_path = folder / "run.yaml"
    if not info_path.exists():
        print(f"  missing: {info_path}")
        return None
    info = yaml.safe_load(info_path.read_text())
    if info.get("status", "done") != "done":
        print(f"  not finished ({info['status']}): {folder}")
        return None
    if info["git_dirty"]:
        print(f"  made with uncommitted changes: {folder}")
        return None
    return info


def fmt(value, spec):
    """A number as the report shows it; '--' where there is none (e.g. nothing tracked)."""
    return "--" if value in ("", "nan") or value != value else spec.format(float(value))


def running_median(x, n):
    """Centred running median over n samples (fewer at the ends); NaN (reference stood still) ignored."""
    h = n // 2
    return np.array([np.nanmedian(x[max(0, i - h) : i + h + 1]) for i in range(len(x))])


def smooth_stretches(frames, values, n, max_gap):
    """running_median over each continuous stretch of frames separately (split_at_gaps), so the
    median never mixes windows from both sides of a gap in time (e.g. a fused map)."""
    out = np.empty(len(values))
    for idx in split_at_gaps(frames, max_gap):
        out[idx] = running_median(values[idx], n)
    return out


def write_table(rows, header, keys, path, tex_rows=None):
    """rows (lists of strings) as <path>.csv (column names keys) and as a booktabs tabular
    <path>.tex (column headers header, LaTeX). tex_rows: other rows for the .tex, where a
    plain string is a group heading over the whole width (e.g. the sequence)."""
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([keys] + rows)
    body = [
        f"\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{r}}}}} \\\\" if isinstance(r, str)
        else " & ".join(r) + " \\\\"
        for r in (rows if tex_rows is None else tex_rows)
    ]
    lines = [
        "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        "\\toprule",
        *[" & ".join((h + "|").split("|")[line] for h in header) + " \\\\" for line in (0, 1)],
        "\\midrule",
        *body,
        "\\bottomrule",
        "\\end{tabular}",
    ]
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def e1_table(runs, seqs, variant, out):
    """E1 per-area table, one heading per sequence; returns its sources, or None if not ready."""
    rows, tex_rows, sources = [], [], {}
    for seq in seqs:
        folder = runs / seq / variant / "analysis_final"
        run_info, info = check_finished(runs / seq / variant), check_finished(folder)
        if run_info is None or info is None:
            return None
        by_area = {row["area"]: row for row in read_csv(folder / "per_area.csv")}
        unknown = set(by_area) - set(AREAS)
        if unknown:
            raise SystemExit(f"{seq}: areas without a report name: {sorted(unknown)}")
        tex_rows.append(SEQ_NAMES[seq])
        for area, name in AREAS.items():
            if area in by_area:
                cells = [fmt(by_area[area][key], spec) for key, _, spec in E1_COLUMNS]
                rows.append([seq, area] + cells)
                tex_rows.append([name] + cells)
        sources[seq] = {"input": str(folder.relative_to(ROOT)), "run_commit": run_info["git_commit"],
                        "analysis_commit": info["git_commit"]}
    header = ["Area"] + [h for _, h, _ in E1_COLUMNS]
    write_table(rows, header, ["seq", "area"] + [k for k, _, _ in E1_COLUMNS], out / "areas", tex_rows)
    print(f"  areas: {len(rows)} rows -> {out / 'areas'}.tex")
    return sources


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fix_row(runs, seq, variant, fused, fps, n_video):
    """Numbers of one row of the fixes table, or None (reason printed) if an input is not ready."""
    run = runs / seq / variant
    base = run / "fused" if fused else run
    ev = base / ("eval" if variant == "ba_off" else "eval_final")
    infos = [check_finished(f) for f in [run, ev] + ([run / "fused"] if fused else [])]
    if any(i is None for i in infos):
        return None
    metrics = read_csv(ev / "metrics.csv")
    total = next((m for m in metrics if m["segment"] == "all"), metrics[0])  # pooled, or the only map
    segment = np.load(base / ("map_fused.npz" if fused else "map.npz"))["segment"]
    _, frames_per_map = np.unique(segment, return_counts=True)
    windows = read_csv(ev / "per_window.csv")
    frame, seg, ratio = (np.array([float(w[k]) for w in windows]) for k in ("frame", "segment", "scale_ratio"))
    n = max(1, round(SMOOTH_S * fps / np.median(np.diff(frame))))
    smooth = np.concatenate([smooth_stretches(frame[seg == s], ratio[seg == s], n, fps)
                             for s in np.unique(seg)])
    seconds = infos[0]["seconds"] + (infos[2]["seconds"] if fused else 0.0)
    return {
        "maps": len(frames_per_map),
        "largest_map_pct": 100 * frames_per_map.max() / n_video,
        "ate_pct": 100 * float(total["ate_rmse"]) / float(total["ref_path_length"]),
        "rpe_rot": float(total["rpe_rot_rmse_deg"]),  # evaluation.rpe_window_s = 1 s -> deg/s
        "scale_p5": float(np.nanpercentile(smooth, 5)),
        "scale_p95": float(np.nanpercentile(smooth, 95)),
        "minutes": seconds / 60,
        "sources": {"input": str(ev.relative_to(ROOT)), "commits": sorted({i["git_commit"] for i in infos})},
    }


def fixes_table(runs, seqs, fps, out):
    """E2 + E3 table (both sequences); returns its sources, or None if any input is not ready."""
    rows, tex_rows, sources = [], [], {}
    for seq in seqs:
        n_video = len(load_sequence(ROOT / "data" / seq))
        tex_rows.append(SEQ_NAMES[seq])
        for variant, fused, label in FIX_ROWS:
            r = fix_row(runs, seq, variant, fused, fps, n_video)
            if r is None:
                return None
            name = f"{variant}{' fused' if fused else ''}"
            sources[f"{seq} {name}"] = r["sources"]
            rows.append([seq, name, f"{r['maps']}", f"{r['largest_map_pct']:.0f}", f"{r['ate_pct']:.2f}",
                         f"{r['rpe_rot']:.2f}", f"{r['scale_p5']:.2f}", f"{r['scale_p95']:.2f}",
                         f"{r['minutes']:.0f}"])
            tex_rows.append([label, f"{r['maps']}", f"{r['largest_map_pct']:.0f}", f"{r['ate_pct']:.2f}",
                             f"{r['rpe_rot']:.2f}", f"{r['scale_p5']:.2f}--{r['scale_p95']:.2f}"])
    write_table(rows, FIX_HEADER, FIX_KEYS, out / "fixes", tex_rows)
    print(f"  fixes: {len(rows)} rows -> {out / 'fixes'}.tex")
    return sources


def main():
    parser = argparse.ArgumentParser(description="Report tables from finished results.")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "experiments")
    parser.add_argument("--variant", default=MAIN, help="run folder name for E1 (e.g. ba_local)")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()
    fps = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]["fps"]

    out = args.out / "E1"
    out.mkdir(parents=True, exist_ok=True)
    print("E1:")
    sources = e1_table(args.runs, SEQS, args.variant, out)
    if sources is not None:
        (out / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False))

    out = args.out / "E2_E3"
    out.mkdir(parents=True, exist_ok=True)
    print("E2 + E3:")
    sources = fixes_table(args.runs, SEQS, fps, out)
    if sources is not None:
        (out / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False))


if __name__ == "__main__":
    main()
