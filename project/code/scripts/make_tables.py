"""Tables for the report from finished results in results/runs/ (M5). Reads only, computes nothing new.

    uv run python scripts/make_tables.py            # every table whose inputs are finished

E1 (one table per sequence): the per-area table of analyse_run.py for the main variant
(ba_local+global, final trajectory, unfused map.npz):
    tracked %      frames of the area that were tracked
    losses         tracking-loss events that start in the area
    inlier ratio   median over the area's frames (a lost frame counts as 0)
    ATE %          median camera error after Sim(3) alignment, % of the median scene depth
    angle          median triangulation angle of the points created in the area (deg)
    precision %    points within tau (2 % of the scene depth) of the COLMAP cloud
Writes results/experiments/E1/<seq>.csv and <seq>.tex (a booktabs tabular for \\input in the
report; the caption lives in the report), and sources.yaml (every input folder with its commit).
Every input must have a finished run.yaml without uncommitted changes, so a table never mixes
results of unknown code.
"""

import argparse
import csv
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from
MAIN = "ba_local+global"  # the full pipeline: local BA while tracking, global BA at the end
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
# (one IEEE column is 252 pt wide). flight_2 gets the short set.
E1_COLUMNS = {
    "flight_3": [
        ("tracked_pct", "Tracked|\\%", "{:.0f}"),
        ("losses", "Losses|", "{:.0f}"),
        ("inlier_ratio", "Inlier|ratio", "{:.2f}"),
        ("ate_rel_pct", "ATE|\\%", "{:.1f}"),
        ("angle_deg", "Angle|($^\\circ$)", "{:.1f}"),
        ("precision_pct", "Precision|\\%", "{:.0f}"),
    ],
    "flight_2": [
        ("tracked_pct", "Tracked|\\%", "{:.0f}"),
        ("losses", "Losses|", "{:.0f}"),
        ("ate_rel_pct", "ATE|\\%", "{:.1f}"),
        ("precision_pct", "Precision|\\%", "{:.0f}"),
    ],
}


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


def write_table(rows, header, keys, path):
    """rows (lists of strings) as <path>.csv (column names keys) and as a booktabs tabular
    <path>.tex (column headers header, LaTeX)."""
    with open(path.with_suffix(".csv"), "w", newline="") as f:
        csv.writer(f).writerows([keys] + rows)
    lines = [
        "\\begin{tabular}{l" + "r" * (len(header) - 1) + "}",
        "\\toprule",
        *[" & ".join((h + "|").split("|")[line] for h in header) + " \\\\" for line in (0, 1)],
        "\\midrule",
        *[" & ".join(row) + " \\\\" for row in rows],
        "\\bottomrule",
        "\\end{tabular}",
    ]
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def e1_table(runs, seq, variant, out):
    """E1 per-area table of one sequence; returns its sources entry, or None if not ready."""
    folder = runs / seq / variant / "analysis_final"
    run_info, info = check_finished(runs / seq / variant), check_finished(folder)
    if run_info is None or info is None:
        return None
    with open(folder / "per_area.csv") as f:
        by_area = {row["area"]: row for row in csv.DictReader(f)}
    columns = E1_COLUMNS[seq]
    rows = [
        [name] + [fmt(by_area[area][key], spec) for key, _, spec in columns]
        for area, name in AREAS.items()
        if area in by_area
    ]
    unknown = set(by_area) - set(AREAS)
    if unknown:
        raise SystemExit(f"{seq}: areas without a report name: {sorted(unknown)}")
    header, keys = ["Area"] + [h for _, h, _ in columns], ["area"] + [k for k, _, _ in columns]
    write_table(rows, header, keys, out / seq)
    print(f"  E1 {seq}: {len(rows)} areas -> {out / seq}.tex")
    return {
        "input": str(folder.relative_to(ROOT)),
        "run_commit": run_info["git_commit"],
        "analysis_commit": info["git_commit"],
    }


def main():
    parser = argparse.ArgumentParser(description="Report tables from finished results.")
    parser.add_argument("--runs", type=Path, default=ROOT / "results" / "runs")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "experiments")
    parser.add_argument("--variant", default=MAIN, help="run folder name for E1 (e.g. ba_local)")
    args = parser.parse_args()

    out = args.out / "E1"
    out.mkdir(parents=True, exist_ok=True)
    print("E1:")
    sources = {seq: e1_table(args.runs, seq, args.variant, out) for seq in E1_COLUMNS}
    sources = {seq: s for seq, s in sources.items() if s is not None}
    (out / "sources.yaml").write_text(yaml.safe_dump(sources, sort_keys=False))


if __name__ == "__main__":
    main()
