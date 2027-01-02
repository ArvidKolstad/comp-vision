"""Run the whole chain for several sequences and BA modes, one job at a time.

    uv run python scripts/run_all.py                              # flight_2 + flight_3, all BA modes
    uv run python scripts/run_all.py --seq flight_2 --steps analyse --force   # e.g. after new labels

Per sequence and BA mode: run_slam.py -> fuse_segments.py -> evaluate.py -> analyse_run.py, each as
its own process (a crash stops only that run, and there is one way to run each step). evaluate.py
and analyse_run.py run on the map and the fused map, each also with --final when BA is on (without
BA the final trajectory is the tracked one).
A step is skipped when its output folder has a finished run.yaml (status done for run_slam and
fuse_segments; evaluate.py and analyse_run.py only write it at the end); --force redoes it.
Each step's terminal output goes to stdout.log in its output folder. At the end a table of all
steps (status, seconds) is printed and saved as <out-root>/run_all_<date_time>.csv.
Refuses to start with uncommitted changes (--allow-dirty overrides), so every result in run.yaml
points to a commit that describes its code.
"""

import argparse
import csv
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from slam.io import run_result_dir

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from
STEPS = ["slam", "fuse", "eval", "analyse"]


def is_done(out):
    """A finished step: run.yaml exists, with status done if it has a status (run_slam, fuse)."""
    info = out / "run.yaml"
    if not info.exists():
        return False
    return yaml.safe_load(info.read_text()).get("status", "done") == "done"


def jobs(seq, ba, run, steps, config):
    """(step, output folder, command) for one run, in the order they must run."""
    script = lambda name: [sys.executable, str(ROOT / "scripts" / f"{name}.py")]
    cfg = ["--config", config]
    out = []
    if "slam" in steps:
        out.append(("slam", run, script("run_slam") + ["--seq", seq, "--ba", ba, "--out", str(run)] + cfg))
    if "fuse" in steps:
        out.append(("fuse", run / "fused", script("fuse_segments") + ["--run", str(run)] + cfg))
    finals = [False, True] if ba != "off" else [False]
    for step, kind, name in (("eval", "eval", "evaluate"), ("analyse", "analysis", "analyse_run")):
        if step not in steps:
            continue
        for fused in (False, True):
            for final in finals:
                flags = ["--fused"] * fused + ["--final"] * final
                out.append((step, run_result_dir(run, fused, final, kind),
                            script(name) + ["--run", str(run)] + flags + cfg))
    return out


def main():
    parser = argparse.ArgumentParser(description="The whole chain for several runs, one at a time.")
    parser.add_argument("--seq", nargs="+", default=["flight_2", "flight_3"])
    parser.add_argument("--ba", nargs="+", default=["off", "local", "local+global"],
                        choices=["off", "local", "local+global"])
    parser.add_argument("--steps", nargs="+", default=STEPS, choices=STEPS)
    parser.add_argument("--out-root", type=Path, default=ROOT / "results" / "runs",
                        help="runs go to <out-root>/<seq>/ba_<mode>/")
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--force", action="store_true", help="redo steps that are already done")
    parser.add_argument("--dry-run", action="store_true", help="only print what would run")
    parser.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes")
    args = parser.parse_args()

    missing = [seq for seq in args.seq if not (ROOT / "data" / seq).is_dir()]
    if missing:
        raise SystemExit(f"no folder under data/ for: {' '.join(missing)}")
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    if dirty and not (args.allow_dirty or args.dry_run):
        raise SystemExit(f"uncommitted changes (commit first, or --allow-dirty):\n{dirty}")

    todo = [(seq, ba, *job) for seq in args.seq for ba in args.ba
            for job in jobs(seq, ba, args.out_root / seq / f"ba_{ba}", args.steps, args.config)]
    rows = []
    for i, (seq, ba, step, out, cmd) in enumerate(todo, 1):
        row = {"seq": seq, "ba": ba, "step": step, "out": str(out), "status": "", "seconds": ""}
        rows.append(row)
        if is_done(out) and not args.force:
            row["status"] = "skipped (done)"
            continue
        print(f"[{i}/{len(todo)}] {seq} ba_{ba} {step}: {out}", flush=True)
        if args.dry_run:
            row["status"] = "would run"
            print("   ", " ".join(cmd))
            continue
        # A step reads the output of the steps whose folder contains its own (run_slam's run folder,
        # fuse's fused/): skip it if one of those failed in this batch.
        if any(r["status"].startswith("failed") and Path(r["out"]) in out.parents for r in rows[:-1]):
            row["status"] = "not run (earlier step failed)"
            continue
        out.mkdir(parents=True, exist_ok=True)
        # An old finished run.yaml would mark this step done even if the redo fails.
        (out / "run.yaml").unlink(missing_ok=True)
        tic = time.perf_counter()
        with open(out / "stdout.log", "w") as log:
            code = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT).returncode
        row["seconds"] = round(time.perf_counter() - tic, 1)
        row["status"] = "done" if code == 0 else f"failed (exit {code}, see stdout.log)"
        print(f"    {row['status']} in {row['seconds']} s", flush=True)

    print(f"\n{'seq':10s} {'ba':14s} {'step':8s} {'status':36s} seconds  out")
    for r in rows:
        print(f"{r['seq']:10s} {r['ba']:14s} {r['step']:8s} {r['status']:36s} {str(r['seconds']):7s}  {r['out']}")
    if not args.dry_run:
        path = args.out_root / f"run_all_{datetime.now():%Y-%m-%d_%H%M%S}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
