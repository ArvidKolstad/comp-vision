"""Area labels from measurements: data/<seq>/segments.yaml from the hand labels plus two per-frame measures.

    uv run python scripts/auto_labels.py --seq flight_3

By eye, a fast spin past a white door looks like both a doorway and low texture, so the labels
that can be measured are measured, and only the rest is labelled by hand:
    rotation speed  angle between consecutive COLMAP camera poses / time between them (deg/s),
                    from the reference reconstruction, so independent of our SLAM;
    texture         mean Sobel gradient magnitude of the undistorted frame at 480 x 270,
                    smoothed over a few frames.
Each frame gets one label, the first rule that applies (thresholds in config labels:):
    1. high_rotation  rotation speed > rot_thr_deg_s for at least min_run_s (fast motion: small
                      baseline and motion blur, whatever is in view);
    2. the hand labels of data/<seq>/segments_manual.yaml (doorway, corridor, reflective,
       repetitive: what only the video shows);
    3. low_texture    texture < texture_thr for at least min_run_s;
    4. textured.
Leftover runs shorter than min_run_s join the run before them.
Frames without a COLMAP pose get no rotation speed, so rule 1 cannot apply there.
Writes data/<seq>/segments.yaml (with the rule in its header) and results/labels/<seq>.png
(both measures over the frame index, shaded by the new labels).
"""

import argparse
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import numpy as np
import yaml
from analyse_run import area_colour  # scripts/ is on sys.path when this file is run

from slam.evaluation import rotation_error_deg
from slam.io import load_segments, load_sequence

ROOT = Path(__file__).resolve().parents[1]  # the code/ folder, wherever the script is run from


def rotation_speed(colmap_frames, R, n_frames, fps, max_gap):
    """Rotation speed (deg/s) of every video frame. COLMAP registers every few frames; each pair of
    consecutive registered poses (frames a < b) gives
        speed = angle(R_a, R_b) * fps / (b - a)
    for the frames a..b. Pairs more than max_gap frames apart (unregistered frames in between)
    and frames outside COLMAP's range stay NaN."""
    out = np.full(n_frames, np.nan)
    for a in range(len(colmap_frames) - 1):
        f_a, f_b = colmap_frames[a], colmap_frames[a + 1]
        if f_b - f_a <= max_gap:
            out[f_a : f_b + 1] = rotation_error_deg(R[a + 1], R[a]) * fps / (f_b - f_a)
    return out


def texture(frames, size, smooth):
    """Mean gradient magnitude (Sobel) of each frame at the given size, smoothed over `smooth`
    frames. Plain surfaces (white doors, plywood) and blur give low values."""
    grad = []
    for _, path in frames:
        g = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_AREA)
        g = g.astype(np.float32)
        grad.append(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).mean())
    return np.convolve(grad, np.ones(smooth) / smooth, mode="same")


def long_runs(mask, min_len):
    """mask with every run of True shorter than min_len frames set to False (no flicker)."""
    out = np.zeros_like(mask)
    k = 0
    while k < len(mask):
        if mask[k]:
            end = k
            while end + 1 < len(mask) and mask[end + 1]:
                end += 1
            if end - k + 1 >= min_len:
                out[k : end + 1] = True
            k = end + 1
        else:
            k += 1
    return out


def label_frames(rot, tex, manual, n_frames, rot_thr, tex_thr, min_len):
    """One label per frame by the rules in the module docstring. manual: (name, first, last)."""
    labels = np.full(n_frames, "textured", dtype=object)
    labels[long_runs(tex < tex_thr, min_len)] = "low_texture"
    for name, first, last in manual:
        labels[first : last + 1] = name
    labels[long_runs(np.nan_to_num(rot) > rot_thr, min_len)] = "high_rotation"
    # A high_rotation run cutting into a hand label can leave a few frames of it between two
    # runs; such leftovers (shorter than min_len) join the run before them.
    for name, ranges in to_ranges(labels).items():
        for first, last in ranges:
            if last - first + 1 < min_len and first > 0:
                labels[first : last + 1] = labels[first - 1]
    return labels


def to_ranges(labels):
    """{name: [[first, last], ...]} from a per-frame label array."""
    out = {}
    start = 0
    for k in range(1, len(labels) + 1):
        if k == len(labels) or labels[k] != labels[start]:
            out.setdefault(labels[start], []).append([start, k - 1])
            start = k
    return out


def plot(rot, tex, labels, cfg, title, path):
    """Both measures over the frame index, shaded by the labels, with the thresholds."""
    colours = area_colour(labels)
    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    for ax in axes:
        for name, ranges in to_ranges(labels).items():
            for first, last in ranges:
                ax.axvspan(first, last + 1, color=colours[name], alpha=0.35, lw=0)
        ax.grid(alpha=0.3)
    axes[0].plot(rot, color="k", lw=0.8)
    axes[0].axhline(cfg["rot_thr_deg_s"], color="r", ls="--", lw=0.8)
    axes[0].set(ylabel="rotation speed [deg/s]\n(COLMAP)", title=title)
    axes[1].plot(tex, color="k", lw=0.8)
    axes[1].axhline(cfg["texture_thr"], color="r", ls="--", lw=0.8)
    axes[1].set(ylabel="texture (mean gradient)", xlabel="frame")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[n], alpha=0.5) for n in colours if n in set(labels)]
    axes[0].legend(handles, [n for n in colours if n in set(labels)], ncol=7, fontsize=8, loc="upper right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Area labels from hand labels plus measures.")
    parser.add_argument("--seq", required=True, help="folder under data/")
    parser.add_argument("--ref", type=Path, help="COLMAP folder (default results/colmap/<seq>)")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    lc, fps = cfg["labels"], cfg["evaluation"]["fps"]
    seq_dir = ROOT / "data" / args.seq
    frames = load_sequence(seq_dir)
    ref = np.load((args.ref or ROOT / "results" / "colmap" / args.seq) / "trajectory.npz")
    manual_path = seq_dir / "segments_manual.yaml"
    manual = load_segments(seq_dir, "segments_manual.yaml")

    rot = rotation_speed(ref["frames"], ref["R"], len(frames), fps, lc["max_gap_frames"])
    tex = texture(frames, tuple(lc["texture_size"]), lc["texture_smooth"])
    min_len = round(lc["min_run_s"] * fps)
    labels = label_frames(rot, tex, manual, len(frames), lc["rot_thr_deg_s"], lc["texture_thr"], min_len)

    header = (
        f"# Area types of {args.seq}, frame ranges inclusive. WRITTEN BY scripts/auto_labels.py:\n"
        f"# edit {manual_path.name} (doorway, corridor, reflective, repetitive) and re-run, not this file.\n"
        f"# Per frame, first rule that applies: high_rotation (COLMAP rotation > {lc['rot_thr_deg_s']} deg/s\n"
        f"# for >= {lc['min_run_s']} s), the hand labels, low_texture (mean gradient < {lc['texture_thr']}\n"
        f"# for >= {lc['min_run_s']} s), textured.\n"
    )
    body = "".join(f"{name}: {ranges}\n" for name, ranges in to_ranges(labels).items())
    (seq_dir / "segments.yaml").write_text(header + body)
    plot(rot, tex, labels, lc, f"{args.seq}: labels from measures + hand labels",
         ROOT / "results" / "labels" / f"{args.seq}.png")
    for name in dict.fromkeys(labels):
        n = int(np.sum(labels == name))
        print(f"{name:14s} {n:5d} frames ({n / fps:5.1f} s, {100 * n / len(labels):3.0f} %)")
    print(f"wrote {seq_dir / 'segments.yaml'} and results/labels/{args.seq}.png")


if __name__ == "__main__":
    main()
