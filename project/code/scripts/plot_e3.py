"""E3 figure: ATE error and scale ratio of several runs against one reference.

    uv run python scripts/plot_e3.py --ref tum:tum_fr3_structure_texture_far \\
        --run "BA off=results/E3/ba_off/map.npz" \\
        --run "local BA=results/E3/ba_local/map.npz:final" --out results/E3/fig_e3

--run takes "label=path", with ":final" for the trajectory after BA (see run_slam.py). --ref is as
in evaluate.py (an .npz or tum:<seq>). Every run is aligned to the reference with its own Sim(3).
The scale ratio uses longer windows than evaluate.py (--window-s), because 1 s windows are too
noisy to see a trend. Writes <out>.pdf (for the report) and <out>.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only write image files, no window
import matplotlib.pyplot as plt
import yaml

from evaluate import load_trajectory  # scripts/ is on sys.path when this file is run
from slam.evaluation import ate, camera_centres, match_frames, rpe

ROOT = Path(__file__).resolve().parents[1]
REF_COLOUR = "#3d3d3a"
RUN_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # fixed categorical order


def main():
    parser = argparse.ArgumentParser(description="E3 figure: several runs vs one reference.")
    parser.add_argument("--ref", required=True)
    parser.add_argument("--run", action="append", required=True, help='"label=path[:final]"')
    parser.add_argument("--out", required=True, type=Path, help="output path without extension")
    parser.add_argument("--window-s", type=float, help="override config evaluation.plot_scale_window_s")
    parser.add_argument("--units-scale", type=float, help="multiply reference units by this (to metres)")
    parser.add_argument("--config", default="config/default.yaml")
    args = parser.parse_args()

    ec = yaml.safe_load((ROOT / args.config).read_text())["evaluation"]
    fps, window_s = ec["fps"], args.window_s or ec["plot_scale_window_s"]
    u = args.units_scale or 1.0
    unit = "cm" if (args.units_scale or args.ref.startswith("tum:")) else "ref. units"
    to_unit = 100 * u if unit == "cm" else 1.0
    f_ref, R_ref, t_ref = load_trajectory(args.ref)

    # No top view: at report size, cm errors on a path of metres are invisible (all lines overlap).
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4))
    for colour, spec in zip(RUN_COLOURS, args.run):
        label, path = spec.split("=", 1)
        final = path.endswith(":final")
        f_est, R_est, t_est = load_trajectory(path.removesuffix(":final"), final)
        ie, ir = match_frames(f_est, f_ref)
        frames = f_est[ie]
        C_est, C_ref = camera_centres(R_est[ie], t_est[ie]), camera_centres(R_ref[ir], t_ref[ir])
        a = ate(C_est, C_ref)
        w = rpe(frames, R_est[ie], t_est[ie], R_ref[ir], t_ref[ir], round(fps * window_s), a["s"])

        # (a) ATE error per frame, (b) scale ratio per window.
        axes[0].plot(frames, to_unit * a["errors"], color=colour, lw=1.0,
                     label=f"{label} (ATE RMSE {to_unit * a['rmse']:.1f} {unit})")
        axes[1].plot(w["frame"], w["scale_ratio"], color=colour, lw=1.0)

    axes[0].set(title="(a) Position error after Sim(3) alignment", xlabel="frame",
                ylabel=f"ATE error [{unit}]")
    axes[1].axhline(1.0, color=REF_COLOUR, lw=0.8, ls="--")
    axes[1].set(title=f"(b) Scale ratio over {window_s:g} s windows (1 = no scale drift)",
                xlabel="frame (window start)", ylabel="ours / reference")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(args.run), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"))
    fig.savefig(args.out.with_suffix(".png"), dpi=200)
    print(f"-> {args.out}.pdf / .png")


if __name__ == "__main__":
    main()
