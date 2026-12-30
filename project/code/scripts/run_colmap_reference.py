"""COLMAP reference reconstruction of a sequence (batch structure from motion, Schönberger & Frahm 2016).

    uv run python scripts/run_colmap_reference.py --seq tum_fr3_structure_texture_far

Every colmap.frame_step-th frame goes through SIFT extraction -> matching with geometric
verification -> incremental mapping (registration, triangulation, bundle adjustment). The camera is
fixed to our calibration K, so COLMAP and our SLAM differ only in the algorithm.
If COLMAP cannot connect all images it makes several models, each with its own origin and scale;
the largest one is the reference and the others are reported.
Writes results/colmap/<seq>/: database.db, sparse/<i>/ (every model), points.npz (3D points of the
reference model: X, track length, error), trajectory.npz (largest
model, common format: frames, R, t world-to-camera) and summary.yaml.
Paths come from the arguments and settings from the config, so the same script runs on Minerva.
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pycolmap
import yaml

from slam.io import (
    find_calibration,
    load_calibration,
    load_colmap_points,
    load_colmap_trajectory,
    load_sequence,
)

ROOT = (
    Path(__file__).resolve().parents[1]
)  # the code/ folder, wherever the script is run from


def main():
    parser = argparse.ArgumentParser(description="COLMAP reference reconstruction.")
    parser.add_argument(
        "--seq", required=True, help="folder name under the data folder"
    )
    parser.add_argument(
        "--calib", help="default: data/<seq>/calib.yaml, else the TUM camera"
    )
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--data-dir", default=ROOT / "data", type=Path)
    parser.add_argument("--out-dir", default=ROOT / "results" / "colmap", type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text())["colmap"]
    seq_dir = args.data_dir / args.seq
    K, _, _ = load_calibration(
        ROOT / (args.calib or find_calibration(seq_dir, "data/calib/tum_fr3.yaml"))
    )
    out = args.out_dir / args.seq
    out.mkdir(parents=True, exist_ok=True)
    # COLMAP adds to an existing database and model folder, so start from scratch each run.
    (out / "database.db").unlink(missing_ok=True)
    shutil.rmtree(out / "sparse", ignore_errors=True)
    (out / "sparse").mkdir()

    names = [str(path.relative_to(seq_dir)) for _, path in load_sequence(seq_dir)]
    used = names[:: cfg["frame_step"]]
    device = getattr(pycolmap.Device, cfg["device"])
    pycolmap.set_random_seed(cfg["seed"])
    db = out / "database.db"
    timings = {}

    # 1. SIFT in every image. One shared PINHOLE camera (fx, fy, cx, cy) = our K.
    tic = time.time()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = ",".join(
        str(v) for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    )
    pycolmap.extract_features(
        db,
        seq_dir,
        image_names=used,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        device=device,
    )
    timings["extract_s"] = time.time() - tic

    # 2. Match image pairs; each pair is verified with RANSAC on E / F / H (COLMAP default).
    # Guided matching: after verification, match the pair again but only near the epipolar
    # lines of the found geometry, so on repeated patterns (tiles, lace) a twin elsewhere in the
    # image no longer makes the ratio test reject the right match.
    tic = time.time()
    matching = pycolmap.FeatureMatchingOptions()
    matching.guided_matching = cfg["guided_matching"]
    if cfg["matching"] == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = cfg["overlap"]
        pairing.quadratic_overlap = True  # also match 2, 4, 8, ... steps ahead
        pycolmap.match_sequential(
            db, matching_options=matching, pairing_options=pairing, device=device
        )
    else:
        pycolmap.match_exhaustive(db, matching_options=matching, device=device)
    timings["match_s"] = time.time() - tic

    # 3. Incremental mapping. K stays fixed: bundle adjustment refines only poses and points.
    tic = time.time()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.random_seed = cfg["seed"]
    models = pycolmap.incremental_mapping(db, seq_dir, out / "sparse", opts)
    timings["mapping_s"] = time.time() - tic
    if not models:
        print("COLMAP could not reconstruct anything (no initial pair found).")
        return

    best = max(models, key=lambda i: models[i].num_reg_images())
    frames, R, t = load_colmap_trajectory(out / "sparse" / str(best), names)
    np.savez(out / "trajectory.npz", frames=frames, R=R, t=t)
    X, track, error = load_colmap_points(
        out / "sparse" / str(best)
    )  # for point-cloud accuracy (M4)
    np.savez(out / "points.npz", X=X, track=track, error=error)

    n_placed = sum(rec.num_reg_images() for rec in models.values())
    summary = {
        "images_used": len(used),
        "frame_step": cfg["frame_step"],
        "matching": cfg["matching"],
        "guided_matching": cfg["guided_matching"],
        "reference_model": best,
        "models": {
            int(i): {
                "images": rec.num_reg_images(),
                "points": rec.num_points3D(),
                "mean_reproj_err_px": float(rec.compute_mean_reprojection_error()),
            }
            for i, rec in models.items()
        },
        "images_not_placed": len(used) - n_placed,
        **{k: round(v, 1) for k, v in timings.items()},
    }
    (out / "summary.yaml").write_text(yaml.safe_dump(summary, sort_keys=False))
    print(yaml.safe_dump(summary, sort_keys=False))
    print(
        f"Reference: model {best}, {len(frames)}/{len(used)} images -> {out / 'trajectory.npz'}"
    )


if __name__ == "__main__":
    main()
