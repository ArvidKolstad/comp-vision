# Indoor monocular SLAM (EEN020 project)

Offline, causal monocular SLAM on a phone video: SIFT features, two-view initialisation, PnP
tracking with own Levenberg–Marquardt refinement, keyframe mapping, local bundle adjustment
(own LM with a Schur complement), relocalisation and re-initialisation after a tracking loss.
Evaluated against a COLMAP reconstruction of the same frames, overall and per area type (white
wall, doorway, repetitive pattern, ...). Project plan and conventions: `CLAUDE.md`.

## Install

```bash
uv sync                  # Python 3.13, dependencies from pyproject.toml / uv.lock
uv run pytest -q         # synthetic-scene tests, a few seconds
```

`pycolmap-cuda12` runs COLMAP on the GPU when CUDA is available (`colmap.device: auto`).

## Data layout

```
data/calib/dji_neo2_1080p.yaml K + distortion of the drone camera (scripts/calibrate.py)
data/calib/tum_fr3.yaml        TUM camera (fallback when a sequence has no calib.yaml)
data/<seq>/<seq>.mov           the video (git-ignored)
data/<seq>/frames/, frames.txt undistorted frames + list   (scripts/extract_frames.py)
data/<seq>/calib.yaml          K of the undistorted frames (written with the frames)
data/<seq>/segments_manual.yaml hand labels: doorway, corridor, reflective, repetitive
data/<seq>/segments.yaml       area labels per frame range (scripts/auto_labels.py, do not edit)
data/<seq>/cache/              SIFT features per parameter set (automatic)
```

TUM RGB-D sequences (`rgb.txt` + `groundtruth.txt`) can be put in `data/<seq>/` as they are.

## Running a recorded video, step by step

Every setting is in `config/default.yaml`; command-line options only override it.

```bash
# 1. Calibration (once per camera setting): board image, film it, calibrate
uv run python scripts/calibrate.py --make-board board.png
uv run python scripts/calibrate.py --video data/calib/checkerboard.mov --square-mm <measured>
#    -> data/calib/iphone16.yaml; check RMS < 0.5 px and the .coverage.png / .preview.jpg next to it

# 2. Video -> undistorted frames, frames.txt, calib.yaml
uv run python scripts/extract_frames.py --video data/kitchen/kitchen.mov --seq kitchen

# 3. Hand labels (what only the video shows): write data/kitchen/segments_manual.yaml, e.g.
#       doorway:  [[1200, 1290], [2650, 2730]]   # passing through a door frame (not a spin past it)
#       corridor: [[340, 520]]
#    (reflective, repetitive likewise); high_rotation and low_texture are measured in step 5b

# 4. SLAM                                  -> results/runs/kitchen/ba_<mode>/ (--ba off / local / local+global)
uv run python scripts/run_slam.py --seq kitchen --ba local

# 4b. Optional: fuse map segments that see the same place -> <run>/fused/ (map_fused.npz, fusion.yaml)
#     (map.npz stays unfused; E1, E3 and E4 use map.npz)
uv run python scripts/fuse_segments.py --run results/runs/kitchen/ba_local

# 5. COLMAP reference (independent of step 4). The evaluation reference (config evaluation.reference)
#    is the exhaustive one, every 6th frame -> results/colmap_exhaustive/kitchen/
uv run python scripts/run_colmap_reference.py --seq kitchen --config config/colmap_exhaustive.yaml \
    --out-dir results/colmap_exhaustive
#    sequential, every 3rd frame (denser poses for the rotation speed in 5b) -> results/colmap/kitchen/
uv run python scripts/run_colmap_reference.py --seq kitchen

# 5b. Area labels: hand labels + measures -> data/kitchen/segments.yaml, results/labels/kitchen.png
#     high_rotation = COLMAP rotation > 40 deg/s, low_texture = mean image gradient < 30 (config labels:)
uv run python scripts/auto_labels.py --seq kitchen
uv run python scripts/view_segments.py --seq kitchen      # check the borders

# 6. Trajectory metrics: ATE, RPE, scale ratio, drift, loop gap, per segment -> <run>/[fused/]eval[_final]/
uv run python scripts/evaluate.py --run results/runs/kitchen/ba_local [--fused] [--final]

# 7. Failure analysis per area: point-cloud accuracy, per-area table, theory link
#    -> <run>/[fused/]analysis[_final]/
uv run python scripts/analyse_run.py --run results/runs/kitchen/ba_local [--fused] [--final]
```

Steps 4, 4b, 6 and 7 for several sequences and BA modes, one job at a time (skips finished steps;
`--force` redoes them, `--steps analyse` only one step, `--dry-run` lists the jobs):

```bash
uv run python scripts/run_all.py --seq flight_2 flight_3 --ba off local local+global
```

Every output folder of steps 4, 4b, 6 and 7 gets a `run.yaml`: the command, date, git commit
(`git_dirty: true` = uncommitted changes), the input paths and the config as used.

```
results/runs/<seq>/ba_<mode>/
├── run.yaml, map.npz, segments.pkl, log.csv, plots       # run_slam.py
├── eval/  eval_final/  analysis/  analysis_final/         # as tracked / final trajectory
└── fused/                                                 # fuse_segments.py
    ├── run.yaml, map_fused.npz, fusion.yaml
    └── eval/  eval_final/  analysis/  analysis_final/
```

If step 4 finds no initial pair, `scripts/init_demo.py --seq kitchen` shows every tried pair and
why it was rejected.

### What each step writes

| Script | Output | Read by |
|---|---|---|
| `calibrate.py` | `data/calib/dji_neo2_1080p.yaml` | `extract_frames.py` |
| `extract_frames.py` | `data/<seq>/frames/`, `frames.txt`, `calib.yaml` | everything below |
| `run_slam.py` | `log.csv` (one row per frame), `map.npz` (trajectories, keyframes, points), `diagnostics.png`, `trajectory*.png` (TUM only), `map_3d*.png` | `evaluate.py`, `analyse_run.py`, `plot_e3.py` |
| `fuse_segments.py` | `fused/map_fused.npz`, `fused/fusion.yaml` (in the run folder) | `evaluate.py --fused`, `analyse_run.py --fused` |
| `run_colmap_reference.py` | `trajectory.npz`, `points.npz`, `sparse/`, `summary.yaml` | `evaluate.py`, `analyse_run.py`, `auto_labels.py` |
| `auto_labels.py` | `data/<seq>/segments.yaml`, `results/labels/<seq>.png` | `analyse_run.py`, `view_segments.py` |
| `evaluate.py` | `metrics.csv`, `per_frame.csv`, `per_window.csv`, `trajectory.png`, `errors.png` | report |
| `analyse_run.py` | `metrics.yaml`, `per_area.csv`, figures, `.ply` clouds | report |

### Two trajectories in `map.npz`

`R`, `t` are the poses **as tracked** (what a live system knew at that moment); `final_R`,
`final_t` re-attach every frame to its keyframe's **final, BA-refined** pose. `evaluate.py` and
`analyse_run.py` use the tracked ones by default and the final ones with `--final`; without BA
they are identical. After a tracking loss the run continues in a new **segment** (new map, own
origin and scale); evaluation aligns each segment separately.

## Experiments

```bash
# E3: bundle adjustment off / local / local+global
uv run python scripts/run_slam.py --seq <seq> --ba off       # and --ba local, --ba local+global
uv run python scripts/plot_e3.py --ref results/colmap_exhaustive/<seq>/trajectory.npz \
    --run "BA off=results/runs/<seq>/ba_off/map.npz" \
    --run "local BA=results/runs/<seq>/ba_local/map.npz:final" --out results/experiments/E3/fig_e3_<seq>
```

Development checks on TUM (has ground truth): `--ref tum:<seq>` in `evaluate.py` and
`plot_e3.py`; `scripts/track_demo.py` tracks against a fixed two-view map.

## Code map (`src/slam/`)

| Module | Job |
|---|---|
| `io.py` | frame lists, calibration, TUM / COLMAP loaders, `segments.yaml`, video -> frames |
| `calibration.py` | checkerboard calibration (Zhang, via OpenCV) |
| `features.py` | SIFT (+ RootSIFT, grid), ratio-test + mutual matching, feature cache |
| `geometry.py` | DLT triangulation, Sampson error, E (OpenCV USAC), pose from E (own) |
| `initialisation.py` | two-view pair test (H/E ratio, cheirality, parallax), sliding `InitSearch` |
| `map.py` | keyframes, map points and their two-way links, covisibility |
| `tracking.py` | per-frame pose: local map -> matching -> PnP RANSAC -> own LM, re-classify |
| `mapping.py` | keyframe rule, linking tracked points, triangulating new points |
| `lm.py` | generic Levenberg–Marquardt (residual / Jacobian / update / solver as functions) |
| `bundle_adjustment.py` | pose refinement, BA residuals + sparse Jacobian, Schur solve, local BA |
| `relocalisation.py` | rank all keyframes, verify the best with PnP + LM |
| `evaluation.py` | Umeyama Sim(3), ATE / RPE / drift / loop gap, point-cloud accuracy, per-area stats |

`scripts/run_slam.py` holds the per-frame state machine (`SlamRun`: track -> relocalise ->
lost -> search -> new segment) and writes the outputs.
