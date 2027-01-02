# Project: SLAM Implementation for Exploring 3D Modelling Indoors

Individual project in the Computer Vision course EEN020 at Chalmers (examiner: Fredrik Kahl),
track A "own-designed project", target grade 4.

> **Source of truth:** the approved proposal in `../planning-report/main.tex`. If anything in this
> file conflicts with the proposal, **the proposal wins**. Parts of this file that go beyond the
> proposal are kept as optional ideas and are marked as such.
> The proposal is followed in spirit, not to the letter. Rule for components: use a library where
> it gives a clear speed win, otherwise implement it myself.

- **Proposal:** approved by the examiner.
- **Final deadline (report + code):** Sunday 10 January 2027, 23:59
- **AI use:** Claude Code is allowed because it is declared in the proposal. **I must understand
  and be able to explain every line of code I submit** (possibly in an oral exam).

---

## How to work with me (instructions for Claude Code)

1. **Explain before you write.** Before you write a new module, give a short plan: what it does,
   the math behind it, and how it fits the pipeline. Wait for my OK on anything non-trivial.
2. **Small steps.** One module or function at a time. No large code dumps across many files.
3. **Clarity over performance.** Use plain NumPy and short functions. Put the key equation in each
   docstring (e.g. the triangulation DLT system, the epipolar constraint). Comment the _why_, not the _what_.
4. **Respect the "own implementation" list below.** Never silently replace one of those components
   with an OpenCV or library call. Library versions may be used **only as a cross-check** in tests.
5. **Test with synthetic data first.** Each geometric function gets a test on a synthetic scene with
   known cameras and points (with and without noise and outliers) before it is used on real data.
6. **Suggest a sanity-check visualisation** after each step (matches, triangulated points + cameras,
   trajectory plot, reprojection overlay).
7. **Ask before adding dependencies.** Keep the environment small.
8. **Reproducibility:** fix random seeds (`np.random.seed`), keep all parameters in a config file,
   and cache intermediate results (features, matches) to disk.
9. If something I ask for is a bad idea or will not fit the timeline, say so.

---

## Goal and research question

**Main goal:** implement an offline SLAM pipeline that turns a filmed video into a 3D model of a
room (sparse point cloud) and, at the same time, tracks the camera's position in that space.

> **Research question: How do aspects like flat, plain surfaces or doorways affect the model,
> where in the model does it fail and why, and what methods could be used to combat these problems?**

Specific hypotheses to test:

- Textureless areas (white walls), reflective surfaces (mirrors, windows) and repetitive patterns
  (tiles, radiators) cause low inlier ratios, tracking loss and drift.
- Doorways and turning on the spot (small baseline) make triangulation poorly conditioned and
  cause scale drift.
- ~~A learned dense matcher (RoMa v2) improves tracking in textureless areas, but may produce
  confident false matches on repetitive patterns.~~ **Dropped 30 Dec** (time; replaced by segment
  fusion, see Experiments). Mention as future work.
- Tracking loss in hard areas splits the map into segments; joining segments that see the same
  place (segment fusion) gives one consistent map again.
- Local bundle adjustment (Levenberg–Marquardt) reduces scale drift compared with pure
  frame-to-frame tracking.

**Approach (from the proposal):** first build a working SLAM pipeline (SIFT, RANSAC, and, if needed,
camera + 3D point refinement with Levenberg–Marquardt). Then identify the problematic areas of the
model, and, depending on the time left, apply known fixes to some of them (e.g. RoMa v2 instead of
SIFT, local bundle adjustment against scale drift). **Chosen fixes:** local BA (E3) and offline
segment fusion (instead of RoMa v2, which the proposal only named as an example).

**Expected outcome:** a complete SLAM pipeline that creates a recognisable 3D model of the room
geometry, with a camera trajectory that diverges only a small amount from the COLMAP reference.

---

## Scope

**In scope**

- Offline processing of a recorded video (DJI Neo 2 drone; the proposal said iPhone), done **causally**: frame _k_ may only use
  frames 0…k. This simulates live SLAM without needing to run in real time.
- Sparse 3D model (points + keyframes) and the camera trajectory.
- A short video going between 2 rooms (e.g. kitchen → hallway), starting and ending in the same
  place (to measure drift). Recorded: a drone flight through several rooms of a house (flight_3).
- Evaluation against a COLMAP batch reconstruction (both the trajectory and the 3D points).
- Failure analysis per area: visual inspection and heatmaps.

**Out of scope**

- Real-time performance, a phone app, a game engine.
- Loop closure / pose-graph optimisation (E6): decide at M5 (~2 Jan); recommended 30 Dec: skip, as
  future work. Relocalisation and offline segment fusion are done; fusion reuses the loop-closure
  machinery (see Pipeline step 10) but writes its own file, so E1–E4 keep the loop gap.
- The whole house.

**Stretch goal (only if everything else is done)**

- Dense mesh of one room: COLMAP dense MVS on the keyframes + Poisson meshing in Open3D.

---

## Optional extensions (not in the approved proposal)

Kept from an earlier plan; only do these if the core project is done and there is time left.

- **AR overlay:** a virtual cube anchored on a detected plane (e.g. a tabletop), rendered into
  every frame. Pipeline steps:
  1. **Plane detection:** sequential RANSAC planes on the map points, then cluster the inliers
     spatially to separate coplanar surfaces. Extent = convex hull of the inliers projected onto the plane.
  2. **AR anchor:** click a pixel on the table in a chosen frame, cast a ray through it, intersect the
     ray with the plane, and place the cube's base there, aligned with the plane normal.
  3. **Rendering:** project the cube's 3D vertices with each frame's pose and draw the edges/faces
     with OpenCV. Write an output video.
- **AR stability metric:** pixel distance between the projected cube anchor and the detected ArUco
  marker centre, over time (mean, max, drift rate).
- **ArUco markers** (also useful without AR, for metric scale): print 2–3 markers of known size.
  Place one where the AR cube would sit and keep them out of the "hard" test areas, because markers
  add texture.

---

## Hardware and data

- **Laptop:** Linux, NVIDIA RTX 4060 Laptop GPU (8 GB VRAM). Main development machine;
  the core SLAM pipeline (NumPy/SciPy) runs here.
- **Chalmers Minerva cluster (CSE):** for heavy batch jobs only. These are the COLMAP reference
  reconstructions and the dense-mesh stretch goal (COLMAP has so far run fine on the laptop GPU).
  Keep scripts for these jobs runnable both locally and on the cluster (paths and device from the config),
  and write results to files that are copied back for evaluation. Exact GPU types and queue system: TBD.
- **Camera (changed 22 Dec, the proposal said iPhone 16):** DJI Neo 2 drone, 1080p, 29.97 fps,
  FOV Linear, stabilisation EIS RockSteady **on** (it crops and shifts the image, which changes the
  effective intrinsics: a limitation for the report). Calibrated at the same settings.
- **Calibration:** checkerboard **video** recorded with the same settings, then
  `cv2.calibrateCamera` on extracted frames (k1, k2 only): `data/calib/dji_neo2_1080p.yaml`
  (RMS ~0.12 px; image edges/corners were not covered, so distortion there is extrapolated).
  `data/<seq>/calib.yaml` is the camera of the undistorted frames.
- **Metric scale (optional):** ArUco markers of known size (see optional extensions) or
  tape-measured room dimensions.
- **Sequences:** `flight_3` (main hard sequence: house with wallpaper, white doors, doorways,
  tiles, mirror/window; the drone sees itself in the mirror around frame 3000), `flight_2`; `flight_1`
  (**not used in the experiments**, 2 Jan: many fast spins, 14 % of frames high_rotation, and COLMAP
  itself splits it into ≥ 4 models, so no good reference; only a qualitative failure example); `radomia_test1` (iPhone dry run, 18 Dec); TUM fr3
  sequences for development (ground truth). `flight_3_cut` = flight_3 run up to before the mirror.
- Area labels per frame in `data/<seq>/segments.yaml`, so that metrics can be reported per area type.
  **Written by `scripts/auto_labels.py`, not by hand** (30 Dec: by eye, a fast spin past a white door
  looked like both a doorway and low texture). One label per frame, the first rule that applies:
  1. `high_rotation`: COLMAP rotation speed > 40 °/s for ≥ 0.5 s (measured);
  2. hand labels from `data/<seq>/segments_manual.yaml`, what only the video shows: `doorway`
     (passing through a door frame into the next room; an open door in view or a spin past a door
     frame is not one), `corridor` (flying along a long narrow corridor; kept apart from doorway),
     `reflective`, `repetitive`;
  3. `low_texture`: mean image gradient < 30 for ≥ 0.5 s (measured);
  4. `textured` (control).
  Thresholds in config `labels:`; plot of both measures in `results/labels/<seq>.png`. Labelled:
  flight_3, flight_2 (three of its doorways still to check in the video). Thumbnails cannot tell a
  spin from a doorway, so doorways come from watching the video.

---

## Pipeline

All poses are stored **world-to-camera**: `x_cam = R @ X + t`, `P = K [R | t]`,
camera centre `C = -R.T @ t`. Work in **normalised image coordinates** (`K^-1 x`) inside the
geometry, and convert pixel thresholds to normalised units (`thr / f`).

Point convention (as in the EEN020 course): 3D points homogeneous `(4, N)`, 2D points homogeneous
`(3, N)`, last coordinate = 1 (`pflat` after every operation that can change it). In LM/BA each
point is parametrised with 3 numbers (a homogeneous 4-vector has an extra scale freedom).

1. **Frame extraction:** read the video, undistort the frames, optionally subsample (every n-th frame).
2. **Features + matching:** SIFT (OpenCV) + nearest-neighbour matching with Lowe's ratio test.
   Features are cached to disk (`data/<seq>/cache/`).
3. **Initialisation:** choose two frames with enough baseline (median parallax above a threshold),
   estimate E with `cv2.findEssentialMat` (RANSAC + 5-point, normalised coordinates with K = I,
   threshold `thr_px / f`), decompose into (R, t) using cheirality,
   triangulate the inliers, and fix the scale (e.g. median depth = 1, or the ArUco size).
4. **Tracking (each new frame):** match against the descriptors of recently seen map points
   → 2D–3D correspondences → robust pose with `cv2.solvePnPRansac`
   → nonlinear refinement of the pose with **own Levenberg–Marquardt** (minimise reprojection error).
   Log: number of matches, inlier ratio, reprojection error, tracking success.
5. **Keyframe decision:** add a keyframe when tracked points drop below X % or parallax exceeds a threshold.
6. **Mapping:** triangulate new points between the new keyframe and earlier keyframes. Reject points
   with a small triangulation angle, negative depth, or high reprojection error.
7. **Refinement / local bundle adjustment:** camera + 3D point refinement with **own
   Levenberg–Marquardt** over the last N keyframes and their points: analytic Jacobian (checked
   against finite differences), sparse normal equations (`scipy.sparse` or Schur complement),
   rotation update `R ← exp([δω]×) R`, gauge fixed by holding the oldest keyframe(s) constant,
   robust (Huber) loss via IRLS. First used "if needed" to get the pipeline working, later
   evaluated as a fix for scale drift. Must be switchable on/off for experiments.
8. **Tracking loss handling:** relocalisation against all keyframes of the current map
   (`relocalisation.py`); if that fails for `run.max_lost` frames, re-initialise a new map segment
   (own world frame and scale) and report it.
9. **Failure analysis per area:** colour the point cloud and the trajectory by per-frame diagnostics
   (inlier count, number of good points, reprojection error, error vs. COLMAP), and make heatmaps
   to locate the problematic areas.

10. **Segment fusion (offline, after the run; not in the proposal, replaces RoMa v2):**
    `scripts/fuse_segments.py` on the run's `segments.pkl`. For each later segment j against each
    earlier fused map i: relocalise every keyframe of j in i → 3D–3D point pairs → Sim(3)
    `X_i = s R X_j + t` by RANSAC Umeyama with inliers by reprojection error in both maps (4 px);
    join only with ≥ 50 agreeing pairs from ≥ 2 keyframes (a wrong join is worse than a missed
    one). Then move j's keyframes/points/frame poses into i, merge the paired duplicates
    (`Map.merge_points`) and run one global BA. Writes `map_fused.npz` + `fusion.yaml`;
    `map.npz` stays unfused (E1–E4 use it). Code in `src/slam/merging.py`.

(Former steps for planes, AR anchor and rendering: see "Optional extensions".)

**Design rules for a later loop closure** (cheap now, makes E6 an add-on instead of a rewrite):

1. **Keep every keyframe** with its pose, SIFT descriptors and observations; never discard old ones,
   even though local BA only uses the last N.
2. **Generic LM solver** (residual + Jacobian functions passed in), so it can be reused for
   Sim(3) pose-graph optimisation.
3. **Umeyama Sim(3) alignment as a reusable function**, not only inside the evaluation code
   (needed for the loop transform, estimated with RANSAC on matched 3D points).
4. **Map points store references to the keyframes that observe them**, so duplicated points can be
   merged after a loop is detected.

Loop closure parts, if E6 is done: detection (brute-force SIFT matching of the current keyframe
against all old keyframes + geometric verification with E/RANSAC), loop transform as Sim(3)
because monocular scale drifts (Strasdat et al. 2010), correction by Sim(3) pose-graph
optimisation with own LM, then map-point fusion and optional global BA.

---

## Own implementation vs. off-the-shelf

| Component                                                                 | Own implementation | Library allowed                                     |
| ------------------------------------------------------------------------- | ------------------ | --------------------------------------------------- |
| Essential matrix with RANSAC (5-point)                                    | –                  | OpenCV `findEssentialMat`                           |
| (R, t) from E + cheirality                                                | ✅                 | cross-check only                                    |
| Triangulation (DLT)                                                       | ✅                 | cross-check only                                    |
| Robust pose from 2D–3D (RANSAC + minimal solver)                          | –                  | OpenCV `solvePnPRansac`                             |
| Levenberg–Marquardt solver (generic, reused below)                        | ✅                 | `scipy.optimize.least_squares` cross-check/fallback |
| Pose refinement + local bundle adjustment (residuals, Jacobian, sparsity) | ✅                 | `scipy.optimize.least_squares` cross-check/fallback |
| Keyframe logic, map management                                            | ✅                 | –                                                   |
| Trajectory/point-cloud alignment (Umeyama, Sim(3)) + metrics              | ✅                 | –                                                   |
| Relocalisation, segment fusion (Sim(3) RANSAC, map join, point merging)    | ✅                 | –                                                   |
| Heatmaps / failure analysis                                               | ✅                 | matplotlib, Open3D for display                      |
| Plane RANSAC, clustering, ray–plane intersection (optional)               | ✅                 | –                                                   |
| Cube projection and rendering (optional)                                  | ✅                 | OpenCV drawing functions                            |
| SIFT detection/description                                                | –                  | OpenCV                                              |
| Camera calibration, ArUco detection                                       | –                  | OpenCV                                              |
| Reference reconstruction                                                  | –                  | COLMAP / pycolmap                                   |
| 3D visualisation, meshing                                                 | –                  | Open3D                                              |

The LM solver is my own because no library gives a clear speed win, and it is the core of
experiment E3. If M3 runs late, `scipy.optimize.least_squares` may be used as the solver for the experiments
(residuals and Jacobian still my own); this must then be stated in the report.

---

## Evaluation

**Reference:** COLMAP run in batch on the same frames (e.g. every 3rd–5th frame) gives the reference
trajectory and 3D model. Align my trajectory to it with Sim(3) (Umeyama), because monocular scale is
unknown. Note that COLMAP may itself fail in the hardest segments; report this honestly.

Metrics (overall **and per segment type**):

- **3D model accuracy:** after Sim(3) alignment, distance from each of my 3D points to the nearest
  COLMAP point; reported per area and shown as a coloured point cloud.
- **Heatmaps + visual inspection:** accuracy and number of good points per area, to find where the
  model fails.
- **ATE** (absolute trajectory error) after Sim(3) alignment; **RPE** (relative pose error) per
  second of motion.
- **Scale drift:** the ratio of my segment lengths to COLMAP's, over time.
- **Tracking robustness:** % frames tracked, number and location of tracking losses.
- **Per-frame diagnostics:** number of matches, RANSAC inlier ratio, mean reprojection error,
  number of tracked map points, plotted over the frame index with segment shading.
- **Loop gap:** the sequence starts and ends at the same place; the distance between the first and
  last camera position (in metres if a metric scale is available, e.g. ArUco or tape measure).
- **Theory link:** compare the measured depth error with the error predicted from the triangulation
  angle / baseline.
- **AR stability (optional):** see "Optional extensions".

---

## Experiments

E2 and E3 are the "fixes", applied after the problem areas have been identified (E1).
E2 was SIFT vs. RoMa v2 in the proposal; replaced 30 Dec by segment fusion.

| ID            | What varies                                                                        | Purpose                                                                        |
| ------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| E1            | Area type (segments)                                                               | Which parts of a home are hard, and why (inlier ratio, triangulation angle)    |
| E2            | Segment fusion off / on (`map.npz` vs `map_fused.npz`)                              | How many segments join, ATE with one Sim(3), point-cloud accuracy (flights 2–3) |
| E3            | Local BA (LM) on / off                                                             | How much does BA reduce scale drift?                                           |
| E4            | Frames per second used for mapping/localisation (subsampling, keyframe thresholds) | Baseline vs. tracking continuity trade-off                                     |
| E5 (optional) | Capture strategy at doorways                                                       | Does "bridging" motion prevent tracking loss?                                  |
| E6 (optional) | Loop closure on / off (decide at M5; recommended: skip)                            | How much of the loop gap / drift does loop closure remove?                     |

Fusion can join the last segment onto the first, which closes the loop and removes the loop gap
used to measure drift, so E1, E3 and E4 always use the unfused `map.npz`.

Every experiment: same input frames, fixed seed, results saved as CSV + plots in `results/<exp_id>/`.

---

## Repository structure

```
code/
├── CLAUDE.md               # this file
├── README.md               # how to install and run
├── config/
│   └── default.yaml        # all thresholds and parameters
├── data/
│   ├── calib/              # K, distortion
│   └── <sequence>/         # extracted frames, calib.yaml, segments_manual.yaml, segments.yaml
├── src/slam/
│   ├── io.py               # video/frame loading, undistortion
│   ├── calibration.py      # checkerboard calibration (Zhang 2000 via OpenCV), board image
│   ├── features.py         # SIFT (RootSIFT, grid), matching, caching
│   ├── geometry.py         # E estimation, pose from E, triangulation, robust pose
│   ├── initialisation.py   # two-view initialisation: pair test (E vs H, parallax, cheirality), scale
│   ├── lm.py               # generic Levenberg–Marquardt solver
│   ├── map.py              # keyframes, map points, observations, merge_points, save/load segments
│   ├── tracking.py         # per-frame tracking loop
│   ├── mapping.py          # keyframe decision, linking tracked points, triangulating new points
│   ├── relocalisation.py   # tracking loss: rank keyframes, verify with PnP (also E6 loop detection)
│   ├── merging.py          # segment fusion: overlap, Sim(3) between two maps, joining them
│   ├── bundle_adjustment.py  # residuals, Jacobians, sparsity for pose refinement + local BA
│   ├── evaluation.py       # Umeyama, ATE/RPE, point-cloud accuracy, heatmaps, plots
│   ├── planes.py           # (optional, not written) plane RANSAC, clustering, ray–plane intersection
│   └── render.py           # (optional, not written) AR cube rendering, output video
├── scripts/                # run chain in README.md
│   ├── calibrate.py
│   ├── extract_frames.py   # video -> undistorted frames, frames.txt, calib.yaml
│   ├── auto_labels.py      # area labels: hand labels + rotation speed / texture -> segments.yaml
│   ├── view_segments.py    # step through a sequence with its area labels
│   ├── init_demo.py        # M1: two-view initialisation on a TUM sequence + plots + ground-truth check
│   ├── track_demo.py       # M2: tracking against a fixed initial map
│   ├── run_slam.py         # main entry: map.npz, segments.pkl, log.csv, plots
│   ├── fuse_segments.py    # segment fusion after the run: map_fused.npz, fusion.yaml
│   ├── run_colmap_reference.py
│   ├── evaluate.py         # trajectory vs reference: ATE, RPE, scale ratio, drift, loop gap
│   ├── analyse_run.py      # M4 failure analysis: point-cloud accuracy, per-area table, theory link
│   └── plot_e3.py          # E3 figure
├── tests/                  # synthetic-scene tests for each geometric function
└── results/
```

**Stack:** Python 3.13 (managed by uv), numpy, scipy, opencv-contrib-python, matplotlib, open3d, pyyaml, pycolmap.
pycolmap-cuda12 for COLMAP on the GPU. (torch + romav2 dropped with E2.)

---

## Milestones

| Dates        | Milestone                          | Done when                                                                                       |
| ------------ | ---------------------------------- | ----------------------------------------------------------------------------------------------- |
| by 16 Dec    | **M0** Setup                       | Environment works, camera calibrated, test video recorded (proposal ✅); RoMa test dropped      |
| 18–22 Dec    | **M1** Two-view initialisation     | E/pose/triangulation pass synthetic tests; first real point cloud + 2 cameras look right        |
| 22–27 Dec    | **M2** Tracking + mapping          | Whole easy sequence tracked frame by frame (incl. LM pose refinement); trajectory plausible     |
| 27–30 Dec    | **M3** BA + reference              | Own LM local BA works; COLMAP reference; ATE/RPE computed                                       |
| 30 Dec–2 Jan | **M4** 3D model + failure analysis | Point-cloud accuracy vs. COLMAP, heatmaps, per-area metrics; problem areas identified           |
| 2–6 Jan      | **M5** Experiments (fixes)         | E1–E4 run on the hard sequence (E2 = segment fusion), plots ready, failures investigated        |
| 6–10 Jan     | **M6** Report                      | IEEE template, max ~4 pages; code cleaned, README with run instructions                         |
| if time      | Optional                           | E6 loop closure (decide at M5); AR cube + ArUco stability; dense mesh stretch goal              |

---

## Report outline (for reference)

1. Motivation and goal: SLAM / 3D modelling of indoor spaces; link to course (epipolar geometry,
   RANSAC, triangulation, resectioning, Levenberg–Marquardt, bundle adjustment).
2. Background on the methods, in my own words.
3. Data and setup; what I implemented vs. used off the shelf; that I used Claude Code; changes
   from the proposal (drone instead of iPhone, EIS on; segment fusion instead of RoMa v2).
4. Results: quantitative (tables, per-segment plots, heatmaps) and qualitative (3D model,
   trajectories, failure cases).
5. Discussion: why things fail, linked to geometry (baseline, triangulation angle, inlier ratio,
   degeneracies such as pure rotation and dominant planes).
6. Conclusion: a clear answer to the research question.
