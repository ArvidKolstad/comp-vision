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
- A learned dense matcher (RoMa v2) improves tracking in textureless areas, but may produce
  confident false matches on repetitive patterns.
- Local bundle adjustment (Levenberg–Marquardt) reduces scale drift compared with pure
  frame-to-frame tracking.

**Approach (from the proposal):** first build a working SLAM pipeline (SIFT, RANSAC, and, if needed,
camera + 3D point refinement with Levenberg–Marquardt). Then identify the problematic areas of the
model, and, depending on the time left, apply known fixes to some of them (e.g. RoMa v2 instead of
SIFT, local bundle adjustment against scale drift).

**Expected outcome:** a complete SLAM pipeline that creates a recognisable 3D model of the room
geometry, with a camera trajectory that diverges only a small amount from the COLMAP reference.

---

## Scope

**In scope**

- Offline processing of a recorded iPhone video, done **causally**: frame _k_ may only use
  frames 0…k. This simulates live SLAM without needing to run in real time.
- Sparse 3D model (points + keyframes) and the camera trajectory.
- A short video going between 2 rooms (e.g. kitchen → hallway), starting and ending in the same
  place (to measure drift).
- Evaluation against a COLMAP batch reconstruction (both the trajectory and the 3D points).
- Failure analysis per area: visual inspection and heatmaps.

**Out of scope**

- Real-time performance, a phone app, a game engine.
- Loop closure / relocalisation for now. Loop closure may be added late as experiment E6 (decide at
  M5, ~2 Jan, only if E1–E4 are done and 3–4 days remain); otherwise mention as future work.
  Design for it from the start, see "Design rules for a later loop closure" under Pipeline.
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
  reconstructions, RoMa v2 on many pairs or at higher resolution, and the dense-mesh stretch goal.
  Keep scripts for these jobs runnable both locally and on the cluster (paths and device from the config),
  and write results to files that are copied back for evaluation. Exact GPU types and queue system: TBD.
- **Camera:** iPhone 16 (pre-calibrated), **main 1× lens only**.
  - Macro Control on and auto-macro off (otherwise the phone silently switches lenses).
  - Fixed focus and exposure (a manual camera app, or AE/AF lock).
  - Video at 1080p, 30 fps. Turn off any extra stabilisation modes (Action mode etc.) if possible,
    because stabilisation crops and shifts the image, which changes the effective intrinsics.
    Note any remaining stabilisation as a limitation in the report.
- **Calibration:** checkerboard **video** recorded with the same settings, then
  `cv2.calibrateCamera` on extracted frames. Store K and distortion in `data/calib/`.
- **Metric scale (optional):** ArUco markers of known size (see optional extensions) or
  tape-measured room dimensions.
- **Sequences to record (plan):**
  1. Easy: a textured room, slow motion, ending where it started (drift test).
  2. Hard: two rooms with white wall, mirror/window, repetitive pattern, passing through a doorway,
     ending where it started.
  3. Repeat of 2 with a "fix" applied where relevant (e.g. bridging motion through the doorway).
- Annotate frame ranges by area type in `data/<seq>/segments.yaml`
  (e.g. `white_wall: [340, 520]`) so that metrics can be reported per area type.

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
   Option: RoMa v2 for the experiments. Cache results to disk.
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
8. **Tracking loss handling:** if the pose fails, log it and attempt re-initialisation
   (simple version: start a new map segment and report it).
9. **Failure analysis per area:** colour the point cloud and the trajectory by per-frame diagnostics
   (inlier count, number of good points, reprojection error, error vs. COLMAP), and make heatmaps
   to locate the problematic areas.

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
| Heatmaps / failure analysis                                               | ✅                 | matplotlib, Open3D for display                      |
| Plane RANSAC, clustering, ray–plane intersection (optional)               | ✅                 | –                                                   |
| Cube projection and rendering (optional)                                  | ✅                 | OpenCV drawing functions                            |
| SIFT detection/description                                                | –                  | OpenCV                                              |
| Camera calibration, ArUco detection                                       | –                  | OpenCV                                              |
| Reference reconstruction                                                  | –                  | COLMAP / pycolmap                                   |
| Learned matcher                                                           | –                  | RoMa v2 (`pip install romav2`, **not** `roma`)      |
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

| ID            | What varies                                                                        | Purpose                                                                        |
| ------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| E1            | Area type (segments)                                                               | Which parts of a home are hard, and why (inlier ratio, triangulation angle)    |
| E2            | SIFT vs. RoMa v2 (in hard segments)                                                | Does a learned matcher fix textureless areas? Does it fail on repetitive ones? |
| E3            | Local BA (LM) on / off                                                             | How much does BA reduce scale drift?                                           |
| E4            | Frames per second used for mapping/localisation (subsampling, keyframe thresholds) | Baseline vs. tracking continuity trade-off                                     |
| E5 (optional) | Capture strategy at doorways                                                       | Does "bridging" motion prevent tracking loss?                                  |
| E6 (optional) | Loop closure on / off (decide at M5)                                               | How much of the loop gap / drift does loop closure remove?                     |

Loop closure removes the loop gap used to measure drift, so it must stay switchable and all other
experiments are run with it **off**.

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
│   └── <sequence>/         # video, extracted frames, segments.yaml
├── src/slam/
│   ├── io.py               # video/frame loading, undistortion
│   ├── calibration.py      # checkerboard calibration (Zhang 2000 via OpenCV), board image
│   ├── features.py         # SIFT, matching, caching, RoMa v2 wrapper
│   ├── geometry.py         # E estimation, pose from E, triangulation, robust pose
│   ├── initialisation.py   # two-view initialisation: pair test (E vs H, parallax, cheirality), scale
│   ├── lm.py               # generic Levenberg–Marquardt solver
│   ├── map.py              # keyframes, map points, observations
│   ├── tracking.py         # per-frame tracking loop
│   ├── mapping.py          # keyframe decision, linking tracked points, triangulating new points
│   ├── relocalisation.py   # tracking loss: rank keyframes, verify with PnP (also E6 loop detection)
│   ├── bundle_adjustment.py  # residuals, Jacobians, sparsity for pose refinement + local BA
│   ├── evaluation.py       # Umeyama, ATE/RPE, point-cloud accuracy, heatmaps, plots
│   ├── planes.py           # (optional) plane RANSAC, clustering, ray–plane intersection
│   └── render.py           # (optional) AR cube rendering, output video
├── scripts/
│   ├── calibrate.py
│   ├── init_demo.py        # M1: two-view initialisation on a TUM sequence + plots + ground-truth check
│   ├── run_slam.py         # main entry: python scripts/run_slam.py --seq kitchen --config ...
│   ├── run_colmap_reference.py
│   └── run_experiment.py
├── tests/                  # synthetic-scene tests for each geometric function
└── results/
```

**Stack:** Python 3.13 (managed by uv), numpy, scipy, opencv-contrib-python, matplotlib, open3d, pyyaml, pycolmap.
Optional: torch + romav2 (GPU).

---

## Milestones

| Dates        | Milestone                          | Done when                                                                                       |
| ------------ | ---------------------------------- | ----------------------------------------------------------------------------------------------- |
| by 16 Dec    | **M0** Setup                       | Environment works, RoMa v2 test pair runs, camera calibrated, test video recorded (proposal ✅) |
| 18–22 Dec    | **M1** Two-view initialisation     | E/pose/triangulation pass synthetic tests; first real point cloud + 2 cameras look right        |
| 22–27 Dec    | **M2** Tracking + mapping          | Whole easy sequence tracked frame by frame (incl. LM pose refinement); trajectory plausible     |
| 27–30 Dec    | **M3** BA + reference              | Own LM local BA works; COLMAP reference; ATE/RPE computed                                       |
| 30 Dec–2 Jan | **M4** 3D model + failure analysis | Point-cloud accuracy vs. COLMAP, heatmaps, per-area metrics; problem areas identified           |
| 2–6 Jan      | **M5** Experiments (fixes)         | E1–E4 run on the hard sequence, plots ready, failures investigated                              |
| 6–10 Jan     | **M6** Report                      | IEEE template, max ~4 pages; code cleaned, README with run instructions                         |
| if time      | Optional                           | E6 loop closure (decide at M5); AR cube + ArUco stability; dense mesh stretch goal              |

---

## Report outline (for reference)

1. Motivation and goal: SLAM / 3D modelling of indoor spaces; link to course (epipolar geometry,
   RANSAC, triangulation, resectioning, Levenberg–Marquardt, bundle adjustment).
2. Background on the methods, in my own words.
3. Data and setup; what I implemented vs. used off the shelf; that I used Claude Code.
4. Results: quantitative (tables, per-segment plots, heatmaps) and qualitative (3D model,
   trajectories, failure cases).
5. Discussion: why things fail, linked to geometry (baseline, triangulation angle, inlier ratio,
   degeneracies such as pure rotation and dominant planes).
6. Conclusion: a clear answer to the research question.
