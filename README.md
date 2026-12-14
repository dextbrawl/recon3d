# recon3d

[![CI](https://github.com/dextbrawl/recon3d/actions/workflows/ci.yml/badge.svg)](https://github.com/dextbrawl/recon3d/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

```text
       .  *  .
     .- [ object ] -.
   /  3D <- 2D  <-   \
  '-------------------'
        ☐ PLY / NPZ
```

Monocular 3D reconstruction of an object from video. The program computes a **3D point cloud** of the object, without the background, and exports it to PLY, NPZ and `metadata.json`.

It uses classical computer vision: Structure from Motion with OpenCV, SciPy and NumPy, with no neural networks. This is a learning project, so the code favours clarity, and every design decision is documented in an [ADR](docs/adr/).

Learning project created by Nicolás Sánchez Álvarez, inspired by and created for the work of David Sánchez.

- [How it works](#how-it-works)
- [Results on real video](#results-on-real-video)
- [Installation](#installation)
- [Try what already works (synthetic demo)](#try-what-already-works-synthetic-demo)
- [Tutorial: calibrate the camera](#tutorial-calibrate-the-camera)
- [Tutorial: record the object](#tutorial-record-the-object)
- [Tutorial: check the ingestion of your video](#tutorial-check-the-ingestion-of-your-video)
- [Tutorial: reconstruct your video](#tutorial-reconstruct-your-video)
- [Known limitations](#known-limitations)
- [Code structure](#code-structure)
- [Development](#development)
- [License](#license)

---

## How it works

```mermaid
flowchart LR
    V["Video + calibration"] --> I["Ingestion<br/>undistortion, mask,<br/>sharpness, keyframes"]
    I --> F["SIFT inside the mask<br/>+ ratio test"]
    F --> P["Initial pair<br/>MAGSAC++ → E → pose"]
    P --> R["Incremental registration<br/>PnP + triangulation<br/>(5-view window)"]
    R --> B["Global bundle<br/>adjustment (Huber)"]
    B --> O["Outlier filter"]
    O --> E["PLY / NPZ /<br/>metadata.json"]
```

1. **Ingestion**: lens distortion is removed using the calibration, the object is separated from the background (by HSV colour or GrabCut), blurry frames are discarded and keyframes are selected by optical flow. Sharpness and flow are measured **inside the mask**, so it works both with a moving camera and with the object on a turntable ([ADR-0010](docs/adr/0010-risks-capture-assumptions-and-mitigations.md)).
2. **Initial pair**: among the first 10 views, the program looks for a partner for view 0 with a sufficient baseline that is neither a plane nor a pure rotation ([ADR-0016](docs/adr/0016-initial-pair-selection.md)). Its pose comes from the essential matrix estimated with MAGSAC++ ([ADR-0014](docs/adr/0014-essential-matrix-without-linear-refit.md)).
3. **Incremental registration**: each new view is localised with PnP + RANSAC against the 3D points of the 5 registered views closest in time, and adds new points by triangulation ([ADR-0015](docs/adr/0015-registration-window-and-track-merging.md)).
4. **Bundle adjustment**: jointly refines all cameras and points by minimizing the reprojection error, with a sparse Jacobian and a robust Huber loss ([ADR-0017](docs/adr/0017-bundle-adjustment-stopping-criterion.md)).
5. **Filtering and export**: isolated points are removed and the cloud and metadata are written.

Conventions: world→camera pose $X_c = R X_w + t$, relative scale set by the first baseline $\|t_{0 \to 1}\| = 1$ ([ADR-0005](docs/adr/0005-geometric-conventions.md)).

---

## Results on real video

A book on a turntable in front of a green background, recorded with a MacBook webcam (1280×720). Measured with `scripts/benchmark_videos.py`:

| Video | Keyframes | Registered views | Points | Reprojection error (RMSE) | Reconstructed rotation | Time |
|---|---|---|---|---|---|---|
| libro2 | 93 | 59 (63 %) | 12,382 | 0.34 px | 236° | 40 s |
| libro3 | 77 | 34 (44 %) | 4,858 | 0.31 px | 145° | 13 s |

What does get registered is fitted very well (error below half a pixel), but the full revolution is not yet reconstructed: see [known limitations](#known-limitations).

With synthetic scenes, where the ground truth is known, the tests check geometric invariants (epipolar constraint, chirality, orthonormality of $R$, reprojection error) and, after aligning with Sim(3), the absolute trajectory error (ATE) and the rotation error ([ADR-0008](docs/adr/0008-testing-strategy-synthetic-invariants.md)).

---

## Installation

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/) and Python 3.12. On macOS, Open3D needs `libusb`.

```bash
brew install libusb        # macOS only, for the Open3D viewer
uv sync                    # installs dependencies into .venv
uv run pytest              # checks that everything passes
```

---

## Try what already works (synthetic demo)

No camera needed. It creates a virtual object and two virtual cameras, and generates noisy correspondences with 20 % wrong matches. From these it reconstructs the cloud, filters it, exports it and opens it in a 3D viewer:

```bash
uv run python scripts/demo_synthetic.py
uv run python scripts/demo_synthetic.py --shape cylinder --points 3000 --noise 1.0
uv run python scripts/demo_synthetic.py --no-view          # export only, no window
```

What you will see:

- **Grey points**: the true shape (ground truth).
- **Coloured points**: the reconstruction. They range from blue to red according to the reprojection error: blue is low and red is high.
- **Pyramids**: the cameras. Green is camera 0 and orange is camera 1.

In the viewer: drag with the mouse to rotate, use the wheel to zoom and press `Q` to close.

The terminal prints the camera rotation error and the distance from the cloud to the true shape. The files are written to `output/demo/` (`cloud.ply`, `cloud.npz`, `metadata.json`), and `cloud.ply` can also be opened in MeshLab, CloudCompare or Blender.

### Full pipeline on rendered images (`--clip`)

This mode generates **images** of a textured sphere or tilted cube, seen by an orbiting camera. It then runs those images through the full pipeline, the same one your video will use: masked SIFT, incremental SfM, bundle adjustment, outlier filtering and export.

```bash
uv run python scripts/demo_synthetic.py --clip                       # cube, 10 views
uv run python scripts/demo_synthetic.py --clip --shape sphere --views 12
```

The images are written to `output/demo_clip/frames/` (so you can see what SIFT sees) and the cloud to `output/demo_clip/reconstruction.ply`. The terminal compares against the ground truth: the ATE after aligning with Sim(3) and the camera rotation error. The viewer shows the cloud with the texture colours and all the cameras.

---

## Tutorial: calibrate the camera

Calibration measures your camera's **intrinsics**: the focal length and optical centre (matrix `K`) and the lens distortion (`D`). Without them, 3D reconstruction is not possible. It is done **once per camera and recording mode**.

### Golden rule: same camera, same mode and same resolution

`K` is only valid for the **exact resolution and mode** you calibrate with. On a phone, *Photo* mode (4:3) and *Video* mode (16:9) crop the sensor differently and give different `K` matrices. Therefore:

> **Calibrate by recording a VIDEO of the chessboard, in the same mode and resolution you will use to record the object.**

The script accepts video directly. It also accepts a folder of photos, but that only makes sense if the object will also be photographed in that same mode.

### 1. Choose and lock the camera settings (before anything else)

| Setting | Recommended value | Why |
|---|---|---|
| Resolution | **1920×1080 (1080p)** at 30 fps | Enough detail and fast processing. 4K also works, but is slower |
| Orientation | **Landscape**, always the same | If you change it, the image rotates and `K` is no longer valid |
| Lens | The main one (1×). **No zoom** | Each lens or zoom level has its own `K` |
| Automatic lens switching | **Disabled** (iPhone: *Settings > Camera > Macro Control*) | The phone may silently switch to the wide-angle lens at close range |
| Video stabilization | **Disabled** (iPhone: *Action* mode off and *Enhanced Stabilization* off) | Digital stabilization crops and shifts the image in every frame |
| Focus and exposure | **Locked** (on the phone, long-press on the image: *AE/AF Lock*) | Focusing slightly changes the focal length |
| Format | Whatever comes out (`.mov` / `.mp4`). If you use photos: **JPG**, not HEIC | OpenCV cannot read HEIC (iPhone: *Settings > Camera > Formats > Most Compatible*) |

Use **exactly these settings** when recording the object as well.

### 2. Print the chessboard

- **Pattern**: a chessboard of **10 × 7 squares**, which gives **9 × 6 inner corners**. This is the script's default. Inner corners are the points where four squares meet; the outer edges of the board do not count.
- **Size**: **25 mm** squares. The board measures 250 × 175 mm and fits on a **landscape A4** sheet with a white margin around it.
- **Where to get it**:
  - [calib.io pattern generator](https://calib.io/pages/camera-calibration-pattern-generator): *Target Type: Checkerboard*, *Rows: 7*, *Columns: 10*, *Checker Width: 25 mm*, *Page: A4*. Download the PDF.
  - Or the `pattern.png` from the OpenCV documentation, which is the same 9×6 pattern.
- **When printing**: scale **100 % / actual size**, **without** "fit to page". Then **measure one square with a ruler**. If it is not 25 mm, note what it measures and pass it with `--square-size`. That value does not change `K`; it only documents the scale.
- **Mounting**: glue it **perfectly flat** onto something rigid (foam board, a stiff folder or a board). Wavy paper ruins the calibration. **Matte** paper is best, to avoid reflections.
- Leave the **white margin** around the chessboard; the detector needs it.

### 3. Record the calibration video (30–60 s)

With the chessboard still on a well-lit table, move the camera **slowly**:

1. Make the chessboard appear in the **centre** and in the **four corners** and along the edges of the image. Distortion is measured mostly at the edges.
2. **Tilt** the camera about 30–45° to each side (left, right, up and down).
3. Vary the **distance**: the chessboard should fill between ¼ and ¾ of the image.
4. The chessboard must always be **fully visible**: all its corners inside the image.
5. Avoid motion blur: move slowly, with good light and without backlighting or reflections on the paper.

Save it in `data/` (which is outside git), for example `data/calibration.mov`.

### 4. Run the calibration

```bash
uv run python scripts/calibrate_camera.py data/calibration.mov --debug-dir output/calibration_debug
# with photos instead of video:
uv run python scripts/calibrate_camera.py data/calibration/
```

Useful options:

- `--frames 40`: number of video frames to analyse.
- `--pattern 9x6`: inner corners of the chessboard.
- `--square-size 25`: square side length in mm.
- `--output data/calibration.json`: where the result is saved.

Example output:

```
  [ok]        frame_00123  (1920x1080)
  [descarta]  frame_00456  (1920x1080): tablero no encontrado
...
Fotos usadas:      34 de 40
Resolución:        1920x1080 px (usa ESTA misma en el vídeo)
Focales fx, fy:    1450.12, 1449.87 px
Punto principal:   958.40, 541.10 px
Campo de visión:   67.0 grados en horizontal
Distorsión D:      [ 0.12 -0.31  0.    0.    0.25]  (k1, k2, p1, p2, k3)
Error RMSE:        0.312 px -> EXCELENTE (< 0.5 px)

Calibración guardada en data/calibration.json
```

### 5. Is the calibration good?

- **RMSE < 0.5 px**: excellent. **< 1 px**: acceptable. **≥ 1 px**: redo it.
- **At least 10–15 valid views.** If many are discarded, check the lighting, the blur, and that the chessboard is fully visible.
- Look at `output/calibration_debug/`: each image shows the detected corners joined by coloured lines, which must fall exactly on the chessboard corners.
- The **principal point** should land near the image centre (at 1080p, close to 960, 540).
- `fx` and `fy` should be almost equal.

If it goes wrong: the chessboard is not flat, stabilization is on, focus is not locked, or there are too few views near the image corners.

---

## Tutorial: record the object

Use **the same settings** as the calibration (same resolution, lens, focus and exposure, and with stabilization disabled).

**The object**:

- Rigid (it must not deform), with **plenty of texture** on all its sides: drawings, lettering or rough surfaces.
- Avoid shiny, transparent or plain single-colour objects. The method relies on finding recognisable points on the surface.
- Comfortable size: from a mug to a shoebox.

**The background and lighting**:

- A **plain background in a colour that contrasts** with the object (a sheet of card or a plain bed sheet). Classical segmentation separates the object from the background by colour.
- Diffuse, even lighting, without hard shadows or reflections.

**The recording**, in one of these two ways:

- **Camera around the object**: a full (~360°) turn, **slow and continuous**, lasting 30–60 s, at a roughly constant distance and height.
- **Static camera and object on a turntable**: this works because the plain background falls outside the mask and contributes no points. The turntable must rotate **slowly** (one revolution in 30–60 s) and the background must be uniform.

In both cases:

- The object should fill between ⅓ and ½ of the image and always stay fully inside it.
- Save it in `data/`, for example `data/object_orbit.mov`.

There is no need to draw masks by hand: ingestion separates the object from the background (next tutorial).

Remember: `data/` and `output/` are outside git. Check with `git status` that no video or image shows up.

---

## Tutorial: check the ingestion of your video

Before reconstructing, look at which frames and masks the pipeline will use:

```bash
uv run python scripts/ingest_video.py data/object_orbit.mov --hsv-bg 35,60,40:85,255,255
```

The script does, in order:

1. Reads 1 out of every `--stride` frames (5 by default). If the resolution does not match `data/calibration.json`, it stops: record in the same mode you calibrated with.
2. Removes the lens distortion. From here on `K` is the calibrated one and the distortion is zero.
3. Separates the object from the background in one of two ways:
   - `--hsv-bg h,s,v:h,s,v`: you give the colour range **of the background** in HSV (H goes from 0 to 179) and everything else is treated as the object. For example, a green card ≈ `35,60,40:85,255,255` and a blue one ≈ `95,60,40:130,255,255`.
   - `--grabcut x,y,width,height`: you give a box that contains the object in **all** the frames.
   - With neither option, the whole image is used.
4. Discards blurry frames, measuring sharpness **only inside the mask**, as well as frames where the object fills less than 1 % of the image. The script prints the sharpness of each frame: if it discards too many, lower `--blur-threshold` (100 by default). The right value depends on the resolution and the texture.
5. Keeps as keyframes only those that have moved at least `--min-flow` pixels (5 by default) relative to the previous one, measuring the object's optical flow. It warns if the motion looks like a pure rotation, with no translation, because such a view provides no depth.

In `output/ingest/` you will find each keyframe and a version with the background darkened. **Check that the object is complete and that no background is left over.** If not, adjust the HSV range or the box.

## Tutorial: reconstruct your video

Once the masks look right, use **the same flags** with the reconstruction script:

```bash
uv run python scripts/reconstruct_video.py data/objeto_macbook.mov  --calibration data/calibration_macbook.json --hsv-bg 35,60,40:85,255,255 --view
```

It writes `reconstruction.ply`, `reconstruction.npz` and `metadata.json` to `output/reconstruction/`. If it fails or registers few views, check the following (we learned this from the synthetic scenes, [ADR-0013](docs/adr/0013-pipeline-orchestrator-and-synthetic-clip.md)):

- **Texture**: a smooth object, or one with large blotches, yields few SIFT points. One with fine patterns, lettering or grain is better.
- **Size in the frame**: if the object fills little of the image, the initial pose can come out wrong (the camera appears to "move forward" instead of orbiting). Move closer so that it fills a good part of the image.
- **Flat faces**: if the first two views see only one flat face, the geometry is degenerate. Start the video with the object at a corner, showing 2 or 3 faces.

---

## Known limitations

- **The chain breaks**: if several consecutive views see little texture (for example, the white edge of a book), PnP cannot find enough 2D-3D correspondences and the rest of the video is not registered. A slower recording and an object with texture everywhere help a lot.
- **Drift over 360°**: without loop closure, the error accumulates over the revolution and the end does not line up exactly with the start (it shows up as duplicated surfaces seen from above). See [#27](https://github.com/dextbrawl/recon3d/issues/27).
- **Relative scale**: the cloud is not in metres. It can be scaled with a global factor if something on the object is measured.
- **Classical segmentation**: separating by colour requires a plain, contrasting background. Learned segmentation (SAM) and feed-forward models (DUSt3R, MASt3R, VGGT) are the project's second track ([#20](https://github.com/dextbrawl/recon3d/issues/20)).

---

## Code structure

| Module | What it does |
|---|---|
| `recon3d.calibrate` | Calibrates the camera with a chessboard and saves and loads `calibration.json` |
| `recon3d.ingest` | Reads the video, removes distortion, separates the object from the background (HSV or GrabCut), discards blurry frames and selects keyframes by optical flow |
| `recon3d.sfm.matching` | SIFT restricted to the mask, Lowe's ratio test and a clear error (`InsufficientMatchesError`) if there are fewer than 50 inliers |
| `recon3d.sfm.two_view` | Essential matrix with MAGSAC++, chirality-based disambiguation and triangulation |
| `recon3d.sfm.pnp` | Pose of a new view with PnP + RANSAC and LM refinement |
| `recon3d.sfm.incremental` | Initial pair, windowed registration and visibility tracks ([ADR-0012](docs/adr/0012-point-tracks-observation-table.md)) |
| `recon3d.sfm.bundle_adjustment` | Global bundle adjustment with a sparse Jacobian and Huber loss |
| `recon3d.reconstruct` | Full pipeline: keyframes → exported cloud ([ADR-0013](docs/adr/0013-pipeline-orchestrator-and-synthetic-clip.md)) |
| `recon3d.filter` | Statistical removal of isolated 3D points |
| `recon3d.export` | Binary PLY, `.npz`, `metadata.json` and access to the in-memory arrays |
| `recon3d.eval` | Sim(3) alignment (Umeyama), ATE, rotation error and Chamfer distance |
| `recon3d.benchmark` | Summarizes each run as one row of the metrics table |
| `recon3d.ingest.synthetic_clip` | Synthetic images rendered by ray tracing, with ground truth |
| `scripts/` | `calibrate_camera.py`, `demo_synthetic.py`, `ingest_video.py`, `reconstruct_video.py` and `benchmark_videos.py` |

---

## Development

```bash
uv run pytest && uv run ruff check .     # full check (the same one CI runs)
uv run ruff format .                     # format
```

- Design decisions are in [`docs/adr/`](docs/adr/) and the vocabulary in [`GLOSSARY.md`](GLOSSARY.md).
- Workflow: design grilling → spec → tickets (GitHub issues) → TDD → verification → review.
- Videos, images and point clouds stay out of git (`data/` and `output/`).

---

## License

[MIT](LICENSE) © 2026 Nicolás Sánchez Álvarez. You may use, modify and redistribute the code freely, including for commercial purposes, as long as you keep the copyright notice and the license.
