# Showcase and ground-truth evaluation on Objectron

- **Status**: Accepted
- **Resolution date**: 2026-12-14

We decided to showcase and evaluate the classical pipeline on a public calibrated dataset, **Objectron** (Google), instead of self-recorded video. The best self-recorded reconstruction (a book on a turntable, 63 % of views registered) is not recognisable when rendered, and self-recorded video has no ground truth, so the metrics of ADR-0007 could never be reported.

## Rationale

Objectron fits the pipeline almost as it is:

- Each sequence is a real phone video (about 24 s, 30 fps) of a camera walking around a static object, which is the capture the pipeline was designed for (ADR-0001).
- Every frame carries ARKit intrinsics and a camera pose in a metric, gravity-aligned world, plus an annotated 3D bounding box of the object. That gives ground truth for the camera trajectory (ATE in metres, rotation error in degrees) and a way to discard the background.
- Sequences download one at a time (about 50 MB of video and under 1 MB of annotations).

Alternatives considered: CO3D v2 (masks and reference clouds, but image folders, very large category downloads and a non-commercial licence), Middlebury templeRing (small and classic, but low resolution and little texture) and NeRF Synthetic (renders; proves nothing about real data).

## Decisions

1. **Adapter, not a new ingestion path.** `recon3d.objectron` converts one sequence into the inputs the pipeline already takes: a video, a calibration JSON with `D = 0`, and ground-truth poses for evaluation. The core pipeline does not change. The pure conversion functions live in `src/` so they can be tested; downloading and running are scripts.
2. **Annotations are parsed with the standard library.** The `.pbdata` files are plain protobuf wire format; a ~30-line decoder reads the fields we need, so no `protobuf` dependency is added.
3. **Pose conversion.** ARKit gives camera-to-world transforms with OpenGL camera axes (x right, y up, z backward). The world-to-camera OpenCV pose (ADR-0005) is `R = (R_c2w · diag(1, −1, −1))ᵀ`, `t = −R C`.
4. **Orientation.** Videos are stored in landscape (1920×1440) with a −90° display rotation, and the intrinsics refer to the stored landscape frame. OpenCV and ffmpeg apply the rotation when decoding, so the adapter rotates the intrinsics and camera axes into the portrait frame: `u' = (H − 1) − v`, `v' = u`. The video is also downscaled once with ffmpeg, and `K` is scaled with it.
5. **Fixed intrinsics: the per-frame median.** ARKit intrinsics change slightly from frame to frame (about 1.5 % in focal length, from autofocus). The pipeline assumes one `K` (ADR-0002), so the adapter uses the per-element median over all frames. Bundle Adjustment absorbs part of the remaining error.
6. **No 2D mask; crop in 3D.** Objectron has no segmentation masks and real, cluttered backgrounds, so the HSV and GrabCut segmenters do not apply. The pipeline runs on the full image (background texture also helps registration). After reconstruction, the cloud is aligned to the ground-truth world with Sim(3) (Umeyama on the camera centres, ADR-0007) and cropped with the annotated 3D box, slightly enlarged. The output still contains only the object.
7. **Reported metrics.** For every sequence tried (including failures): views registered, points on the object, BA RMSE, ATE in metres and rotation error in degrees after Sim(3) alignment. The README shows all of them, not only the best one.
8. **Showcase GIF.** Rendered offscreen with Open3D and assembled with ffmpeg: the cropped cloud turning, with the estimated and ground-truth camera trajectories. Frames of the dataset videos are not redistributed, only our reconstructions.

## Consequences

- The scale of the reconstruction stays arbitrary (‖t₀→₁‖ = 1, ADR-0016); metric errors exist only after the Sim(3) alignment, which uses the ground truth.
- The median `K` is an approximation; a per-frame `K` would require changes in the core and in BA and is out of scope.
- The 3D crop depends on the ground-truth alignment. A reconstruction that cannot be aligned (too few registered views) has no meaningful crop; that sequence is reported as a failure.
- Data stays out of git under `data/objectron/`.
