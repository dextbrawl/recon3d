# Risk matrix, capture assumptions and mitigations

We decided to formally state the physical assumptions and the mitigations for known risks of classical computer vision:

1. **Texture and optical properties**: The pipeline assumes rigid, non-specular surfaces with abundant visual texture. An early-failure guard is implemented in feature extraction (abort if the number of SIFT inliers is $< 50$), avoiding obscure mathematical errors downstream.
2. **Blur and degenerate parallax**: Video ingestion includes automatic quality filtering:
   - Blurry frames are discarded using a Laplacian variance threshold.
   - Frames with pure rotation or insufficient baseline are discarded by a minimum optical flow check before being promoted to keyframes.
   - Orbit capture assumption: the camera follows a continuous orbital trajectory around the static object. A turntable with a static camera is ruled out to avoid motion fields that are incompatible between the object and the surrounding static scene.
3. **Decoupling from GPU and AI**: The MVP runs 100% on CPU with permissive standard libraries (OpenCV, NumPy, SciPy, Open3D). Any later deep learning model will be confined to isolated packages without altering the base environment or the production dependencies.
4. **Software licenses**: All MVP dependencies are verified to have permissive open-source licenses (Apache 2.0, BSD, MIT).

## Amendment (2026-11-30): metrics inside the mask and turntable

The first real recordings (fixed webcam, book spinning on a turntable, green background) force a revision of point 2:

- **Turntable allowed if the background stays outside the mask.** If the foreground mask excludes the whole static scene, the relative motion between camera and object is geometrically equivalent to an orbital trajectory. What remains excluded is any static part of the scene (background, fixed base of the turntable) entering the mask.
- **Sharpness and optical flow are measured only inside the mask**, eroded by 5 px so the silhouette edge is not counted. With the plain background, the Laplacian variance of the whole image made every frame look blurry, and the optical flow of the whole image (dominated by the still background) made the keyframe spacing and the pure-rotation warning meaningless.
- **Frames whose mask covers less than 1 % of the image are discarded.**
- **Default sharpness threshold: kept at 100**, now measured inside the mask. Measurement (2026-11-30, MacBook webcam at 1280x720, `--stride 5`, HSV background `35,60,40:85,255,255`):

  | Video | Frames | Whole image p5 / p50 | Inside the mask p5 / p50 / min. |
  |---|---|---|---|
  | `object_orbit2.mov` | 226 | 32 / 71 | 53 / 338 / 7 |
  | `objetc_orbit3.mov` | 177 | 39 / 74 | 201 / 338 / 118 |

  Inside the mask there is a gap between ~55 and 118: below it only the 17 final frames of `object_orbit2.mov` remain (end of the recording, the camera stops pointing at the green background and the mask covers a plain wall). With 100 those are discarded and no valid frame is; on the whole image, by contrast, 100 discarded more than half of the good ones.
