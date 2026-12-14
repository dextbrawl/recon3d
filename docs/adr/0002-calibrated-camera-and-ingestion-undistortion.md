# Prior camera calibration and immediate undistortion at ingestion

We decided that the whole reconstruction pipeline will operate under the calibrated camera model, assuming an intrinsic matrix $K$ and lens distortion coefficients known a priori through calibration with a pattern (chessboard or ChArUco). Frames are undistorted immediately in the ingestion stage.

This decision rules out online self-calibration (*uncalibrated SfM*) and heuristic focal length estimation from EXIF metadata. By rectifying distortion at the input and fixing $K$, the pipeline works directly in normalized camera coordinates and with the essential matrix $E$ (5 degrees of freedom) instead of the fundamental matrix $F$ (7 degrees of freedom), eliminating focal length drift and projective ambiguities during incremental registration and Bundle Adjustment.

### Capture protocol: orbiting camera
Video capture is performed exclusively with the camera smoothly orbiting around the static object (~360°). The use of a turntable with a static camera is explicitly ruled out: on a turntable, the object rotates while the room background stays still relative to the camera, which produces two independent motion fields and violates the basic geometric assumption of a standard SfM scene.
