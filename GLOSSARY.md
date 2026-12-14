# recon3d

Computer vision study on monocular 3D reconstruction of objects from video, discarding the background and exporting point clouds.

## Language

**Monocular reconstruction**:
Estimation of the 3D geometric structure and the camera trajectory from a single visual sequence, without active depth sensors or a calibrated stereo camera.
_Avoid_: Stereo reconstruction, RGB-D capture.

**Sparse point cloud**:
Set of 3D coordinates triangulated from geometric correspondences of 2D features matched across keyframes.
_Avoid_: Dense cloud, polygonal mesh, volumetric surface.

**Keyframe**:
Frame selected from the video sequence for providing sufficient baseline (parallax) and visual overlap with respect to the previous frames.
_Avoid_: Arbitrary frame, continuous frame.

**Intrinsic matrix ($K$)**:
$3 \times 3$ matrix describing the internal geometric parameters of the camera (focal lengths $f_x, f_y$ and principal point $c_x, c_y$) under the *pinhole* model.
_Avoid_: Full projection matrix, approximate EXIF metadata.

**Essential matrix ($E$)**:
Rank-2 $3 \times 3$ matrix that encodes the metric epipolar constraint between two calibrated views ($E = [t]_\times R$), relating points in normalized camera coordinates.
_Avoid_: Fundamental matrix ($F$).

**Undistortion**:
Geometric transformation applied to the frames at ingestion that corrects the radial and tangential lens distortion to fit the image to the ideal pinhole model.
_Avoid_: Epipolar rectification, perspective correction.

**Foreground mask**:
2D binary image where the active values indicate the region occupied by the object of interest, restricting feature detection and matching exclusively to its surface.
_Avoid_: Raw alpha channel, saliency map.

**Outlier removal**:
Spatial removal of isolated or noisy 3D points through statistical analysis of neighbor distances or connectivity in the point cloud.
_Avoid_: Point decimation, random sampling.

**Point track**:
Set of 2D observations, across different views, of the same 3D point. It is stored as `(camera, point, pixel)` rows of the `Observations` table (ADR-0012).
_Avoid_: Trajectory (reserved for the sequence of camera poses), optical flow tracking.

**Initial pair**:
Pair of keyframes with which incremental reconstruction starts: view 0 and the first later view with sufficient baseline and a scene not explainable by a homography.
_Avoid_: First pair, pair (0, 1).

**Registration window**:
Set of already-registered views closest in time to a new view, against which it is matched in order to register and triangulate new tracks.
_Avoid_: Previous view, spatial neighborhood.

**View registration**:
Estimation of the pose of a new keyframe within the frame of the existing reconstruction, by PnP over 2D-3D correspondences inherited from the tracks.
_Avoid_: 2D image registration (homographies), cloud alignment.

**Arbitrary scale**:
Non-metric dimensional scale factor inherent to pure monocular reconstruction, determined by the unit-norm convention assigned to the first baseline.
_Avoid_: Unknown scale, uncalibrated dimension.

**World reference frame**:
Global Euclidean 3D coordinate system of the reconstruction, canonically fixed at the pose of the first keyframe.
_Avoid_: Absolute system, global GPS coordinates.

**World-to-camera transform ($T_{w \to c}$)**:
Euclidean matrix composed of a rotation $R$ and a translation vector $t$ that maps 3D coordinates from the global system to the camera system ($X_c = R X_w + t$).
_Avoid_: Camera-to-world matrix, inverted extrinsic pose.

**Optical center ($C$)**:
3D coordinate of the camera's nodal point expressed in the world reference frame, computed as $C = -R^T t$.
_Avoid_: Direct translation $t$, geometric focus.

**2D point**:
Continuous coordinate on the image plane expressed as a `[u, v]` pair (horizontal column, vertical row) in arrays of shape `(N, 2)`.
_Avoid_: Matrix coordinate `(row, column)`, transposed array `(2, N)`.

**3D point**:
Euclidean coordinate in three-dimensional space expressed as an `[x, y, z]` triple in arrays of shape `(N, 3)`.
_Avoid_: Column vector `(3, 1)`, transposed array `(3, N)`.

**Reconstruction result (`ReconstructionResult`)**:
Immutable domain structure that encapsulates the estimated camera poses, the 3D coordinates and colors of the point cloud and their associated reprojection metrics.
_Avoid_: Heterogeneous scene model, mutable SfM graph.

**Cheirality check**:
Geometric verification requiring that the triangulated 3D points have positive depth ($Z > 0$), lying strictly in front of the focal planes of the cameras that observe them.
_Avoid_: Visibility filtering, frustum culling.

**Sim(3) similarity alignment**:
7-degree-of-freedom rigid transformation (rotation, translation and isotropic scale factor via the Umeyama method) used to superimpose two monocular reconstructions and evaluate their metric errors.
_Avoid_: Affine transformation, ICP alignment without rescaling.

**Reprojection error**:
Euclidean distance in pixels between the position of a feature detected in the 2D image and the perspective projection of the triangulated 3D point.
_Avoid_: Three-dimensional geometric error, epipolar matching residual.

**Absolute Trajectory Error (ATE)**:
Root-mean-square metric of the position deviation between the reconstructed camera centers and the reference cameras after applying Sim(3) similarity alignment.
_Avoid_: Relative pose error, instantaneous odometric drift.

**Chamfer distance**:
Symmetric geometric discrepancy between two point clouds computed as the sum of the mean nearest-neighbor distances, decoupled from the total number of points.
_Avoid_: Hausdorff distance, point-to-plane difference.

**Synthetic scene**:
Virtual in-memory geometric environment generated analytically with 3D points and cameras with exact *ground truth* for deterministic, noise-free unit tests.
_Avoid_: Prerecorded image mock, slow photorealistic render.

**Geometric invariant**:
Formal mathematical property that a geometric estimate must satisfy exactly (e.g. orthonormality of $SO(3)$ matrices, positive depth by cheirality or the epipolar constraint) to be considered valid.
_Avoid_: Empirical magic threshold, fuzzy visual regression test.

**Tracer bullet**:
Minimal end-to-end working implementation that connects all layers of the architecture (ingestion, estimation and export to disk) to verify interfaces and data flow early.
_Avoid_: Throwaway prototype, partial mock or stub.

**Two-view reconstruction**:
Estimation of the relative pose and initial 3D triangulation computed from exactly two keyframes through decomposition of the essential matrix.
_Avoid_: Incremental multi-view SfM, rectified stereo.

**Baseline**:
Euclidean spatial distance between the optical centers of two cameras; if insufficient or zero (pure rotation), triangulation degenerates geometrically.
_Avoid_: Temporal frame offset, angular velocity.

**Laplacian variance**:
High-frequency metric applied to the luminance plane of the image, used to measure sharpness and discard frames affected by *motion blur*.
_Avoid_: Raw Sobel filter, Canny edge detection.

**Raw 3D reconstruction**:
Three-dimensional point cloud obtained directly from the reconstruction engine after discarding the background and outliers, delivered without artificial densification algorithms or point reduction/decimation.
_Avoid_: Reduced cloud, semantically post-processed cloud.

**Orbital trajectory**:
Continuous relative motion between camera and object in which the camera describes, in the object frame, a smooth orbit around it. It can be achieved by moving the camera or by rotating the object in front of a fixed camera, as long as the static scene stays outside the foreground mask.
_Avoid_: Panoramic sweep (pure rotation), capture with a static background inside the mask.
