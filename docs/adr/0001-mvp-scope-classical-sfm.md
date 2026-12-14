# MVP scoped to offline monocular classical SfM with a sparse point cloud

We decided to restrict the MVP strictly to Lane 1 (incremental classical Structure from Motion with OpenCV and SciPy) from prerecorded monocular video processed in batch, producing a raw 3D reconstruction (a sparse point cloud filtered of background and outliers, neither densified nor decimated).

Explicitly out of the MVP are real-time capture with a live camera, point cloud densification through Multi-View Stereo (MVS), and any machine learning or neural network model (DUSt3R, MASt3R, SAM). This decision prioritizes mastery of the epipolar geometry fundamentals (calibration, homographies, essential matrix, PnP and Bundle Adjustment), the absence of heavy GPU dependencies, and early end-to-end validation of the pipeline.

### Consequence for density and the future learned lane
By fixing that `recon3d` delivers the raw reconstruction (without forcing MVS densification in the classical lane or artificial decimation in the learned lane), both lanes deliver their natural density directly. This greatly reduces the architectural complexity of the project: point approximation and reduction are confined exclusively to the external consumer.
