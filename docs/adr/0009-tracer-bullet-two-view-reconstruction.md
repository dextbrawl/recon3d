# First vertical slice: end-to-end calibrated two-view reconstruction

We decided that the first functional implementation milestone (*tracer bullet*) will consist of a calibrated two-view reconstruction (2 keyframes), going through all layers of the system from ingestion to exporting a `.ply` file.

Instead of postponing end-to-end verification until the full incremental $N$-view SfM engine with PnP and global Bundle Adjustment is ready, the two-view slice validates early:
1. Ingestion of undistorted frames with 2D masks.
2. Masked SIFT extraction and matching with Lowe's *ratio test*.
3. Robust estimation of the essential matrix $E$ with RANSAC and decomposition with chirality disambiguation (`recoverPose`).
4. Triangulation of 3D coordinates, RGB color sampling and reprojection error computation.
5. Export of the resulting cloud in a PLY format readable by 3D viewers.

This verified foundation will serve as an anchor to iterate incrementally on the following slices.
