# Interoperability contract and delivery of the raw point cloud

- **Status**: Accepted
- **Resolution date**: 2026-11-18
- **Guiding criterion**: Maximum interoperability and strict separation of responsibilities.

## Decision and delivery scope

We decided that `recon3d` will deliver exclusively the **raw 3D reconstruction** of the object (background removed and spatially filtered for outliers), without densifying and without reducing the number of points.

The reduction to 21 keypoints, the assignment of real metric scale, later densification, and the conversion to the navigation coordinate system (ROS / drones) are the exclusive responsibilities of the external consumer system (David). Therefore, `recon3d` will not implement ROS- or drone-specific logic, nor arbitrary semantic sampling.

## Technical specification of the contract

1. **Delivery formats**:
   - **Primary on-disk format**: **Binary PLY** file (`.ply` *little-endian*). It is the most interoperable universal standard for 3D point clouds (read natively by Open3D, CloudCompare, MeshLab, Blender and robotics tools such as PCL). It contains vertices with `x, y, z` coordinates (`float32`), optional `red, green, blue` color (`uint8` in range 0-255) and an optional scalar quality field `reprojection_error` (`float32`).
   - **Secondary on-disk format**: Compressed NumPy file (`.npz`) with flat arrays `points: (N, 3)` (`float32`), `colors: (N, 3)` (`uint8`, optional) and `errors: (N,)` (`float32`, optional).
   - **In-memory access (Python API)**: Function `export_to_arrays(result) -> tuple[np.ndarray, np.ndarray | None]` in the `recon3d.export` module, which directly returns the NumPy arrays `(points, colors)` for in-memory integrations without disk I/O.

2. **Coordinate system and pose convention (immutable)**:
   - **World reference frame**: Canonically centered on the pose of the first keyframe ($T_0 = [I \mid 0]$) following the standard computer vision convention (OpenCV):
     - $+X$: to the right.
     - $+Y$: down.
     - $+Z$: forward (depth along the optical axis).
   - **Camera poses**: World-to-Camera convention $T_{w \to c} = [R \mid t]$, with camera centers in the world $C = -R^T t$.
   - **Transformation matrix to robotic body convention (REP 103 / body frame)**:
     For systems that require coordinates in body convention (+X forward, +Y left, +Z up relative to the initial orientation of camera 0), the fixed orthogonal conversion rotation matrix is documented:
     $$X_{\text{body}} = R_{\text{vision} \to \text{body}} X_{\text{vision}}, \quad R_{\text{vision} \to \text{body}} = \begin{bmatrix} 0 & 0 & 1 \\ -1 & 0 & 0 \\ 0 & -1 & 0 \end{bmatrix}$$
     *Technical note*: This transformation defines a body frame (REP 103 `base_link`), not a geographic ENU (*East-North-Up*) navigation frame. The resulting +Z axis ("up") is strictly the -Y axis of camera 0; it does not coincide with the physical gravity vertical unless camera 0 was perfectly level during capture. `recon3d` does not assume gravity nor perform inertial leveling.

3. **Handling and documentation of scale**:
   - The cloud is delivered in **arbitrary relative scale** ($\|t_{0 \to 1}\| = 1.0$).
   - This is explicitly documented in the metadata file (`"scale": "arbitrary"`) and as a header comment in the PLY file (`comment scale: arbitrary (unit baseline)`), allowing the consumer to apply their own scalar metric factor if physical measurements are available.

4. **Complementary metadata (`metadata.json`)**:
   - Alongside the cloud, an optional `metadata.json` file with quality information is generated:
     - `point_count`: number of reconstructed 3D points.
     - `scale`: `"arbitrary"`.
     - `coordinate_convention`: `"opencv_vision"` (`+X right, +Y down, +Z forward`).
     - `reprojection_error_rmse` and `reprojection_error_median`: residuals in pixels.
     - `bounding_box`: spatial bounds `{"min": [x, y, z], "max": [x, y, z]}`.
     - `camera_count`: number of successfully registered cameras.
     - `cameras`: list of poses $\{[R_i \mid t_i]\}$ and optical centers $\{C_i\}$.

5. **Reversibility and isolation**:
   - All serialization is encapsulated in the `recon3d.export` adapter module. The `ReconstructionResult` domain structure remains completely unaware of storage details. Changing formats or adding future serializers is confined exclusively to this module.
