# Geometric conventions: world-to-camera poses, array shapes and relative scale

We decided to fix the following geometric conventions strictly and immutably across the pipeline:

1. **Camera pose**: The World-to-Camera convention is adopted ($T_{w \to c} = [R \mid t]$), where a 3D point is transformed as $X_c = R X_w + t$ and projected as $x \sim K X_c$. The camera center in the world is computed as $C = -R^T t$. This convention aligns the system directly with OpenCV (`solvePnP`, `projectPoints`), COLMAP and the standard epipolar literature.
2. **Coordinate array shapes**: Canonical dimensions `(N, 2)` are imposed for image coordinates `[u, v]` and `(N, 3)` for 3D coordinates `[x, y, z]`. Any secondary format required by legacy OpenCV calls must be adapted internally and not exposed in public interfaces.
3. **Intrinsics and distortion**: Since undistortion is resolved at the input (ADR-0002), the distortion coefficient vector is zero ($D = 0$) throughout the SfM and optimization core, operating with pure linear projection.
4. **Scale**: Three-dimensional coordinates operate in an arbitrary relative scale imposed by the normalization $\|t_{0 \to 1}\| = 1.0$. Here "1" is the second registered view in temporal order, which does not necessarily coincide with the second view of the initial pair (ADR-0016).
