# Point tracks as a flat observation table and sequential registration

- **Status**: Accepted; point 3 (matching only against the last registered view) is modified by ADR-0015
- **Resolution date**: 2026-11-23

We decided, for the incremental loop (Ticket 7B, #9) and its consumption in BA (#10) and SOR (#11):

1. **Representation**: tracks are stored as a flat `Observations` table with three parallel arrays: `camera_idx (M,)`, `point_idx (M,)` and `uv (M, 2)`. Each row is a reprojection residual: "camera `camera_idx` sees point `point_idx` at pixel `uv`". During construction, the loop uses an internal per-view dictionary `keypoint -> point_id`, which does not leave the module.
2. **Contract**: `ReconstructionResult` gains an optional field `observations: Observations | None = None`. It is backward compatible. `camera_idx` indexes `poses` and `point_idx` indexes `points`. Any operation that removes points (SOR) must reindex the observations (`Observations.select_points`).
3. **Matching**: each new view is matched only against the **last registered view**. Long tracks arise by chaining: if keypoint `a` of view `k-1` already belongs to point `p`, its match `b` in view `k` adds an observation to `p`.
4. **Input seam**: the loop receives a list of `ViewFeatures(keypoints (N, 2), descriptors (N, D), colors (N, 3) | None)`. On real video they come from `extract_features`. In the synthetic tests each 3D point has a random descriptor (plus per-view noise), so the real `match_features` is tested.

## Rationale

- The flat table is exactly the shape BA needs: each row generates 2 residuals that depend on one camera and one point, and `jac_sparsity` follows directly from it.
- Carrying the observations inside the result avoids an intermediate type and lets SOR and export work on the same object.
- Sequential matching is the simplest case that works with an orbital video of keyframes.

## Consequences

- Two-view initialization only provides poses 0 and 1 (with scale $\|t_{0 \to 1}\| = 1$). The initial points are re-triangulated with the same function as the new ones, so there is a single path that creates tracks.
- There is no loop closure or track merging between non-consecutive views. If needed, the natural option is to match against the last *k* views.
- A view that cannot be registered (few 2D-3D correspondences or failed PnP) is skipped with a warning, and the next one is matched against the last registered one. The loop returns the indices of the registered views.
