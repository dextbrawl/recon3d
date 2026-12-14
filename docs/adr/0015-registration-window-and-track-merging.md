# Registration window and track merging

- **Status**: Accepted (modifies point 3 and the consequences of ADR-0012)
- **Resolution date**: 2026-11-30

We decided that each new view $k$ is not matched only against the last registered one, but against its **registration window**: the $M = 5$ already-registered views closest to $k$ by temporal index. Views are still registered in index order.

1. **Registration (PnP)**: the descriptors of $k$ are matched against those of each view in the window, and the 2D-3D correspondences from all of them are pooled. If a keypoint of $k$ points to different 3D points depending on the view, the one from the temporally closest view is used. RANSAC discards the inconsistent ones.
2. **Mapping (triangulation)**: $k$ is triangulated against each view in the window, from the closest to the farthest, and keypoints that already have a 3D point in either of the two views are skipped. This way a track that is lost in $k-1$ and reappears in $k-2$ is extended instead of duplicated.

## Rationale

- **Fragile chain, measured with real video**: with matching only against the last view, a single view that cannot be registered (for example, the white edge of the pages with ~150 SIFT features) is enough to prevent any later view from registering. This is what cut video 2 at view 49 of 90.
- **Duplicate points**: a point not seen in $k-1$ was triangulated again as a distinct point, which weakens BA and produces duplicate layers in the cloud.
- Matching against **all** registered views (quadratic cost and spurious matches with the opposite face of the object) and **retrying at the end** the skipped views (it does not avoid duplicates) were ruled out.

## Consequences

- Matching costs ~$M$ times more per view, which is affordable compared with BA.
- There is still no loop closure. The accumulated drift will be evaluated with the benchmark before deciding whether intermediate BA or loop closure is needed.
