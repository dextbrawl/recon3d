# Initial pair selection by baseline and non-planarity

- **Status**: Accepted
- **Resolution date**: 2026-11-30

We decided that the **initial pair** is no longer always $(0, 1)$. View 0 is kept (it fixes the world frame, ADR-0005) and its partner $j \in \{1, \dots, 10\}$ is searched for. The **first** $j$ that meets all three conditions is chosen:

1. Inlier ratio $H/E < 0.8$: a homography does not explain the scene almost as well as $E$, so it is neither planar nor pure rotation.
2. Median triangulation angle $\geq 2°$: the baseline is sufficient.
3. At least 100 valid points after triangulation (chirality and reprojection error).

If no $j$ qualifies, the one with the highest score is used and a warning is logged. Initialization uses $\|t_{0 \to j}\| = 1$ only internally. Afterwards the views are registered in index order: first $1, \dots, j-1$ and then $j+1, \dots, N-1$, with the registration window of ADR-0015.

## Rationale

- With a still camera and a rotating object, two consecutive keyframes can have very little baseline. A badly conditioned initialization contaminates the whole reconstruction, and BA does not correct it (ADR-0013, "nearly flat valley").
- The **first** valid $j$ was chosen instead of the best one: maximizing the baseline reduces the overlap with the intermediate views, which are later registered by PnP against the points of the initial pair.

## Consequences

- **Scale**: the poses of the result are delivered in temporal order and BA fixes the final scale with the baseline between the first two views registered in time ($\|t\| = 1$ between `poses[0]` and `poses[1]`). If $j > 1$ and view 1 is registered, that baseline is $0 \to 1$ even though initialization used $0 \to j$. Fixing the scale with the initial pair was ruled out because it would force BA and the consumers to know which $j$ was used.
- The incremental loop no longer traverses the views strictly in temporal order from initialization, which is why the window is defined by temporal proximity and not as "last registered".

## Clarifications (2026-11-30, during implementation)

- **Fallback scoring**: the $j$ that meets the most of the three criteria wins; on a tie, the one with the largest median triangulation angle.
- **Inliers of $E$** for the $H/E$ ratio: the points returned by the two-view reconstruction (MAGSAC++ inliers that pass the chirality check). Those of $H$: inliers of `cv2.findHomography` (RANSAC) with the same pixel threshold.
- **Scale also at the exit of the incremental loop**: `reconstruct_incremental` reorders poses and observations into temporal order and rescales poses and points so that $\|t\| = 1$ between `poses[0]` and `poses[1]`, so its result already complies with the ADR-0005 convention before BA.
