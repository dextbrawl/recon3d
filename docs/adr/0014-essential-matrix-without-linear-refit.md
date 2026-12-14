# MAGSAC++ essential matrix without the linear 8-point refit

- **Status**: Accepted (supersedes ADR-0011)
- **Resolution date**: 2026-11-30

We decided to remove the linear 8-point refit that ADR-0011 applied after MAGSAC++. `estimate_two_view_geometry` uses the $E$ of the robust estimator directly (5-point with local optimization) and fine precision is left to Bundle Adjustment.

## Rationale

- **The 8-point algorithm degenerates on planar scenes.** With all 3D points on a plane, the linear system $A\,\mathrm{vec}(E) = 0$ loses rank and its null space no longer has a unique solution, so the chosen singular vector is arbitrary. The 5-point algorithm has no such degeneracy. A book seen almost head-on is practically a plane.
- **Measured with real video** (MacBook webcam, book on a turntable, 2026-11-30):

| Video | With refit | Without refit |
|---|---|---|
| `objetc_orbit3.mov` | 2/76 views, 17 points | 32/76 views, 4518 points, BA RMSE 0.27 px |
| `object_orbit2.mov` | — | 49/90 views, 10,821 points, BA RMSE 0.25 px |

- The advantage that justified the refit in ADR-0011 was machine precision (~1e-15) with zero noise on synthetic scenes, which are not planar. With realistic noise its p50 was even worse than that of MAGSAC alone (0.24° versus 0.21°).

## Consequences

- With zero noise, the two-view pose is only recovered up to the internal precision of USAC (~1e-6, single precision). The tolerances of the noiseless synthetic tests become `1e-5` for the pose and `1e-4` for the points. ADR-0008 remains in force: invariants are checked, but with that tolerance at this stage.
- A synthetic test with a nearly planar scene documents the degeneracy: the linear refit fails and the current path does not.
- The `method` parameter (MAGSAC++ versus RANSAC) is kept.
