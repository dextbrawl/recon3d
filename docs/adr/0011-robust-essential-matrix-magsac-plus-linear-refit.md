# Robust estimation of E: MAGSAC++ for inliers + linear 8-point refit in float64

- **Status**: Superseded by ADR-0014 (2026-11-30): the 8-point refit degenerates on nearly planar scenes
- **Resolution date**: 2026-11-21

We decided to estimate the essential matrix in two stages inside `estimate_two_view_geometry`:

1. **Robust inlier classification** with `cv2.findEssentialMat(method=cv2.USAC_MAGSAC)` (MAGSAC++, 5-point algorithm with local optimization). The method is exposed as a `method` parameter in case we want to compare it with `cv2.RANSAC`.
2. **Least-squares refit** of $E$ over all inliers with the linear 8-point algorithm in normalized coordinates $\hat{x} = K^{-1}[u, v, 1]^T$, implemented in NumPy `float64`, and projection onto the essential manifold (singular values $(1, 1, 0)$).

## Rationale

Measured on 20 synthetic scenes (cube, 300 points, 0.5 px noise and 20 % outliers), with the rotation error at percentiles p50 / p90 / max:

| Estimator | p50 | p90 | max | Zero noise ($\max\lvert R - R_{GT}\rvert$) |
|---|---|---|---|---|
| `cv2.RANSAC` (minimal sample) | 1.27° | 2.73° | 3.63° | ~1e-15 |
| `cv2.USAC_MAGSAC` alone | 0.21° | 0.40° | 0.56° | ~1e-6 |
| MAGSAC++ + 8-point `float64` | 0.24° | 0.44° | 0.87° | ~1e-15 |

- Classic RANSAC returns the model of the best minimal sample, without refitting it on the consensus set, and is therefore imprecise under noise.
- The USAC paths in OpenCV 5 refine in single precision, which prevents recovering the pose to machine precision with zero noise (criterion of ADR-0008 and Ticket 3).
- The combination meets both requirements. It also separates, in a pedagogical way, *which points are reliable* (robust stage) from *which is the best model for them* (least squares).

## Consequences

- If there are fewer than 8 inliers, the $E$ from the robust estimator is kept.
- Optimal refinement (nonlinear, on the reprojection error) is left to Bundle Adjustment (Ticket 8).
