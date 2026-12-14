"""Global Bundle Adjustment with SciPy and a sparse Jacobian (Ticket 8).

Jointly refines camera poses and 3D points to minimize the 2D reprojection residuals
of every observation (ADR-0012 table). Design choices:

- Parameters: camera 0 is fixed at [I | 0] and gets no parameters. Cameras 1..C-1 have
  6 each (Rodrigues rotation vector + translation) and points have 3 each.
- Sparsity: each observation produces 2 residuals that depend only on its camera's 6
  parameters and its point's 3. `jac_sparsity` tells SciPy so, and the cost becomes
  linear in the number of observations instead of quadratic.
- Loss: Huber with `f_scale` in pixels (robust to residual wrong matches), after a
  plain least-squares warm start. f_scale defaults to 2 px, above typical SIFT noise:
  with f_scale ~ sigma most residuals sit at the Huber knee and SciPy needs ~10x more
  evaluations to converge (measured: 1440 vs 277 evaluations, 6 cameras x 200 points).
- Scale gauge: the reprojection cost is invariant to a global scale. ||t_1|| is left
  free during optimization and the whole scene is divided by ||t_1|| at the end, which
  restores ||t_{0->1}|| = 1 exactly without changing the cost.
- Stopping (ADR-0017): ftol = 1e-5 and at most 200 evaluations per stage. On real video
  (~15k-37k parameters) the optimum is reached in ~50-150 evaluations; past it, inexact
  TRF/lsmr steps keep lowering the cost by ~1e-6 per step while drifting along a
  near-flat valley, so SciPy's default ftol = 1e-8 (with no cap) ran for ~35 minutes
  without lowering the RMSE.
"""

from dataclasses import dataclass
from functools import partial

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation

from recon3d.sfm.types import CameraPose, ReconstructionResult

_CAM = 6  # parameters per free camera
_PT = 3  # parameters per point


@dataclass(frozen=True)
class BundleAdjustmentReport:
    """Optimization summary.

    Attributes:
        initial_cost, final_cost: robust cost 0.5 * sum(rho(r^2)) before and after.
        initial_rmse, final_rmse: per-coordinate RMSE of the raw residuals, in pixels.
        num_iterations: function evaluations of the final (robust) stage.
        success: SciPy convergence flag.
    """

    initial_cost: float
    final_cost: float
    initial_rmse: float
    final_rmse: float
    num_iterations: int
    success: bool


def bundle_adjustment_sparsity(
    num_cameras: int, num_points: int, camera_idx: np.ndarray, point_idx: np.ndarray
):
    """Boolean sparsity pattern (2M x [6(C-1) + 3P]) of the BA Jacobian.

    Rows 2m and 2m+1 (u and v of observation m) depend only on the parameters of camera
    camera_idx[m] (none for camera 0, which is fixed) and of point point_idx[m].
    """
    cam = np.asarray(camera_idx)
    pt = np.asarray(point_idx)
    n_cam_params = _CAM * (num_cameras - 1)
    A = lil_matrix((2 * len(cam), n_cam_params + _PT * num_points), dtype=bool)
    rows = np.arange(len(cam))
    free = cam > 0
    for j in range(_CAM):
        for uv in (0, 1):
            A[2 * rows[free] + uv, _CAM * (cam[free] - 1) + j] = True
    for j in range(_PT):
        for uv in (0, 1):
            A[2 * rows + uv, n_cam_params + _PT * pt + j] = True
    return A


def _pack(poses: list[CameraPose], points: np.ndarray) -> np.ndarray:
    cams = [np.hstack([Rotation.from_matrix(p.R).as_rotvec(), p.t]) for p in poses[1:]]
    return np.hstack([np.ravel(cams), points.ravel()])


def _unpack(x: np.ndarray, num_cameras: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns rotations (C, 3, 3), translations (C, 3) and points (P, 3); camera 0 = [I|0]."""
    n = _CAM * (num_cameras - 1)
    cams = x[:n].reshape(-1, _CAM)
    R = np.concatenate([np.eye(3)[None], Rotation.from_rotvec(cams[:, :3]).as_matrix()])
    t = np.vstack([np.zeros(3), cams[:, 3:]])
    return R, t, x[n:].reshape(-1, 3)


def _residuals(x, num_cameras, cam_idx, pt_idx, uv, K) -> np.ndarray:
    """Flattened [du_0, dv_0, du_1, ...] reprojection residuals in pixels."""
    R, t, points = _unpack(x, num_cameras)
    # X_c = R X_w + t for every observation, vectorized over rows.
    pts_c = np.einsum("mij,mj->mi", R[cam_idx], points[pt_idx]) + t[cam_idx]
    proj = (pts_c @ K.T)[:, :2] / pts_c[:, 2:3]
    return (proj - uv).ravel()


_LOSSES = {
    "linear": lambda z: z,
    "huber": lambda z: np.where(z <= 1.0, z, 2.0 * np.sqrt(z) - 1.0),
    "soft_l1": lambda z: 2.0 * (np.sqrt(1.0 + z) - 1.0),
    "cauchy": np.log1p,
    "arctan": np.arctan,
}


def _robust_cost(residuals: np.ndarray, loss: str, f_scale: float) -> float:
    """SciPy's cost 0.5 * f_scale^2 * sum(rho((r / f_scale)^2)) for a named loss."""
    z = (residuals / f_scale) ** 2
    return float(0.5 * f_scale**2 * np.sum(_LOSSES[loss](z)))


def bundle_adjust(
    result: ReconstructionResult,
    K: np.ndarray,
    loss: str = "huber",
    f_scale: float = 2.0,
    ftol: float = 1e-5,
    max_nfev: int | None = 200,
) -> tuple[ReconstructionResult, BundleAdjustmentReport]:
    """Refines poses and points of a reconstruction by minimizing reprojection error.

    Args:
        result: Reconstruction with observations; poses[0] must be [I | 0] and at least
            2 poses are required.
        K: (3, 3) intrinsic matrix (D = 0).
        loss: SciPy robust loss ('huber', 'soft_l1', 'linear', ...).
        f_scale: Inlier residual scale of the robust loss, in pixels (about 2-3 sigma).
        ftol: Relative cost decrease below which each stage stops (SciPy's ftol).
        max_nfev: Cap on function evaluations per stage (None = SciPy's default, 100 x
            number of parameters).

    Returns:
        (refined, report): new ReconstructionResult with refined poses and points, the
        unit first baseline restored, per-point mean reprojection errors, and the same
        observations and colors; plus a BundleAdjustmentReport.

    Raises:
        ValueError: if observations are missing, fewer than 2 poses, or poses[0] != [I|0].
    """
    obs = result.observations
    if obs is None or len(obs) == 0:
        raise ValueError("bundle_adjust requires a result with observations")
    num_cameras = len(result.poses)
    if num_cameras < 2:
        raise ValueError(f"At least 2 poses are required, got {num_cameras}")
    p0 = result.poses[0]
    if not (np.allclose(p0.R, np.eye(3)) and np.allclose(p0.t, 0.0)):
        raise ValueError("poses[0] must be the canonical [I | 0] (gauge)")
    if loss not in _LOSSES:
        raise ValueError(f"loss must be one of {sorted(_LOSSES)}, got {loss!r}")
    k_mat = np.asarray(K, dtype=np.float64)

    args = (num_cameras, obs.camera_idx, obs.point_idx, obs.uv, k_mat)
    x0 = _pack(result.poses, result.points)
    sparsity = bundle_adjustment_sparsity(
        num_cameras, len(result.points), obs.camera_idx, obs.point_idx
    )
    solve = partial(
        least_squares,
        _residuals,
        jac_sparsity=sparsity,
        x_scale="jac",
        method="trf",
        ftol=ftol,
        max_nfev=max_nfev,
        args=args,
    )
    # Stage 1 (only for robust losses): plain least squares from the initial guess. With
    # residuals far above f_scale, every observation sits in the robust regime and the
    # robust solver crawls; a linear warm start brings them near the noise level first.
    x_start = x0 if loss == "linear" else solve(x0).x
    # Stage 2: the requested (robust) loss.
    solution = solve(x_start, loss=loss, f_scale=f_scale)

    r0 = _residuals(x0, *args)
    r1 = solution.fun

    # Restore the scale gauge ||t_{0->1}|| = 1 (cost-invariant).
    R, t, points = _unpack(solution.x, num_cameras)
    scale = np.linalg.norm(t[1])
    t, points = t / scale, points / scale
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3))]
    poses += [CameraPose(R=R[c], t=t[c]) for c in range(1, num_cameras)]

    norms = np.linalg.norm(r1.reshape(-1, 2), axis=1)
    counts = np.bincount(obs.point_idx, minlength=len(points))
    errors = np.bincount(obs.point_idx, weights=norms, minlength=len(points)) / np.maximum(
        counts, 1
    )

    refined = ReconstructionResult(
        points=points,
        errors=errors,
        poses=poses,
        colors=result.colors,
        observations=obs,
    )
    report = BundleAdjustmentReport(
        initial_cost=_robust_cost(r0, loss, f_scale),
        final_cost=_robust_cost(r1, loss, f_scale),
        initial_rmse=float(np.sqrt(np.mean(r0**2))),
        final_rmse=float(np.sqrt(np.mean(r1**2))),
        num_iterations=int(solution.nfev),
        success=bool(solution.success),
    )
    return refined, report
