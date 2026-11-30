"""Evaluation of a monocular reconstruction against a reference (ADR-0007).

A monocular reconstruction is only defined up to a global similarity (gauge freedom):
rotation, translation and scale (7 DoF). Before comparing against ground truth or COLMAP
we therefore align the estimated camera centres to the reference ones with a Sim(3)
transform (Umeyama), and only then measure:

- ATE: Absolute Trajectory Error of the optical centres C_i = -R_i^T t_i.
- Geodesic rotation error of each camera, in degrees.
- Symmetric Chamfer distance between two point clouds.

Conventions (ADR-0005): poses are world-to-camera, X_c = R X_w + t; point arrays are (N, 3).
"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from recon3d.sfm.types import CameraPose


def _check_points(points: np.ndarray, name: str) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {pts.shape}")
    return pts


@dataclass(frozen=True)
class Sim3:
    """Similarity transform of the world frame: X' = s * R @ X + t."""

    s: float
    R: np.ndarray
    t: np.ndarray

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Applies the transform to (N, 3) points."""
        return self.s * _check_points(points, "points") @ self.R.T + self.t


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least-squares similarity transform (Umeyama, 1991) such that dst ~ s * R @ src + t.

    Args:
        src: (N, 3) source points, N >= 3.
        dst: (N, 3) corresponding target points.

    Returns:
        (s, R, t): scalar scale, (3, 3) proper rotation (det = +1, never a reflection)
        and (3,) translation.

    Raises:
        ValueError: if shapes are not (N, 3), differ, or N < 3.
    """
    src = _check_points(src, "src")
    dst = _check_points(dst, "dst")
    if src.shape != dst.shape:
        raise ValueError(f"src and dst must have the same shape, got {src.shape} and {dst.shape}")
    n = src.shape[0]
    if n < 3:
        raise ValueError(f"At least 3 correspondences are required, got {n}")

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    # Cross-covariance of the centred sets and its SVD.
    cov = dst_c.T @ src_c / n
    U, D, Vt = np.linalg.svd(cov)

    # Flip the last axis if needed so that det(R) = +1 (no reflection).
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0

    R = U @ S @ Vt
    var_src = np.sum(src_c**2) / n
    s = float(np.sum(D * np.diag(S)) / var_src)
    t = mu_dst - s * R @ mu_src
    return s, R, t


def _centers(poses: list[CameraPose]) -> np.ndarray:
    return np.array([p.optical_center for p in poses]).reshape(-1, 3)


def _check_pair(est: list[CameraPose], ref: list[CameraPose]) -> None:
    if len(est) != len(ref):
        raise ValueError(
            f"est and ref must have the same number of poses, got {len(est)}, {len(ref)}"
        )


def align_poses(est: list[CameraPose], ref: list[CameraPose]) -> Sim3:
    """Sim(3) that maps the estimated camera centres onto the reference ones."""
    _check_pair(est, ref)
    s, R, t = umeyama_sim3(_centers(est), _centers(ref))
    return Sim3(s, R, t)


def apply_sim3_to_pose(pose: CameraPose, sim3: Sim3) -> CameraPose:
    """Expresses a camera in the world frame X' = s R_s X + t_s.

    The optical centre moves like any point: C' = s R_s C + t_s. The rotation of the
    camera (world -> camera) changes by the inverse of the world rotation:
    R_c' = R_c R_s^T (since X_c = R_c X = R_c R_s^T X'_rot). The translation follows from
    t' = -R_c' C'. Scale does not affect R_c'.
    """
    R_new = pose.R @ sim3.R.T
    C_new = sim3.s * sim3.R @ pose.optical_center + sim3.t
    return CameraPose(R=R_new, t=-R_new @ C_new)


@dataclass(frozen=True)
class TrajectoryError:
    """ATE statistics (same units as the reference) and the Sim(3) used to align."""

    rmse: float
    mean: float
    median: float
    sim3: Sim3


def absolute_trajectory_error(est: list[CameraPose], ref: list[CameraPose]) -> TrajectoryError:
    """Absolute Trajectory Error of the optical centres after Sim(3) alignment.

    Residual per camera: e_i = || s R C_est_i + t - C_ref_i ||. Returns RMSE, mean and
    median of e_i together with the alignment.
    """
    sim3 = align_poses(est, ref)
    residuals = np.linalg.norm(sim3.apply(_centers(est)) - _centers(ref), axis=1)
    return TrajectoryError(
        rmse=float(np.sqrt(np.mean(residuals**2))),
        mean=float(residuals.mean()),
        median=float(np.median(residuals)),
        sim3=sim3,
    )


@dataclass(frozen=True)
class RotationError:
    """Geodesic rotation error in degrees: one value per camera plus statistics."""

    per_camera: np.ndarray
    mean: float
    median: float
    max: float


def rotation_angle_deg(R: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix (its angle about its own axis), in degrees.

    atan2 of (sin, cos) stays accurate for tiny angles, unlike arccos((trace - 1) / 2).
    """
    sin_vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return float(np.degrees(np.arctan2(np.linalg.norm(sin_vec) / 2, (np.trace(R) - 1) / 2)))


def rotation_error_deg(est: list[CameraPose], ref: list[CameraPose], sim3: Sim3) -> RotationError:
    """Geodesic angle of R_ref^T R_est_aligned for every camera, in degrees.

    The estimated cameras are first moved into the reference world with
    `apply_sim3_to_pose` (R_est_aligned = R_est R_s^T).
    """
    _check_pair(est, ref)
    angles = []
    for e, r in zip(est, ref, strict=True):
        angles.append(rotation_angle_deg(r.R.T @ apply_sim3_to_pose(e, sim3).R))
    per_camera = np.array(angles)
    return RotationError(
        per_camera=per_camera,
        mean=float(per_camera.mean()),
        median=float(np.median(per_camera)),
        max=float(per_camera.max()),
    )


def chamfer_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric Chamfer distance between two point clouds.

    chamfer(a, b) = ( mean_{p in a} min_{q in b} ||p - q||
                    + mean_{q in b} min_{p in a} ||q - p|| ) / 2

    Using means (not sums) makes it independent of the number of points; duplicating
    points of a cloud does not change it. Two parallel planar grids at distance d,
    with aligned points, give exactly d. Units are those of the inputs.
    """
    a = _check_points(a, "a")
    b = _check_points(b, "b")
    if a.shape[0] == 0 or b.shape[0] == 0:
        raise ValueError("Both point clouds must be non-empty")
    d_ab = cKDTree(b).query(a)[0].mean()
    d_ba = cKDTree(a).query(b)[0].mean()
    return float((d_ab + d_ba) / 2)
