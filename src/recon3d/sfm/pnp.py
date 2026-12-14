"""Pose of a new view from known 3D points: Perspective-n-Point with RANSAC."""

import cv2
import numpy as np

from recon3d.sfm.two_view import enforce_so3
from recon3d.sfm.types import CameraPose


def estimate_pose_pnp(
    points_3d: np.ndarray,
    points_2d: np.ndarray,
    K: np.ndarray,
    reprojection_threshold: float = 2.0,
    confidence: float = 0.999,
    max_iters: int = 1000,
) -> tuple[CameraPose, np.ndarray]:
    """Estimates the world-to-camera pose [R | t] of a view observing known 3D points.

    Two stages: `cv2.solvePnPRansac` (EPnP minimal solver) separates inliers from wrong
    2D-3D matches, then Levenberg-Marquardt (`cv2.solvePnPRefineLM`) minimizes the
    reprojection error over all inliers.

    Args:
        points_3d: (N, 3) world points X_w, N >= 4.
        points_2d: (N, 2) observed pixels [u, v] (undistorted, D = 0).
        K: (3, 3) intrinsic matrix.
        reprojection_threshold: RANSAC inlier threshold in pixels.
        confidence: RANSAC confidence level.
        max_iters: Maximum RANSAC iterations.

    Returns:
        (pose, inliers): CameraPose with R in SO(3) and t of shape (3,), and an (N,) bool
        mask of the correspondences RANSAC kept.

    Raises:
        ValueError: On invalid shapes or fewer than 4 correspondences.
        RuntimeError: If RANSAC finds no consistent pose.
    """
    pts3 = np.asarray(points_3d, dtype=np.float64)
    pts2 = np.asarray(points_2d, dtype=np.float64)
    k_mat = np.asarray(K, dtype=np.float64)

    if pts3.ndim != 2 or pts3.shape[1] != 3:
        raise ValueError(f"points_3d must have shape (N, 3), got {pts3.shape}")
    if pts2.ndim != 2 or pts2.shape[1] != 2:
        raise ValueError(f"points_2d must have shape (N, 2), got {pts2.shape}")
    if len(pts3) != len(pts2):
        raise ValueError(f"points_3d and points_2d count mismatch: {len(pts3)} vs {len(pts2)}")
    if len(pts3) < 4:
        raise ValueError(f"At least 4 2D-3D correspondences required, got {len(pts3)}")
    if k_mat.shape != (3, 3):
        raise ValueError(f"K matrix must have shape (3, 3), got {k_mat.shape}")

    no_distortion = np.zeros(5)
    ok, rvec, tvec, inlier_idx = cv2.solvePnPRansac(
        objectPoints=pts3,
        imagePoints=pts2,
        cameraMatrix=k_mat,
        distCoeffs=no_distortion,
        iterationsCount=max_iters,
        reprojectionError=reprojection_threshold,
        confidence=confidence,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inlier_idx is None or len(inlier_idx) < 4:
        raise RuntimeError("PnP RANSAC failed to find a consistent camera pose")

    # OpenCV returns inlier indices as (M, 1); convert to an (N,) boolean mask
    inliers = np.zeros(len(pts3), dtype=bool)
    inliers[inlier_idx.ravel()] = True

    # OpenCV's default LM stop (20 iterations, float32 epsilon) halts around 1e-8;
    # a double-precision criterion lets exact data converge to machine precision.
    lm_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-15)
    rvec, tvec = cv2.solvePnPRefineLM(
        pts3[inliers], pts2[inliers], k_mat, no_distortion, rvec, tvec, criteria=lm_criteria
    )

    R, _ = cv2.Rodrigues(rvec)
    return CameraPose(R=enforce_so3(R), t=tvec.ravel()), inliers
