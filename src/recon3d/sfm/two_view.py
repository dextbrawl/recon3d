import cv2
import numpy as np

from recon3d.sfm.types import CameraPose, ReconstructionResult


def enforce_so3(R: np.ndarray) -> np.ndarray:
    """Projects a 3x3 matrix onto SO(3) using SVD to guarantee R^T R = I and det(R) = +1."""
    u, _, vt = np.linalg.svd(R)
    r_orth = u @ vt
    if np.linalg.det(r_orth) < 0.0:
        u[:, -1] *= -1.0
        r_orth = u @ vt
    return r_orth


def estimate_two_view_geometry(
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    ransac_threshold: float = 1.0,
    confidence: float = 0.999,
    max_iters: int = 1000,
) -> ReconstructionResult:
    """Estimates calibrated two-view geometry, relative pose, and triangulates 3D points.

    Canonically fixes Camera 0 at [I | 0] with unit baseline ||t_{0 -> 1}|| = 1.0.

    Args:
        points0: (N, 2) pixel coordinates in camera 0.
        points1: (N, 2) pixel coordinates in camera 1.
        K: (3, 3) camera intrinsic matrix (D = 0).
        ransac_threshold: Maximum epipolar distance in pixels for RANSAC inliers.
        confidence: Desired RANSAC confidence level (e.g. 0.999).
        max_iters: Maximum RANSAC iterations.

    Returns:
        ReconstructionResult with camera poses T_0, T_1, 3D points, and reprojection errors.

    Raises:
        ValueError: If input dimensions or point counts are invalid.
        RuntimeError: If essential matrix estimation or chirality check fails.
    """
    pts0 = np.asarray(points0, dtype=np.float64)
    pts1 = np.asarray(points1, dtype=np.float64)
    k_mat = np.asarray(K, dtype=np.float64)

    if pts0.ndim != 2 or pts0.shape[1] != 2:
        raise ValueError(f"points0 must have shape (N, 2), got {pts0.shape}")
    if pts1.ndim != 2 or pts1.shape[1] != 2:
        raise ValueError(f"points1 must have shape (N, 2), got {pts1.shape}")
    if len(pts0) != len(pts1):
        raise ValueError(f"points0 and points1 count mismatch: {len(pts0)} vs {len(pts1)}")
    if len(pts0) < 5:
        raise ValueError(f"At least 5 point correspondences required, got {len(pts0)}")
    if k_mat.shape != (3, 3):
        raise ValueError(f"K matrix must have shape (3, 3), got {k_mat.shape}")

    # 1. Estimate Essential Matrix E using 5-point algorithm with RANSAC
    # cv2.findEssentialMat expects (N, 1, 2) or (N, 2) float32/float64
    E, mask_e = cv2.findEssentialMat(
        points1=pts0,
        points2=pts1,
        cameraMatrix=k_mat,
        method=cv2.RANSAC,
        prob=confidence,
        threshold=ransac_threshold,
        maxIters=max_iters,
    )

    if E is None or mask_e is None:
        raise RuntimeError("Failed to compute Essential matrix from 2D correspondences")

    # In case multiple 3x3 solutions were returned stacked vertically
    if E.shape[0] > 3:
        E = E[:3, :3]

    # 2. Decompose E and recover pose with chirality check (Z > 0)
    num_inliers, R_rec, t_rec, mask_pose = cv2.recoverPose(
        E=E,
        points1=pts0,
        points2=pts1,
        cameraMatrix=k_mat,
        mask=mask_e.copy(),
    )

    if num_inliers < 5:
        raise RuntimeError(f"Chirality check failed: only {num_inliers} points passed Z > 0 test")

    # Enforce exact mathematical invariants
    R1 = enforce_so3(R_rec)
    t1 = t_rec.ravel() / np.linalg.norm(t_rec)

    # Inlier indices from both RANSAC and chirality check
    inlier_indices = np.where(mask_pose.ravel() > 0)[0]

    # 3. Triangulate inlier points
    P0 = k_mat @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = k_mat @ np.hstack([R1, t1[:, np.newaxis]])

    pts0_in = pts0[inlier_indices]
    pts1_in = pts1[inlier_indices]

    pts4d = cv2.triangulatePoints(
        projMatr1=P0,
        projMatr2=P1,
        projPoints1=pts0_in.T,
        projPoints2=pts1_in.T,
    )
    # Homogeneous divide to obtain Euclidean coordinates X_w
    points_3d = (pts4d[:3, :] / pts4d[3, :]).T

    # 4. Strict chirality verification (Z > 0 in both cameras)
    zc0 = points_3d[:, 2]
    pts_c1 = points_3d @ R1.T + t1
    zc1 = pts_c1[:, 2]

    positive_depth = (zc0 > 0.0) & (zc1 > 0.0)
    if not np.all(positive_depth):
        points_3d = points_3d[positive_depth]
        pts0_in = pts0_in[positive_depth]
        pts1_in = pts1_in[positive_depth]
        pts_c1 = pts_c1[positive_depth]
        zc0 = zc0[positive_depth]
        zc1 = pts_c1[:, 2]
        inlier_indices = inlier_indices[positive_depth]

    if len(points_3d) < 5:
        raise RuntimeError(
            f"Triangulation yielded insufficient positive depth points: {len(points_3d)}"
        )

    # 5. Compute reprojection errors
    fx, fy = k_mat[0, 0], k_mat[1, 1]
    cx, cy = k_mat[0, 2], k_mat[1, 2]

    # Camera 0 projection
    u0_proj = fx * (points_3d[:, 0] / zc0) + cx
    v0_proj = fy * (points_3d[:, 1] / zc0) + cy
    err0 = np.sqrt((u0_proj - pts0_in[:, 0]) ** 2 + (v0_proj - pts0_in[:, 1]) ** 2)

    # Camera 1 projection
    u1_proj = fx * (pts_c1[:, 0] / zc1) + cx
    v1_proj = fy * (pts_c1[:, 1] / zc1) + cy
    err1 = np.sqrt((u1_proj - pts1_in[:, 0]) ** 2 + (v1_proj - pts1_in[:, 1]) ** 2)

    errors = (err0 + err1) / 2.0

    pose0 = CameraPose(R=np.eye(3), t=np.zeros(3))
    pose1 = CameraPose(R=R1, t=t1)

    return ReconstructionResult(
        points=points_3d,
        errors=errors,
        poses=[pose0, pose1],
    )
