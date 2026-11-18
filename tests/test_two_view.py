import numpy as np

from recon3d.sfm import (
    SyntheticScene,
    estimate_two_view_geometry,
)
from recon3d.sfm.types import ReconstructionResult


def test_two_view_invariants_zero_noise():
    """Validates mathematical invariants on zero-noise synthetic correspondences."""
    scene = SyntheticScene.create(
        num_cameras=2,
        num_points=100,
        shape="sphere",
        seed=42,
    )
    pts0, pts1, _ = scene.get_correspondences(0, 1, noise_std=0.0, outlier_ratio=0.0)
    K = scene.K

    result = estimate_two_view_geometry(
        points0=pts0,
        points1=pts1,
        K=K,
        ransac_threshold=1.0,
        confidence=0.999,
    )

    assert isinstance(result, ReconstructionResult)
    assert len(result.poses) == 2

    # Camera 0: canonically fixed at [I | 0]
    pose0 = result.poses[0]
    assert np.allclose(pose0.R, np.eye(3), atol=1e-10)
    assert np.allclose(pose0.t, np.zeros(3), atol=1e-10)
    assert np.allclose(pose0.optical_center, np.zeros(3), atol=1e-10)

    # Camera 1: invariants
    pose1 = result.poses[1]
    # Invariant 1: SO(3) orthonormality R^T R = I and det(R) = +1
    assert np.allclose(pose1.R.T @ pose1.R, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(pose1.R), 1.0, atol=1e-10)

    # Invariant 2: Unit baseline ||t_{0 -> 1}|| = 1.0
    assert np.isclose(np.linalg.norm(pose1.t), 1.0, atol=1e-10)
    assert np.isclose(np.linalg.norm(pose1.optical_center), 1.0, atol=1e-10)

    # Recovery matches ground truth within numerical precision
    gt_pose1 = scene.poses[1]
    assert np.allclose(pose1.R, gt_pose1.R, atol=1e-6)
    assert np.allclose(pose1.t, gt_pose1.t, atol=1e-6)
    assert np.allclose(result.camera_centers[1], gt_pose1.optical_center, atol=1e-6)

    # Invariant 3: Strict Cheirality (Z > 0 in both cameras for 100% of points)
    assert result.points.shape == (100, 3)
    pts_c0 = pose0.transform(result.points)
    pts_c1 = pose1.transform(result.points)
    assert np.all(pts_c0[:, 2] > 0.0)
    assert np.all(pts_c1[:, 2] > 0.0)

    # Reconstructed 3D points match ground truth exactly
    assert np.allclose(result.points, scene.points_3d, atol=1e-5)

    # Invariant 4: Reprojection residuals near zero (< 1e-5 px)
    assert result.errors.shape == (100,)
    assert np.all(result.errors < 1e-5)

    # Invariant 5: Epipolar constraint x_1_norm^T @ E @ x_0_norm = 0
    t_skew = np.array(
        [
            [0.0, -pose1.t[2], pose1.t[1]],
            [pose1.t[2], 0.0, -pose1.t[0]],
            [-pose1.t[1], pose1.t[0], 0.0],
        ]
    )
    E = t_skew @ pose1.R
    K_inv = np.linalg.inv(K)
    pts0_hom = np.column_stack([pts0, np.ones(len(pts0))])
    pts1_hom = np.column_stack([pts1, np.ones(len(pts1))])
    pts0_norm = (K_inv @ pts0_hom.T).T
    pts1_norm = (K_inv @ pts1_hom.T).T

    # Compute epipolar error for each point: x1^T E x0
    epipolar_errors = np.abs(np.sum(pts1_norm * (pts0_norm @ E.T), axis=1))
    assert np.all(epipolar_errors < 1e-6)
