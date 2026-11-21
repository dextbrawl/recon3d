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


def test_cheirality_disambiguation_rejects_spurious_solutions():
    """Chirality selects the unique valid pose and rejects the 3 spurious ones."""
    from recon3d.sfm.two_view import (
        decompose_essential_matrix_candidates,
        evaluate_pose_chirality,
    )

    scene = SyntheticScene.create(
        num_cameras=2,
        num_points=100,
        shape="cube",
        seed=101,
    )
    pts0, pts1, _ = scene.get_correspondences(0, 1, noise_std=0.0)
    K = scene.K
    gt_pose1 = scene.poses[1]

    # Compute ground truth E
    t = gt_pose1.t
    t_skew = np.array(
        [
            [0.0, -t[2], t[1]],
            [t[2], 0.0, -t[0]],
            [-t[1], t[0], 0.0],
        ]
    )
    E = t_skew @ gt_pose1.R

    candidates = decompose_essential_matrix_candidates(E)
    assert len(candidates) == 4

    chirality_counts = []
    for R_cand, t_cand in candidates:
        # Check that candidate R is valid SO(3)
        assert np.allclose(R_cand.T @ R_cand, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(R_cand), 1.0, atol=1e-10)
        # Check unit baseline
        assert np.isclose(np.linalg.norm(t_cand), 1.0, atol=1e-10)

        count, _ = evaluate_pose_chirality(R_cand, t_cand, pts0, pts1, K)
        chirality_counts.append(count)

    # Exactly one solution has all 100 points with positive depth in both cameras
    assert max(chirality_counts) == 100
    assert chirality_counts.count(100) == 1

    # The 3 spurious solutions fail chirality (0 or strictly < 100 points)
    spurious_counts = [c for c in chirality_counts if c < 100]
    assert len(spurious_counts) == 3
    for c in spurious_counts:
        assert c < 100

    # The winning solution matches ground truth pose
    best_idx = int(np.argmax(chirality_counts))
    best_R, best_t = candidates[best_idx]
    assert np.allclose(best_R, gt_pose1.R, atol=1e-6)
    assert np.allclose(best_t, gt_pose1.t, atol=1e-6)


def _rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Geodesic angle between two rotations: acos((trace(R_a^T R_b) - 1) / 2)."""
    cos_theta = (np.trace(R_a.T @ R_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))))


def test_ransac_recovers_pose_with_noise_and_outliers():
    """With 0.5 px Gaussian noise and 20% outliers, RANSAC still recovers the relative pose."""
    scene = SyntheticScene.create(num_cameras=2, num_points=300, shape="cube", seed=7)
    pts0, pts1, inlier_mask = scene.get_correspondences(
        0, 1, noise_std=0.5, outlier_ratio=0.2, seed=7
    )
    gt_pose1 = scene.poses[1]

    result = estimate_two_view_geometry(pts0, pts1, scene.K, ransac_threshold=1.0)
    pose1 = result.poses[1]

    # Rotation error below 1 degree
    assert _rotation_angle_deg(pose1.R, gt_pose1.R) < 1.0

    # Translation direction error below 2 degrees (both are unit vectors)
    cos_t = np.clip(np.dot(pose1.t, gt_pose1.t), -1.0, 1.0)
    assert np.degrees(np.arccos(cos_t)) < 2.0

    # Outliers are rejected: the surviving points are (at most) the genuine inliers
    assert len(result.points) <= int(inlier_mask.sum())
    assert len(result.points) > 0.8 * int(inlier_mask.sum())

    # Residuals of kept points stay within the RANSAC noise regime
    assert np.median(result.errors) < 1.0
