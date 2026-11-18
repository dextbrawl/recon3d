import numpy as np

from recon3d.sfm.synthetic import (
    SyntheticScene,
    create_synthetic_points,
    generate_orbital_cameras,
)
from recon3d.sfm.types import CameraPose


def test_create_synthetic_points_shapes():
    num_points = 120
    center = np.array([0.0, 0.0, 3.0])
    radius = 0.5

    for shape in ["sphere", "cube", "cylinder"]:
        pts = create_synthetic_points(
            shape=shape,
            num_points=num_points,
            radius=radius,
            center=center,
            seed=42,
        )
        assert isinstance(pts, np.ndarray)
        assert pts.shape == (num_points, 3)
        assert pts.dtype == np.float64
        # All points must be in front of the camera (Z > 0)
        assert np.all(pts[:, 2] > 0)
        # Check bounding region around center
        dist_to_center = np.linalg.norm(pts - center, axis=1)
        assert np.all(dist_to_center <= radius * np.sqrt(3) + 1e-5)


def test_camera_pose_optical_center_and_projection():
    # Camera at origin looking along +Z
    R0 = np.eye(3)
    t0 = np.zeros(3)
    pose0 = CameraPose(R=R0, t=t0)
    assert np.allclose(pose0.optical_center, np.zeros(3))

    # Camera displaced by t = [0, 0, -1] with R = I
    # C = -R^T t = [0, 0, 1]
    pose1 = CameraPose(R=np.eye(3), t=np.array([0.0, 0.0, -1.0]))
    assert np.allclose(pose1.optical_center, np.array([0.0, 0.0, 1.0]))

    # Test analytical projection
    K = np.array(
        [
            [1000.0, 0.0, 500.0],
            [0.0, 1000.0, 400.0],
            [0.0, 0.0, 1.0],
        ]
    )
    points_3d = np.array(
        [
            [0.0, 0.0, 2.0],
            [1.0, -1.0, 2.0],
        ]
    )
    # For point (0, 0, 2):
    # u = 1000 * (0/2) + 500 = 500
    # v = 1000 * (0/2) + 400 = 400
    # For point (1, -1, 2):
    # u = 1000 * (1/2) + 500 = 1000
    # v = 1000 * (-1/2) + 400 = -100
    expected_2d = np.array(
        [
            [500.0, 400.0],
            [1000.0, -100.0],
        ]
    )
    proj = pose0.project(points_3d, K)
    assert np.allclose(proj, expected_2d)


def test_generate_orbital_cameras_extensible():
    # Test N = 2 cameras
    poses_2, K = generate_orbital_cameras(num_cameras=2, radius=3.0)
    assert len(poses_2) == 2
    assert K.shape == (3, 3)

    # Camera 0 is canonically at [I | 0]
    assert np.allclose(poses_2[0].R, np.eye(3))
    assert np.allclose(poses_2[0].t, np.zeros(3))
    assert np.allclose(poses_2[0].optical_center, np.zeros(3))

    # Camera 1 has unit baseline ||t_{0 -> 1}|| = 1.0
    baseline_t = np.linalg.norm(poses_2[1].t)
    assert np.isclose(baseline_t, 1.0)
    baseline_C = np.linalg.norm(poses_2[1].optical_center - poses_2[0].optical_center)
    assert np.isclose(baseline_C, 1.0)

    # Both rotations are in SO(3): R^T R = I, det(R) = +1
    for pose in poses_2:
        assert np.allclose(pose.R.T @ pose.R, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(pose.R), 1.0, atol=1e-10)

    # Test N = 5 cameras
    poses_5, _ = generate_orbital_cameras(num_cameras=5, radius=3.0)
    assert len(poses_5) == 5
    for pose in poses_5:
        assert np.allclose(pose.R.T @ pose.R, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(pose.R), 1.0, atol=1e-10)


def test_synthetic_scene_projections_and_correspondences():
    scene = SyntheticScene.create(
        num_cameras=3,
        num_points=100,
        shape="sphere",
        seed=123,
    )
    assert scene.num_cameras == 3
    assert scene.num_points == 100
    assert len(scene.projections) == 3

    for proj in scene.projections:
        assert proj.shape == (100, 2)
        # Verify coordinates are valid pixel numbers
        assert not np.any(np.isnan(proj))
        assert not np.any(np.isinf(proj))

    # Noise-free correspondences
    pts0, pts1, mask = scene.get_correspondences(0, 1)
    assert pts0.shape == (100, 2)
    assert pts1.shape == (100, 2)
    assert mask.shape == (100,)
    assert np.all(mask)  # All are inliers
    assert np.allclose(pts0, scene.projections[0])
    assert np.allclose(pts1, scene.projections[1])

    # Noisy correspondences with outliers
    noise_std = 0.5
    outlier_ratio = 0.2
    pts0_n, pts1_n, mask_n = scene.get_correspondences(
        0, 1, noise_std=noise_std, outlier_ratio=outlier_ratio, seed=42
    )
    assert pts0_n.shape == (100, 2)
    assert pts1_n.shape == (100, 2)
    # Check that ~20% are marked as outliers
    num_outliers = np.sum(~mask_n)
    assert num_outliers == int(100 * outlier_ratio)

    # Inliers should be close to ground truth within ~4 sigma
    inlier_indices = np.where(mask_n)[0]
    diff0 = np.abs(pts0_n[inlier_indices] - pts0[inlier_indices])
    assert np.all(diff0 < 4.0 * noise_std + 1e-3)
