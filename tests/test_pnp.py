import numpy as np

from recon3d.sfm import CameraPose, SyntheticScene, estimate_pose_pnp


def _assert_so3(R: np.ndarray) -> None:
    assert R.shape == (3, 3)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)


def test_pnp_recovers_exact_pose_with_zero_noise():
    """20 exact 2D-3D correspondences of a new view give back its pose to machine precision."""
    scene = SyntheticScene.create(num_cameras=4, num_points=20, shape="cube", seed=3)
    gt = scene.poses[3]

    pose, inliers = estimate_pose_pnp(scene.points_3d, scene.projections[3], scene.K)

    assert isinstance(pose, CameraPose)
    _assert_so3(pose.R)
    assert pose.t.shape == (3,)
    assert np.allclose(pose.R, gt.R, atol=1e-9)
    assert np.allclose(pose.t, gt.t, atol=1e-9)
    assert np.allclose(pose.optical_center, gt.optical_center, atol=1e-9)
    assert inliers.shape == (20,) and inliers.dtype == bool and inliers.all()


def test_pnp_ransac_isolates_30_percent_outliers_and_converges():
    """Gaussian pixel noise plus 30% corrupted 2D-3D pairs: RANSAC rejects them, pose holds."""
    rng = np.random.default_rng(11)
    scene = SyntheticScene.create(num_cameras=3, num_points=200, shape="sphere", seed=11)
    gt = scene.poses[2]
    w, h = 2.0 * scene.K[0, 2], 2.0 * scene.K[1, 2]

    points_2d = scene.projections[2] + rng.normal(0.0, 0.5, size=(200, 2))
    is_outlier = np.zeros(200, dtype=bool)
    is_outlier[rng.choice(200, size=60, replace=False)] = True
    points_2d[is_outlier] = rng.uniform([0.0, 0.0], [w, h], size=(60, 2))

    pose, inliers = estimate_pose_pnp(
        scene.points_3d, points_2d, scene.K, reprojection_threshold=2.0
    )

    _assert_so3(pose.R)
    # Every corrupted pair is rejected and nearly all genuine ones are kept
    assert not np.any(inliers & is_outlier)
    assert inliers[~is_outlier].mean() > 0.95
    # Pose error stays bounded: rotation < 0.5 deg, optical center < 1% of the unit baseline
    cos_angle = np.clip((np.trace(pose.R.T @ gt.R) - 1.0) / 2.0, -1.0, 1.0)
    assert np.degrees(np.arccos(cos_angle)) < 0.5
    assert np.linalg.norm(pose.optical_center - gt.optical_center) < 0.01
