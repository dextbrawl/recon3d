import numpy as np
from scipy.spatial.transform import Rotation

from recon3d.sfm import (
    CameraPose,
    Observations,
    ReconstructionResult,
    SyntheticScene,
    bundle_adjust,
    bundle_adjustment_sparsity,
    reconstruct_incremental,
)


def _assert_so3(R: np.ndarray) -> None:
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)


def _exact_result(num_cameras=5, num_points=150, seed=0):
    """Synthetic scene already in the reconstruction gauge: T_0 = [I|0], ||t_1|| = 1."""
    scene = SyntheticScene.create(num_cameras=num_cameras, num_points=num_points, seed=seed)
    cam = np.repeat(np.arange(num_cameras), num_points)
    pt = np.tile(np.arange(num_points), num_cameras)
    uv = np.vstack(scene.projections)
    obs = Observations(camera_idx=cam, point_idx=pt, uv=uv)
    result = ReconstructionResult(
        points=scene.points_3d,
        errors=np.zeros(num_points),
        poses=scene.poses,
        observations=obs,
    )
    return scene, result


def _perturbed(result: ReconstructionResult, pixel_sigma: float, seed: int) -> ReconstructionResult:
    """Noisy observations plus perturbed initial poses (except camera 0) and points."""
    rng = np.random.default_rng(seed)
    obs = result.observations
    noisy = Observations(
        camera_idx=obs.camera_idx,
        point_idx=obs.point_idx,
        uv=obs.uv + rng.normal(0.0, pixel_sigma, size=obs.uv.shape),
    )
    poses = [result.poses[0]]
    for pose in result.poses[1:]:
        dR = Rotation.from_rotvec(rng.normal(0.0, 0.01, size=3)).as_matrix()
        poses.append(CameraPose(R=dR @ pose.R, t=pose.t + rng.normal(0.0, 0.02, size=3)))
    points = result.points + rng.normal(0.0, 0.02, size=result.points.shape)
    return ReconstructionResult(
        points=points, errors=result.errors, poses=poses, observations=noisy
    )


def test_sparsity_matches_camera_and_point_dependencies():
    # 3 cameras (camera 0 fixed -> no parameters), 2 points, 4 observations.
    cam = np.array([0, 1, 2, 1])
    pt = np.array([0, 0, 1, 1])

    A = bundle_adjustment_sparsity(num_cameras=3, num_points=2, camera_idx=cam, point_idx=pt)

    n_cam_params = 6 * 2
    expected = np.zeros((2 * 4, n_cam_params + 3 * 2), dtype=bool)
    for m, (c, p) in enumerate(zip(cam, pt, strict=True)):
        for row in (2 * m, 2 * m + 1):
            if c > 0:
                expected[row, 6 * (c - 1) : 6 * c] = True
            expected[row, n_cam_params + 3 * p : n_cam_params + 3 * p + 3] = True
    assert A.shape == expected.shape
    assert np.array_equal(A.toarray() != 0, expected)


def test_exact_reconstruction_is_a_fixed_point():
    scene, result = _exact_result()

    refined, report = bundle_adjust(result, scene.K)

    assert report.final_rmse < 1e-8
    assert np.allclose(refined.points, result.points, atol=1e-8)
    for est, gt in zip(refined.poses, result.poses, strict=True):
        assert np.allclose(est.R, gt.R, atol=1e-9)
        assert np.allclose(est.t, gt.t, atol=1e-9)


def test_converges_to_noise_level_with_monotone_cost():
    sigma = 1.0
    scene, exact = _exact_result(num_cameras=6, num_points=200, seed=1)
    start = _perturbed(exact, pixel_sigma=sigma, seed=1)

    refined, report = bundle_adjust(start, scene.K)

    assert report.final_cost <= report.initial_cost
    assert report.final_rmse < report.initial_rmse
    # Per-coordinate RMSE of an ML fit sits just below sigma (sigma * sqrt(1 - p / n)).
    assert 0.8 * sigma < report.final_rmse < 1.1 * sigma
    for pose in refined.poses:
        _assert_so3(pose.R)
    # Per-point errors and observations are carried over consistently.
    assert refined.errors.shape == (len(refined.points),)
    assert refined.observations is start.observations


def test_gauge_camera_zero_and_unit_baseline_are_preserved():
    scene, exact = _exact_result(num_cameras=5, num_points=150, seed=2)
    start = _perturbed(exact, pixel_sigma=0.5, seed=2)

    refined, _ = bundle_adjust(start, scene.K)

    assert np.array_equal(refined.poses[0].R, np.eye(3))
    assert np.array_equal(refined.poses[0].t, np.zeros(3))
    assert np.isclose(np.linalg.norm(refined.poses[1].t), 1.0, atol=1e-12)
    # With gauge fixed, the refined structure is close to ground truth (no free drift).
    assert np.median(np.linalg.norm(refined.points - exact.points, axis=1)) < 0.02


def test_refines_output_of_incremental_loop():
    """The incremental loop's ReconstructionResult feeds BA directly (ADR-0012 contract)."""
    scene = SyntheticScene.create(num_cameras=6, num_points=300, seed=5)
    views, _ = scene.view_features(pixel_noise=0.5, seed=5)
    initial, _ = reconstruct_incremental(views, scene.K)

    refined, report = bundle_adjust(initial, scene.K)

    assert report.final_rmse <= report.initial_rmse
    assert report.final_rmse < 0.6
    assert np.isclose(np.linalg.norm(refined.poses[1].t), 1.0, atol=1e-12)
    assert len(refined.points) == len(initial.points)


def test_looser_ftol_stops_earlier_at_the_same_noise_level():
    """ftol is the stopping knob (ADR-0017): past the optimum, extra evaluations only drift
    along a near-flat valley without lowering the RMSE."""
    sigma = 1.0
    scene, exact = _exact_result(num_cameras=6, num_points=200, seed=3)
    start = _perturbed(exact, pixel_sigma=sigma, seed=3)

    _, tight = bundle_adjust(start, scene.K, ftol=1e-10, max_nfev=None)
    _, loose = bundle_adjust(start, scene.K, ftol=1e-3, max_nfev=None)

    assert loose.num_iterations < tight.num_iterations
    assert np.isclose(loose.final_rmse, tight.final_rmse, rtol=1e-2)


def test_max_nfev_caps_the_robust_stage():
    scene, exact = _exact_result(num_cameras=6, num_points=200, seed=4)
    start = _perturbed(exact, pixel_sigma=1.0, seed=4)

    _, report = bundle_adjust(start, scene.K, ftol=1e-12, max_nfev=3)

    assert report.num_iterations <= 3


def test_pipeline_config_defaults_match_bundle_adjust():
    import inspect

    from recon3d.reconstruct import ReconstructionConfig

    params = inspect.signature(bundle_adjust).parameters
    config = ReconstructionConfig()
    assert config.ba_ftol == params["ftol"].default == 1e-5
    assert config.ba_max_nfev == params["max_nfev"].default == 200
