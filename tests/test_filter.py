import numpy as np
import pytest

from recon3d.filter import remove_statistical_outliers
from recon3d.sfm import CameraPose, ReconstructionResult
from recon3d.sfm.synthetic import create_synthetic_points


def _result(points, errors=None, colors=None) -> ReconstructionResult:
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3)), CameraPose(R=np.eye(3), t=[1.0, 0, 0])]
    if errors is None:
        errors = np.zeros(len(points))
    return ReconstructionResult(points=points, errors=errors, poses=poses, colors=colors)


def test_removes_far_outliers_and_keeps_dense_sphere():
    sphere = create_synthetic_points("sphere", num_points=500, radius=0.5, seed=0)
    rng = np.random.default_rng(1)
    directions = rng.normal(size=(10, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    outliers = np.array([0.0, 0.0, 3.0]) + directions * rng.uniform(5.0, 10.0, size=(10, 1))
    result = _result(np.vstack([sphere, outliers]))

    filtered = remove_statistical_outliers(result)

    # Every outlier removed, >95% of the sphere retained (nothing else survives).
    kept = filtered.points
    assert not np.any(np.linalg.norm(kept - np.array([0.0, 0.0, 3.0]), axis=1) > 2.0)
    assert len(kept) > 0.95 * len(sphere)
    assert len(kept) <= len(sphere)


def test_homogeneous_cloud_is_not_massively_pruned_with_default_parameters():
    rng = np.random.default_rng(2)
    cloud = rng.uniform(-1.0, 1.0, size=(1000, 3))

    filtered = remove_statistical_outliers(_result(cloud))

    assert len(filtered.points) > 0.9 * len(cloud)

    # Invalid parameters are rejected; too-small clouds are returned unchanged.
    with pytest.raises(ValueError):
        remove_statistical_outliers(_result(cloud), k=0)
    with pytest.raises(ValueError):
        remove_statistical_outliers(_result(cloud), alpha=0.0)
    tiny = _result(cloud[:5])
    assert remove_statistical_outliers(tiny) is tiny


def test_points_errors_colors_stay_aligned_and_poses_preserved():
    rng = np.random.default_rng(3)
    cloud = np.vstack([rng.normal(scale=0.1, size=(200, 3)), [[50.0, 50.0, 50.0]]])
    errors = np.arange(len(cloud), dtype=float)
    colors = np.tile(np.arange(len(cloud))[:, None], (1, 3)).astype(np.uint8)
    result = _result(cloud, errors=errors, colors=colors)

    filtered = remove_statistical_outliers(result)

    n = len(filtered.points)
    assert n < len(cloud)
    assert filtered.errors.shape == (n,)
    assert filtered.colors.shape == (n, 3)
    # Same boolean mask: the error value identifies the original row of each kept point.
    np.testing.assert_array_equal(filtered.points, cloud[filtered.errors.astype(int)])
    np.testing.assert_array_equal(filtered.colors[:, 0], filtered.errors.astype(np.uint8))
    assert filtered.poses is result.poses
    assert remove_statistical_outliers(_result(cloud)).colors is None


def test_sor_reindexes_observations_of_kept_points():
    from recon3d.sfm import Observations

    sphere = create_synthetic_points("sphere", num_points=200, radius=0.5, seed=0)
    points = np.vstack([sphere, [[0.0, 0.0, 50.0]]])
    n = len(points)
    obs = Observations(
        camera_idx=np.tile([0, 1], n),
        point_idx=np.repeat(np.arange(n), 2),
        uv=np.repeat(np.arange(n, dtype=float), 2)[:, None] * np.ones((1, 2)),
    )
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3)), CameraPose(R=np.eye(3), t=[1.0, 0, 0])]
    result = ReconstructionResult(points=points, errors=np.zeros(n), poses=poses, observations=obs)

    filtered = remove_statistical_outliers(result)

    assert len(filtered.points) == n - 1
    fo = filtered.observations
    assert fo.point_idx.max() == n - 2
    assert len(fo.point_idx) == 2 * (n - 1)
    # The uv of each kept observation still encodes its original point id.
    original = fo.uv[:, 0].astype(int)
    assert np.allclose(filtered.points[fo.point_idx], points[original])
