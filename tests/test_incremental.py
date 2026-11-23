import numpy as np
import pytest

from recon3d.sfm import (
    CameraPose,
    Observations,
    ReconstructionResult,
    SyntheticScene,
    ViewFeatures,
    reconstruct_incremental,
)


def _assert_so3(R: np.ndarray) -> None:
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)


def _synthetic_views(
    scene: SyntheticScene,
    visible: list[np.ndarray] | None = None,
    pixel_noise: float = 0.0,
    seed: int = 0,
) -> tuple[list[ViewFeatures], list[np.ndarray]]:
    """Fake SIFT: each 3D point has a random descriptor, perturbed slightly in every view.

    Keypoints are shuffled per view so the loop cannot rely on row order. Returns the
    views and, per view, the ground-truth 3D point id of each keypoint.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(scene.num_points, 32)).astype(np.float32)
    views, point_ids = [], []
    for cam in range(scene.num_cameras):
        ids = np.arange(scene.num_points) if visible is None else visible[cam]
        ids = rng.permutation(ids)
        uv = scene.projections[cam][ids] + rng.normal(0.0, pixel_noise, size=(len(ids), 2))
        desc = base[ids] + rng.normal(0.0, 0.02, size=(len(ids), 32)).astype(np.float32)
        views.append(ViewFeatures(keypoints=uv, descriptors=desc))
        point_ids.append(ids)
    return views, point_ids


def _gt_in_reconstruction_frame(scene: SyntheticScene) -> list[CameraPose]:
    """Ground-truth poses expressed in camera 0's frame with ||t_{0->1}|| = 1."""
    R0, t0 = scene.poses[0].R, scene.poses[0].t
    rel = [(p.R @ R0.T, p.t - p.R @ R0.T @ t0) for p in scene.poses]
    scale = 1.0 / np.linalg.norm(rel[1][1])
    return [CameraPose(R=R, t=t * scale) for R, t in rel]


def test_registers_all_five_orbital_views_with_exact_poses():
    scene = SyntheticScene.create(num_cameras=5, num_points=200, shape="sphere", seed=1)
    views, _ = _synthetic_views(scene)

    result, registered = reconstruct_incremental(views, scene.K)

    assert registered == [0, 1, 2, 3, 4]
    assert isinstance(result, ReconstructionResult)
    assert len(result.poses) == 5
    for est, gt in zip(result.poses, _gt_in_reconstruction_frame(scene), strict=True):
        _assert_so3(est.R)
        assert np.allclose(est.R, gt.R, atol=1e-6)
        assert np.allclose(est.t, gt.t, atol=1e-6)
    # Gauge: camera 0 canonical and unit first baseline.
    assert np.allclose(result.poses[0].R, np.eye(3)) and np.allclose(result.poses[0].t, 0.0)
    assert np.isclose(np.linalg.norm(result.poses[1].t), 1.0)
    assert np.median(result.errors) < 1e-6


def test_feature_seen_in_three_consecutive_views_is_a_single_point_with_three_observations():
    scene = SyntheticScene.create(num_cameras=4, num_points=120, shape="cube", seed=2)
    everyone = np.arange(120)
    # Point 0 is visible only in views 1, 2, 3 (never in the initial pair's camera 0).
    visible = [everyone[1:], everyone, everyone, everyone]
    views, point_ids = _synthetic_views(scene, visible=visible, seed=2)

    result, registered = reconstruct_incremental(views, scene.K)
    obs = result.observations

    assert registered == [0, 1, 2, 3]
    # Find the reconstructed point observed at the keypoint of GT point 0 in view 1.
    kp_in_view1 = int(np.flatnonzero(point_ids[1] == 0)[0])
    uv = views[1].keypoints[kp_in_view1]
    hit = (obs.camera_idx == 1) & np.all(np.isclose(obs.uv, uv), axis=1)
    assert hit.sum() == 1
    pid = obs.point_idx[hit][0]
    assert sorted(obs.camera_idx[obs.point_idx == pid].tolist()) == [1, 2, 3]
    # No duplicate point was created for GT point 0.
    for cam in (2, 3):
        kp = int(np.flatnonzero(point_ids[cam] == 0)[0])
        rows = (obs.camera_idx == cam) & np.all(
            np.isclose(obs.uv, views[cam].keypoints[kp]), axis=1
        )
        assert obs.point_idx[rows].tolist() == [pid]
    # Dense sequence: mean track length >= 3 views.
    assert np.bincount(obs.point_idx).mean() >= 3.0


def test_all_points_in_front_of_every_observing_camera_under_noise():
    scene = SyntheticScene.create(num_cameras=6, num_points=300, shape="sphere", seed=3)
    views, _ = _synthetic_views(scene, pixel_noise=0.5, seed=3)

    result, registered = reconstruct_incremental(views, scene.K)
    obs = result.observations

    assert len(registered) / scene.num_cameras > 0.85
    for pose in result.poses:
        _assert_so3(pose.R)
    for cam, pose in enumerate(result.poses):
        pts = result.points[obs.point_idx[obs.camera_idx == cam]]
        assert np.all(pose.transform(pts)[:, 2] > 0.0)
    assert np.median(result.errors) < 1.0


def test_unregistrable_view_is_skipped_and_next_matches_last_registered():
    scene = SyntheticScene.create(num_cameras=5, num_points=200, shape="sphere", seed=4)
    views, _ = _synthetic_views(scene, seed=4)
    rng = np.random.default_rng(0)
    junk = ViewFeatures(
        keypoints=rng.uniform(0, 600, size=(200, 2)),
        descriptors=rng.normal(size=(200, 32)).astype(np.float32),
    )
    views[2] = junk

    result, registered = reconstruct_incremental(views, scene.K)

    assert registered == [0, 1, 3, 4]
    assert len(result.poses) == 4
    assert result.observations.camera_idx.max() == 3


def test_observations_contract_validates_indices():
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3)), CameraPose(R=np.eye(3), t=[1.0, 0, 0])]
    pts = np.zeros((2, 3))
    good = Observations(camera_idx=[0, 1, 0], point_idx=[0, 0, 1], uv=np.zeros((3, 2)))
    ReconstructionResult(points=pts, errors=np.zeros(2), poses=poses, observations=good)

    bad_point = Observations(camera_idx=[0], point_idx=[5], uv=np.zeros((1, 2)))
    with pytest.raises(ValueError):
        ReconstructionResult(points=pts, errors=np.zeros(2), poses=poses, observations=bad_point)
    bad_cam = Observations(camera_idx=[2], point_idx=[0], uv=np.zeros((1, 2)))
    with pytest.raises(ValueError):
        ReconstructionResult(points=pts, errors=np.zeros(2), poses=poses, observations=bad_cam)
    with pytest.raises(ValueError):
        Observations(camera_idx=[0, 1], point_idx=[0], uv=np.zeros((2, 2)))


def test_select_points_drops_and_reindexes_observations():
    obs = Observations(
        camera_idx=[0, 1, 0, 1, 1], point_idx=[0, 0, 1, 2, 3], uv=np.arange(10.0).reshape(5, 2)
    )
    keep = np.array([True, False, True, True])

    sub = obs.select_points(keep)

    assert sub.point_idx.tolist() == [0, 0, 1, 2]
    assert sub.camera_idx.tolist() == [0, 1, 1, 1]
    assert np.array_equal(sub.uv, np.array([[0, 1], [2, 3], [6, 7], [8, 9]], dtype=float))
