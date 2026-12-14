import logging

import numpy as np
import pytest

from recon3d.eval import absolute_trajectory_error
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


def _synthetic_views(scene, visible=None, pixel_noise=0.0, seed=0):
    return scene.view_features(visible=visible, pixel_noise=pixel_noise, seed=seed)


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
        # Zero noise, but the initial pair is only exact to USAC precision (~1e-6, ADR-0014)
        # and PnP propagates it along the chain.
        assert np.allclose(est.R, gt.R, atol=1e-4)
        assert np.allclose(est.t, gt.t, atol=1e-4)
    # Gauge: camera 0 canonical and unit first baseline.
    assert np.allclose(result.poses[0].R, np.eye(3)) and np.allclose(result.poses[0].t, 0.0)
    assert np.isclose(np.linalg.norm(result.poses[1].t), 1.0)
    assert np.median(result.errors) < 1e-3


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


def test_unregistrable_view_is_skipped_and_chain_continues():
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


def _gt_ids_per_point(result, registered, views, point_ids) -> list[set[int]]:
    """Ground-truth point ids seen by each reconstructed point, through its observations."""
    lookup = [
        {tuple(uv): int(gt) for uv, gt in zip(view.keypoints, ids, strict=True)}
        for view, ids in zip(views, point_ids, strict=True)
    ]
    gt_ids: list[set[int]] = [set() for _ in range(len(result.points))]
    obs = result.observations
    for cam, pid, uv in zip(obs.camera_idx, obs.point_idx, obs.uv, strict=True):
        gt_ids[pid].add(lookup[registered[cam]][tuple(uv)])
    return gt_ids


def test_track_that_skips_a_view_is_extended_not_duplicated():
    """ADR-0015: a point hidden in view k-1 but seen in k-2 and k keeps a single 3D point."""
    scene = SyntheticScene.create(num_cameras=6, num_points=150, shape="sphere", seed=5)
    everyone = np.arange(150)
    hidden = everyone[:40]  # occluded in view 3 only
    visible = [everyone] * 6
    visible[3] = everyone[40:]
    views, point_ids = _synthetic_views(scene, visible=visible, seed=5)

    result, registered = reconstruct_incremental(views, scene.K)

    assert registered == [0, 1, 2, 3, 4, 5]
    gt_ids = _gt_ids_per_point(result, registered, views, point_ids)
    # Every reconstructed point is one physical point, and no physical point is rebuilt twice.
    assert all(len(ids) == 1 for ids in gt_ids)
    rebuilt = np.bincount([next(iter(ids)) for ids in gt_ids], minlength=150)
    assert rebuilt.max() == 1
    # The hidden points keep growing their tracks after the gap (observed in views 4 and 5).
    obs = result.observations
    for gt in hidden[:5]:
        pid = next(i for i, ids in enumerate(gt_ids) if ids == {int(gt)})
        cams = sorted(obs.camera_idx[obs.point_idx == pid].tolist())
        assert 3 not in cams and {4, 5} <= set(cams)


def test_textureless_view_mid_sequence_does_not_break_the_chain():
    """ADR-0015: with sparse detections, views after a textureless one still register."""
    num_cams, num_pts = 10, 300
    scene = SyntheticScene.create(num_cameras=num_cams, num_points=num_pts, shape="sphere", seed=0)
    rng = np.random.default_rng(0)
    # Each view detects about half of the points (feature repeatability), view 5 almost none.
    visible = [np.flatnonzero(rng.random(num_pts) < 0.5) for _ in range(num_cams)]
    visible[5] = visible[5][:3]
    views, _ = _synthetic_views(scene, visible=visible, pixel_noise=0.3, seed=0)

    result, registered = reconstruct_incremental(views, scene.K)

    assert registered == [0, 1, 2, 3, 4, 6, 7, 8, 9]
    gt = _gt_in_reconstruction_frame(scene)
    ate = absolute_trajectory_error(result.poses, [gt[i] for i in registered])
    assert ate.rmse < 0.02  # unit first baseline: 2 % of it


@pytest.mark.parametrize("window_size", [1, 3])
def test_window_size_is_a_parameter(window_size):
    scene = SyntheticScene.create(num_cameras=5, num_points=200, shape="sphere", seed=1)
    views, _ = _synthetic_views(scene)

    _, registered = reconstruct_incremental(views, scene.K, window_size=window_size)

    assert registered == [0, 1, 2, 3, 4]


# --- Initial pair selection (ADR-0016) ---


def _scene_with_near_duplicate_view1(num_cameras: int = 7, seed: int = 6) -> SyntheticScene:
    """Orbital scene where view 1 sits 1 cm from view 0 (almost no baseline)."""
    base = SyntheticScene.create(num_cameras=num_cameras, num_points=200, shape="sphere", seed=seed)
    poses = list(base.poses)
    poses[1] = CameraPose(R=poses[0].R, t=poses[0].t + np.array([0.01, 0.0, 0.0]))
    projections = [pose.project(base.points_3d, base.K) for pose in poses]
    return SyntheticScene(points_3d=base.points_3d, poses=poses, K=base.K, projections=projections)


def _initial_pair_from_log(caplog) -> str:
    return next(
        r.getMessage() for r in caplog.records if r.getMessage().startswith("Initial pair (")
    )


def test_near_zero_baseline_first_pair_picks_a_later_partner(caplog):
    scene = _scene_with_near_duplicate_view1()
    views, _ = _synthetic_views(scene, pixel_noise=0.3, seed=6)

    with caplog.at_level(logging.INFO, logger="recon3d.sfm.incremental"):
        result, registered = reconstruct_incremental(views, scene.K)

    assert "(0, 1)" not in _initial_pair_from_log(caplog)
    # Every view registers, and poses come back in temporal order.
    assert registered == list(range(7))
    assert len(result.poses) == 7
    for pose in result.poses:
        _assert_so3(pose.R)
    # Scale gauge on the first two views in time (ADR-0005/0016), not on the initial pair.
    assert np.allclose(result.poses[0].R, np.eye(3)) and np.allclose(result.poses[0].t, 0.0)
    assert np.isclose(np.linalg.norm(result.poses[1].t), 1.0)
    # Trajectory matches ground truth up to a similarity.
    ate = absolute_trajectory_error(result.poses, list(scene.poses))
    assert ate.rmse < 0.02 * np.linalg.norm(scene.poses[2].optical_center)
    # Observations index the temporally ordered poses.
    assert result.observations.camera_idx.max() == 6


def test_good_first_pair_keeps_view_1_as_partner(caplog):
    scene = SyntheticScene.create(num_cameras=5, num_points=200, shape="sphere", seed=1)
    views, _ = _synthetic_views(scene)

    with caplog.at_level(logging.INFO, logger="recon3d.sfm.incremental"):
        _, registered = reconstruct_incremental(views, scene.K)

    assert "(0, 1)" in _initial_pair_from_log(caplog)
    assert registered == [0, 1, 2, 3, 4]


def test_no_candidate_meets_criteria_falls_back_with_a_warning(caplog):
    scene = SyntheticScene.create(num_cameras=5, num_points=200, shape="sphere", seed=1)
    views, _ = _synthetic_views(scene)

    with caplog.at_level(logging.INFO, logger="recon3d.sfm.incremental"):
        result, registered = reconstruct_incremental(views, scene.K, init_min_points=10_000)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("initial pair" in r.getMessage().lower() for r in warnings)
    assert registered == [0, 1, 2, 3, 4]
    assert np.isclose(np.linalg.norm(result.poses[1].t), 1.0)
