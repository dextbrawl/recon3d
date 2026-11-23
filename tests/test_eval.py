"""Tests for recon3d.eval: Sim(3) alignment, ATE, rotation error and Chamfer distance."""

import numpy as np
import pytest

from recon3d.eval import (
    Sim3,
    absolute_trajectory_error,
    align_poses,
    apply_sim3_to_pose,
    chamfer_distance,
    rotation_error_deg,
    umeyama_sim3,
)
from recon3d.sfm.types import CameraPose


def rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for a unit axis and an angle in radians."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    kx = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]],
    )
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


S_TRUE = 2.5
R_TRUE = rot(np.array([1.0, 2.0, -0.5]), 0.9)
T_TRUE = np.array([0.3, -1.2, 4.0])


def make_poses(n: int = 8, seed: int = 0) -> list[CameraPose]:
    """Cameras on a noisy arc, each with a distinct (valid) rotation."""
    rng = np.random.default_rng(seed)
    poses = []
    for i in range(n):
        R = rot(rng.normal(size=3), 0.2 + 0.1 * i)
        C = np.array([np.cos(i / 2), np.sin(i / 2), 0.1 * i]) * 3 + rng.normal(scale=0.05, size=3)
        poses.append(CameraPose(R=R, t=-R @ C))
    return poses


def transform_world(poses: list[CameraPose], s: float, R_s: np.ndarray, t_s: np.ndarray):
    """Ground-truth world change X' = s R_s X + t_s applied to camera poses."""
    out = []
    for p in poses:
        R_new = p.R @ R_s.T
        C_new = s * R_s @ p.optical_center + t_s
        out.append(CameraPose(R=R_new, t=-R_new @ C_new))
    return out


def test_umeyama_recovers_known_sim3():
    rng = np.random.default_rng(1)
    src = rng.normal(size=(30, 3))
    dst = S_TRUE * src @ R_TRUE.T + T_TRUE
    s, R, t = umeyama_sim3(src, dst)
    assert s == pytest.approx(S_TRUE, abs=1e-9)
    np.testing.assert_allclose(R, R_TRUE, atol=1e-9)
    np.testing.assert_allclose(t, T_TRUE, atol=1e-9)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_umeyama_never_returns_reflection():
    rng = np.random.default_rng(2)
    src = rng.normal(size=(20, 3))
    dst = src * np.array([-1.0, 1.0, 1.0])  # mirrored: best proper rotation still needed
    _, R, _ = umeyama_sim3(src, dst)
    assert np.linalg.det(R) == pytest.approx(1.0)
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)


@pytest.mark.parametrize("shape", [(2, 3), (5, 2), (5,)])
def test_umeyama_rejects_bad_shapes(shape):
    bad = np.zeros(shape)
    with pytest.raises(ValueError):
        umeyama_sim3(bad, bad)


def test_umeyama_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        umeyama_sim3(np.zeros((4, 3)), np.zeros((5, 3)))


def test_ate_zero_after_exact_sim3():
    ref = make_poses()
    est = transform_world(ref, 1 / S_TRUE, R_TRUE.T, np.array([5.0, 1.0, -2.0]))
    ate = absolute_trajectory_error(est, ref)
    assert ate.rmse < 1e-6
    assert ate.sim3.s == pytest.approx(S_TRUE, abs=1e-6)  # undoes the 1/S_TRUE scale


def test_ate_stats_with_known_constant_offsets():
    # Known per-camera offsets of magnitude 0.1..0.4 along x, alternating sign.
    ref = make_poses(n=8)
    centers = np.array([p.optical_center for p in ref])
    mags = np.array([0.1, 0.2, 0.3, 0.4])
    d = np.array([1.0, 0.0, 0.0])
    offsets = np.zeros((8, 3))
    offsets[0::2] = mags[:, None] * d
    offsets[1::2] = -mags[:, None] * d
    est = [
        CameraPose(R=p.R, t=-p.R @ (c + o)) for p, c, o in zip(ref, centers, offsets, strict=True)
    ]
    # Sim(3) may absorb some of the offset; verify against residuals recomputed by hand.
    ate = absolute_trajectory_error(est, ref)
    s, R, t = ate.sim3.s, ate.sim3.R, ate.sim3.t
    est_c = np.array([p.optical_center for p in est])
    err = np.linalg.norm(s * est_c @ R.T + t - centers, axis=1)
    assert ate.rmse == pytest.approx(np.sqrt(np.mean(err**2)))
    assert ate.mean == pytest.approx(err.mean())
    assert ate.median == pytest.approx(np.median(err))
    # Optimal alignment can only improve on the identity (RMSE of raw offsets).
    assert ate.rmse <= np.sqrt(np.mean(np.sum(offsets**2, axis=1))) + 1e-12
    assert ate.rmse > 0.0


def test_ate_gaussian_noise_is_loosely_bounded():
    rng = np.random.default_rng(3)
    ref = make_poses(n=200, seed=4)
    sigma = 0.05
    est = [
        CameraPose(R=p.R, t=-p.R @ (p.optical_center + rng.normal(scale=sigma, size=3)))
        for p in ref
    ]
    ate = absolute_trajectory_error(est, ref)
    # E||e||^2 = 3 sigma^2 (slightly less after fitting 7 DoF).
    assert ate.rmse == pytest.approx(np.sqrt(3) * sigma, rel=0.15)
    assert ate.median <= ate.rmse * 1.2
    assert ate.mean <= ate.rmse + 1e-12


def test_ate_requires_matching_pose_counts():
    with pytest.raises(ValueError):
        absolute_trajectory_error(make_poses(5), make_poses(6))


def test_aligned_pose_rotation_is_R_c_times_Rs_T():
    ref = make_poses()
    s_w, R_w, t_w = 0.7, rot(np.array([0.0, 1.0, 1.0]), 0.5), np.array([1.0, 2.0, 3.0])
    est = ref
    aligned = apply_sim3_to_pose(est[0], Sim3(s_w, R_w, t_w))
    np.testing.assert_allclose(aligned.R, est[0].R @ R_w.T, atol=1e-12)
    np.testing.assert_allclose(aligned.R.T @ aligned.R, np.eye(3), atol=1e-12)
    assert np.linalg.det(aligned.R) == pytest.approx(1.0)
    expected_c = s_w * R_w @ est[0].optical_center + t_w
    np.testing.assert_allclose(aligned.optical_center, expected_c, atol=1e-12)


def test_aligned_poses_project_like_transformed_points():
    # Camera-frame points are invariant up to scale: X_c' = s X_c, so depth scales by s.
    pose = make_poses(1)[0]
    s_w, R_w, t_w = 1.8, R_TRUE, T_TRUE
    X = np.array([[0.5, -0.2, 1.0]])
    aligned = apply_sim3_to_pose(pose, Sim3(s_w, R_w, t_w))
    X_new = s_w * X @ R_w.T + t_w
    np.testing.assert_allclose(aligned.transform(X_new), s_w * pose.transform(X), atol=1e-12)


def test_rotation_error_zero_after_exact_alignment():
    ref = make_poses()
    est = transform_world(ref, 1 / S_TRUE, R_TRUE.T, np.array([5.0, 1.0, -2.0]))
    ate = absolute_trajectory_error(est, ref)
    rot_err = rotation_error_deg(est, ref, ate.sim3)
    assert rot_err.max < 1e-5
    assert rot_err.per_camera.shape == (len(ref),)


def test_rotation_error_equals_injected_angle():
    ref = make_poses()
    angle = np.deg2rad(3.0)
    axis = np.array([0.3, -1.0, 0.7])
    est = [
        CameraPose(R=p.R @ rot(axis, angle), t=p.t)  # perturbed orientation only
        for p in ref
    ]
    identity = align_poses(ref, ref)
    rot_err = rotation_error_deg(est, ref, identity)
    np.testing.assert_allclose(rot_err.per_camera, 3.0, atol=1e-9)
    assert rot_err.mean == pytest.approx(3.0)
    assert rot_err.median == pytest.approx(3.0)


def test_chamfer_parallel_planes_equals_distance():
    g = np.linspace(0.0, 1.0, 11)
    xx, yy = np.meshgrid(g, g)
    plane = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    d = 0.37
    other = plane + np.array([0.0, 0.0, d])
    assert chamfer_distance(plane, other) == pytest.approx(d, abs=1e-12)


def test_chamfer_is_symmetric_zero_on_identical_and_density_decoupled():
    g = np.linspace(0.0, 1.0, 11)
    xx, yy = np.meshgrid(g, g)
    plane = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    dense = np.vstack([plane, plane, plane])  # same surface, 3x the points
    shifted = plane + np.array([0.0, 0.0, 0.2])
    assert chamfer_distance(plane, plane) == 0.0
    assert chamfer_distance(plane, shifted) == pytest.approx(chamfer_distance(shifted, plane))
    assert chamfer_distance(dense, shifted) == pytest.approx(chamfer_distance(plane, shifted))


def test_chamfer_rejects_bad_shapes():
    with pytest.raises(ValueError):
        chamfer_distance(np.zeros((4, 2)), np.zeros((4, 3)))
    with pytest.raises(ValueError):
        chamfer_distance(np.zeros((0, 3)), np.zeros((4, 3)))
