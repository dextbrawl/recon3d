"""Incremental multi-view SfM: grow a reconstruction one keyframe at a time (ADR-0012).

Loop, for views 0..N-1:
1. Initialization (ADR-0016): view 0 and the first partner j in 1..10 with enough
   baseline and a non-planar scene (essential matrix, ||t_{0->j}|| = 1 internally).
   Views are then registered in the order 1..j-1, j+1..N-1.
2. Registration of each new view k against its registration window (ADR-0015): the M
   registered views closest to k in time. Keypoints of k matched to keypoints of the
   window that already belong to a track give 2D-3D correspondences (pooled over the
   window, nearest view first), from which PnP + RANSAC estimates the pose of k.
3. Mapping: k is triangulated against each window view, nearest first, skipping
   keypoints that already have a 3D point in either view. A track lost in k-1 but seen
   in k-2 is thus extended through PnP instead of being triangulated again.
4. Output: poses and observations in temporal order, rescaled so that
   ||t|| = 1 between the first two views in time (ADR-0005).
"""

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from recon3d.sfm.matching import InsufficientMatchesError, match_features
from recon3d.sfm.pnp import estimate_pose_pnp
from recon3d.sfm.two_view import estimate_two_view_geometry
from recon3d.sfm.types import CameraPose, Observations, ReconstructionResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ViewFeatures:
    """Features of one keyframe: the input seam of the incremental loop.

    Attributes:
        keypoints: (N, 2) pixel coordinates [u, v] (undistorted).
        descriptors: (N, D) float32 descriptors (SIFT: D = 128).
        colors: optional (N, 3) uint8 color sampled at each keypoint.
    """

    keypoints: np.ndarray
    descriptors: np.ndarray
    colors: np.ndarray | None = None

    def __post_init__(self) -> None:
        kps = np.asarray(self.keypoints, dtype=np.float64)
        desc = np.asarray(self.descriptors, dtype=np.float32)
        if kps.ndim != 2 or kps.shape[1] != 2:
            raise ValueError(f"keypoints must have shape (N, 2), got {kps.shape}")
        if desc.ndim != 2 or len(desc) != len(kps):
            raise ValueError(f"descriptors must have shape ({len(kps)}, D), got {desc.shape}")
        if self.colors is not None and np.shape(self.colors) != (len(kps), 3):
            raise ValueError(f"colors must have shape ({len(kps)}, 3)")
        object.__setattr__(self, "keypoints", kps)
        object.__setattr__(self, "descriptors", desc)


def _reprojection_error(pose: CameraPose, points: np.ndarray, uv: np.ndarray, K: np.ndarray):
    """Per-point pixel error and depth of points (N, 3) observed at uv (N, 2) by pose."""
    pts_c = pose.transform(points)
    z = pts_c[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = (pts_c @ K.T)[:, :2] / z[:, None]
    return np.linalg.norm(proj - uv, axis=1), z


def triangulate_pair(
    pose_a: CameraPose,
    pose_b: CameraPose,
    uv_a: np.ndarray,
    uv_b: np.ndarray,
    K: np.ndarray,
    max_reprojection_error: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Linear (DLT) triangulation between two posed views, with validity filter.

    A point is valid if it lies in front of both cameras (Z > 0) and reprojects within
    `max_reprojection_error` pixels in both. The filter also discards wrong matches.

    Returns:
        (points, valid): (N, 3) world points and (N,) bool mask of valid ones.
    """
    P_a = K @ np.hstack([pose_a.R, pose_a.t.reshape(3, 1)])
    P_b = K @ np.hstack([pose_b.R, pose_b.t.reshape(3, 1)])
    pts4d = cv2.triangulatePoints(P_a, P_b, uv_a.T, uv_b.T)
    with np.errstate(divide="ignore", invalid="ignore"):
        points = (pts4d[:3] / pts4d[3]).T
    valid = np.all(np.isfinite(points), axis=1)
    for pose, uv in ((pose_a, uv_a), (pose_b, uv_b)):
        err, z = _reprojection_error(pose, np.nan_to_num(points), uv, K)
        valid &= (z > 0.0) & (err < max_reprojection_error)
    return points, valid


class _TrackBuilder:
    """Mutable state of the loop: 3D points and, per view, keypoint -> point id."""

    def __init__(self) -> None:
        self.points: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []
        self.obs_cam: list[int] = []
        self.obs_pt: list[int] = []
        self.obs_uv: list[np.ndarray] = []
        self.kp_to_point: list[dict[int, int]] = []  # indexed by registered camera

    def add_camera(self) -> int:
        self.kp_to_point.append({})
        return len(self.kp_to_point) - 1

    def observe(self, cam: int, kp: int, point_id: int, uv: np.ndarray) -> None:
        self.kp_to_point[cam][kp] = point_id
        self.obs_cam.append(cam)
        self.obs_pt.append(point_id)
        self.obs_uv.append(uv)

    def new_point(self, xyz: np.ndarray, color: np.ndarray) -> int:
        self.points.append(xyz)
        self.colors.append(color)
        return len(self.points) - 1


def _triangulate_new_tracks(
    tracks: _TrackBuilder,
    cams: tuple[int, int],
    poses: list[CameraPose],
    views: tuple[ViewFeatures, ViewFeatures],
    pairs: np.ndarray,
    K: np.ndarray,
    max_reprojection_error: float,
) -> int:
    """Triangulates matched keypoint pairs that have no 3D point yet in either view."""
    cam_a, cam_b = cams
    view_a, view_b = views
    fresh = np.array(
        [
            a not in tracks.kp_to_point[cam_a] and b not in tracks.kp_to_point[cam_b]
            for a, b in pairs
        ],
        dtype=bool,
    )
    pairs = pairs[fresh] if len(pairs) else pairs
    if len(pairs) == 0:
        return 0
    uv_a, uv_b = view_a.keypoints[pairs[:, 0]], view_b.keypoints[pairs[:, 1]]
    points, valid = triangulate_pair(
        poses[cam_a], poses[cam_b], uv_a, uv_b, K, max_reprojection_error
    )
    for (a, b), xyz, ok in zip(pairs, points, valid, strict=True):
        if not ok:
            continue
        color = view_a.colors[a] if view_a.colors is not None else np.zeros(3, np.uint8)
        pid = tracks.new_point(xyz, color)
        tracks.observe(cam_a, int(a), pid, view_a.keypoints[a])
        tracks.observe(cam_b, int(b), pid, view_b.keypoints[b])
    return int(valid.sum())


def _registration_window(registered: list[int], k: int, size: int) -> list[int]:
    """Camera indices of the `size` registered views closest in time to view k.

    Sorted nearest first; on a tie the earlier view comes first.
    """
    by_distance = sorted(
        range(len(registered)), key=lambda cam: (abs(registered[cam] - k), registered[cam])
    )
    return by_distance[:size]


def _window_correspondences(
    tracks: "_TrackBuilder", window: list[int], matches: dict[int, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """2D-3D correspondences of the new view pooled over the window.

    A keypoint of the new view takes the 3D point of the nearest window view that maps it,
    and each 3D point is used by at most one keypoint (first one, i.e. nearest view).

    Returns:
        (point_ids, keypoints): (C,) point ids and (C,) keypoint indices of the new view.
    """
    point_of_kp: dict[int, int] = {}
    used_points: set[int] = set()
    for cam in window:  # nearest first
        for a, b in matches[cam]:
            pid = tracks.kp_to_point[cam].get(int(a))
            if pid is None or int(b) in point_of_kp or pid in used_points:
                continue
            point_of_kp[int(b)] = pid
            used_points.add(pid)
    kps = np.array(list(point_of_kp.keys()), dtype=np.int64)
    point_ids = np.array(list(point_of_kp.values()), dtype=np.int64)
    return point_ids, kps


@dataclass(frozen=True)
class _InitialPairCandidate:
    """Two-view geometry of (0, j) and the three quality measures of ADR-0016."""

    j: int
    pairs: np.ndarray  # matches between view 0 and view j
    poses: list[CameraPose]  # [I | 0] and view j, ||t|| = 1
    homography_ratio: float  # inliers of H / inliers of E
    median_angle_deg: float  # median triangulation angle
    num_points: int  # triangulated points within the reprojection threshold

    def criteria_met(self, max_ratio: float, min_angle_deg: float, min_points: int) -> int:
        return (
            int(self.homography_ratio < max_ratio)
            + int(self.median_angle_deg >= min_angle_deg)
            + int(self.num_points >= min_points)
        )


def _median_triangulation_angle_deg(points: np.ndarray, pose_j: CameraPose) -> float:
    """Median angle between the two viewing rays of each point (camera 0 at the origin)."""
    rays0 = points
    rays_j = points - pose_j.optical_center
    cos = np.sum(rays0 * rays_j, axis=1) / (
        np.linalg.norm(rays0, axis=1) * np.linalg.norm(rays_j, axis=1)
    )
    return float(np.degrees(np.median(np.arccos(np.clip(cos, -1.0, 1.0)))))


def _evaluate_initial_pair(
    views: list[ViewFeatures],
    j: int,
    K: np.ndarray,
    ratio: float,
    ransac_threshold: float,
    max_reprojection_error: float,
) -> _InitialPairCandidate | None:
    """Two-view reconstruction of (0, j) and its quality; None if it cannot be computed."""
    pairs = match_features(views[0].descriptors, views[j].descriptors, ratio)
    if len(pairs) < 8:
        return None
    pts0, pts_j = views[0].keypoints[pairs[:, 0]], views[j].keypoints[pairs[:, 1]]
    try:
        two_view = estimate_two_view_geometry(pts0, pts_j, K, ransac_threshold=ransac_threshold)
    except RuntimeError:
        return None
    # Inliers of a homography: if H explains the matches about as well as E, the scene is
    # planar or the motion is a pure rotation, and E (and the pose) is ill-conditioned.
    _, h_mask = cv2.findHomography(pts0, pts_j, cv2.RANSAC, ransac_threshold)
    h_inliers = 0 if h_mask is None else int(h_mask.sum())
    good = two_view.errors < max_reprojection_error
    return _InitialPairCandidate(
        j=j,
        pairs=pairs,
        poses=list(two_view.poses),
        homography_ratio=h_inliers / max(len(two_view.points), 1),
        median_angle_deg=_median_triangulation_angle_deg(two_view.points[good], two_view.poses[1])
        if good.any()
        else 0.0,
        num_points=int(good.sum()),
    )


def _select_initial_pair(
    views: list[ViewFeatures],
    K: np.ndarray,
    ratio: float,
    ransac_threshold: float,
    max_reprojection_error: float,
    max_offset: int,
    max_homography_ratio: float,
    min_angle_deg: float,
    min_points: int,
) -> _InitialPairCandidate:
    """First partner j of view 0 meeting the three ADR-0016 criteria, else the best one.

    Best = most criteria met, then largest median triangulation angle.

    Raises:
        InsufficientMatchesError: if no pair (0, j) can be reconstructed at all.
    """
    candidates = []
    for j in range(1, min(max_offset, len(views) - 1) + 1):
        cand = _evaluate_initial_pair(views, j, K, ratio, ransac_threshold, max_reprojection_error)
        if cand is None:
            logger.info(
                "Initial pair candidate (0, %d): no two-view geometry (few matches or degenerate)",
                j,
            )
            continue
        logger.info(
            "Initial pair candidate (0, %d): H/E %.2f, median angle %.1f deg, %d points",
            j,
            cand.homography_ratio,
            cand.median_angle_deg,
            cand.num_points,
        )
        if cand.criteria_met(max_homography_ratio, min_angle_deg, min_points) == 3:
            return cand
        candidates.append(cand)
    if not candidates:
        n_matches = len(match_features(views[0].descriptors, views[1].descriptors, ratio))
        raise InsufficientMatchesError((0, 1), n_matches, 8)
    best = max(
        candidates,
        key=lambda c: (
            c.criteria_met(max_homography_ratio, min_angle_deg, min_points),
            c.median_angle_deg,
        ),
    )
    logger.warning(
        "No initial pair (0, j) meets H/E < %.2f, angle >= %.1f deg and >= %d points; "
        "using the best one, (0, %d). The recording may lack baseline or texture.",
        max_homography_ratio,
        min_angle_deg,
        min_points,
        best.j,
    )
    return best


def reconstruct_incremental(
    views: list[ViewFeatures],
    K: np.ndarray,
    ratio: float = 0.75,
    ransac_threshold: float = 1.0,
    pnp_threshold: float = 2.0,
    max_reprojection_error: float = 2.0,
    min_pnp_inliers: int = 15,
    window_size: int = 5,
    init_max_offset: int = 10,
    init_max_homography_ratio: float = 0.8,
    init_min_angle_deg: float = 2.0,
    init_min_points: int = 100,
) -> tuple[ReconstructionResult, list[int]]:
    """Reconstructs cameras and sparse points from a sequence of keyframe features.

    Each new view is registered and mapped against its registration window: the
    `window_size` registered views closest in time (ADR-0015). Views that cannot be
    registered are skipped with a warning, and the chain goes on.

    Args:
        views: Features of keyframes 0..N-1 in temporal order, N >= 2.
        K: (3, 3) intrinsic matrix (D = 0).
        ratio: Lowe ratio for descriptor matching.
        ransac_threshold: Epipolar threshold (px) for the initial pair.
        pnp_threshold: PnP RANSAC reprojection threshold (px).
        max_reprojection_error: Max error (px) for a newly triangulated point to be kept.
        min_pnp_inliers: Minimum PnP inliers to accept a view as registered.
        window_size: M, number of registered views each new view is matched against.
        init_max_offset: initial pair partners j are searched in 1..init_max_offset.
        init_max_homography_ratio: max inliers(H) / inliers(E) of the initial pair.
        init_min_angle_deg: min median triangulation angle of the initial pair.
        init_min_points: min valid triangulated points of the initial pair.

    Returns:
        (result, registered): ReconstructionResult with poses of registered views in
        temporal order (||t|| = 1 between poses[0] and poses[1]), points, per-point mean
        reprojection errors, colors and observations (`camera_idx` indexes
        `result.poses`); and the input indices of those views, sorted.

    Raises:
        ValueError: if fewer than 2 views are given.
        InsufficientMatchesError: if no initial pair (0, j) has enough matches.
    """
    if len(views) < 2:
        raise ValueError(f"At least 2 views are required, got {len(views)}")
    k_mat = np.asarray(K, dtype=np.float64)

    # 1. Initialization: relative pose only; points are (re)created by the mapping step.
    init = _select_initial_pair(
        views,
        k_mat,
        ratio,
        ransac_threshold,
        max_reprojection_error,
        init_max_offset,
        init_max_homography_ratio,
        init_min_angle_deg,
        init_min_points,
    )
    j = init.j
    poses = list(init.poses)
    registered = [0, j]
    tracks = _TrackBuilder()
    tracks.add_camera()
    tracks.add_camera()
    n_new = _triangulate_new_tracks(
        tracks, (0, 1), poses, (views[0], views[j]), init.pairs, k_mat, max_reprojection_error
    )
    logger.info("Initial pair (0, %d): %d points", j, n_new)

    # 2-3. Register each remaining view against its window, then map against it.
    remaining = [*range(1, j), *range(j + 1, len(views))]
    for k in remaining:
        window = _registration_window(registered, k, window_size)
        matches = {
            cam: match_features(views[registered[cam]].descriptors, views[k].descriptors, ratio)
            for cam in window
        }
        point_ids, kps = _window_correspondences(tracks, window, matches)
        if len(kps) < max(min_pnp_inliers, 4):
            logger.warning("View %d skipped: only %d 2D-3D correspondences", k, len(kps))
            continue
        points_3d = np.array(tracks.points)[point_ids]
        try:
            pose, inliers = estimate_pose_pnp(
                points_3d, views[k].keypoints[kps], k_mat, reprojection_threshold=pnp_threshold
            )
        except RuntimeError as exc:
            logger.warning("View %d skipped: PnP failed (%s)", k, exc)
            continue
        if inliers.sum() < min_pnp_inliers:
            logger.warning("View %d skipped: only %d PnP inliers", k, int(inliers.sum()))
            continue

        cam_k = tracks.add_camera()
        poses.append(pose)
        registered.append(k)
        for pid, kp in zip(point_ids[inliers], kps[inliers], strict=True):
            tracks.observe(cam_k, int(kp), int(pid), views[k].keypoints[kp])
        n_new = 0
        for cam in window:  # nearest first
            n_new += _triangulate_new_tracks(
                tracks,
                (cam, cam_k),
                poses,
                (views[registered[cam]], views[k]),
                matches[cam],
                k_mat,
                max_reprojection_error,
            )
        logger.info(
            "View %d registered against views %s: %d PnP inliers, %d new points",
            k,
            [registered[cam] for cam in window],
            inliers.sum(),
            n_new,
        )

    return _temporal_order(_assemble(tracks, poses, k_mat), registered)


def _assemble(
    tracks: _TrackBuilder, poses: list[CameraPose], K: np.ndarray
) -> ReconstructionResult:
    """Freezes the track builder into a ReconstructionResult with per-point mean errors."""
    points = np.array(tracks.points, dtype=np.float64).reshape(-1, 3)
    obs = Observations(camera_idx=tracks.obs_cam, point_idx=tracks.obs_pt, uv=tracks.obs_uv)
    err_sum = np.zeros(len(points))
    for cam, pose in enumerate(poses):
        rows = obs.camera_idx == cam
        err, _ = _reprojection_error(pose, points[obs.point_idx[rows]], obs.uv[rows], K)
        np.add.at(err_sum, obs.point_idx[rows], err)
    errors = err_sum / np.maximum(np.bincount(obs.point_idx, minlength=len(points)), 1)
    return ReconstructionResult(
        points=points,
        errors=errors,
        poses=poses,
        colors=np.array(tracks.colors, dtype=np.uint8).reshape(-1, 3),
        observations=obs,
    )


def _temporal_order(
    result: ReconstructionResult, registered: list[int]
) -> tuple[ReconstructionResult, list[int]]:
    """Reorders cameras by view index and fixes the scale on the first two of them.

    The loop stores cameras in registration order (0, j, 1, ..., j-1, j+1, ...). Consumers
    expect temporal order, with ||t|| = 1 between poses[0] (view 0, [I | 0]) and poses[1]
    (ADR-0005, ADR-0016). Rescaling moves every t and point by the same factor, so the
    reprojection errors do not change.
    """
    order = np.argsort(registered)
    new_cam = np.empty(len(order), dtype=np.int64)
    new_cam[order] = np.arange(len(order))
    scale = 1.0 / np.linalg.norm(result.poses[order[1]].t)
    poses = [CameraPose(R=result.poses[c].R, t=result.poses[c].t * scale) for c in order]
    obs = result.observations
    reordered = ReconstructionResult(
        points=result.points * scale,
        errors=result.errors,
        poses=poses,
        colors=result.colors,
        observations=Observations(
            camera_idx=new_cam[obs.camera_idx], point_idx=obs.point_idx, uv=obs.uv
        ),
    )
    return reordered, sorted(registered)
