from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from recon3d.sfm.types import CameraPose

if TYPE_CHECKING:
    from recon3d.sfm.incremental import ViewFeatures


def create_synthetic_points(
    shape: str = "sphere",
    num_points: int = 100,
    radius: float = 0.5,
    center: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 3.0),
    seed: int | None = None,
) -> np.ndarray:
    """Generates synthetic 3D point cloud of specified geometric shape in front of camera.

    Args:
        shape: Geometric shape ('sphere', 'cube', or 'cylinder').
        num_points: Total number of 3D points to generate.
        radius: Characteristic radius or half-extent of the object.
        center: 3D center position [x, y, z] of the object in world coordinates.
        seed: Optional random seed for reproducible sampling.

    Returns:
        (num_points, 3) float64 array of 3D coordinates.
    """
    rng = np.random.default_rng(seed)
    center_arr = np.asarray(center, dtype=np.float64)

    if shape == "sphere":
        # Uniform sampling on surface of sphere (Fibonacci lattice or random spherical coordinates)
        indices = np.arange(num_points, dtype=np.float64) + 0.5
        phi = np.arccos(1.0 - 2.0 * indices / num_points)
        theta = np.pi * (1.0 + 5.0**0.5) * indices
        x = radius * np.sin(phi) * np.cos(theta)
        y = radius * np.sin(phi) * np.sin(theta)
        z = radius * np.cos(phi)
        points = np.column_stack([x, y, z])

    elif shape == "cube":
        # Points uniformly distributed across the 6 faces of a cube
        points_per_face = int(np.ceil(num_points / 6))
        face_pts = []
        for axis in range(3):
            for sign in [-1.0, 1.0]:
                u = rng.uniform(-radius, radius, size=points_per_face)
                v = rng.uniform(-radius, radius, size=points_per_face)
                w = np.full(points_per_face, sign * radius)
                if axis == 0:
                    pts = np.column_stack([w, u, v])
                elif axis == 1:
                    pts = np.column_stack([u, w, v])
                else:
                    pts = np.column_stack([u, v, w])
                face_pts.append(pts)
        all_cube_pts = np.vstack(face_pts)
        indices = rng.choice(len(all_cube_pts), size=num_points, replace=False)
        points = all_cube_pts[indices]

    elif shape == "cylinder":
        # Cylinder aligned with Y axis
        height = 2.0 * radius
        points_side = int(0.7 * num_points)
        points_caps = num_points - points_side

        # Side surface
        theta_side = rng.uniform(0.0, 2.0 * np.pi, size=points_side)
        y_side = rng.uniform(-height / 2.0, height / 2.0, size=points_side)
        x_side = radius * np.cos(theta_side)
        z_side = radius * np.sin(theta_side)
        side_pts = np.column_stack([x_side, y_side, z_side])

        # Caps
        caps_per_cap = points_caps // 2
        caps_pts = []
        for y_cap in [-height / 2.0, height / 2.0]:
            r_cap = radius * np.sqrt(rng.uniform(0.0, 1.0, size=caps_per_cap))
            th_cap = rng.uniform(0.0, 2.0 * np.pi, size=caps_per_cap)
            caps_pts.append(
                np.column_stack(
                    [r_cap * np.cos(th_cap), np.full(caps_per_cap, y_cap), r_cap * np.sin(th_cap)]
                )
            )
        points = np.vstack([side_pts] + caps_pts)
        if len(points) < num_points:
            diff = num_points - len(points)
            extra = side_pts[:diff]
            points = np.vstack([points, extra])
        elif len(points) > num_points:
            points = points[:num_points]

    else:
        raise ValueError(
            f"Unknown shape: '{shape}'. Supported shapes are: 'sphere', 'cube', 'cylinder'"
        )

    return points + center_arr


def generate_orbital_cameras(
    num_cameras: int = 2,
    radius: float = 3.0,
    target: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 3.0),
    fov_deg: float = 60.0,
    image_size: tuple[int, int] = (800, 600),
) -> tuple[list[CameraPose], np.ndarray]:
    """Generates N virtual cameras along an orbit around target, enforcing ADR-0005.

    Camera 0 is fixed at [I | 0] at origin [0, 0, 0] looking along +Z at target.
    Camera 1 has normalized unit baseline ||t_{0 -> 1}|| = 1.0.
    Cameras 2..N-1 follow successive orbital steps.

    Args:
        num_cameras: Total number of cameras (N >= 2).
        radius: Distance from camera 0 to target (target is placed at [0, 0, radius]).
        target: 3D coordinates of orbit center / object.
        fov_deg: Horizontal field of view in degrees.
        image_size: (width, height) in pixels.

    Returns:
        (poses, K): list of N CameraPose objects and (3, 3) intrinsic matrix.
    """
    if num_cameras < 2:
        raise ValueError(f"num_cameras must be >= 2, got {num_cameras}")

    w, h = image_size
    cx, cy = w / 2.0, h / 2.0
    fx = (w / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    fy = fx
    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    target_pt = np.asarray(target, dtype=np.float64)
    d = float(radius)

    # For unit chord distance between camera 0 and camera 1:
    # ||C(theta_1) - C(0)||^2 = 2 * d^2 * (1 - cos(theta_1)) = 1.0
    # cos(theta_1) = 1.0 - 1.0 / (2.0 * d^2)
    cos_step = 1.0 - 1.0 / (2.0 * d * d)
    if cos_step < -1.0 or cos_step > 1.0:
        raise ValueError(f"Invalid radius {d} for unit baseline camera generation")
    step_angle = np.arccos(cos_step)

    poses: list[CameraPose] = []
    y_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    for i in range(num_cameras):
        if i == 0:
            # Camera 0 is canonically at origin [I | 0]
            poses.append(CameraPose(R=np.eye(3), t=np.zeros(3)))
            continue

        theta = i * step_angle
        # Camera center on horizontal orbit around target:
        cx_i = -d * np.sin(theta)
        cy_i = 0.0
        cz_i = d * (1.0 - np.cos(theta))
        C_i = np.array([cx_i, cy_i, cz_i], dtype=np.float64)

        # Look-at orientation in OpenCV convention (+X right, +Y down, +Z forward):
        z_c = target_pt - C_i
        z_c /= np.linalg.norm(z_c)

        x_c = np.cross(y_ref, z_c)
        norm_x = np.linalg.norm(x_c)
        if norm_x < 1e-8:
            x_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x_c /= norm_x

        y_c = np.cross(z_c, x_c)
        y_c /= np.linalg.norm(y_c)

        R = np.vstack([x_c, y_c, z_c])
        t = -R @ C_i
        poses.append(CameraPose(R=R, t=t))

    return poses, K


@dataclass(frozen=True)
class SyntheticScene:
    """Analytical synthetic scene in memory for testing geometric invariants."""

    points_3d: np.ndarray
    poses: list[CameraPose]
    K: np.ndarray
    projections: list[np.ndarray]

    @property
    def num_cameras(self) -> int:
        return len(self.poses)

    @property
    def num_points(self) -> int:
        return len(self.points_3d)

    @classmethod
    def create(
        cls,
        num_cameras: int = 2,
        num_points: int = 100,
        shape: str = "sphere",
        radius: float = 0.5,
        orbit_radius: float = 3.0,
        fov_deg: float = 60.0,
        image_size: tuple[int, int] = (800, 600),
        seed: int | None = None,
    ) -> "SyntheticScene":
        """Creates a fully configured synthetic scene with ground-truth cameras and points."""
        target = np.array([0.0, 0.0, orbit_radius], dtype=np.float64)
        points_3d = create_synthetic_points(
            shape=shape,
            num_points=num_points,
            radius=radius,
            center=target,
            seed=seed,
        )
        poses, K = generate_orbital_cameras(
            num_cameras=num_cameras,
            radius=orbit_radius,
            target=target,
            fov_deg=fov_deg,
            image_size=image_size,
        )
        projections = [pose.project(points_3d, K) for pose in poses]
        return cls(points_3d=points_3d, poses=poses, K=K, projections=projections)

    def get_correspondences(
        self,
        cam_i: int,
        cam_j: int,
        noise_std: float = 0.0,
        outlier_ratio: float = 0.0,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns 2D correspondences between cameras cam_i and cam_j with optional noise/outliers.

        Args:
            cam_i: Index of first camera.
            cam_j: Index of second camera.
            noise_std: Gaussian pixel noise standard deviation.
            outlier_ratio: Fraction of correspondences to corrupt with outliers.
            seed: Random seed for noise and outlier injection.

        Returns:
            (pts_i, pts_j, inlier_mask):
                pts_i: (N, 2) float64 pixel coordinates in camera i.
                pts_j: (N, 2) float64 pixel coordinates in camera j.
                inlier_mask: (N,) bool array where True indicates genuine inlier correspondences.
        """
        rng = np.random.default_rng(seed)
        pts_i = self.projections[cam_i].copy()
        pts_j = self.projections[cam_j].copy()
        n = self.num_points
        inlier_mask = np.ones(n, dtype=bool)

        if noise_std > 0.0:
            pts_i += rng.normal(0.0, noise_std, size=pts_i.shape)
            pts_j += rng.normal(0.0, noise_std, size=pts_j.shape)

        if outlier_ratio > 0.0:
            num_outliers = int(n * outlier_ratio)
            if num_outliers > 0:
                outlier_indices = rng.choice(n, size=num_outliers, replace=False)
                inlier_mask[outlier_indices] = False
                # Corrupt pts_j for outliers with random image coordinates
                w = self.K[0, 2] * 2.0
                h = self.K[1, 2] * 2.0
                pts_j[outlier_indices, 0] = rng.uniform(0.0, w, size=num_outliers)
                pts_j[outlier_indices, 1] = rng.uniform(0.0, h, size=num_outliers)

        return pts_i, pts_j, inlier_mask

    def view_features(
        self,
        visible: list[np.ndarray] | None = None,
        pixel_noise: float = 0.0,
        descriptor_dim: int = 32,
        seed: int | None = None,
    ) -> tuple[list["ViewFeatures"], list[np.ndarray]]:
        """Fake SIFT features per camera, to feed the incremental loop without images.

        Each 3D point gets a random descriptor, perturbed slightly in every view, so the
        real `match_features` finds the true correspondences. Keypoints are shuffled per
        view so that callers cannot rely on row order.

        Args:
            visible: optional per-camera array of visible point ids (default: all).
            pixel_noise: Gaussian pixel noise std added to keypoints.
            descriptor_dim: descriptor length D.
            seed: random seed.

        Returns:
            (views, point_ids): one ViewFeatures per camera and, per view, the
            ground-truth 3D point id of each keypoint.
        """
        from recon3d.sfm.incremental import ViewFeatures

        rng = np.random.default_rng(seed)
        base = rng.normal(size=(self.num_points, descriptor_dim)).astype(np.float32)
        views, point_ids = [], []
        for cam in range(self.num_cameras):
            ids = np.arange(self.num_points) if visible is None else np.asarray(visible[cam])
            ids = rng.permutation(ids)
            uv = self.projections[cam][ids] + rng.normal(0.0, pixel_noise, size=(len(ids), 2))
            noise = rng.normal(0.0, 0.02, size=(len(ids), descriptor_dim)).astype(np.float32)
            views.append(ViewFeatures(keypoints=uv, descriptors=base[ids] + noise))
            point_ids.append(ids)
        return views, point_ids
