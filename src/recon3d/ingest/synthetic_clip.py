"""Synthetic keyframes of a textured object, rendered by analytic ray casting (ADR-0013).

Every pixel casts a ray from the camera; where it hits the object (a sphere or a rotated
cube) the pixel takes the color of a procedural 3D texture at that surface point. The
texture lives in the object's frame, so the same surface point has the same color in
every view: SIFT corners are real, fixed 3D points, unlike 2D sprites. Ground-truth poses
come from `generate_orbital_cameras` (camera 0 = [I | 0], ||t_{0->1}|| = 1).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from recon3d.ingest.video import Keyframe
from recon3d.sfm.synthetic import generate_orbital_cameras
from recon3d.sfm.types import CameraPose

# A cube seen face-on is a single plane, which is degenerate for the essential matrix
# (ADR-0010). Tilting it shows 2-3 faces at once.
CUBE_ROTATION = Rotation.from_euler("yx", [40.0, 25.0], degrees=True).as_matrix()


@dataclass(frozen=True)
class SyntheticClip:
    """Rendered keyframes plus the ground-truth poses that produced them."""

    keyframes: list[Keyframe]
    poses: list[CameraPose]


def _procedural_texture(rng: np.random.Generator, frequency: float, num_waves: int = 12):
    """Returns color(X): (..., 3) object-frame points -> (..., 3) uint8 BGR.

    Each channel sums `num_waves` plane waves with random directions; `frequency` (rad per
    world unit) sets the blob size. Too low gives few SIFT features.
    """
    directions = rng.normal(size=(3, num_waves, 3)) * frequency
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(3, num_waves))

    def color(points: np.ndarray) -> np.ndarray:
        channels = [np.sin(points @ directions[c].T + phases[c]).sum(-1) for c in range(3)]
        return np.clip(128.0 + 40.0 * np.stack(channels, -1), 0, 255).astype(np.uint8)

    return color


def _pixel_rays(pose: CameraPose, K: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    """(H, W, 3) unit world-frame direction of the ray through every pixel center.

    Back-projection: d_c = K^-1 [u, v, 1]^T in the camera, d_w = R^T d_c in the world.
    """
    w, h = image_size
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    rays_cam = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T
    rays_world = rays_cam @ pose.R  # R^T d for every row vector d
    rays_world /= np.linalg.norm(rays_world, axis=-1, keepdims=True)
    return rays_world


def _intersect(origin: np.ndarray, rays: np.ndarray, shape: str, size: float):
    """First ray/object intersection in the object frame (object centered at the origin).

    Returns:
        (distance, hit): (H, W) distance along each ray and (H, W) bool hit mask.
    """
    if shape == "sphere":
        # |o + s d|^2 = r^2 with |d| = 1  ->  s = -b - sqrt(b^2 - c)
        b = rays @ origin
        c = origin @ origin - size**2
        disc = b * b - c
        hit = disc > 0.0
        dist = -b - np.sqrt(np.where(hit, disc, 0.0))
    elif shape == "cube":
        # Slab method on the axis-aligned box [-size, size]^3.
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (-size - origin) / rays
            t2 = (size - origin) / rays
        dist = np.nanmax(np.minimum(t1, t2), axis=-1)
        far = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = dist < far
    else:
        raise ValueError(f"shape must be 'sphere' or 'cube', got {shape!r}")
    return dist, hit & (dist > 0.0)


def render_synthetic_clip(
    shape: str = "sphere",
    num_views: int = 8,
    size: float = 1.0,
    orbit_radius: float = 6.0,
    texture_frequency: float = 40.0,
    image_size: tuple[int, int] = (800, 600),
    fov_deg: float = 60.0,
    background: int = 40,
    mask_erosion: int = 3,
    seed: int = 0,
) -> SyntheticClip:
    """Renders an orbital clip of a textured object with known ground truth.

    Args:
        shape: 'sphere' (radius = size) or 'cube' (half side = size, tilted).
        num_views: number of keyframes (>= 2), one per orbital camera.
        size: object radius / half side, in world units.
        orbit_radius: distance from camera 0 to the object center. The orbit step keeps a
            unit chord between consecutive cameras (step ~ 1 / orbit_radius rad).
        texture_frequency: spatial frequency of the procedural texture.
        image_size: (width, height) in pixels.
        fov_deg: horizontal field of view.
        background: gray level of the background.
        mask_erosion: pixels removed from the silhouette, whose corners are not fixed 3D
            points (they slide over the surface as the view changes).
        seed: texture seed.

    Returns:
        SyntheticClip with Keyframe(index=i, image, mask, K) and the ground-truth poses.
    """
    if shape not in ("sphere", "cube"):
        raise ValueError(f"shape must be 'sphere' or 'cube', got {shape!r}")
    poses, K = generate_orbital_cameras(
        num_cameras=num_views,
        radius=orbit_radius,
        target=(0.0, 0.0, orbit_radius),
        fov_deg=fov_deg,
        image_size=image_size,
    )
    center = np.array([0.0, 0.0, orbit_radius])
    to_object = CUBE_ROTATION if shape == "cube" else np.eye(3)  # world -> object: X @ M
    color = _procedural_texture(np.random.default_rng(seed), texture_frequency)
    kernel = np.ones((2 * mask_erosion + 1,) * 2, np.uint8)

    keyframes = []
    for i, pose in enumerate(poses):
        rays_obj = _pixel_rays(pose, K, image_size) @ to_object
        origin_obj = (pose.optical_center - center) @ to_object
        dist, hit = _intersect(origin_obj, rays_obj, shape, size)
        surface = origin_obj + rays_obj * dist[..., None]

        w, h = image_size
        image = np.full((h, w, 3), background, np.uint8)
        image[hit] = color(surface[hit])
        mask = cv2.erode(hit.astype(np.uint8), kernel) > 0
        keyframes.append(Keyframe(index=i, image=image, mask=mask, K=K))
    return SyntheticClip(keyframes=keyframes, poses=poses)
