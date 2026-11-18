from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    """Euclidean camera pose in World-to-Camera convention (T_{w -> c} = [R | t]).

    Attributes:
        R: (3, 3) rotation matrix in SO(3), mapping world to camera frame.
        t: (3,) translation vector, mapping world to camera frame.
    """

    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        r = np.asarray(self.R, dtype=np.float64)
        t = np.asarray(self.t, dtype=np.float64).ravel()
        if r.shape != (3, 3):
            raise ValueError(f"Rotation matrix R must be shape (3, 3), got {r.shape}")
        if t.shape != (3,):
            raise ValueError(f"Translation vector t must have 3 elements, got {t.shape}")
        object.__setattr__(self, "R", r)
        object.__setattr__(self, "t", t)

    @property
    def optical_center(self) -> np.ndarray:
        """Optical center C in world coordinates: C = -R^T @ t."""
        return -self.R.T @ self.t

    def transform(self, points_3d: np.ndarray) -> np.ndarray:
        """Transforms 3D points from world to camera coordinates: X_c = X_w @ R^T + t."""
        pts = np.asarray(points_3d, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points_3d must have shape (N, 3), got {pts.shape}")
        return pts @ self.R.T + self.t

    def project(self, points_3d: np.ndarray, K: np.ndarray) -> np.ndarray:
        """Analytically projects 3D world points to 2D image coordinates [u, v].

        Args:
            points_3d: (N, 3) array of world coordinates.
            K: (3, 3) camera intrinsic matrix.

        Returns:
            (N, 2) array of pixel coordinates [u, v].
        """
        pts_c = self.transform(points_3d)
        zc = pts_c[:, 2]
        if np.any(zc <= 0):
            raise ValueError("Cannot project points with non-positive depth (Z <= 0)")
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        u = fx * (pts_c[:, 0] / zc) + cx
        v = fy * (pts_c[:, 1] / zc) + cy
        return np.column_stack([u, v])


@dataclass(frozen=True)
class ReconstructionResult:
    """Immutable domain result encapsulating sparse 3D reconstruction and camera poses."""

    points: np.ndarray
    errors: np.ndarray
    poses: list[CameraPose]
    colors: np.ndarray | None = None

    def __post_init__(self) -> None:
        pts = np.asarray(self.points)
        err = np.asarray(self.errors)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
        if err.ndim != 1 or err.shape[0] != pts.shape[0]:
            raise ValueError(f"errors must have shape (N,) matching points (N, 3), got {err.shape}")
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "errors", err)
        if self.colors is not None:
            col = np.asarray(self.colors)
            if col.shape != pts.shape:
                raise ValueError(
                    f"colors must have shape {pts.shape} matching points, got {col.shape}"
                )
            object.__setattr__(self, "colors", col)

    @property
    def camera_centers(self) -> list[np.ndarray]:
        """List of camera optical centers in world coordinates."""
        return [pose.optical_center for pose in self.poses]
