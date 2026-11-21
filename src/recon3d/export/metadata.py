"""`metadata.json` writer: quality and pose information accompanying the cloud (ADR-0003)."""

import json
from pathlib import Path

import numpy as np

from recon3d.sfm.types import ReconstructionResult

COORDINATE_CONVENTION = "opencv_vision"
COORDINATE_CONVENTION_DESCRIPTION = (
    "OpenCV vision convention: +X right, +Y down, +Z forward (optical axis). "
    "Camera poses are world-to-camera, X_c = R X_w + t; camera center C = -R^T t. "
    "World frame is the first camera (R = I, t = 0)."
)


def write_metadata(result: ReconstructionResult, path: str | Path) -> Path:
    """Writes the ADR-0003 `metadata.json` for a reconstruction.

    Fields: point_count, scale, coordinate_convention (+ a human-readable description),
    reprojection_error_rmse / _median (pixels), bounding_box {min, max}, camera_count and
    cameras (each with R, t and center). For an empty cloud the error statistics and the
    bounding box are `null`, since they are undefined.

    Returns:
        The path written to.

    Raises:
        ValueError: If any point, error or pose value is NaN or Inf; nothing is written.
    """
    points = np.asarray(result.points, dtype=np.float64)
    errors = np.asarray(result.errors, dtype=np.float64)
    cameras = [
        {"R": pose.R.tolist(), "t": pose.t.tolist(), "center": pose.optical_center.tolist()}
        for pose in result.poses
    ]

    finite = np.all(np.isfinite(points)) and np.all(np.isfinite(errors))
    finite = finite and all(
        np.all(np.isfinite(p.R)) and np.all(np.isfinite(p.t)) for p in result.poses
    )
    if not finite:
        raise ValueError("Refusing to export metadata with non-finite (NaN/Inf) values")

    has_points = len(points) > 0
    metadata = {
        "point_count": len(points),
        "scale": "arbitrary",
        "coordinate_convention": COORDINATE_CONVENTION,
        "coordinate_convention_description": COORDINATE_CONVENTION_DESCRIPTION,
        "reprojection_error_rmse": float(np.sqrt(np.mean(errors**2))) if has_points else None,
        "reprojection_error_median": float(np.median(errors)) if has_points else None,
        "bounding_box": (
            {"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()}
            if has_points
            else None
        ),
        "camera_count": len(cameras),
        "cameras": cameras,
    }

    path = Path(path)
    # allow_nan=False is a second safety net: json would otherwise emit invalid `NaN` tokens.
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
