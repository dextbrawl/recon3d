"""Camera calibration from a planar chessboard (OpenCV, Zhang's method).

Conventions (ADR-0005): public arrays are (N, 2) pixels and (N, 3) world points; OpenCV's
legacy float32 / (N, 1, 2) layouts stay inside this module's private helpers.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Zhang's method with a planar target needs >= 3 views to solve K (with zero skew).
MIN_VIEWS = 3


class CalibrationError(ValueError):
    """Raised when there are not enough valid views to calibrate."""


@dataclass(frozen=True)
class CalibrationResult:
    """Intrinsic calibration.

    Attributes:
        K: (3, 3) float64 intrinsic matrix.
        D: (5,) float64 distortion coefficients (k1, k2, p1, p2, k3).
        rmse: RMS reprojection error in pixels over all views used.
        num_views_used: number of views that entered the solver.
        image_size: (width, height) in pixels the calibration was computed at. K is only
            valid for frames of exactly this resolution.
    """

    K: np.ndarray
    D: np.ndarray
    rmse: float
    num_views_used: int
    image_size: tuple[int, int]


def calibrate_from_correspondences(
    object_points: Sequence[np.ndarray],
    image_points: Sequence[np.ndarray],
    image_size: tuple[int, int],
) -> CalibrationResult:
    """Solves K and D from per-view 3D board points and their 2D pixel observations.

    Args:
        object_points: per-view (N, 3) board points (planar, Z = 0).
        image_points: per-view (N, 2) pixel coordinates matching `object_points`.
        image_size: (width, height) in pixels.
    """
    if len(object_points) != len(image_points):
        raise ValueError("object_points and image_points must have the same number of views")
    if len(object_points) < MIN_VIEWS:
        raise CalibrationError(
            f"Calibration needs at least {MIN_VIEWS} valid views, got {len(object_points)}"
        )
    # OpenCV legacy layout: float32, (N, 3) objects and (N, 1, 2) image points.
    obj = [np.asarray(o, dtype=np.float32).reshape(-1, 3) for o in object_points]
    img = [np.asarray(p, dtype=np.float32).reshape(-1, 1, 2) for p in image_points]
    rms, K, D, _, _ = cv2.calibrateCamera(obj, img, tuple(image_size), None, None)
    return CalibrationResult(
        K=np.asarray(K, dtype=np.float64).reshape(3, 3),
        D=np.asarray(D, dtype=np.float64).ravel()[:5],
        rmse=float(rms),
        num_views_used=len(obj),
        image_size=(int(image_size[0]), int(image_size[1])),
    )


def detect_chessboard_corners(
    image: np.ndarray, pattern_size: tuple[int, int] = (9, 6)
) -> np.ndarray | None:
    """Finds and sub-pixel refines the inner chessboard corners.

    Args:
        image: grayscale (H, W) or BGR (H, W, 3) uint8 image.
        pattern_size: (columns, rows) of INNER corners (not squares).

    Returns:
        (M, 2) float64 pixel coordinates [u, v] with M = columns * rows, or None if the
        pattern is not found.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(gray, tuple(pattern_size), None)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return np.asarray(corners, dtype=np.float64).reshape(-1, 2)


def calibrate_from_images(
    images: Sequence[np.ndarray],
    pattern_size: tuple[int, int] = (9, 6),
    square_size: float = 1.0,
) -> CalibrationResult:
    """Calibrates from chessboard photos, silently discarding views where detection fails.

    Args:
        images: grayscale or BGR images, all with the same resolution.
        pattern_size: (columns, rows) of INNER corners. Default (9, 6), i.e. a 10 x 7 squares board.
        square_size: side of one square in arbitrary units (default 1.0). It only sets the
            scale of the board; K and D do not depend on it.

    Raises:
        CalibrationError: fewer than MIN_VIEWS (3) views had the pattern detected.
    """
    template = board_object_points(pattern_size, square_size)
    object_points, image_points = [], []
    size = None
    for image in images:
        corners = detect_chessboard_corners(image, pattern_size)
        if corners is None:
            continue
        object_points.append(template)
        image_points.append(corners)
        size = (image.shape[1], image.shape[0])
    return calibrate_from_correspondences(object_points, image_points, size)


def board_object_points(pattern_size: tuple[int, int], square_size: float) -> np.ndarray:
    """(N, 3) inner-corner coordinates on the plane Z = 0, in OpenCV's row-major order."""
    cols, rows = pattern_size
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)
    return np.column_stack([grid * square_size, np.zeros(len(grid))])


def save_calibration(result: CalibrationResult, path: str | Path) -> Path:
    """Writes a calibration to JSON: K (3x3), D (5), rmse, num_views_used, image_size.

    Python's JSON float repr round-trips float64 exactly, so `load_calibration` gives back
    bit-identical K and D.
    """
    path = Path(path)
    data = {
        "image_size": list(result.image_size),
        "K": result.K.tolist(),
        "D": result.D.tolist(),
        "rmse": result.rmse,
        "num_views_used": result.num_views_used,
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def load_calibration(path: str | Path) -> CalibrationResult:
    """Reads a calibration JSON written by `save_calibration`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    K = np.asarray(data["K"], dtype=np.float64)
    D = np.asarray(data["D"], dtype=np.float64).ravel()
    if K.shape != (3, 3) or D.shape != (5,):
        raise ValueError(f"Invalid calibration file: K {K.shape}, D {D.shape}")
    width, height = data["image_size"]
    return CalibrationResult(
        K=K,
        D=D,
        rmse=float(data["rmse"]),
        num_views_used=int(data["num_views_used"]),
        image_size=(int(width), int(height)),
    )
