import cv2
import numpy as np
import pytest

from recon3d.calibrate import (
    CalibrationError,
    CalibrationResult,
    calibrate_from_correspondences,
    calibrate_from_images,
    detect_chessboard_corners,
    load_calibration,
    save_calibration,
)
from recon3d.sfm import CameraPose

PATTERN = (9, 6)  # inner corners (columns, rows)
SQUARE = 0.03
IMAGE_SIZE = (640, 480)  # (width, height)
K_GT = np.array([[800.0, 0.0, 320.0], [0.0, 810.0, 240.0], [0.0, 0.0, 1.0]])


def board_points(pattern_size=PATTERN, square_size=SQUARE) -> np.ndarray:
    """(N, 3) inner-corner coordinates on the plane Z = 0, row-major as OpenCV orders them."""
    cols, rows = pattern_size
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2).astype(np.float64)
    return np.column_stack([grid * square_size, np.zeros(len(grid))])


def synthetic_views(num_views=12, seed=0):
    """Projects the board through `num_views` virtual poses with K_GT and D = 0."""
    rng = np.random.default_rng(seed)
    obj = board_points()
    center = obj.mean(axis=0)
    obj_list, img_list = [], []
    for _ in range(num_views):
        rvec = rng.uniform(-0.5, 0.5, size=3)
        R, _ = cv2.Rodrigues(rvec)
        t_center = np.array([*rng.uniform(-0.05, 0.05, size=2), rng.uniform(0.5, 0.8)])
        pose = CameraPose(R=R, t=t_center - R @ center)  # board center lands at t_center
        obj_list.append(obj)
        img_list.append(pose.project(obj, K_GT))
    return obj_list, img_list


def test_solver_recovers_intrinsics_from_analytic_correspondences():
    obj_list, img_list = synthetic_views(num_views=12)

    result = calibrate_from_correspondences(obj_list, img_list, IMAGE_SIZE)

    assert isinstance(result, CalibrationResult)
    assert result.rmse < 1e-3
    assert result.num_views_used == 12
    for i, j in [(0, 0), (1, 1), (0, 2), (1, 2)]:
        assert abs(result.K[i, j] - K_GT[i, j]) / K_GT[i, j] < 0.005


def render_chessboard(pattern_size=PATTERN, square_px=40, margin_px=40):
    """Renders a clean black/white chessboard; returns (image uint8 (H, W), analytic inner corners).

    A (cols, rows) inner-corner pattern has (cols + 1) x (rows + 1) squares. Inner corner (i, j)
    lies on the pixel-edge grid at margin + (i + 1) * square_px, i.e. at pixel-center coordinate
    that value minus 0.5 (OpenCV pixel centers sit at integer coordinates).
    """
    cols, rows = pattern_size
    h = (rows + 1) * square_px + 2 * margin_px
    w = (cols + 1) * square_px + 2 * margin_px
    img = np.full((h, w), 255, dtype=np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                y0, x0 = margin_px + r * square_px, margin_px + c * square_px
                img[y0 : y0 + square_px, x0 : x0 + square_px] = 0
    ii, jj = np.meshgrid(np.arange(cols), np.arange(rows))
    corners = np.column_stack([ii.ravel(), jj.ravel()]).astype(np.float64)
    corners = margin_px + (corners + 1) * square_px - 0.5
    return img, corners


def test_detects_all_inner_corners_with_subpixel_accuracy():
    img, expected = render_chessboard()

    corners = detect_chessboard_corners(img, PATTERN)

    assert corners is not None
    assert corners.shape == (PATTERN[0] * PATTERN[1], 2)
    # OpenCV may return the grid in either direction; match corners as an unordered set.
    dists = np.linalg.norm(corners[:, None, :] - expected[None, :, :], axis=2)
    assert dists.min(axis=1).max() < 0.1
    assert len(set(dists.argmin(axis=1))) == len(expected)


def rendered_views(num_views=8, seed=1, square_px=40, margin_px=40):
    """Warps a rendered chessboard into `num_views` virtual camera images (K_GT, D = 0)."""
    flat, _ = render_chessboard(PATTERN, square_px, margin_px)
    rng = np.random.default_rng(seed)
    # pixel of the flat image -> board-plane world coordinates (corner (0, 0) is the origin)
    s = SQUARE / square_px
    offset = margin_px + square_px - 0.5
    pix_to_world = np.array([[s, 0, -offset * s], [0, s, -offset * s], [0, 0, 1.0]])
    center = np.array([(PATTERN[0] - 1) / 2, (PATTERN[1] - 1) / 2, 0.0]) * SQUARE
    images = []
    for _ in range(num_views):
        R, _ = cv2.Rodrigues(rng.uniform(-0.4, 0.4, size=3))
        t_center = np.array([*rng.uniform(-0.03, 0.03, size=2), rng.uniform(0.55, 0.7)])
        t = t_center - R @ center
        H = K_GT @ np.column_stack([R[:, 0], R[:, 1], t]) @ pix_to_world
        images.append(
            cv2.warpPerspective(flat, H, IMAGE_SIZE, flags=cv2.INTER_CUBIC, borderValue=255)
        )
    return images


def test_calibrate_from_images_output_contract():
    result = calibrate_from_images(rendered_views(), PATTERN, SQUARE)

    assert result.K.shape == (3, 3) and result.K.dtype == np.float64
    assert result.D.shape == (5,) and result.D.dtype == np.float64
    assert isinstance(result.rmse, float) and result.rmse < 1.0
    assert result.num_views_used == 8
    assert abs(result.K[0, 0] - K_GT[0, 0]) / K_GT[0, 0] < 0.05


def test_blank_and_noise_images_are_discarded():
    rng = np.random.default_rng(7)
    blank = np.full((480, 640), 255, dtype=np.uint8)
    noise = rng.integers(0, 256, size=(480, 640), dtype=np.uint8)
    good = rendered_views(num_views=6)

    assert detect_chessboard_corners(blank, PATTERN) is None
    assert detect_chessboard_corners(noise, PATTERN) is None

    result = calibrate_from_images([blank, *good, noise], PATTERN, SQUARE)

    assert result.num_views_used == 6


def test_too_few_valid_views_raises_calibration_error():
    rng = np.random.default_rng(8)
    noise = rng.integers(0, 256, size=(480, 640), dtype=np.uint8)
    good = rendered_views(num_views=2)  # below the documented minimum of 3

    with pytest.raises(CalibrationError, match="at least 3"):
        calibrate_from_images([noise, *good], PATTERN, SQUARE)
    with pytest.raises(CalibrationError):
        calibrate_from_images([], PATTERN, SQUARE)


def test_calibration_json_round_trip_keeps_values_and_resolution(tmp_path):
    """Saved calibration reloads bit-exact, and records the resolution K is valid for."""
    obj_list, img_list = synthetic_views(num_views=12)
    result = calibrate_from_correspondences(obj_list, img_list, IMAGE_SIZE)
    path = tmp_path / "calibration.json"

    save_calibration(result, path)
    loaded = load_calibration(path)

    assert loaded.image_size == IMAGE_SIZE
    assert loaded.K.shape == (3, 3) and loaded.K.dtype == np.float64
    assert loaded.D.shape == (5,) and loaded.D.dtype == np.float64
    np.testing.assert_array_equal(loaded.K, result.K)
    np.testing.assert_array_equal(loaded.D, result.D)
    assert loaded.rmse == result.rmse
    assert loaded.num_views_used == result.num_views_used
