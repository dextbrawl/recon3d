"""Tests for the Laplacian-variance blur filter (ADR-0010) using synthetic images."""

import logging

import cv2
import numpy as np
import pytest

from recon3d.ingest.blur import (
    DEFAULT_BLUR_THRESHOLD,
    filter_blurry_frames,
    is_sharp,
    laplacian_variance,
)


def _sharp_image(size: int = 128, block: int = 1, seed: int = 0) -> np.ndarray:
    """Seeded random black/white noise: lots of high-frequency edges (BGR uint8)."""
    rng = np.random.default_rng(seed)
    cells = rng.integers(0, 2, size=(size // block, size // block), dtype=np.uint8) * 255
    gray = np.kron(cells, np.ones((block, block), dtype=np.uint8))
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _gaussian_blur(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), sigmaX=3.0)


def _motion_blur(image: np.ndarray, length: int = 41) -> np.ndarray:
    """Directional blur: averaging along a diagonal line (a camera moving diagonally)."""
    kernel = np.eye(length, dtype=np.float64) * np.hanning(length + 2)[1:-1]  # tapered ends
    kernel = cv2.GaussianBlur(kernel, (0, 0), sigmaX=1.0)
    kernel /= kernel.sum()
    return cv2.filter2D(image, -1, kernel)


def test_sharp_image_accepted_blurred_rejected():
    sharp = _sharp_image()
    assert is_sharp(sharp)
    assert not is_sharp(_gaussian_blur(sharp))
    assert not is_sharp(_motion_blur(sharp))


def test_blur_reduces_variance():
    sharp = _sharp_image()
    v = laplacian_variance(sharp)
    assert v > laplacian_variance(_gaussian_blur(sharp))
    assert v > laplacian_variance(_motion_blur(sharp))


def test_uniform_image_has_zero_variance_and_is_not_sharp():
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    assert laplacian_variance(flat) == pytest.approx(0.0, abs=1e-9)
    assert not is_sharp(flat)


def test_gray_and_bgr_inputs_agree():
    bgr = _sharp_image()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    assert laplacian_variance(bgr) == pytest.approx(laplacian_variance(gray))


def test_threshold_is_configurable():
    blurred = _gaussian_blur(_sharp_image())
    v = laplacian_variance(blurred)
    assert is_sharp(blurred, threshold=v / 2)
    assert not is_sharp(blurred, threshold=v * 2)


def test_default_threshold_documented_value():
    assert DEFAULT_BLUR_THRESHOLD == 100.0


def test_filter_returns_kept_indices_and_logs_discarded(caplog):
    sharp = _sharp_image()
    frames = [sharp, _gaussian_blur(sharp), sharp, _motion_blur(sharp)]
    with caplog.at_level(logging.INFO, logger="recon3d.ingest.blur"):
        kept = filter_blurry_frames(frames)
    assert kept == [0, 2]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 2
    assert "1" in infos[0].getMessage() and "3" in infos[1].getMessage()
    assert "threshold" in infos[0].getMessage()


def test_filter_does_not_raise_when_all_discarded():
    flat = np.zeros((32, 32), dtype=np.uint8)
    assert filter_blurry_frames([flat, flat]) == []


def test_filter_empty_list():
    assert filter_blurry_frames([]) == []


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((10,), dtype=np.uint8),
        np.zeros((10, 10, 4), dtype=np.uint8),
        np.zeros((2, 10, 10, 3), dtype=np.uint8),
        np.zeros((0, 10), dtype=np.uint8),
    ],
)
def test_invalid_shapes_raise(bad):
    with pytest.raises(ValueError):
        laplacian_variance(bad)
