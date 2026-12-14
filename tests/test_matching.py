import cv2
import numpy as np
import pytest

from recon3d.sfm import (
    InsufficientMatchesError,
    extract_features,
    match_features,
    match_image_pair,
)
from recon3d.sfm.matching import check_min_inliers

K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
SHIFT = 8.0


def _textured_image(seed: int = 0, shape=(480, 640)) -> np.ndarray:
    """Seeded random-blob texture: rich in SIFT keypoints, fully deterministic."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=shape, dtype=np.uint8)
    img = cv2.GaussianBlur(noise, (0, 0), 3.0)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    return img


def _shifted(img: np.ndarray, dx: float) -> np.ndarray:
    """Pure x translation at constant depth: a valid essential geometry (t along x)."""
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)


def test_extract_features_shapes_and_dtypes():
    kps, desc = extract_features(_textured_image())
    assert kps.ndim == 2 and kps.shape[1] == 2 and kps.dtype == np.float64
    assert desc.shape == (len(kps), 128) and desc.dtype == np.float32
    assert len(kps) > 50


def test_extract_features_uniform_image_returns_empty_arrays():
    kps, desc = extract_features(np.full((100, 100), 128, dtype=np.uint8))
    assert kps.shape == (0, 2)
    assert desc.shape == (0, 128)


def test_extract_features_respects_mask():
    img = _textured_image()
    mask = np.zeros(img.shape, dtype=bool)
    mask[:, img.shape[1] // 2 :] = True  # left half is zero
    kps, _ = extract_features(img, mask=mask)
    assert len(kps) > 0
    assert np.all(kps[:, 0] >= img.shape[1] // 2 - 1)

    # {0, 255} uint8 masks are accepted too
    kps255, _ = extract_features(img, mask=mask.astype(np.uint8) * 255)
    assert len(kps255) == len(kps)


def test_match_features_robust_to_empty_input():
    empty = np.zeros((0, 128), dtype=np.float32)
    one = np.ones((1, 128), dtype=np.float32)
    for a, b in [(empty, empty), (one, one), (one, empty)]:
        assert match_features(a, b).shape == (0, 2)


def test_match_features_stricter_ratio_yields_fewer_or_equal_matches():
    img = _textured_image()
    _, d0 = extract_features(img)
    _, d1 = extract_features(_shifted(img, SHIFT))
    loose = match_features(d0, d1, ratio=0.9)
    strict = match_features(d0, d1, ratio=0.5)
    assert loose.shape[1] == 2
    assert len(strict) <= len(loose)
    assert len(loose) > 0


def test_uniform_pair_raises_insufficient_matches():
    flat = np.full((240, 320), 100, dtype=np.uint8)
    with pytest.raises(InsufficientMatchesError) as exc:
        match_image_pair(flat, flat, K, view_ids=(3, 4))
    err = exc.value
    assert err.view_ids == (3, 4)
    assert err.num_inliers == 0
    assert err.min_inliers == 50
    msg = str(err)
    assert "3" in msg and "4" in msg and "50" in msg
    assert "texture" in msg and "mask" in msg and "overlap" in msg
    assert isinstance(err, RuntimeError)


def test_textured_pair_passes_and_points_are_consistent_with_shift():
    img = _textured_image()
    p0, p1 = match_image_pair(img, _shifted(img, SHIFT), K)
    assert p0.shape == p1.shape
    assert p0.ndim == 2 and p0.shape[1] == 2
    assert len(p0) >= 50
    expected = p0 + np.array([SHIFT, 0.0])
    # Median is robust to the occasional wrong inlier
    assert np.median(np.linalg.norm(p1 - expected, axis=1)) < 1.0


def test_min_inliers_configurable_above_achievable_raises():
    img = _textured_image()
    with pytest.raises(InsufficientMatchesError) as exc:
        match_image_pair(img, _shifted(img, SHIFT), K, min_inliers=10**6)
    assert exc.value.min_inliers == 10**6
    assert 0 < exc.value.num_inliers < 10**6


def test_check_min_inliers_boundary():
    check_min_inliers(50, 50, (0, 1))  # equal passes
    check_min_inliers(51, 50, (0, 1))
    with pytest.raises(InsufficientMatchesError) as exc:
        check_min_inliers(49, 50, (0, 1))
    assert exc.value.num_inliers == 49
