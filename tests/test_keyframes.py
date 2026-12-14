import logging

import cv2
import numpy as np
import pytest

from recon3d.ingest.keyframes import is_pure_rotation, measure_flow, select_keyframes
from recon3d.sfm.synthetic import SyntheticScene
from recon3d.sfm.types import CameraPose


def make_texture(size: tuple[int, int] = (240, 320), seed: int = 0) -> np.ndarray:
    """Seeded smooth random texture (uint8 BGR) with plenty of trackable corners."""
    rng = np.random.default_rng(seed)
    gray = rng.integers(0, 256, size=size, dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (0, 0), 2.0)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def shift(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Integer pixel translation by (dx, dy) (content moves right/down for positive)."""
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    h, w = image.shape[:2]
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def test_identical_pair_discards_second_frame():
    img = make_texture()
    assert select_keyframes([img, img.copy()], min_displacement=2.0) == [0]


def test_translated_frame_is_accepted():
    img = make_texture()
    assert select_keyframes([img, shift(img, 8, 0)], min_displacement=2.0) == [0, 1]


def test_measured_flow_matches_known_shift():
    img = make_texture()
    p0, p1 = measure_flow(img, shift(img, 6, -4))
    assert p0.ndim == 2 and p0.shape[1] == 2 and p0.shape == p1.shape
    assert len(p0) > 20
    flow = np.median(p1 - p0, axis=0)
    np.testing.assert_allclose(flow, [6.0, -4.0], atol=0.5)


def test_compares_against_last_accepted_keyframe():
    img = make_texture()
    # Each step is 3 px (< 5 threshold); cumulative displacement crosses it at frame 2.
    frames = [shift(img, 3 * i, 0) for i in range(4)]
    assert select_keyframes(frames, min_displacement=5.0) == [0, 2]


def test_thresholds_are_configurable():
    img = make_texture()
    frames = [img, shift(img, 4, 0)]
    assert select_keyframes(frames, min_displacement=2.0) == [0, 1]
    assert select_keyframes(frames, min_displacement=10.0) == [0]


def test_max_displacement_warns_but_accepts(caplog):
    img = make_texture()
    with caplog.at_level(logging.WARNING, logger="recon3d.ingest.keyframes"):
        result = select_keyframes(
            [img, shift(img, 10, 0)], min_displacement=2.0, max_displacement=5.0
        )
    assert result == [0, 1]
    assert any("max_displacement" in r.message for r in caplog.records)


def test_empty_input_returns_empty():
    assert select_keyframes([]) == []


def test_invalid_thresholds_raise():
    img = make_texture()
    with pytest.raises(ValueError):
        select_keyframes([img], min_displacement=10.0, max_displacement=5.0)


# --- pure rotation diagnostic ------------------------------------------------


def _rotation_y(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


@pytest.fixture
def scene():
    return SyntheticScene.create(num_cameras=2, num_points=200, shape="sphere", seed=1)


def _project(scene, R, center):
    pose = CameraPose(R=R, t=-R @ np.asarray(center, dtype=np.float64))
    return pose.project(scene.points_3d, scene.K)


def test_pure_rotation_detected(scene):
    # Same optical center, different orientation.
    p0 = _project(scene, np.eye(3), [0, 0, 0])
    p1 = _project(scene, _rotation_y(5.0), [0, 0, 0])
    assert is_pure_rotation(p0, p1, scene.K, threshold_px=1.0)


def test_translation_is_not_pure_rotation(scene):
    # Sphere radius 0.5 at depth 3 (non-coplanar); camera translated sideways.
    p0 = _project(scene, np.eye(3), [0, 0, 0])
    p1 = _project(scene, np.eye(3), [0.5, 0, 0])
    assert not is_pure_rotation(p0, p1, scene.K, threshold_px=0.5)


def test_rotation_warning_emitted_by_select_keyframes(caplog):
    img = make_texture()
    K = np.array([[300.0, 0, 160.0], [0, 300.0, 120.0], [0, 0, 1.0]])
    # A planar image warp is exactly explained by a homography -> flagged.
    with caplog.at_level(logging.WARNING, logger="recon3d.ingest.keyframes"):
        result = select_keyframes([img, shift(img, 8, 0)], min_displacement=2.0, K=K)
    assert result == [0, 1]  # diagnostic only, never rejects
    assert any("rotation" in r.message.lower() for r in caplog.records)


def test_no_rotation_warning_without_K(caplog):
    img = make_texture()
    with caplog.at_level(logging.WARNING, logger="recon3d.ingest.keyframes"):
        select_keyframes([img, shift(img, 8, 0)], min_displacement=2.0)
    assert not any("rotation" in r.message.lower() for r in caplog.records)


# --- Optical flow inside the foreground mask (ADR-0010 amendment) ---


def _object_moving_on_static_background(dx: int = 12):
    """Textured static background with a different textured square that moves dx px."""
    background = make_texture(seed=1)
    obj = make_texture((80, 80), seed=2)

    def frame(offset: int):
        image = background.copy()
        mask = np.zeros(image.shape[:2], dtype=bool)
        image[80:160, 100 + offset : 180 + offset] = obj
        mask[80:160, 100 + offset : 180 + offset] = True
        return image, mask

    return frame(0), frame(dx)


def test_flow_inside_mask_measures_the_object_not_the_background():
    (img0, mask0), (img1, _) = _object_moving_on_static_background(dx=12)

    p0, p1 = measure_flow(img0, img1)
    whole = np.median(np.linalg.norm(p1 - p0, axis=1))
    p0, p1 = measure_flow(img0, img1, mask=mask0)
    masked = np.median(np.linalg.norm(p1 - p0, axis=1))

    assert whole < 1.0  # the static background dominates
    assert masked == pytest.approx(12.0, abs=0.5)


def test_keyframes_with_masks_follow_the_moving_object():
    (img0, mask0), (img1, mask1) = _object_moving_on_static_background(dx=12)
    frames, masks = [img0, img1], [mask0, mask1]

    assert select_keyframes(frames, min_displacement=5.0) == [0]
    assert select_keyframes(frames, min_displacement=5.0, masks=masks) == [0, 1]
