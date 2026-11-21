"""Ingestion tests (#7): undistortion, classical segmentation and video -> Keyframe sequence.

Every image and video is synthesized on the fly (videos go to pytest's tmp_path), so no
media file is ever committed.
"""

import cv2
import numpy as np
import pytest

from recon3d.calibrate import CalibrationResult
from recon3d.ingest.segment import segment_grabcut, segment_hsv
from recon3d.ingest.undistort import Undistorter
from recon3d.ingest.video import Keyframe, ResolutionMismatchError, ingest_video

WIDTH, HEIGHT = 640, 480
K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
# k1 < 0 is barrel distortion in OpenCV's Brown-Conrady model.
D_BARREL = np.array([-0.25, 0.05, 0.0, 0.0, 0.0])


def _distort(ideal: np.ndarray, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Renders what a lens with distortion D would see of the ideal pinhole image.

    For each pixel of the distorted image we ask where its ray lands in the ideal image
    (cv2.undistortPoints with P=K) and sample it there.
    """
    h, w = ideal.shape[:2]
    us, vs = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    distorted_px = np.column_stack([us.ravel(), vs.ravel()]).reshape(-1, 1, 2)
    ideal_px = cv2.undistortPoints(distorted_px, K, D, P=K).reshape(h, w, 2)
    map_x = ideal_px[..., 0].astype(np.float32)
    map_y = ideal_px[..., 1].astype(np.float32)
    return cv2.remap(ideal, map_x, map_y, interpolation=cv2.INTER_LINEAR)


def _line_rows(gray: np.ndarray, columns: np.ndarray, row_window: slice) -> np.ndarray:
    """Intensity-weighted row centroid of a bright horizontal line, per column."""
    band = gray[row_window, :][:, columns].astype(np.float64)
    rows = np.arange(row_window.start, row_window.stop, dtype=np.float64)[:, None]
    return (band * rows).sum(axis=0) / band.sum(axis=0)


def test_undistortion_restores_straight_lines():
    """A straight line bent by barrel distortion is straight again after undistortion."""
    ideal = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.line(ideal, (0, 80), (WIDTH - 1, 80), 255, thickness=3, lineType=cv2.LINE_AA)
    distorted = _distort(ideal, K, D_BARREL)

    undistorter = Undistorter(K, D_BARREL, (WIDTH, HEIGHT))
    restored = undistorter.undistort(distorted)

    columns = np.arange(int(0.2 * WIDTH), int(0.8 * WIDTH))
    window = slice(40, 140)
    bent = _line_rows(distorted, columns, window)
    straight = _line_rows(restored, columns, window)

    assert np.ptp(bent) > 5.0  # sanity: the distortion really bends the line
    assert np.ptp(straight) < 0.5
    assert np.allclose(straight, 80.0, atol=0.5)
    assert restored.shape == distorted.shape and restored.dtype == np.uint8
    np.testing.assert_array_equal(undistorter.K, K)  # output K = input K, now with D = 0


def test_undistorter_rejects_wrong_resolution():
    undistorter = Undistorter(K, D_BARREL, (WIDTH, HEIGHT))
    with pytest.raises(ValueError, match="640x480"):
        undistorter.undistort(np.zeros((HEIGHT // 2, WIDTH // 2, 3), dtype=np.uint8))


def _object_on_green() -> tuple[np.ndarray, np.ndarray]:
    """BGR frame: two-coloured object over a uniform green background, and its GT mask."""
    image = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    image[:] = (40, 200, 40)  # green background
    gt = np.zeros((HEIGHT, WIDTH), dtype=bool)
    gt[150:330, 220:420] = True
    image[150:330, 220:320] = (200, 60, 30)  # blue half
    image[150:330, 320:420] = (30, 30, 210)  # red half
    return image, gt


def test_hsv_segmentation_isolates_object_on_uniform_background():
    image, gt = _object_on_green()
    # OpenCV hue lives in [0, 180); pure green is ~60.
    mask = segment_hsv(image, lower=(45, 100, 100), upper=(75, 255, 255))

    assert mask.shape == (HEIGHT, WIDTH) and mask.dtype == bool
    np.testing.assert_array_equal(mask, gt)


def test_hsv_segmentation_can_select_object_colour_instead():
    image, gt = _object_on_green()
    red_only = gt.copy()
    red_only[:, :320] = False
    mask = segment_hsv(image, lower=(0, 100, 100), upper=(10, 255, 255), background=False)
    np.testing.assert_array_equal(mask, red_only)


def test_grabcut_converges_to_a_connected_mask_inside_the_box():
    rng = np.random.default_rng(0)
    image = rng.normal((150, 120, 90), 12, size=(HEIGHT, WIDTH, 3)).clip(0, 255).astype(np.uint8)
    gt = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    cv2.circle(gt, (320, 240), 90, 1, thickness=-1)
    obj = rng.normal((40, 60, 220), 12, size=(HEIGHT, WIDTH, 3)).clip(0, 255).astype(np.uint8)
    image[gt > 0] = obj[gt > 0]

    rect = (200, 120, 240, 240)  # (x, y, w, h) enclosing the disc
    mask = segment_grabcut(image, rect)

    assert mask.shape == (HEIGHT, WIDTH) and mask.dtype == bool
    num_labels, _ = cv2.connectedComponents(mask.astype(np.uint8))
    assert num_labels == 2  # background label + exactly one foreground blob
    x, y, w, h = rect
    outside = np.ones_like(mask)
    outside[y : y + h, x : x + w] = False
    assert not mask[outside].any()
    iou = (mask & (gt > 0)).sum() / (mask | (gt > 0)).sum()
    assert iou > 0.95


def _write_clip(path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert writer.isOpened(), "OpenCV build cannot write MJPG/AVI"
    for frame in frames:
        writer.write(frame)
    writer.release()


def _calibration(size=(WIDTH, HEIGHT)) -> CalibrationResult:
    return CalibrationResult(K=K, D=D_BARREL, rmse=0.3, num_views_used=10, image_size=size)


def test_ingest_video_returns_undistorted_masked_keyframes(tmp_path):
    image, gt = _object_on_green()
    clip = tmp_path / "clip.avi"
    _write_clip(clip, [image] * 6)

    def segment(frame: np.ndarray) -> np.ndarray:
        return segment_hsv(frame, lower=(45, 100, 100), upper=(75, 255, 255))

    keyframes = ingest_video(clip, _calibration(), segment=segment)

    assert len(keyframes) == 6
    assert [kf.index for kf in keyframes] == list(range(6))
    expected = Undistorter(K, D_BARREL, (WIDTH, HEIGHT))
    for kf in keyframes:
        assert isinstance(kf, Keyframe)
        assert kf.image.shape == (HEIGHT, WIDTH, 3) and kf.image.dtype == np.uint8
        assert kf.mask.shape == (HEIGHT, WIDTH) and kf.mask.dtype == bool
        np.testing.assert_array_equal(kf.K, K)
        # The mask is computed on the undistorted image, so it matches the undistorted GT.
        gt_undistorted = expected.undistort(gt.astype(np.uint8) * 255) > 127
        assert (kf.mask != gt_undistorted).mean() < 0.01


def test_ingest_video_stride_and_max_frames(tmp_path):
    clip = tmp_path / "clip.avi"
    _write_clip(clip, [np.full((HEIGHT, WIDTH, 3), 128, dtype=np.uint8)] * 10)

    keyframes = ingest_video(clip, _calibration(), stride=3, max_frames=3)

    assert [kf.index for kf in keyframes] == [0, 3, 6]
    assert all(kf.mask.all() for kf in keyframes)  # no segmenter -> keep every pixel


def test_ingest_video_rejects_resolution_that_does_not_match_calibration(tmp_path):
    clip = tmp_path / "clip.avi"
    _write_clip(clip, [np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)] * 2)

    with pytest.raises(ResolutionMismatchError, match="1280x720"):
        ingest_video(clip, _calibration(size=(1280, 720)))


def test_ingest_video_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_video(tmp_path / "nope.avi", _calibration())
