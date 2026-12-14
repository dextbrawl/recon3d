"""Video ingestion: read frames, undistort them and attach a foreground mask.

Output is a list of `Keyframe`, the input contract for feature extraction. Frame-quality
filters (blur, optical-flow keyframe selection) live in sibling modules and can be applied
to this list afterwards.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from recon3d.calibrate import CalibrationResult
from recon3d.ingest.undistort import Undistorter

Segmenter = Callable[[np.ndarray], np.ndarray]
"""Any function BGR (H, W, 3) image -> (H, W) mask (bool or {0, 255})."""


class ResolutionMismatchError(ValueError):
    """The video resolution differs from the calibration's: K would be wrong."""


@dataclass(frozen=True)
class Keyframe:
    """One undistorted frame ready for feature extraction.

    Attributes:
        index: position of the frame in the source video (0-based).
        image: (H, W, 3) BGR uint8, undistorted (D = 0 from here on).
        mask: (H, W) bool, True on the object.
        K: (3, 3) intrinsic matrix valid for `image`.
    """

    index: int
    image: np.ndarray
    mask: np.ndarray
    K: np.ndarray

    def __post_init__(self) -> None:
        h, w = self.image.shape[:2]
        if self.mask.shape != (h, w) or self.mask.dtype != bool:
            raise ValueError(
                f"mask must be bool ({h}, {w}), got {self.mask.dtype} {self.mask.shape}"
            )
        if np.asarray(self.K).shape != (3, 3):
            raise ValueError(f"K must have shape (3, 3), got {np.asarray(self.K).shape}")


def _to_bool_mask(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.shape != shape:
        raise ValueError(f"segmenter returned mask {mask.shape}, expected {shape}")
    return mask if mask.dtype == bool else mask > 0


def ingest_video(
    path: str | Path,
    calibration: CalibrationResult,
    segment: Segmenter | None = None,
    stride: int = 1,
    max_frames: int | None = None,
) -> list[Keyframe]:
    """Reads a video and returns undistorted, masked keyframes.

    The mask is computed on the *undistorted* image, so mask and image share pixel grid.

    Args:
        path: video file readable by OpenCV.
        calibration: K, D and the image size they were estimated at.
        segment: foreground segmenter (e.g. a lambda around `segment_hsv`); None keeps
            every pixel (all-True mask).
        stride: keep one frame out of every `stride` (1 = all frames).
        max_frames: stop after this many keyframes (None = no limit).

    Raises:
        FileNotFoundError: the file does not exist.
        ValueError: OpenCV cannot decode the file.
        ResolutionMismatchError: video resolution != calibration.image_size.
    """
    path = Path(path)
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV cannot open video {path}")

    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cal_w, cal_h = calibration.image_size
        if (width, height) != (cal_w, cal_h):
            raise ResolutionMismatchError(
                f"Video {path.name} is {width}x{height} but the calibration is for "
                f"{cal_w}x{cal_h}. Record the object in the same camera mode used to "
                "calibrate (resolution, zoom and orientation), or recalibrate."
            )
        undistorter = Undistorter(calibration.K, calibration.D, (width, height))

        keyframes: list[Keyframe] = []
        index = 0
        while max_frames is None or len(keyframes) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if index % stride == 0:
                image = undistorter.undistort(frame)
                if segment is None:
                    mask = np.ones((height, width), dtype=bool)
                else:
                    mask = _to_bool_mask(segment(image), (height, width))
                keyframes.append(Keyframe(index=index, image=image, mask=mask, K=undistorter.K))
            index += 1
    finally:
        capture.release()
    return keyframes
