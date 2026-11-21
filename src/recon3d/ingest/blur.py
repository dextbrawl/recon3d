"""Blur detection for frame ingestion via the variance of the Laplacian (ADR-0010).

The Laplacian is a second-derivative operator: it responds strongly to edges and fine
texture. A sharp frame has many strong responses (high variance); a blurred frame
(defocus or motion) has smooth intensities and thus weak responses (low variance).
Discarding low-variance frames protects SIFT detection and sub-pixel accuracy.
"""

import logging
from collections.abc import Sequence

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# 100.0 is the common heuristic popularised by pyimagesearch. The right value depends on
# image resolution and scene content (low-texture scenes score low even when in focus),
# so it is only a default: callers should tune the ``threshold`` parameter.
DEFAULT_BLUR_THRESHOLD = 100.0


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a 2D grayscale (luminance) image from a BGR ``(H, W, 3)`` or gray ``(H, W)`` one."""
    if image.ndim == 2 and image.size > 0:
        return image
    if image.ndim == 3 and image.shape[2] == 3 and image.size > 0:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Expected a non-empty (H, W) or (H, W, 3) image, got shape {image.shape}")


def laplacian_variance(image: np.ndarray) -> float:
    """Variance of the Laplacian response over the luminance channel (sharpness score).

    Args:
        image: BGR uint8 image of shape (H, W, 3) or grayscale image of shape (H, W).

    Returns:
        Variance of ``cv2.Laplacian`` (CV_64F). Higher means sharper; 0 for a uniform image.

    Raises:
        ValueError: If the image shape is not (H, W) or (H, W, 3), or it is empty.
    """
    gray = _to_gray(image)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_sharp(image: np.ndarray, threshold: float = DEFAULT_BLUR_THRESHOLD) -> bool:
    """True if the Laplacian variance of ``image`` is at least ``threshold``."""
    return laplacian_variance(image) >= threshold


def filter_blurry_frames(
    frames: Sequence[np.ndarray], threshold: float = DEFAULT_BLUR_THRESHOLD
) -> list[int]:
    """Select the sharp frames, logging (INFO) every discarded one; never raises on blur.

    Args:
        frames: Sequence of BGR or grayscale images.
        threshold: Minimum Laplacian variance to keep a frame.

    Returns:
        Indices (into ``frames``) of the frames kept, in order.
    """
    kept: list[int] = []
    for index, frame in enumerate(frames):
        variance = laplacian_variance(frame)
        if variance >= threshold:
            kept.append(index)
        else:
            logger.info(
                "Discarding blurry frame %d: Laplacian variance %.2f < threshold %.2f",
                index,
                variance,
                threshold,
            )
    return kept
