"""Blur detection for frame ingestion via the variance of the Laplacian (ADR-0010).

The Laplacian is a second-derivative operator: it responds strongly to edges and fine
texture. A sharp frame has many strong responses (high variance); a blurred frame
(defocus or motion) has smooth intensities and thus weak responses (low variance).
Discarding low-variance frames protects SIFT detection and sub-pixel accuracy.

With a foreground mask the variance is measured only on the (eroded) object: a uniform
background would otherwise make every frame look blurry (ADR-0010 amendment).
"""

import logging
from collections.abc import Sequence

import cv2
import numpy as np

from recon3d.ingest.segment import erode_mask

logger = logging.getLogger(__name__)

# 100.0 is the common heuristic popularised by pyimagesearch. Measured inside the mask on
# the reference webcam videos (1280x720), valid frames score >= 118 (median ~340) and the
# bad ones < 55, so 100 is kept (ADR-0010 amendment). It still depends on resolution and
# object texture: callers can tune the ``threshold`` parameter.
DEFAULT_BLUR_THRESHOLD = 100.0

# Frames whose foreground mask covers less of the image than this are discarded.
MIN_MASK_FRACTION = 0.01


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Return a 2D grayscale (luminance) image from a BGR ``(H, W, 3)`` or gray ``(H, W)`` one."""
    if image.ndim == 2 and image.size > 0:
        return image
    if image.ndim == 3 and image.shape[2] == 3 and image.size > 0:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Expected a non-empty (H, W) or (H, W, 3) image, got shape {image.shape}")


def laplacian_variance(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Variance of the Laplacian response over the luminance channel (sharpness score).

    Args:
        image: BGR uint8 image of shape (H, W, 3) or grayscale image of shape (H, W).
        mask: optional (H, W) bool foreground mask. If given, the variance is taken only
            over the mask eroded by ``MASK_EROSION_PX`` (0 if nothing is left).

    Returns:
        Variance of ``cv2.Laplacian`` (CV_64F). Higher means sharper; 0 for a uniform image.

    Raises:
        ValueError: If the image shape is not (H, W) or (H, W, 3), or it is empty, or the
            mask shape does not match the image.
    """
    gray = _to_gray(image)
    response = cv2.Laplacian(gray, cv2.CV_64F)
    if mask is None:
        return float(response.var())
    if np.shape(mask) != gray.shape:
        raise ValueError(f"mask shape {np.shape(mask)} does not match image {gray.shape}")
    inside = response[erode_mask(mask)]
    return float(inside.var()) if inside.size else 0.0


def is_sharp(
    image: np.ndarray, threshold: float = DEFAULT_BLUR_THRESHOLD, mask: np.ndarray | None = None
) -> bool:
    """True if the Laplacian variance of ``image`` (inside ``mask``) is at least ``threshold``."""
    return laplacian_variance(image, mask) >= threshold


def filter_blurry_frames(
    frames: Sequence[np.ndarray],
    threshold: float = DEFAULT_BLUR_THRESHOLD,
    masks: Sequence[np.ndarray] | None = None,
) -> list[int]:
    """Select the sharp frames, logging (INFO) every discarded one; never raises on blur.

    Args:
        frames: Sequence of BGR or grayscale images.
        threshold: Minimum Laplacian variance to keep a frame.
        masks: optional foreground mask per frame. Sharpness is then measured inside each
            mask, and frames whose mask covers less than ``MIN_MASK_FRACTION`` of the
            image are discarded with a WARNING (empty or lost object).

    Returns:
        Indices (into ``frames``) of the frames kept, in order.

    Raises:
        ValueError: if ``masks`` is given with a different length than ``frames``.
    """
    if masks is not None and len(masks) != len(frames):
        raise ValueError(f"Got {len(masks)} masks for {len(frames)} frames")
    kept: list[int] = []
    for index, frame in enumerate(frames):
        mask = None if masks is None else masks[index]
        if mask is not None:
            fraction = float(np.mean(mask))
            if fraction < MIN_MASK_FRACTION:
                logger.warning(
                    "Discarding frame %d: foreground mask covers %.2f %% of the image (< %.0f %%)",
                    index,
                    100.0 * fraction,
                    100.0 * MIN_MASK_FRACTION,
                )
                continue
        variance = laplacian_variance(frame, mask)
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
