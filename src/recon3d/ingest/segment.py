"""Classical 2D foreground segmentation (ADR-0004, stage 1).

Both segmenters return a strict boolean mask of shape (H, W): True = object (keep),
False = background. SIFT later only looks inside the True region.
"""

import cv2
import numpy as np


def segment_hsv(
    image: np.ndarray,
    lower: tuple[int, int, int],
    upper: tuple[int, int, int],
    background: bool = True,
) -> np.ndarray:
    """Segments by an HSV colour range, like a chroma key.

    HSV separates "which colour" (hue) from "how bright" (value), so a plain background
    stays inside one hue band even under uneven lighting, which RGB ranges handle badly.

    Args:
        image: (H, W, 3) BGR uint8 frame.
        lower, upper: inclusive HSV bounds in OpenCV units: H in [0, 179], S and V in
            [0, 255]. (A range that wraps around red, e.g. H 170..10, needs two calls.)
        background: if True (default) the range describes the background colour and the
            mask is everything outside it; if False the range describes the object itself.

    Returns:
        (H, W) bool mask, True on the object.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3) BGR, got {image.shape}")
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    in_range = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8)) > 0
    return ~in_range if background else in_range


def segment_grabcut(
    image: np.ndarray,
    rect: tuple[int, int, int, int],
    iterations: int = 5,
) -> np.ndarray:
    """Segments with GrabCut initialised from a bounding box (`cv2.GC_INIT_WITH_RECT`).

    Everything outside `rect` is declared background; inside, GrabCut fits colour models
    (Gaussian mixtures) for object and background and solves a graph cut, iterating.

    Args:
        image: (H, W, 3) BGR uint8 frame.
        rect: (x, y, width, height) box that fully encloses the object.
        iterations: GrabCut iterations.

    Returns:
        (H, W) bool mask, True on (definite or probable) foreground.
    """
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image must be (H, W, 3) BGR, got {image.shape}")
    labels = np.zeros(image.shape[:2], dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)  # OpenCV's internal GMM buffers
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.grabCut(
        image,
        labels,
        tuple(int(v) for v in rect),
        bgd_model,
        fgd_model,
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


MASK_EROSION_PX = 5


def erode_mask(mask: np.ndarray, pixels: int = MASK_EROSION_PX) -> np.ndarray:
    """Shrinks a boolean (H, W) mask by `pixels` so its silhouette edge is excluded.

    Quality metrics (sharpness, optical flow) are measured on the eroded mask: the step
    between object and background is a strong edge that belongs to neither (ADR-0010).
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"mask must have shape (H, W), got {mask.shape}")
    if pixels <= 0:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
    return cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
