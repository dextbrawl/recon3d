"""Keyframe selection from optical-flow displacement (ADR-0010).

Frames with almost no apparent motion add no baseline (degenerate triangulation),
so we keep a frame only if its features moved enough relative to the last
accepted keyframe. A diagnostic also flags flow that looks like pure camera
rotation, which carries no parallax and cannot be triangulated.

With foreground masks, corners are tracked only on the (eroded) object, so a static
camera filming an object on a turntable measures the object's motion instead of the
still background (ADR-0010 amendment).
"""

import logging

import cv2
import numpy as np

from recon3d.ingest.segment import erode_mask

logger = logging.getLogger(__name__)

DEFAULT_MIN_DISPLACEMENT_PX = 5.0
DEFAULT_MAX_DISPLACEMENT_PX = 80.0
DEFAULT_ROTATION_THRESHOLD_PX = 1.0


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def measure_flow(
    prev_image: np.ndarray,
    next_image: np.ndarray,
    max_corners: int = 500,
    quality_level: float = 0.01,
    min_distance: float = 7.0,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Tracks corners from prev_image into next_image with pyramidal Lucas-Kanade.

    Args:
        mask: optional (H, W) bool foreground mask of prev_image; corners are only
            detected inside it, eroded by ``MASK_EROSION_PX``.

    Returns:
        (points_prev, points_next): matched (N, 2) float64 pixel arrays [u, v],
        keeping only features whose tracking succeeded. N may be 0.
    """
    prev_gray = _to_gray(prev_image)
    next_gray = _to_gray(next_image)

    detect_mask = None if mask is None else erode_mask(mask).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=max_corners,
        qualityLevel=quality_level,
        minDistance=min_distance,
        mask=detect_mask,
    )
    if corners is None:
        return np.empty((0, 2)), np.empty((0, 2))

    # OpenCV works with float32 (N, 1, 2); reshaping is confined to this function.
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, next_gray, corners, None)
    ok = status.ravel() == 1
    points_prev = corners.reshape(-1, 2)[ok].astype(np.float64)
    points_next = tracked.reshape(-1, 2)[ok].astype(np.float64)
    return points_prev, points_next


def is_pure_rotation(
    points0: np.ndarray,
    points1: np.ndarray,
    K: np.ndarray,
    threshold_px: float = DEFAULT_ROTATION_THRESHOLD_PX,
) -> bool:
    """Heuristically tests whether a correspondence set looks like pure camera rotation.

    Geometry: if the camera only rotates (same optical center), then
    x1 ~ K R K^-1 x0 for every point, regardless of depth, i.e. a single
    homography explains all the flow and there is no parallax. With translation
    and non-planar 3D points, one homography cannot explain the motion.

    We fit a homography with RANSAC and return True if the median transfer error
    |x1 - H x0| is below threshold_px.

    Caveats: a planar scene (or a very distant one) is also explained by a
    homography under translation, so this is a diagnostic, not a proof. K is not
    needed by the fit itself (H absorbs K R K^-1) but is validated for API
    consistency with the rest of the pipeline.

    Args:
        points0, points1: (N, 2) matched pixel coordinates.
        K: (3, 3) intrinsic matrix.
        threshold_px: median transfer error under which the motion is "pure rotation".
    """
    p0 = np.asarray(points0, dtype=np.float64)
    p1 = np.asarray(points1, dtype=np.float64)
    if p0.ndim != 2 or p0.shape[1] != 2 or p0.shape != p1.shape:
        raise ValueError(f"points must be matching (N, 2) arrays, got {p0.shape}, {p1.shape}")
    if np.asarray(K).shape != (3, 3):
        raise ValueError(f"K must be (3, 3), got {np.asarray(K).shape}")
    if len(p0) < 8:
        return False  # not enough evidence

    H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, ransacReprojThreshold=threshold_px)
    if H is None:
        return False

    p0_h = np.column_stack([p0, np.ones(len(p0))])
    mapped = p0_h @ H.T
    mapped = mapped[:, :2] / mapped[:, 2:3]
    errors = np.linalg.norm(mapped - p1, axis=1)
    return bool(np.median(errors) < threshold_px)


def select_keyframes(
    frames: list[np.ndarray],
    min_displacement: float = DEFAULT_MIN_DISPLACEMENT_PX,
    max_displacement: float = DEFAULT_MAX_DISPLACEMENT_PX,
    K: np.ndarray | None = None,
    masks: list[np.ndarray] | None = None,
) -> list[int]:
    """Greedily selects keyframe indices by median optical-flow displacement.

    Frame 0 is always a keyframe. Each later frame is compared with the LAST
    ACCEPTED keyframe (not its predecessor), so slow motion accumulates until
    it crosses min_displacement. The statistic is the median per-feature flow
    magnitude in pixels, which is robust to a few wrongly tracked features.

    A candidate whose displacement exceeds max_displacement is still accepted
    but logs a WARNING: tracking may have failed or the baseline is too wide.
    If K is given and the candidate flow looks like pure rotation, a WARNING is
    logged too (diagnostic only; the frame is not rejected).

    Args:
        frames: sequence of images (grayscale or BGR).
        min_displacement: minimum median displacement in pixels to promote a frame.
        max_displacement: displacement in pixels above which a warning is logged.
        K: optional (3, 3) intrinsics enabling the pure-rotation diagnostic.
        masks: optional foreground mask per frame; flow (and the rotation diagnostic)
            is then measured only on the object of the last keyframe.

    Returns:
        Sorted list of keyframe indices into frames.
    """
    if min_displacement > max_displacement:
        raise ValueError(
            f"min_displacement ({min_displacement}) must be <= max_displacement "
            f"({max_displacement})"
        )
    if masks is not None and len(masks) != len(frames):
        raise ValueError(f"Got {len(masks)} masks for {len(frames)} frames")
    if not frames:
        return []

    keyframes = [0]
    for i in range(1, len(frames)):
        last = keyframes[-1]
        p0, p1 = measure_flow(frames[last], frames[i], mask=None if masks is None else masks[last])
        if len(p0) == 0:
            logger.warning("Frame %d: no features tracked from keyframe %d; skipped", i, last)
            continue

        displacement = float(np.median(np.linalg.norm(p1 - p0, axis=1)))
        if displacement < min_displacement:
            continue

        if displacement > max_displacement:
            logger.warning(
                "Frame %d: median displacement %.1f px exceeds max_displacement %.1f px; "
                "tracking may be unreliable (accepted anyway)",
                i,
                displacement,
                max_displacement,
            )
        if K is not None and is_pure_rotation(p0, p1, K):
            logger.warning(
                "Frame %d looks like pure rotation relative to keyframe %d "
                "(no parallax; triangulation may be degenerate)",
                i,
                last,
            )
        keyframes.append(i)
    return keyframes
