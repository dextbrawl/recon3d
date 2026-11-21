"""SIFT feature extraction and matching with an early-failure guard (ADR-0010).

All point arrays are strictly (N, 2) float64 pixels [u, v]. OpenCV's legacy
shapes are confined to this module's internals.
"""

import cv2
import numpy as np


class InsufficientMatchesError(RuntimeError):
    """Raised when too few geometrically consistent matches survive between two views."""

    def __init__(self, view_ids: tuple, num_inliers: int, min_inliers: int):
        self.view_ids = tuple(view_ids)
        self.num_inliers = int(num_inliers)
        self.min_inliers = int(min_inliers)
        super().__init__(
            f"Insufficient matches between views {self.view_ids[0]} and {self.view_ids[1]}: "
            f"{self.num_inliers} geometric inliers found, at least {self.min_inliers} required. "
            "Probable causes: low texture on the object, an empty or too small foreground "
            "mask, or insufficient angular overlap between the two views."
        )


def check_min_inliers(num_inliers: int, min_inliers: int, view_ids: tuple) -> None:
    """Raises InsufficientMatchesError if num_inliers < min_inliers (equal passes)."""
    if num_inliers < min_inliers:
        raise InsufficientMatchesError(view_ids, num_inliers, min_inliers)


def extract_features(
    image: np.ndarray, mask: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Detects SIFT keypoints, optionally restricted to a foreground mask.

    Args:
        image: (H, W) grayscale or (H, W, 3) BGR uint8 image.
        mask: Optional (H, W) mask, bool or {0, 255}; nonzero means "detect here".

    Returns:
        keypoints_xy: (N, 2) float64 pixel coordinates [u, v].
        descriptors: (N, 128) float32. Both are empty (0, 2) / (0, 128) if nothing is found.
    """
    mask_u8 = None
    if mask is not None:
        mask_u8 = (np.asarray(mask) != 0).astype(np.uint8) * 255

    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(image, mask_u8)

    if descriptors is None or len(keypoints) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 128), dtype=np.float32)

    xy = np.array([kp.pt for kp in keypoints], dtype=np.float64)
    return xy, descriptors.astype(np.float32)


def match_features(desc0: np.ndarray, desc1: np.ndarray, ratio: float = 0.75) -> np.ndarray:
    """Matches descriptors with brute-force L2 and Lowe's ratio test.

    A match is kept if best_distance < ratio * second_best_distance, which discards
    ambiguous matches. Lower ratio = stricter.

    Returns:
        (M, 2) int array of index pairs [i0, i1]; (0, 2) if there is nothing to match.
    """
    if len(desc0) < 1 or len(desc1) < 2:
        return np.zeros((0, 2), dtype=np.int64)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn = matcher.knnMatch(desc0, desc1, k=2)

    pairs = [
        (m.queryIdx, m.trainIdx)
        for neighbours in knn
        if len(neighbours) == 2
        for m, n in [neighbours]
        if m.distance < ratio * n.distance
    ]
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.array(pairs, dtype=np.int64)


def match_image_pair(
    image0: np.ndarray,
    image1: np.ndarray,
    K: np.ndarray,
    mask0: np.ndarray | None = None,
    mask1: np.ndarray | None = None,
    ratio: float = 0.75,
    min_inliers: int = 50,
    ransac_threshold: float = 1.0,
    view_ids: tuple = (0, 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Extracts, matches and geometrically filters features between two views.

    Pipeline: SIFT (masked) -> Lowe ratio test -> essential-matrix RANSAC inliers.

    Returns:
        (points0, points1): (N, 2) float64 pixel coordinates of geometric inliers.

    Raises:
        InsufficientMatchesError: if fewer than 5 ratio matches survive (the minimum for
            the 5-point algorithm) or fewer than `min_inliers` geometric inliers remain.
    """
    kps0, desc0 = extract_features(image0, mask0)
    kps1, desc1 = extract_features(image1, mask1)
    pairs = match_features(desc0, desc1, ratio)

    if len(pairs) < 5:
        raise InsufficientMatchesError(view_ids, 0, min_inliers)

    pts0 = kps0[pairs[:, 0]]
    pts1 = kps1[pairs[:, 1]]

    E, inlier_mask = cv2.findEssentialMat(
        pts0,
        pts1,
        np.asarray(K, dtype=np.float64),
        method=cv2.USAC_MAGSAC,
        prob=0.999,
        threshold=ransac_threshold,
    )
    if E is None or inlier_mask is None:
        raise InsufficientMatchesError(view_ids, 0, min_inliers)

    keep = inlier_mask.ravel() > 0
    check_min_inliers(int(keep.sum()), min_inliers, view_ids)
    return pts0[keep], pts1[keep]
