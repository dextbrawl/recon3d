"""Undistortion at ingestion (ADR-0002): after this step every frame obeys the ideal
pinhole model, so the rest of the pipeline works with D = 0 and the same K.
"""

import cv2
import numpy as np


class Undistorter:
    """Removes lens distortion from frames of one fixed resolution.

    The pixel remapping depends only on (K, D, image size), so it is computed once with
    `cv2.initUndistortRectifyMap` and then applied to every frame with `cv2.remap`, which is
    much cheaper than calling `cv2.undistort` (which rebuilds the maps) per frame.

    The output keeps the same K (newCameraMatrix = K) and the same size. Some pixels near
    the border have no source after undistortion and come out black; we accept that rather
    than changing K, so K stays exactly the calibrated one.

    Attributes:
        K: (3, 3) intrinsic matrix valid for the undistorted frames (distortion is now zero).
        image_size: (width, height) the maps were built for.
    """

    def __init__(self, K: np.ndarray, D: np.ndarray, image_size: tuple[int, int]) -> None:
        k_mat = np.asarray(K, dtype=np.float64)
        d_vec = np.asarray(D, dtype=np.float64).ravel()
        if k_mat.shape != (3, 3):
            raise ValueError(f"K must have shape (3, 3), got {k_mat.shape}")
        self.K = k_mat
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self._map_x, self._map_y = cv2.initUndistortRectifyMap(
            k_mat, d_vec, None, k_mat, self.image_size, cv2.CV_32FC1
        )

    def undistort(self, image: np.ndarray) -> np.ndarray:
        """Returns the undistorted frame (same shape and dtype as the input)."""
        height, width = image.shape[:2]
        if (width, height) != self.image_size:
            w, h = self.image_size
            raise ValueError(f"Frame is {width}x{height} but the undistortion maps are for {w}x{h}")
        return cv2.remap(image, self._map_x, self._map_y, interpolation=cv2.INTER_LINEAR)
