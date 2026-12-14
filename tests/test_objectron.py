"""Objectron adapter (ADR-0018): wire-format parsing and geometric conversions.

Every test builds its own synthetic data with exact ground truth: protobuf bytes encoded
here, cameras placed by hand and 3D points projected with known intrinsics.
"""

import struct

import cv2
import numpy as np
import pytest

from recon3d.objectron import (
    Box3D,
    arkit_to_opencv,
    box_corners,
    median_intrinsics,
    parse_sequence,
    points_in_box,
    scale_intrinsics,
    to_portrait,
)

# --- tiny protobuf encoder (test side only) -------------------------------------------


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _len_field(field: int, payload: bytes) -> bytes:
    return _varint(field << 3 | 2) + _varint(len(payload)) + payload


def _int_field(field: int, value: int) -> bytes:
    return _varint(field << 3 | 0) + _varint(value)


def _floats_field(field: int, values) -> bytes:
    """Packed repeated float (wire type 2), as proto3 encodes it."""
    return _len_field(field, struct.pack(f"<{len(values)}f", *values))


def _camera(transform: np.ndarray, K: np.ndarray, width: int, height: int) -> bytes:
    return (
        _floats_field(3, transform.ravel())
        + _int_field(5, width)
        + _int_field(6, height)
        + _floats_field(7, K.ravel())
    )


def _look_at_c2w(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """ARKit camera-to-world transform (OpenGL axes: x right, y up, z backward)."""
    back = eye - target
    back = back / np.linalg.norm(back)
    right = np.cross([0.0, 1.0, 0.0], back)
    right = right / np.linalg.norm(right)
    up = np.cross(back, right)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([right, up, back])
    T[:3, 3] = eye
    return T


K_LAND = np.array([[1600.0, 0.0, 950.0], [0.0, 1600.0, 720.0], [0.0, 0.0, 1.0]])
W_LAND, H_LAND = 1920, 1440


def _project(K: np.ndarray, pose, X: np.ndarray) -> np.ndarray:
    Xc = X @ pose.R.T + pose.t
    uv = Xc @ K.T
    return uv[:, :2] / uv[:, 2:]


# --- parsing ---------------------------------------------------------------------------


def test_parse_sequence_reads_cameras_and_box():
    T0 = _look_at_c2w(np.array([0.0, 0.2, 1.0]), np.zeros(3))
    T1 = _look_at_c2w(np.array([1.0, 0.2, 0.0]), np.zeros(3))
    rotation = cv2.Rodrigues(np.array([0.0, 0.3, 0.0]))[0]
    box = (
        _int_field(1, 7)
        + _floats_field(4, rotation.ravel())
        + _floats_field(5, [0.1, 0.0, -0.2])
        + _floats_field(6, [0.2, 0.1, 0.3])
    )
    # Frame 0 omits frame_id: proto3 drops fields equal to their default (0).
    frame0 = _len_field(3, _camera(T0, K_LAND, W_LAND, H_LAND))
    frame1 = _int_field(1, 1) + _len_field(3, _camera(T1, K_LAND, W_LAND, H_LAND))
    data = _len_field(1, box) + _len_field(2, frame0) + _len_field(2, frame1)

    seq = parse_sequence(data)

    assert [f.frame_id for f in seq.frames] == [0, 1]
    np.testing.assert_allclose(seq.frames[1].transform, T1, atol=1e-6)
    np.testing.assert_allclose(seq.frames[0].intrinsics, K_LAND, atol=1e-3)
    assert (seq.frames[0].width, seq.frames[0].height) == (W_LAND, H_LAND)
    assert len(seq.boxes) == 1
    np.testing.assert_allclose(seq.boxes[0].rotation, rotation, atol=1e-6)
    np.testing.assert_allclose(seq.boxes[0].translation, [0.1, 0.0, -0.2], atol=1e-6)
    np.testing.assert_allclose(seq.boxes[0].scale, [0.2, 0.1, 0.3], atol=1e-6)


# --- pose conversion -------------------------------------------------------------------


def test_arkit_to_opencv_is_a_proper_rotation_and_keeps_the_centre():
    eye = np.array([0.5, 0.3, 1.2])
    pose = arkit_to_opencv(_look_at_c2w(eye, np.zeros(3)))

    np.testing.assert_allclose(pose.R.T @ pose.R, np.eye(3), atol=1e-12)
    assert np.linalg.det(pose.R) == pytest.approx(1.0)
    np.testing.assert_allclose(pose.optical_center, eye, atol=1e-12)


def test_arkit_to_opencv_matches_the_arkit_projection():
    """ARKit projects with u = fx x/(-z) + cx, v = fy (-y)/(-z) + cy in OpenGL axes."""
    T = _look_at_c2w(np.array([0.4, 0.3, 1.0]), np.zeros(3))
    rng = np.random.default_rng(0)
    X = rng.uniform(-0.2, 0.2, size=(20, 3))

    Xgl = (X - T[:3, 3]) @ T[:3, :3]  # world -> camera with OpenGL axes
    fx, fy, cx, cy = K_LAND[0, 0], K_LAND[1, 1], K_LAND[0, 2], K_LAND[1, 2]
    expected = np.column_stack(
        [fx * Xgl[:, 0] / -Xgl[:, 2] + cx, fy * -Xgl[:, 1] / -Xgl[:, 2] + cy]
    )

    pose = arkit_to_opencv(T)
    Xc = X @ pose.R.T + pose.t
    assert np.all(Xc[:, 2] > 0)  # cheirality: the object is in front of the camera
    np.testing.assert_allclose(_project(K_LAND, pose, X), expected, atol=1e-9)


# --- portrait rotation -----------------------------------------------------------------


def test_to_portrait_maps_pixels_like_a_clockwise_image_rotation():
    pose = arkit_to_opencv(_look_at_c2w(np.array([0.3, 0.2, 1.0]), np.zeros(3)))
    X = np.array([[0.05, -0.03, 0.02]])
    u, v = np.round(_project(K_LAND, pose, X)[0]).astype(int)

    image = np.zeros((H_LAND, W_LAND), np.uint8)
    image[v, u] = 255
    rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)  # what decoders show
    v_rot, u_rot = np.argwhere(rotated == 255)[0]

    K_p, pose_p = to_portrait(K_LAND, pose, H_LAND)
    u_p, v_p = _project(K_p, pose_p, X)[0]

    assert (u_p, v_p) == pytest.approx((u_rot, v_rot), abs=0.5)
    np.testing.assert_allclose(pose_p.optical_center, pose.optical_center, atol=1e-12)
    assert np.linalg.det(pose_p.R) == pytest.approx(1.0)


# --- intrinsics ------------------------------------------------------------------------


def test_scale_intrinsics_matches_projection_on_a_resized_image():
    pose = arkit_to_opencv(_look_at_c2w(np.array([0.3, 0.2, 1.0]), np.zeros(3)))
    X = np.array([[0.05, -0.03, 0.02], [-0.04, 0.06, -0.01]])
    full = _project(K_LAND, pose, X)
    half = _project(scale_intrinsics(K_LAND, 0.5), pose, X)
    # Pixel centres: (u + 0.5) * s - 0.5.
    np.testing.assert_allclose(half, (full + 0.5) * 0.5 - 0.5, atol=1e-9)


def test_median_intrinsics_is_robust_to_one_outlier_frame():
    Ks = [K_LAND.copy() for _ in range(5)]
    Ks[2] = K_LAND.copy()
    Ks[2][0, 0] = 9999.0
    np.testing.assert_allclose(median_intrinsics(Ks), K_LAND)


# --- 3D crop ---------------------------------------------------------------------------


def test_points_in_box_keeps_inside_points_of_a_rotated_box():
    box = Box3D(
        rotation=cv2.Rodrigues(np.array([0.2, 0.7, -0.1]))[0],
        translation=np.array([1.0, -0.5, 2.0]),
        scale=np.array([0.2, 0.4, 0.6]),
    )
    corners = box_corners(box)
    centre = box.translation
    inside = centre + 0.9 * (corners - centre)  # shrunk towards the centre
    outside = centre + 1.2 * (corners - centre)  # pushed out beyond each corner

    assert corners.shape == (8, 3)
    assert points_in_box(inside, box).all()
    assert not points_in_box(outside, box).any()
    assert points_in_box(outside, box, margin=0.25).all()
