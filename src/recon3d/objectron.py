"""Objectron adapter: one dataset sequence -> pipeline inputs and ground truth (ADR-0018).

Objectron (Google) ships, per sequence, a phone video plus an annotation file
(`<class>/batch-<i>/<j>.pbdata`) holding, for every frame, the ARKit camera (intrinsics
and camera-to-world pose in a metric, gravity-aligned world) and the annotated 3D box of
the object. This module turns that into what the classical pipeline already consumes:

- a fixed `K` (median of the per-frame ARKit intrinsics, rotated and scaled to the
  decoded video),
- ground-truth world-to-camera poses in the OpenCV convention of ADR-0005,
- the object's 3D box, used to crop the reconstruction after Sim(3) alignment.

The `.pbdata` file is plain protobuf wire format. Instead of depending on `protobuf`,
a small decoder reads the handful of fields we need (schemas: `annotation_data.proto`,
`object.proto` and `a_r_capture_metadata.proto` in the Objectron repository).
"""

import struct
from dataclasses import dataclass

import numpy as np

from recon3d.sfm.types import CameraPose

# --- protobuf wire format --------------------------------------------------------------

_VARINT, _FIXED64, _LENGTH, _FIXED32 = 0, 1, 2, 5


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    """Base-128 varint: 7 bits per byte, least significant group first."""
    result = shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, pos


def _decode_fields(data: bytes) -> list[tuple[int, int, int | bytes]]:
    """Splits a message into (field number, wire type, value) triples.

    Varints come back as int; every other wire type as raw bytes.
    """
    fields = []
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        number, wire = key >> 3, key & 0x7
        if wire == _VARINT:
            value, pos = _read_varint(data, pos)
        elif wire == _FIXED64:
            value, pos = data[pos : pos + 8], pos + 8
        elif wire == _FIXED32:
            value, pos = data[pos : pos + 4], pos + 4
        elif wire == _LENGTH:
            length, pos = _read_varint(data, pos)
            value, pos = data[pos : pos + length], pos + length
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        fields.append((number, wire, value))
    return fields


def _floats(value: bytes) -> np.ndarray:
    """Packed `repeated float` payload (little-endian float32) as float64."""
    return np.array(struct.unpack(f"<{len(value) // 4}f", value), dtype=np.float64)


# --- dataset records -------------------------------------------------------------------


@dataclass(frozen=True)
class ArFrame:
    """ARKit camera of one video frame, as stored (landscape image, OpenGL axes).

    Attributes:
        frame_id: index of the frame in the video.
        transform: (4, 4) camera-to-world transform; camera axes x right, y up, z back.
        intrinsics: (3, 3) K of the stored landscape image.
        width, height: size of the stored landscape image in pixels.
    """

    frame_id: int
    transform: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class Box3D:
    """Oriented 3D box of the object in the world frame: X = R (scale * x_local) + t.

    `x_local` spans [-0.5, 0.5]^3 (Objectron's unit box), so `scale` is the full size
    along each local axis, in metres.
    """

    rotation: np.ndarray
    translation: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class ObjectronSequence:
    """Cameras (in frame order) and annotated object boxes of one sequence."""

    frames: list[ArFrame]
    boxes: list[Box3D]


def _parse_camera(data: bytes, frame_id: int) -> ArFrame:
    # ARCamera: transform = 3, image_resolution_width = 5, height = 6, intrinsics = 7.
    values = {number: value for number, _, value in _decode_fields(data)}
    return ArFrame(
        frame_id=frame_id,
        transform=_floats(values[3]).reshape(4, 4),
        intrinsics=_floats(values[7]).reshape(3, 3),
        width=int(values.get(5, 0)),
        height=int(values.get(6, 0)),
    )


def _parse_box(data: bytes) -> Box3D:
    # Object: rotation = 4 (3x3 row-major), translation = 5, scale = 6.
    values = {number: value for number, _, value in _decode_fields(data)}
    return Box3D(
        rotation=_floats(values[4]).reshape(3, 3),
        translation=_floats(values[5]),
        scale=_floats(values[6]),
    )


def parse_sequence(data: bytes) -> ObjectronSequence:
    """Parses an Objectron annotation file (`Sequence` message).

    Sequence: objects = 1, frame_annotations = 2. FrameAnnotation: frame_id = 1,
    camera = 3. Proto3 omits fields equal to their default, so a missing frame_id is 0.
    """
    frames, boxes = [], []
    for number, _, value in _decode_fields(data):
        if number == 1:
            boxes.append(_parse_box(value))
        elif number == 2:
            fields = {n: v for n, _, v in _decode_fields(value)}
            if 3 in fields:
                frames.append(_parse_camera(fields[3], int(fields.get(1, 0))))
    frames.sort(key=lambda f: f.frame_id)
    return ObjectronSequence(frames=frames, boxes=boxes)


# --- geometry --------------------------------------------------------------------------

# OpenGL camera axes (x right, y up, z backward) -> OpenCV (x right, y down, z forward).
_GL_TO_CV = np.diag([1.0, -1.0, -1.0])

# Portrait camera axes from landscape ones for a clockwise image rotation:
# x' = -y, y' = x, z' = z.
_LAND_TO_PORTRAIT = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def arkit_to_opencv(transform: np.ndarray) -> CameraPose:
    """ARKit camera-to-world transform -> world-to-camera OpenCV pose (ADR-0005).

    The camera-to-world rotation with OpenCV axes is R_c2w diag(1, -1, -1); the
    world-to-camera rotation is its transpose, and t = -R C with C the optical centre.
    """
    T = np.asarray(transform, dtype=np.float64)
    R = (T[:3, :3] @ _GL_TO_CV).T
    C = T[:3, 3]
    return CameraPose(R=R, t=-R @ C)


def to_portrait(
    K: np.ndarray, pose: CameraPose, landscape_height: int
) -> tuple[np.ndarray, CameraPose]:
    """Re-expresses a landscape camera for the image rotated 90 degrees clockwise.

    Objectron videos are stored in landscape with a display rotation, and decoders
    (OpenCV, ffmpeg) return the rotated portrait frame. A landscape pixel (u, v) lands at
    (u', v') = (H - 1 - v, u), with H the landscape height. Rotating the camera axes
    (x' = -y, y' = x) and swapping the intrinsics reproduces exactly that mapping:
    fx' = fy, fy' = fx, cx' = H - 1 - cy, cy' = cx. The optical centre does not move.
    """
    K = np.asarray(K, dtype=np.float64)
    K_p = np.array(
        [
            [K[1, 1], 0.0, landscape_height - 1 - K[1, 2]],
            [0.0, K[0, 0], K[0, 2]],
            [0.0, 0.0, 1.0],
        ]
    )
    pose_p = CameraPose(R=_LAND_TO_PORTRAIT @ pose.R, t=_LAND_TO_PORTRAIT @ pose.t)
    return K_p, pose_p


def scale_intrinsics(K: np.ndarray, factor: float) -> np.ndarray:
    """K for the image resized by `factor` (pixel centres: c' = (c + 0.5) s - 0.5)."""
    K_s = np.asarray(K, dtype=np.float64).copy()
    K_s[0, 0] *= factor
    K_s[1, 1] *= factor
    K_s[0, 2] = (K_s[0, 2] + 0.5) * factor - 0.5
    K_s[1, 2] = (K_s[1, 2] + 0.5) * factor - 0.5
    return K_s


def median_intrinsics(Ks: list[np.ndarray]) -> np.ndarray:
    """Element-wise median of per-frame intrinsics: one fixed K for the pipeline.

    ARKit refines K every frame (autofocus changes the focal length by ~1.5 %); the
    pipeline assumes a single K (ADR-0002), and the median ignores outlier frames.
    """
    return np.median(np.stack([np.asarray(K, dtype=np.float64) for K in Ks]), axis=0)


def box_corners(box: Box3D) -> np.ndarray:
    """(8, 3) world coordinates of the box corners."""
    signs = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    return (signs * box.scale) @ box.rotation.T + box.translation


def points_in_box(points: np.ndarray, box: Box3D, margin: float = 0.0) -> np.ndarray:
    """(N,) bool: which points lie inside the box enlarged by `margin` (relative).

    margin = 0.1 makes every side 10 % longer. Points are moved into the box frame
    (x_local = R^T (X - t) / scale) and tested against [-0.5, 0.5] * (1 + margin).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    local = (pts - box.translation) @ box.rotation / box.scale
    return np.all(np.abs(local) <= 0.5 * (1.0 + margin), axis=1)
