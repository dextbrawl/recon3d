"""Binary little-endian PLY writer for sparse point clouds (ADR-0003).

The file is written directly from a NumPy structured array, so no third-party PLY
library (e.g. Open3D) is involved and custom properties such as `reprojection_error`
and header comments are fully under our control.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from recon3d.sfm.types import ReconstructionResult

SCALE_COMMENT = "comment scale: arbitrary (unit baseline)"

# PLY property name -> (PLY type name, little-endian NumPy dtype)
_XYZ = [("x", "float", "<f4"), ("y", "float", "<f4"), ("z", "float", "<f4")]
_RGB = [("red", "uchar", "u1"), ("green", "uchar", "u1"), ("blue", "uchar", "u1")]
_ERROR = [("reprojection_error", "float", "<f4")]


def write_ply(result: ReconstructionResult, path: str | Path) -> Path:
    """Writes the reconstruction's points to a binary little-endian PLY file.

    Each vertex holds `x, y, z` (float32), optional `red, green, blue` (uint8, only when
    `result.colors` is set) and `reprojection_error` (float32).

    Returns:
        The path written to.

    Raises:
        ValueError: If any point coordinate or reprojection error is NaN or Inf; nothing is
            written to disk in that case.
    """
    if not (np.all(np.isfinite(result.points)) and np.all(np.isfinite(result.errors))):
        raise ValueError("Refusing to export a point cloud with non-finite (NaN/Inf) values")

    path = Path(path)
    properties = _XYZ + (_RGB if result.colors is not None else []) + _ERROR

    vertices = np.empty(len(result.points), dtype=[(name, dt) for name, _, dt in properties])
    vertices["x"], vertices["y"], vertices["z"] = result.points.T
    if result.colors is not None:
        vertices["red"], vertices["green"], vertices["blue"] = result.colors.T
    vertices["reprojection_error"] = result.errors

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        SCALE_COMMENT,
        f"element vertex {len(vertices)}",
        *(f"property {ply_type} {name}" for name, ply_type, _ in properties),
        "end_header",
    ]
    with path.open("wb") as f:
        f.write(("\n".join(header_lines) + "\n").encode("ascii"))
        f.write(vertices.tobytes())
    return path


_PLY_TO_NUMPY = {"float": "<f4", "uchar": "u1"}


@dataclass(frozen=True)
class PlyCloud:
    """Vertex arrays parsed back from a PLY file written by `write_ply`."""

    points: np.ndarray
    errors: np.ndarray
    colors: np.ndarray | None
    comments: list[str]


def read_ply(path: str | Path) -> PlyCloud:
    """Minimal NumPy parser for the binary little-endian PLY files produced by `write_ply`.

    Independent from Open3D so round-trip tests can check every byte, including the
    custom `reprojection_error` property and the header comments.
    """
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    header = raw[:end].decode("ascii").splitlines()

    if header[0] != "ply" or header[1] != "format binary_little_endian 1.0":
        raise ValueError(f"Unsupported PLY format: {header[:2]}")

    comments, fields, vertex_count = [], [], 0
    for line in header[2:-1]:
        keyword, _, rest = line.partition(" ")
        if keyword == "comment":
            comments.append(rest)
        elif keyword == "element":
            name, count = rest.split()
            if name != "vertex":
                raise ValueError(f"Unsupported PLY element: {name}")
            vertex_count = int(count)
        elif keyword == "property":
            ply_type, name = rest.split()
            fields.append((name, _PLY_TO_NUMPY[ply_type]))

    vertices = np.frombuffer(raw, dtype=fields, count=vertex_count, offset=end)
    names = vertices.dtype.names
    points = np.column_stack([vertices["x"], vertices["y"], vertices["z"]])
    colors = None
    if "red" in names:
        colors = np.column_stack([vertices["red"], vertices["green"], vertices["blue"]])
    return PlyCloud(
        points=points,
        errors=vertices["reprojection_error"].copy(),
        colors=colors,
        comments=comments,
    )
