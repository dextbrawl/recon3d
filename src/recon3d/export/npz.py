"""NumPy `.npz` writer and in-memory array access (ADR-0003 secondary format).

Keys stored in the archive:
- `points`: (N, 3) float32
- `errors`: (N,) float32
- `colors`: (N, 3) uint8, present ONLY when the result has colors. Omitting the key (rather
  than storing an empty/object array) keeps the file loadable with `allow_pickle=False`
  and lets consumers test `"colors" in data.files`.
"""

from pathlib import Path

import numpy as np

from recon3d.sfm.types import ReconstructionResult


def _reject_non_finite(result: ReconstructionResult) -> None:
    if not (np.all(np.isfinite(result.points)) and np.all(np.isfinite(result.errors))):
        raise ValueError("Refusing to export a point cloud with non-finite (NaN/Inf) values")


def export_to_arrays(result: ReconstructionResult) -> tuple[np.ndarray, np.ndarray | None]:
    """Returns `(points, colors)` in memory with no disk I/O.

    `points` is (N, 3) float32 and `colors` is (N, 3) uint8 or None, matching the dtypes of
    the PLY and `.npz` files. `np.asarray(..., dtype=...)` only copies when the dtype differs.
    """
    points = np.asarray(result.points, dtype=np.float32)
    colors = None if result.colors is None else np.asarray(result.colors, dtype=np.uint8)
    return points, colors


def write_npz(result: ReconstructionResult, path: str | Path) -> Path:
    """Writes points, errors and optional colors to a compressed `.npz` archive.

    Returns:
        The path written to.

    Raises:
        ValueError: If any point coordinate or reprojection error is NaN or Inf; nothing is
            written to disk in that case.
    """
    _reject_non_finite(result)
    path = Path(path)
    arrays = {
        "points": result.points.astype(np.float32),
        "errors": result.errors.astype(np.float32),
    }
    if result.colors is not None:
        arrays["colors"] = result.colors.astype(np.uint8)
    # Write through a file handle so numpy does not append ".npz" to a custom suffix.
    with path.open("wb") as f:
        np.savez_compressed(f, **arrays)
    return path
