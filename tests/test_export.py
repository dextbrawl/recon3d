import numpy as np
import pytest

from recon3d.export import read_ply, write_ply
from recon3d.sfm import CameraPose, ReconstructionResult


def _result(points, errors, colors=None) -> ReconstructionResult:
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3)), CameraPose(R=np.eye(3), t=[1.0, 0, 0])]
    return ReconstructionResult(points=points, errors=errors, poses=poses, colors=colors)


def test_ply_header_is_binary_little_endian_with_scale_comment(tmp_path):
    result = _result(
        points=np.array([[0.0, 0.0, 1.0], [1.0, 2.0, 3.0]]),
        errors=np.array([0.1, 0.2]),
        colors=np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
    )
    path = tmp_path / "cloud.ply"

    write_ply(result, path)

    raw = path.read_bytes()
    header = raw[: raw.index(b"end_header\n") + len(b"end_header\n")].decode("ascii")
    assert header.splitlines() == [
        "ply",
        "format binary_little_endian 1.0",
        "comment scale: arbitrary (unit baseline)",
        "element vertex 2",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property float reprojection_error",
        "end_header",
    ]
    # 2 vertices x (3 float32 + 3 uint8 + 1 float32) = 2 x 19 bytes of payload
    assert len(raw) - len(header) == 2 * 19


def test_ply_round_trip_is_bit_exact(tmp_path):
    rng = np.random.default_rng(0)
    n = 500
    result = _result(
        points=rng.normal(size=(n, 3)).astype(np.float32),
        errors=rng.uniform(0.0, 2.0, size=n).astype(np.float32),
        colors=rng.integers(0, 256, size=(n, 3), dtype=np.uint8),
    )
    path = write_ply(result, tmp_path / "cloud.ply")

    cloud = read_ply(path)

    assert cloud.points.dtype == np.float32 and cloud.points.shape == (n, 3)
    assert cloud.colors.dtype == np.uint8 and cloud.colors.shape == (n, 3)
    assert cloud.errors.dtype == np.float32 and cloud.errors.shape == (n,)
    np.testing.assert_array_equal(cloud.points, result.points)
    np.testing.assert_array_equal(cloud.colors, result.colors)
    np.testing.assert_array_equal(cloud.errors, result.errors)
    assert "scale: arbitrary (unit baseline)" in cloud.comments
    assert np.all(np.isfinite(cloud.points)) and np.all(np.isfinite(cloud.errors))


def test_ply_round_trip_without_colors(tmp_path):
    result = _result(points=np.array([[0.5, -1.0, 2.0]]), errors=np.array([0.25]))
    cloud = read_ply(write_ply(result, tmp_path / "cloud.ply"))

    assert cloud.colors is None
    np.testing.assert_array_equal(cloud.points, [[0.5, -1.0, 2.0]])
    np.testing.assert_array_equal(cloud.errors, [0.25])


@pytest.mark.parametrize(
    ("points", "errors"),
    [
        ([[0.0, 0.0, 1.0], [np.nan, 0.0, 1.0]], [0.1, 0.2]),
        ([[0.0, 0.0, 1.0], [0.0, np.inf, 1.0]], [0.1, 0.2]),
        ([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], [0.1, np.nan]),
    ],
    ids=["nan-point", "inf-point", "nan-error"],
)
def test_ply_writer_rejects_non_finite_values_before_touching_disk(tmp_path, points, errors):
    result = _result(points=np.array(points), errors=np.array(errors))
    path = tmp_path / "cloud.ply"

    with pytest.raises(ValueError, match="non-finite"):
        write_ply(result, path)
    assert not path.exists()
