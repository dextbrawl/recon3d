import json

import numpy as np
import pytest

from recon3d.export import export_to_arrays, read_ply, write_metadata, write_npz, write_ply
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


def test_npz_round_trip_is_bit_exact(tmp_path):
    rng = np.random.default_rng(1)
    n = 300
    result = _result(
        points=rng.normal(size=(n, 3)).astype(np.float32),
        errors=rng.uniform(0.0, 2.0, size=n).astype(np.float32),
        colors=rng.integers(0, 256, size=(n, 3), dtype=np.uint8),
    )

    with np.load(write_npz(result, tmp_path / "cloud.npz")) as data:
        assert set(data.files) == {"points", "errors", "colors"}
        assert data["points"].dtype == np.float32
        assert data["errors"].dtype == np.float32
        assert data["colors"].dtype == np.uint8
        np.testing.assert_array_equal(data["points"], result.points)
        np.testing.assert_array_equal(data["errors"], result.errors)
        np.testing.assert_array_equal(data["colors"], result.colors)

    # `colors` key is omitted (not stored as None) when the result has no colors.
    plain = _result(points=np.zeros((2, 3)), errors=np.zeros(2))
    with np.load(write_npz(plain, tmp_path / "plain.npz")) as data:
        assert set(data.files) == {"points", "errors"}

    # Non-finite values are rejected before anything is written, like write_ply.
    bad = _result(points=np.array([[np.nan, 0.0, 1.0], [0.0, 0.0, 1.0]]), errors=np.zeros(2))
    with pytest.raises(ValueError, match="non-finite"):
        write_npz(bad, tmp_path / "bad.npz")
    assert not (tmp_path / "bad.npz").exists()


def test_export_to_arrays_returns_canonical_points_and_colors():
    n = 4
    colors = np.arange(n * 3, dtype=np.uint8).reshape(n, 3)
    result = _result(points=np.ones((n, 3)), errors=np.zeros(n), colors=colors)

    points, out_colors = export_to_arrays(result)

    assert isinstance(points, np.ndarray) and isinstance(out_colors, np.ndarray)
    assert points.shape == (n, 3) and points.dtype == np.float32
    assert out_colors.shape == (n, 3) and out_colors.dtype == np.uint8
    np.testing.assert_array_equal(out_colors, colors)

    no_color_points, no_colors = export_to_arrays(_result(np.ones((n, 3)), np.zeros(n)))
    assert no_color_points.shape == (n, 3) and no_colors is None


def test_metadata_json_schema_and_camera_centers(tmp_path):
    angle = np.deg2rad(30.0)
    rot_y = np.array(
        [[np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]]
    )
    poses = [CameraPose(R=np.eye(3), t=np.zeros(3)), CameraPose(R=rot_y, t=[1.0, 0.2, -0.5])]
    points = np.array([[0.0, 0.0, 1.0], [1.0, -2.0, 3.0], [-1.0, 4.0, 2.0]])
    errors = np.array([0.5, 1.0, 1.5])
    result = ReconstructionResult(points=points, errors=errors, poses=poses)

    path = write_metadata(result, tmp_path / "metadata.json")

    text = path.read_text()
    meta = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-finite {c} in JSON"))
    assert meta["point_count"] == 3
    assert meta["scale"] == "arbitrary"
    assert meta["coordinate_convention"] == "opencv_vision"
    description = meta["coordinate_convention_description"]
    for expected in ("world-to-camera", "+X right", "+Y down", "+Z forward"):
        assert expected in description
    assert meta["reprojection_error_rmse"] == pytest.approx(np.sqrt(np.mean([0.25, 1.0, 2.25])))
    assert meta["reprojection_error_median"] == pytest.approx(1.0)
    assert meta["bounding_box"] == {"min": [-1.0, -2.0, 1.0], "max": [1.0, 4.0, 3.0]}
    assert meta["camera_count"] == 2 == len(meta["cameras"])
    for cam, pose in zip(meta["cameras"], poses, strict=True):
        R, t, C = np.array(cam["R"]), np.array(cam["t"]), np.array(cam["center"])
        assert R.shape == (3, 3) and t.shape == (3,) and C.shape == (3,)
        np.testing.assert_allclose(R, pose.R)
        np.testing.assert_allclose(C, -R.T @ t, atol=1e-12)
