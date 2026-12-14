import json

import numpy as np
import pytest

from recon3d.eval import absolute_trajectory_error
from recon3d.export import read_ply
from recon3d.ingest import Keyframe
from recon3d.ingest.synthetic_clip import render_synthetic_clip
from recon3d.reconstruct import ReconstructionConfig, reconstruct
from recon3d.sfm import InsufficientMatchesError


@pytest.fixture(scope="module")
def sphere_clip():
    return render_synthetic_clip(shape="sphere", num_views=8, seed=0)


def test_rendered_clip_is_deterministic_and_masked(sphere_clip):
    again = render_synthetic_clip(shape="sphere", num_views=2, seed=0)
    kf = sphere_clip.keyframes[0]

    assert np.array_equal(kf.image, again.keyframes[0].image)
    assert kf.mask.dtype == bool and kf.mask.shape == kf.image.shape[:2]
    assert 0.05 < kf.mask.mean() < 0.5  # the object fills a reasonable part of the frame
    assert np.all(kf.image[0, :] == kf.image[0, 0])  # plain background row
    assert kf.image[kf.mask].std() > 20.0  # textured object
    assert np.allclose(sphere_clip.poses[0].R, np.eye(3))
    assert np.isclose(np.linalg.norm(sphere_clip.poses[1].t), 1.0)


def test_reconstructs_synthetic_clip_end_to_end(sphere_clip, tmp_path):
    output = reconstruct(sphere_clip.keyframes, tmp_path)

    for name in ("reconstruction.ply", "reconstruction.npz", "metadata.json"):
        assert (tmp_path / name).is_file()
        assert output.files[name] == tmp_path / name
    assert output.registered == [kf.index for kf in sphere_clip.keyframes]
    gt = [sphere_clip.poses[i] for i in range(len(sphere_clip.keyframes))]
    assert absolute_trajectory_error(output.result.poses, gt).rmse < 0.02
    assert output.ba_report.final_rmse < 0.5
    assert len(output.result.points) > 500


def test_artifacts_are_mutually_consistent(sphere_clip, tmp_path):
    output = reconstruct(sphere_clip.keyframes, tmp_path)

    ply = read_ply(tmp_path / "reconstruction.ply")
    npz = np.load(tmp_path / "reconstruction.npz")
    meta = json.loads((tmp_path / "metadata.json").read_text())

    n = len(output.result.points)
    assert len(ply.points) == len(npz["points"]) == meta["point_count"] == n
    assert np.array_equal(ply.points, npz["points"])
    assert np.array_equal(ply.errors, npz["errors"])
    rmse = float(np.sqrt(np.mean(npz["errors"].astype(np.float64) ** 2)))
    assert np.isclose(meta["reprojection_error_rmse"], rmse, rtol=1e-6)
    assert meta["camera_count"] == len(output.registered)
    assert ply.colors is not None and np.array_equal(ply.colors, npz["colors"])


def test_fewer_than_two_keyframes_is_rejected(sphere_clip, tmp_path):
    with pytest.raises(ValueError, match="2 keyframes"):
        reconstruct(sphere_clip.keyframes[:1], tmp_path)


def test_textureless_keyframes_fail_with_descriptive_error(sphere_clip, tmp_path):
    K = sphere_clip.keyframes[0].K
    blank = np.full((600, 800, 3), 40, np.uint8)
    keyframes = [Keyframe(i, blank, np.ones((600, 800), bool), K) for i in range(3)]

    with pytest.raises(InsufficientMatchesError):
        reconstruct(keyframes, tmp_path, ReconstructionConfig())
    assert not (tmp_path / "reconstruction.ply").exists()


def test_tilted_cube_clip_reconstructs_too(tmp_path):
    clip = render_synthetic_clip(shape="cube", size=0.8, num_views=6, seed=1)

    output = reconstruct(clip.keyframes, tmp_path)

    assert output.registered == list(range(6))
    assert absolute_trajectory_error(output.result.poses, clip.poses).rmse < 0.02
